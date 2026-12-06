"""
Benchmark Pipeline: chunking, embedding and retrieval-strategy comparison in one run.

The corpus is parsed (and OCR'd) once, then:

  Part 1 - chunking: balanced (500/100) vs coarsed (1024/256), both embedded with
           TF-IDF and scored on the golden set.
  Part 2 - embeddings: the balanced chunks embedded with nomic-embed-text (Ollama),
           FastText and TF-IDF, each scored on the same questions.
  Part 3 - retrieval strategies: always nomic-embed-text (Ollama), whichever model wins
           part 2, is used to compare
             baseline_hybrid - BM25 + FAISS rank fusion over all chunks
             modality_aware  - detects whether a question is about a table or an image
                               and searches only chunks of that modality
           with Recall@5 also broken down by the modality of each question's source.

Only golden-set questions whose source document is in the benchmarked corpus are used
(questions with no source document are excluded). The same questions are used for every
row, so rows are comparable. Retrieval is hybrid BM25 + FAISS with rank fusion; a hit
means the source document appears in the top 5 chunks.

Metrics: Recall@5, MRR@5 and average query latency (includes query embedding).

Fixed locations (see src/utils/pipeline_paths.py; [domain_name] is the domain in
config/default.yaml). The benchmark runs on a hand-picked set of documents:
    reads:   data/[domain_name]/raw/benchmark_corpus/
             data/[domain_name]/raw/benchmark_golden_set.json
             (falls back to raw/golden_set.json, with a notice, if that file is missing)
    writes:  data/[domain_name]/processed/benchmark_extracted_images/
             data/[domain_name]/processed/chunking_[balanced|coarsed]/chunk_cache.json
             data/[domain_name]/processed/embedding_[model]/   (the saved indexes)
             data/[domain_name]/evaluation/chunking_comparison/results.csv
             data/[domain_name]/evaluation/embedding_comparison/results.csv
             data/[domain_name]/evaluation/retrieval_strategies/results.csv
             data/[domain_name]/evaluation/retrieval_strategies/per_question.csv

Usage:
    python -m src.scripts.benchmark_pipeline

    # First 5 documents of the benchmark corpus
    python -m src.scripts.benchmark_pipeline --limit-doc 5

Arguments:
    --limit-doc: Use only the first N documents (default: the whole benchmark corpus)
    -v, --verbose: Verbose logging
"""

import argparse
import csv
import gc
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.data.ingest import (
    CHUNK_PRESETS,
    build_chunks_from_assets,
    extract_corpus_assets,
    write_chunk_cache,
)
from src.embeddings.encoder import EmbeddingEncoder
from src.evaluation.metrics_calculator import mrr_at_k, recall_at_k
from src.retrieval.retriever import HybridRetriever
from src.utils import pipeline_paths as paths
from src.utils.config_loader import load_config

TOP_K = 5

MODEL_LABELS = {
    "nomic-embed-text": "nomic-embed-text (Ollama)",
    "fasttext": "FastText",
    "tfidf": "TF-IDF",
}

PART3_MODEL = "nomic-embed-text"  # part 3 always uses this model, not the part 2 winner

CHUNKING_FIELDS = [
    "config",
    "chunk_size",
    "overlap",
    "chunks",
    "queries",
    "hits",
    "recall_at_5",
    "mrr",
    "avg_latency_ms",
]
EMBEDDING_FIELDS = [
    "model",
    "status",
    "embedding_dim",
    "chunks",
    "load_seconds",
    "encode_seconds",
    "time_per_chunk_ms",
    "queries",
    "hits",
    "recall_at_5",
    "mrr",
    "avg_latency_ms",
    "used_for_part3",
]

CANDIDATES = 100  # taken from each of BM25 and FAISS before rank fusion
RRF_K = 60
MIN_QUESTIONS_PER_MODALITY = 5

IMAGE_CUES = (
    "diagram",
    "figure",
    "image",
    "picture",
    "illustration",
    "screenshot",
    "flowchart",
    "wheel",
)
TABLE_CUES = ("table", "tabular", "matrix", "spreadsheet", "row", "column")

STRATEGY_FIELDS = [
    "strategy",
    "embedding_model",
    "queries",
    "hits",
    "recall_at_5",
    "mrr",
    "avg_latency_ms",
    "n_text_questions",
    "n_table_questions",
    "n_image_questions",
    "recall_at_5_text_questions",
    "recall_at_5_table_questions",
    "recall_at_5_image_questions",
]
STRATEGY_DETAIL_FIELDS = [
    "strategy",
    "question_id",
    "question",
    "question_source_modality",
    "detected_intent",
    "searched_modality",
    "expected_document",
    "hit",
    "reciprocal_rank",
    "top_document",
    "latency_ms",
]


def setup_logging(verbose: bool = False):
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def select_questions(golden_set: List[Dict], document_ids: set) -> List[Dict]:
    """Golden-set questions that can be answered from the benchmarked corpus."""
    usable = [
        q
        for q in golden_set
        if q.get("question")
        and q.get("source_document_id")
        and q["source_document_id"] in document_ids
    ]

    no_source = sum(1 for q in golden_set if not q.get("source_document_id"))
    print(
        f"Golden set: {len(golden_set)} questions, {len(usable)} usable "
        f"({no_source} have no source document, "
        f"{len(golden_set) - no_source - len(usable)} refer to documents outside this corpus)"
    )

    by_modality: Dict[str, int] = {}
    for q in usable:
        key = q.get("source_modality") or "unknown"
        by_modality[key] = by_modality.get(key, 0) + 1
    print(f"Usable questions by source modality: {by_modality}")
    thin = [
        m
        for m in ("text", "table", "image")
        if by_modality.get(m, 0) < MIN_QUESTIONS_PER_MODALITY
    ]
    if thin:
        print(
            f"WARNING: fewer than {MIN_QUESTIONS_PER_MODALITY} questions for {thin}; "
            "per-modality results for those are anecdotal"
        )
    return usable


def evaluate_retrieval(encoder: EmbeddingEncoder, questions: List[Dict]) -> Dict:
    """Recall@5, MRR@5 and latency of hybrid retrieval over the given questions."""
    retriever = HybridRetriever(encoder=encoder, config={}, indexes_dir=".")

    # Untimed first call so lazy model loading does not count as query latency
    retriever.retrieve(questions[0]["question"], top_k=TOP_K)

    hits = 0
    reciprocal_ranks = []
    latencies = []
    for item in questions:
        started = time.perf_counter()
        results = retriever.retrieve(item["question"], top_k=TOP_K)
        latencies.append((time.perf_counter() - started) * 1000)

        expected = item["source_document_id"]
        hits += int(recall_at_k(results, expected, k=TOP_K))
        reciprocal_ranks.append(mrr_at_k(results, expected, k=TOP_K))

    return {
        "queries": len(questions),
        "hits": hits,
        "recall_at_5": round(hits / len(questions) * 100, 2),
        "mrr": round(float(np.mean(reciprocal_ranks)), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
    }


def write_csv(path: str, rows: List[Dict], fields: List[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_chunking_comparison(chunk_sets, questions, domain) -> List[Dict]:
    print("\n" + "=" * 70)
    print("PART 1: CHUNKING COMPARISON (TF-IDF embeddings)")
    print("=" * 70)

    rows = []
    for name, (chunks, _) in chunk_sets.items():
        preset = CHUNK_PRESETS[name]
        print(
            f"\n[{name}] size {preset['chunk_size']}, overlap {preset['overlap']}: {len(chunks)} chunks"
        )

        chunk_file = (
            Path(paths.resolve(paths.CHUNKING_DIR, domain, name=name))
            / "chunk_cache.json"
        )
        write_chunk_cache(chunks, str(chunk_file))
        print(f"  Chunks saved: {chunk_file}")

        encoder, _ = EmbeddingEncoder.build_for_pipeline(chunks, requested="tfidf")
        metrics = evaluate_retrieval(encoder, questions)
        rows.append(
            {
                "config": name,
                "chunk_size": preset["chunk_size"],
                "overlap": preset["overlap"],
                "chunks": len(chunks),
                **metrics,
            }
        )
        del encoder
        gc.collect()

    output_csv = paths.evaluation_file(domain, paths.TEST_CHUNKING, paths.RESULTS_CSV)
    write_csv(output_csv, rows, CHUNKING_FIELDS)

    print(
        f"\n{'Config':<12} {'Size/Overlap':<14} {'Chunks':<9} {'Recall@5':<10} {'MRR@5':<8} {'Latency (ms)'}"
    )
    print("-" * 66)
    for r in rows:
        print(
            f"{r['config']:<12} {str(r['chunk_size']) + '/' + str(r['overlap']):<14} "
            f"{r['chunks']:<9} {str(r['recall_at_5']) + '%':<10} {r['mrr']:<8} {r['avg_latency_ms']}"
        )
    print(f"\nSaved: {output_csv}")
    return rows


def run_embedding_comparison(
    chunks, questions, domain
) -> Tuple[List[Dict], Optional[Dict]]:
    """Score every embedding model. Returns (rows, part3) where part3 keeps the
    PART3_MODEL encoder (indexes in memory) for part 3, or None if it could not be built.
    """
    print("\n" + "=" * 70)
    print("PART 2: EMBEDDING COMPARISON (balanced chunks)")
    print("=" * 70)

    rows = []
    part3 = None
    for model in EmbeddingEncoder.PIPELINE_MODELS:
        label = MODEL_LABELS[model]
        print(f"\n[{label}] {len(chunks)} chunks")
        row = {"model": label, "chunks": len(chunks)}

        try:
            encoder, build = EmbeddingEncoder.build_for_pipeline(
                chunks,
                requested=model,
                output_dir=paths.resolve(paths.EMBEDDING_DIR, domain, name=model),
            )
            metrics = evaluate_retrieval(encoder, questions)
        except Exception as e:
            # One unavailable or failing model must not stop the others
            row["status"] = f"skipped: {e}"
            print(f"  SKIPPED: {e}")
            rows.append(row)
            continue

        row.update(
            {
                "status": "ok",
                "embedding_dim": build["embedding_dim"],
                "load_seconds": build["load_seconds"],
                "encode_seconds": build["encode_seconds"],
                "time_per_chunk_ms": build["time_per_chunk_ms"],
                **metrics,
            }
        )
        rows.append(row)

        if model == PART3_MODEL:
            part3 = {"label": label, "encoder": encoder, "row": row}
        else:
            del encoder
        gc.collect()

    if part3:
        part3["row"]["used_for_part3"] = "yes"
    output_csv = paths.evaluation_file(domain, paths.TEST_EMBEDDING, paths.RESULTS_CSV)
    write_csv(output_csv, rows, EMBEDDING_FIELDS)

    print(
        f"\n{'Model':<28} {'Dims':<6} {'Load (s)':<9} {'Encode (s)':<11} "
        f"{'Recall@5':<10} {'MRR@5':<8} {'Latency (ms)'}"
    )
    print("-" * 88)
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['model']:<28} {r['status']}")
            continue
        print(
            f"{r['model']:<28} {r['embedding_dim']:<6} {r['load_seconds']:<9} "
            f"{r['encode_seconds']:<11} {str(r['recall_at_5']) + '%':<10} "
            f"{r['mrr']:<8} {r['avg_latency_ms']}"
        )
    if part3:
        print(f"\nModel used for part 3: {part3['label']}")
    print(f"Saved: {output_csv}")
    return rows, part3


def detect_modality(question: str) -> str:
    """Guess whether a question is about an image, a table, or plain text."""
    lowered = question.lower()

    def mentions(cues) -> int:
        return sum(1 for cue in cues if re.search(rf"\b{cue}s?\b", lowered))

    image_hits, table_hits = mentions(IMAGE_CUES), mentions(TABLE_CUES)
    if image_hits > table_hits:
        return "image"
    if table_hits > image_hits:
        return "table"
    return "text"


class StrategySearcher:
    """Hybrid search over an encoder's indexes, optionally limited to one chunk modality."""

    def __init__(self, encoder: EmbeddingEncoder):
        self.encoder = encoder
        self.chunks = encoder.chunks

        positions: Dict[str, List[int]] = {}
        for position, chunk in enumerate(self.chunks):
            positions.setdefault(chunk.get("modality", "text"), []).append(position)
        self.ids_by_modality = {
            modality: np.array(ids, dtype=np.int64)
            for modality, ids in positions.items()
        }

    def _sparse_ranking(
        self, question: str, allowed: Optional[np.ndarray]
    ) -> List[int]:
        scores = self.encoder.bm25_index.get_scores(question.lower().split())
        if allowed is not None:
            masked = np.full(scores.shape, -np.inf)
            masked[allowed] = scores[allowed]
            scores = masked
        order = np.argsort(scores)[::-1][:CANDIDATES]
        return [int(i) for i in order if scores[i] > 0]

    def _dense_ranking(self, question: str, allowed: Optional[np.ndarray]) -> List[int]:
        import faiss

        vector = self.encoder.encode_query(question).astype(np.float32).reshape(1, -1)
        params = None
        if allowed is not None:
            params = faiss.SearchParameters()
            params.sel = faiss.IDSelectorBatch(allowed)
        _, ids = self.encoder.faiss_index.search(vector, CANDIDATES, params=params)
        return [int(i) for i in ids[0] if i >= 0]

    def search(
        self, question: str, modality: Optional[str] = None
    ) -> Tuple[List[Dict], str]:
        """Top chunks by reciprocal rank fusion. Returns (chunks, modality searched).

        The modality filter is applied inside both searches, not on their output, so
        rare modalities are not lost when they fall outside the top candidates.
        """
        allowed = self.ids_by_modality.get(modality) if modality else None
        searched = modality if allowed is not None else "all"

        fused: Dict[int, float] = {}
        for ranking in (
            self._sparse_ranking(question, allowed),
            self._dense_ranking(question, allowed),
        ):
            for rank, position in enumerate(ranking, 1):
                fused[position] = fused.get(position, 0.0) + 1.0 / (RRF_K + rank)

        if not fused and allowed is not None:
            return self.search(question)

        best = sorted(fused, key=fused.get, reverse=True)[:TOP_K]
        return [self.chunks[p] for p in best], searched


def _baseline_strategy(searcher: StrategySearcher, question: str, intent: str):
    return searcher.search(question)


def _modality_aware_strategy(searcher: StrategySearcher, question: str, intent: str):
    return searcher.search(question, modality=intent)


STRATEGIES = {
    "baseline_hybrid": _baseline_strategy,
    "modality_aware": _modality_aware_strategy,
}


def _percent(hits: List[bool]):
    return round(sum(hits) / len(hits) * 100, 2) if hits else ""


def run_strategy_comparison(
    encoder: EmbeddingEncoder,
    model_label: str,
    questions: List[Dict],
    domain: str,
) -> List[Dict]:
    print("\n" + "=" * 70)
    print(f"PART 3: RETRIEVAL STRATEGY COMPARISON ({model_label})")
    print("=" * 70)

    searcher = StrategySearcher(encoder)
    searcher.search("warm up")  # untimed: the first query may load the model

    summary, detail = [], []
    for name, strategy in STRATEGIES.items():
        reciprocal_ranks, latencies = [], []
        hits_by_source: Dict[str, List[bool]] = {"text": [], "table": [], "image": []}

        for item in questions:
            intent = detect_modality(item["question"])
            started = time.perf_counter()
            chunks, searched = strategy(searcher, item["question"], intent)
            latency_ms = (time.perf_counter() - started) * 1000

            expected = item["source_document_id"]
            hit = recall_at_k(chunks, expected, k=TOP_K)
            rr = mrr_at_k(chunks, expected, k=TOP_K)

            source = item.get("source_modality") or "unknown"
            hits_by_source.setdefault(source, []).append(hit)
            reciprocal_ranks.append(rr)
            latencies.append(latency_ms)
            detail.append(
                {
                    "strategy": name,
                    "question_id": item.get("question_id"),
                    "question": item["question"],
                    "question_source_modality": source,
                    "detected_intent": intent,
                    "searched_modality": searched,
                    "expected_document": expected,
                    "hit": int(hit),
                    "reciprocal_rank": round(rr, 4),
                    "top_document": chunks[0].get("document_id") if chunks else "",
                    "latency_ms": round(latency_ms, 2),
                }
            )

        total_hits = sum(sum(v) for v in hits_by_source.values())
        summary.append(
            {
                "strategy": name,
                "embedding_model": model_label,
                "queries": len(questions),
                "hits": total_hits,
                "recall_at_5": round(total_hits / len(questions) * 100, 2),
                "mrr": round(float(np.mean(reciprocal_ranks)), 4),
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
                **{
                    f"n_{m}_questions": len(hits_by_source[m])
                    for m in ("text", "table", "image")
                },
                **{
                    f"recall_at_5_{m}_questions": _percent(hits_by_source[m])
                    for m in ("text", "table", "image")
                },
            }
        )

    summary_csv = paths.evaluation_file(
        domain, paths.TEST_STRATEGIES, paths.RESULTS_CSV
    )
    detail_csv = paths.evaluation_file(
        domain, paths.TEST_STRATEGIES, paths.PER_QUESTION_CSV
    )
    write_csv(summary_csv, summary, STRATEGY_FIELDS)
    write_csv(detail_csv, detail, STRATEGY_DETAIL_FIELDS)

    print(
        f"\n{'Strategy':<18} {'Recall@5':<10} {'MRR@5':<8} {'Latency (ms)':<14} "
        "Recall@5 by question source (n)"
    )
    print("-" * 90)
    for r in summary:
        by_source = ", ".join(
            f"{m}={r[f'recall_at_5_{m}_questions']}% (n={r[f'n_{m}_questions']})"
            for m in ("text", "table", "image")
            if r[f"n_{m}_questions"]
        )
        print(
            f"{r['strategy']:<18} {str(r['recall_at_5']) + '%':<10} {r['mrr']:<8} "
            f"{r['avg_latency_ms']:<14} {by_source}"
        )
    print(f"\nSaved: {summary_csv}\n       {detail_csv}")
    return summary


def run_benchmark_pipeline(
    domain: str,
    limit_doc,
    min_chunk_chars: int = 50,
) -> int:
    started = time.time()

    corpus_dir = paths.resolve(paths.BENCHMARK_CORPUS_DIR, domain)
    images_root = paths.resolve(paths.BENCHMARK_EXTRACTED_IMAGES_DIR, domain)
    golden_set_path = paths.resolve(paths.BENCHMARK_GOLDEN_SET, domain)

    print("\n" + "=" * 70)
    print("BENCHMARK PIPELINE")
    print("=" * 70)
    print(f"Corpus:     {corpus_dir}" + (f" (first {limit_doc})" if limit_doc else ""))

    problem = paths.corpus_problem(corpus_dir)
    if problem:
        print(f"ERROR: {problem}")
        return 1

    if not Path(golden_set_path).exists():
        fallback = paths.resolve(paths.GOLDEN_SET, domain)
        print(f"NOTE: {golden_set_path} not found; using {fallback} instead")
        golden_set_path = fallback
    print(f"Golden set: {golden_set_path}")

    if not Path(golden_set_path).exists():
        print(f"ERROR: golden set not found: {golden_set_path}")
        return 1
    with open(golden_set_path, "r", encoding="utf-8") as f:
        golden_set = json.load(f)

    print("\nExtracting documents and OCR (once for all parts)")
    extraction = extract_corpus_assets(corpus_dir, images_root, limit_docs=limit_doc)
    if not extraction["documents"]:
        print(f"ERROR: no documents could be read from {corpus_dir}")
        return 1
    for item in extraction["failed"]:
        print(f"WARNING: {item['document']} failed and is excluded: {item['error']}")

    chunk_sets = {
        name: build_chunks_from_assets(
            extraction["documents"],
            preset["chunk_size"],
            preset["overlap"],
            min_chunk_chars,
        )
        for name, preset in CHUNK_PRESETS.items()
    }

    # Same questions for every row: documents present in all chunk sets
    common_docs = set.intersection(
        *({c["document_id"] for c in chunks} for chunks, _ in chunk_sets.values())
    )
    print()
    questions = select_questions(golden_set, common_docs)
    if not questions:
        print("ERROR: no golden-set questions match the benchmarked documents")
        return 1

    run_chunking_comparison(chunk_sets, questions, domain)
    _, part3 = run_embedding_comparison(chunk_sets["balanced"][0], questions, domain)

    if part3 is None:
        print(
            f"\nPART 3 skipped: {MODEL_LABELS[PART3_MODEL]} could not be built "
            "(is Ollama running with the model pulled?)"
        )
    else:
        run_strategy_comparison(part3["encoder"], part3["label"], questions, domain)

    print(f"\nBenchmark pipeline finished in {(time.time() - started) / 60:.1f} min")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Compare chunking configs, embedding models and retrieval strategies"
    )
    parser.add_argument(
        "--limit-doc",
        type=int,
        default=None,
        help="Use only the first N documents of the benchmark corpus (default: all)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    setup_logging(args.verbose)

    config = load_config()
    return run_benchmark_pipeline(
        domain=config.get("domain"),
        limit_doc=args.limit_doc,
        min_chunk_chars=config.get("ingestion", {}).get("min_chunk_length", 50),
    )


if __name__ == "__main__":
    sys.exit(main())
