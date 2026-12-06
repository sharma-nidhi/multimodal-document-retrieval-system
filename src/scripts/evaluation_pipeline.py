"""
Evaluation Pipeline: golden-set evaluation of the corpus_pipeline indexes.

Reads the artifacts written by corpus_pipeline (chunks, FAISS/BM25 indexes) and
evaluates the complete golden set against the complete index:

   - Retrieval metrics: Recall@5, MRR@5, precision@5, latency
   - Answer quality (LLM-as-judge, as in prompt_ablation_pipeline): correctness against the
     expected answer and faithfulness against the retrieved chunks, 0-10 each
   - Grouping of the answers (grounded / correct) and failure case analysis

Only golden-set questions whose source document is in the indexed corpus are used;
questions with no source document are excluded. If the generation model is not
available in Ollama, answer generation and judging are skipped with a warning and the
retrieval metrics are still written.

Retrieval strategy comparison is part of benchmark_pipeline, not this script.

Workflow:
    python -m src.scripts.corpus_pipeline
    python -m src.scripts.evaluation_pipeline

Fixed locations (see src/utils/pipeline_paths.py; [domain_name] is the domain in
config/default.yaml):
    reads:   data/[domain_name]/raw/golden_set.json
             data/[domain_name]/processed/indexes/   (written by corpus_pipeline)
             data/[domain_name]/processed/corpus_pipeline_stats.json   (shown in the log)
    writes:  data/[domain_name]/evaluation/golden_set_evaluation/
                 retrieval_metrics.csv, answer_metrics.csv, evaluation_results.json,
                 agreement_analysis.json, failure_analysis.json

Usage:
    python -m src.scripts.evaluation_pipeline

    # Only 5 questions, to check the setup quickly (results replace the full run's files)
    python -m src.scripts.evaluation_pipeline --limit 5

Arguments:
    --limit: Use only N questions, spread over the question types (default: all)
    -v, --verbose: Enable verbose logging
"""

import argparse
import csv
import json
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from src.embeddings.encoder import EmbeddingEncoder
from src.evaluation.answer_generator import ollama_model_available
from src.evaluation.evaluator import GoldenSetEvaluator, UNGROUNDED_MAX
from src.evaluation.golden_set_manager import balanced_sample
from src.prompting.generator import list_prompt_variants
from src.scripts.prompt_ablation_pipeline import (
    DEFAULT_JUDGE_MODEL,
    make_progress,
    setup_logging,
    validate_prompts,
)
from src.utils import pipeline_paths as paths
from src.utils.config_loader import load_config

RETRIEVAL_FIELDS = [
    "question_id",
    "question",
    "expected_doc_id",
    "recall_at_5",
    "mrr_at_5",
    "precision_at_5",
    "query_latency_ms",
    "num_retrieved",
]
ANSWER_FIELDS = [
    "question_id",
    "question",
    "correctness_score",
    "faithfulness_score",
    "num_hallucinations",
]


def save_metrics_csv(results: dict, output_dir: Path) -> List[Path]:
    """Write retrieval_metrics.csv and answer_metrics.csv; returns the files written."""
    written = []

    if results.get("retrieval_results"):
        path = output_dir / "retrieval_metrics.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=RETRIEVAL_FIELDS)
            writer.writeheader()
            for r in results["retrieval_results"]:
                writer.writerow(
                    {
                        "question_id": r["question_id"],
                        "question": r["question"],
                        "expected_doc_id": r["expected_doc_id"],
                        "recall_at_5": 1 if r["recall_at_5"] else 0,
                        "mrr_at_5": f"{r['mrr_at_5']:.3f}",
                        "precision_at_5": f"{r['precision_at_5']:.3f}",
                        "query_latency_ms": f"{r['query_latency_ms']:.1f}",
                        "num_retrieved": r["num_retrieved"],
                    }
                )
        written.append(path)

    if results.get("answer_results"):
        path = output_dir / "answer_metrics.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=ANSWER_FIELDS)
            writer.writeheader()
            for a in results["answer_results"]:
                writer.writerow(
                    {
                        "question_id": a["question_id"],
                        "question": a["question"],
                        "correctness_score": f"{a['correctness_score']:.1f}",
                        "faithfulness_score": f"{a['faithfulness_score']:.1f}",
                        "num_hallucinations": len(a.get("hallucinations", [])),
                    }
                )
        written.append(path)

    return written


def print_summary(results: dict) -> None:
    """Retrieval, answer, agreement and failure results of the run."""
    retrieval = results.get("retrieval_results")
    if retrieval:
        hits = sum(1 for r in retrieval if r["recall_at_5"])
        mrr = sum(r["mrr_at_5"] for r in retrieval) / len(retrieval)
        latency = sum(r["query_latency_ms"] for r in retrieval) / len(retrieval)
        print(
            f"Retrieval:   Recall@5 {hits}/{len(retrieval)} ({hits / len(retrieval):.1%}), "
            f"MRR@5 {mrr:.3f}, avg latency {latency:.1f} ms"
        )

    answers = results.get("answer_results")
    if answers:
        count = len(answers)
        total = len(retrieval or [])
        print(
            f"Answers:     {count}/{total} scored: "
            f"correctness {sum(a['correctness_score'] for a in answers) / count:.2f}/10, "
            f"faithfulness {sum(a['faithfulness_score'] for a in answers) / count:.2f}/10"
        )
        ungrounded = sum(
            1 for a in answers if a["faithfulness_score"] <= UNGROUNDED_MAX
        )
        print(
            f"             answers with hallucinations (faithfulness <= {UNGROUNDED_MAX}): "
            f"{ungrounded}/{count}"
        )

    errors = results.get("errors") or []
    if errors:
        print(
            f"\nNot scored:  {len(errors)} question(s), left out of the answer scores"
        )
        for item in errors:
            print(f"  - {item['question_id']} ({item['stage']}): {item['error'][:110]}")

    agreement = results.get("agreement_analysis") or {}
    categories = agreement.get("agreement_categories")
    if categories:
        print("\nAnswers grouped by grounding (faithfulness) and correctness:")
        for name, data in categories.items():
            print(
                f"  {name}: {data['count']}/{agreement['total_answers']} ({data['pct']:.1f}%)"
            )
            print(f"    {data['meaning']}")

    failure = results.get("failure_analysis") or {}
    if failure:
        print(f"\nFailures:    {failure['total_failures']}")
        for failure_type, count in failure.get("failure_distribution", {}).items():
            print(f"  - {failure_type}: {count}")
        for i, case in enumerate(failure.get("top_failures") or [], 1):
            print(f"\n  Failure #{i}: {case['question_id']} ({case['type']})")
            print(f"    Question:    {case['question'][:80]}...")
            print(f"    Root cause:  {case['root_cause_analysis'][:100]}...")
            print(f"    Proposed fix: {case['proposed_fix'][:100]}...")


def select_questions(golden_set: List[Dict], document_ids: set) -> List[Dict]:
    """Golden-set questions whose source document is in the indexed corpus."""
    usable = [
        q
        for q in golden_set
        if q.get("question")
        and q.get("source_document_id")
        and q["source_document_id"] in document_ids
    ]
    no_source = sum(1 for q in golden_set if not q.get("source_document_id"))
    print(
        f"Questions:   {len(usable)} usable of {len(golden_set)} "
        f"({no_source} have no source document, "
        f"{len(golden_set) - no_source - len(usable)} refer to documents outside the corpus)"
    )
    return usable


def print_index_provenance(
    encoder: EmbeddingEncoder, indexes_dir: str, stats_path: str
) -> None:
    """Say which corpus_pipeline build is being evaluated."""
    built = datetime.fromtimestamp(
        (Path(indexes_dir) / "faiss_index.bin").stat().st_mtime
    )
    modalities = dict(Counter(c.get("modality", "text") for c in encoder.chunks))
    documents = len({c.get("document_id") for c in encoder.chunks})
    print(
        f"Index:       {encoder.model_name} embeddings, {len(encoder.chunks)} chunks "
        f"{modalities} from {documents} documents, built {built:%Y-%m-%d %H:%M}"
    )

    try:
        params = json.loads(Path(stats_path).read_text(encoding="utf-8"))["parameters"]
        print(
            f"Built with:  chunking {params['chunk_preset']} "
            f"(size {params['chunk_size']}, overlap {params['overlap']}), "
            f"documents limit {params['limit_doc'] or 'none'}"
        )
    except (OSError, ValueError, KeyError):
        print(f"Built with:  unknown ({stats_path} not found or unreadable)")


def judging_progress():
    """Callback for the judging step: prints its heading, then a progress line."""
    state = {}

    def report(done: int, total: int) -> None:
        if done == 0:
            print("\n[2/3] Judging answers")
            state["tick"] = make_progress("Answers", total)
        else:
            state["tick"](done)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the complete golden set against the corpus_pipeline indexes"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only N questions, spread over the question types (default: all)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    setup_logging(args.verbose)

    config = load_config()
    domain = config.get("domain")

    golden_set_path = Path(paths.resolve(paths.GOLDEN_SET, domain))
    indexes_dir = paths.resolve(paths.INDEXES_DIR, domain)
    stats_path = paths.resolve(paths.CORPUS_PIPELINE_STATS, domain)
    output_dir = Path(paths.resolve(paths.GOLDEN_EVAL_DIR, domain))

    started = time.time()
    print("\n" + "=" * 70)
    print("EVALUATION PIPELINE")
    print("=" * 70)
    print(f"Golden set:  {golden_set_path}")
    print(f"Indexes:     {indexes_dir}")
    print(f"Output:      {output_dir}")

    try:
        if not golden_set_path.exists():
            print(
                f"\nERROR: golden set not found: {golden_set_path} "
                "(the full golden set belongs at data/[domain_name]/raw/golden_set.json)"
            )
            return 1
        with open(golden_set_path, "r", encoding="utf-8") as f:
            golden_set = json.load(f)

        # The indexes written by corpus_pipeline, with the model they were built with
        try:
            encoder = EmbeddingEncoder.load_pipeline_encoder(indexes_dir)
        except (FileNotFoundError, RuntimeError) as e:
            print(f"\nERROR: {e}")
            return 1
        print_index_provenance(encoder, indexes_dir, stats_path)

        golden_set = select_questions(
            golden_set, {c.get("document_id") for c in encoder.chunks}
        )
        if not golden_set:
            print("\nERROR: no golden-set questions match the indexed documents")
            return 1
        if args.limit and args.limit < len(golden_set):
            golden_set = balanced_sample(golden_set, args.limit)
            print(
                f"Limit:       {len(golden_set)} questions, spread over question types"
            )

        generation_model = config.get("prompting", {}).get("model_name")
        judge_model = config.get("evaluation", {}).get(
            "judge_model", DEFAULT_JUDGE_MODEL
        )
        prompts = config.get("prompts") or {}
        templates = list_prompt_variants(prompts)
        if not templates:
            print(f"\nERROR: no prompt templates found in config/{domain}/prompts.yaml")
            return 1
        prompt_template = templates[0]  # the same default as the other pipelines
        problem = validate_prompts(prompts, [prompt_template])
        if problem:
            print(f"\nERROR: config/{domain}/prompts.yaml: {problem}")
            return 1

        missing = [
            m for m in (generation_model, judge_model) if not ollama_model_available(m)
        ]
        generate_answers = not missing
        print(f"Models:      {generation_model} generates, {judge_model} judges")
        print(f"Prompt:      {prompt_template} (config/{domain}/prompts.yaml)")
        if missing:
            print(
                f"WARNING: {', '.join(missing)} not available in Ollama; answers are skipped "
                f"(run 'ollama pull {missing[0]}' to enable)"
            )

        print("\n[1/3] Retrieving and answering questions")
        evaluator = GoldenSetEvaluator(
            encoder,
            indexes_dir,
            config,
            generation_model=generation_model,
            judge_model=judge_model,
            prompt_template=prompt_template,
        )
        results = evaluator.evaluate_golden_set(
            golden_set,
            generate_answers=generate_answers,
            progress=make_progress("Questions", len(golden_set)),
            judge_progress=judging_progress(),
        )

        print("\n[3/3] Saving results")
        output_dir.mkdir(parents=True, exist_ok=True)
        written = [output_dir / "evaluation_results.json"]
        with open(written[0], "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)
        written += save_metrics_csv(results, output_dir)
        for name in ("agreement_analysis", "failure_analysis"):
            path = output_dir / f"{name}.json"
            with open(path, "w", encoding="utf-8") as f:
                json.dump(results.get(name, {}), f, indent=2, default=str)
            written.append(path)
        for path in written:
            print(f"  {path}")

        elapsed = time.time() - started
        print("\n" + "=" * 70)
        print("EVALUATION COMPLETE")
        print("=" * 70)
        print_summary(results)
        print(f"\nTotal time:  {elapsed:.1f}s ({elapsed / 60:.1f} min)")
        print(f"Results:     {output_dir}")
        return 0

    except Exception as e:
        print(f"\nERROR: evaluation failed: {e}")
        if args.verbose:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
