"""
Corpus Pipeline: ingest + image extraction/OCR + chunking + embedding in one command.

Steps:
  1. Parse every document in the corpus folder (text, tables, images). Images already
     extracted by an earlier run are reused, and so is their cached OCR text.
  2. Chunk page by page with the selected chunk preset and write chunk_cache.json.
  3. Embed the chunks and build the FAISS + BM25 indexes.

The artifacts are written to fixed locations (see src/utils/pipeline_paths.py), which is
where evaluation_pipeline reads them from:
    reads:   data/[domain_name]/raw/corpus/
    writes:  data/[domain_name]/processed/extracted_images/
             data/[domain_name]/processed/chunk_cache.json
             data/[domain_name]/processed/indexes/
             data/[domain_name]/processed/corpus_pipeline_stats.json
[domain_name] is the domain in config/default.yaml. Running with --limit-doc replaces
the chunk cache and indexes with artifacts for the smaller corpus.

Usage:
    # Whole corpus, balanced chunks (500/100), best available embedding model
    python -m src.scripts.corpus_pipeline

    # First 10 documents
    python -m src.scripts.corpus_pipeline --limit-doc 10

    # Coarsed chunks (1024/256) and a specific embedding model
    python -m src.scripts.corpus_pipeline --chunk-size coarsed --embedding tfidf

Arguments:
    --limit-doc: Use only the first N documents (default: the whole corpus)
    --chunk-size: balanced (500/100, default) or coarsed (1024/256; 'coarse' also works)
    --embedding: auto (default) | nomic-embed-text | fasttext | tfidf
        auto tries nomic-embed-text (Ollama), then FastText if its vectors are already
        downloaded, then TF-IDF. An explicit model is never replaced by another one.
    -v, --verbose: Verbose logging
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from src.data.ingest import (
    CHUNK_PRESETS,
    build_chunks_from_assets,
    short_ocr_images,
    extract_corpus_assets,
    write_chunk_cache,
)
from src.embeddings.encoder import EmbeddingEncoder
from src.utils import pipeline_paths as paths
from src.utils.config_loader import load_config

EMBEDDING_CHOICES = ["auto", "nomic-embed-text", "fasttext", "tfidf"]
EMBEDDING_ALIASES = {"tf-idf": "tfidf", "ollama": "nomic-embed-text"}
CHUNK_ALIASES = {"coarse": "coarsed"}  # keys of CHUNK_PRESETS are the real names


def _embedding_arg(value: str) -> str:
    value = value.lower()
    return EMBEDDING_ALIASES.get(value, value)


def _chunk_arg(value: str) -> str:
    value = value.lower()
    return CHUNK_ALIASES.get(value, value)


def setup_logging(verbose: bool = False):
    # The pipeline prints its own progress; INFO from parsers would repeat it
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def run_corpus_pipeline(
    corpus_dir: str,
    images_root: str,
    chunk_cache: str,
    indexes_dir: str,
    stats_path: str,
    limit_doc,
    chunk_preset: str,
    embedding: str,
    min_chunk_chars: int = 50,
) -> int:
    preset = CHUNK_PRESETS[chunk_preset]
    total_started = time.time()

    problem = paths.corpus_problem(corpus_dir)
    if problem:
        print(f"\nERROR: {problem}")
        return 1

    print("\n" + "=" * 70)
    print("CORPUS PIPELINE")
    print("=" * 70)
    print(f"Corpus:      {corpus_dir}" + (f" (first {limit_doc})" if limit_doc else ""))
    print(
        f"Chunking:    {chunk_preset} (size {preset['chunk_size']}, overlap {preset['overlap']})"
    )
    print(f"Embedding:   {embedding}")
    print(f"Chunk cache: {chunk_cache}")
    print(f"Indexes:     {indexes_dir}")
    if limit_doc:
        print(
            "Note: these paths will hold the limited corpus, replacing any earlier artifacts."
        )

    # Step 1: parse documents, reuse images, OCR
    print("\n[1/3] Extracting documents and OCR")
    started = time.time()
    extraction = extract_corpus_assets(corpus_dir, images_root, limit_docs=limit_doc)
    extract_seconds = time.time() - started

    if not extraction["documents"]:
        print(f"\nERROR: no documents could be read from {corpus_dir}")
        return 1

    # Step 2: chunk
    print("\n[2/3] Chunking")
    started = time.time()
    chunks, chunk_stats = build_chunks_from_assets(
        extraction["documents"],
        chunk_size=preset["chunk_size"],
        overlap=preset["overlap"],
        min_chunk_chars=min_chunk_chars,
    )
    if not chunks:
        print("\nERROR: no chunks were produced")
        return 1
    write_chunk_cache(chunks, chunk_cache)
    chunk_seconds = time.time() - started
    print(
        f"  {len(chunks)} chunks "
        f"(text {chunk_stats['text']}, table {chunk_stats['table']}, image {chunk_stats['image']}) "
        f"-> {chunk_cache}"
    )

    # Step 3: embed + index
    print("\n[3/3] Embedding and indexing")
    started = time.time()
    try:
        _, embed_stats = EmbeddingEncoder.build_for_pipeline(
            chunks, requested=embedding, output_dir=indexes_dir
        )
    except RuntimeError as e:
        print(f"\nERROR: {e}")
        return 1
    embed_seconds = time.time() - started

    total_seconds = time.time() - total_started

    # Dropped images are summarised per document and reason (one PDF can hold hundreds
    # of invisible page overlays); images kept but without OCR text are listed in full
    dropped_counts: dict = {}
    for item in extraction["skipped_images"]:
        key = (item["document"], item["reason"])
        dropped_counts[key] = dropped_counts.get(key, 0) + 1
    dropped_summary = [
        {"document": doc, "reason": reason, "count": count}
        for (doc, reason), count in sorted(dropped_counts.items())
    ]

    stats = {
        "parameters": {
            "limit_doc": limit_doc,
            "chunk_preset": chunk_preset,
            **preset,
            "embedding_requested": embedding,
        },
        "extraction": extraction["stats"],
        "failed_documents": extraction["failed"],
        "images_without_ocr_text": extraction["images_without_ocr_text"],
        "images_skipped_short_ocr_text": short_ocr_images(extraction["documents"]),
        "images_skipped_at_extraction": dropped_summary,
        "chunking": {"total_chunks": len(chunks), **chunk_stats},
        "embedding": embed_stats,
        "seconds": {
            "extraction_and_ocr": round(extract_seconds, 1),
            "chunking": round(chunk_seconds, 1),
            "embedding_and_indexing": round(embed_seconds, 1),
            "total": round(total_seconds, 1),
        },
    }
    Path(stats_path).parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    ex = extraction["stats"]
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(
        f"Documents:   {ex['documents'] - ex['documents_failed']}/{ex['documents']} processed"
    )
    print(
        f"Images:      {ex['images']} kept, {ex['images_with_ocr_text']} with OCR text, "
        f"{chunk_stats['images_skipped_no_ocr_text']} not indexed (no OCR text), "
        f"{chunk_stats['images_skipped_short_ocr_text']} not indexed (too little OCR text)"
    )
    print(
        f"             dropped at extraction: {ex['images_dropped_at_extraction'] or 'none'}"
    )
    print(f"Chunks:      {len(chunks)}")
    print(f"Embedding:   {embed_stats['model']} ({embed_stats['embedding_dim']} dims)")
    print(f"Total time:  {total_seconds:.1f}s ({total_seconds / 60:.1f} min)")
    print(f"Statistics:  {stats_path}")

    if extraction["failed"]:
        print(
            f"\nWARNING: {len(extraction['failed'])} document(s) failed and are NOT in the index:"
        )
        for item in extraction["failed"]:
            print(f"  - {item['document']}: {item['error']}")
    if not ex["ocr_available"]:
        print(
            "\nWARNING: OCR was unavailable, so image chunks are missing from the index."
        )
    elif ex["ocr_failures"]:
        print(f"\nWARNING: OCR failed for {ex['ocr_failures']} image(s).")

    print("\nNext: python -m src.scripts.evaluation_pipeline")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Ingest, extract/OCR images, chunk and embed the corpus"
    )
    parser.add_argument(
        "--limit-doc",
        type=int,
        default=None,
        help="Use only the first N documents (default: whole corpus)",
    )
    parser.add_argument(
        "--chunk-size",
        type=_chunk_arg,
        choices=list(CHUNK_PRESETS),
        default="balanced",
        help="balanced = 500/100 (default), coarsed = 1024/256",
    )
    parser.add_argument(
        "--embedding",
        type=_embedding_arg,
        choices=EMBEDDING_CHOICES,
        default="auto",
        help="auto = nomic-embed-text, then fasttext, then tfidf (default)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    setup_logging(args.verbose)

    config = load_config()
    domain = config.get("domain")

    return run_corpus_pipeline(
        corpus_dir=paths.resolve(paths.CORPUS_DIR, domain),
        images_root=paths.resolve(paths.EXTRACTED_IMAGES_DIR, domain),
        chunk_cache=paths.resolve(paths.CHUNK_CACHE, domain),
        indexes_dir=paths.resolve(paths.INDEXES_DIR, domain),
        stats_path=paths.resolve(paths.CORPUS_PIPELINE_STATS, domain),
        limit_doc=args.limit_doc,
        chunk_preset=args.chunk_size,
        embedding=args.embedding,
        min_chunk_chars=config.get("ingestion", {}).get("min_chunk_length", 50),
    )


if __name__ == "__main__":
    sys.exit(main())
