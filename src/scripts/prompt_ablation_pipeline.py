"""
Prompt Ablation Pipeline: compare prompt variants on the golden set.

For every answerable golden-set question the top-5 chunks are retrieved once from the
corpus_pipeline index, so all variants see the same context. Each prompt variant is then
built from the question and those chunks and sent, unchanged, to the generation model. A
separate judge model scores each answer:
    correctness   - against the golden-set expected answer (0-10)
    faithfulness  - against the retrieved chunks (0-10)
Input tokens, output tokens and generation latency are recorded as well.

Domain-specific content comes only from config/[domain_name]/ (loaded by load_config):
  - prompts.yaml: every template in it is one variant (the names are not fixed in the
    code), filled with the file's domain_role and domain_expertise.
  - ontology.json: the entities mentioned in the question and retrieved passages become
    the 'topics' a template can use (the Jinja2 variant does).
  Guardrails (guardrails.yaml) guard live answering and are not part of this comparison.

Design notes:
  - Generation (temperature and seed from config prompting.*) runs for all questions first,
    then judging runs, so the two models are not swapped in and out of memory.
  - The generation model is config prompting.model_name; the judge is
    config evaluation.judge_model (default mistral). Use a different, stronger judge than
    the generator: a model grading its own answers is biased towards them.
  - A failed generation or judge call is reported, never scored as 0, and left out of the
    averages. The summary shows how many answers were scored.
  - Retrieval is shared, so a wrong retrieval hurts every variant equally; the retrieval
    hit rate is reported once.

Workflow:
    python -m src.scripts.corpus_pipeline
    python -m src.scripts.prompt_ablation_pipeline

Fixed locations (see src/utils/pipeline_paths.py; [domain_name] is the domain in
config/default.yaml):
    reads:   data/[domain_name]/raw/golden_set.json
             data/[domain_name]/processed/indexes/   (written by corpus_pipeline)
    writes:  data/[domain_name]/evaluation/prompt_ablation/
                 results.csv            one row per variant
                 per_question.csv       one row per variant and question
                 ablation_detailed.json prompts, raw responses, answers, judge reasoning

Usage:
    python -m src.scripts.prompt_ablation_pipeline

    # First 5 questions, to check the setup quickly
    python -m src.scripts.prompt_ablation_pipeline --limit 5

Arguments:
    --limit: Use only the first N answerable questions (default: all)
    -v, --verbose: Verbose logging
"""

import argparse
import csv
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from src.embeddings.encoder import EmbeddingEncoder
from src.evaluation.answer_generator import AnswerGenerator, ollama_model_available
from src.evaluation.golden_set_manager import select_answerable_questions
from src.evaluation.llm_judge import OllamaLLMJudge
from src.evaluation.metrics_calculator import recall_at_k
from src.prompting.generator import (
    extract_final_answer,
    format_context,
    list_prompt_variants,
    render_prompt,
    template_metadata,
)
from src.retrieval.retriever import HybridRetriever
from src.utils import pipeline_paths as paths
from src.utils.config_loader import load_config

TOP_K = 5
DEFAULT_JUDGE_MODEL = "mistral"
DETAILED_JSON = "ablation_detailed.json"

SUMMARY_FIELDS = [
    "variant",
    "questions",
    "scored",
    "generation_failures",
    "judge_failures",
    "avg_correctness",
    "avg_faithfulness",
    "avg_input_tokens",
    "avg_output_tokens",
    "avg_total_tokens",
    "p50_latency_ms",
    "p95_latency_ms",
]
QUESTION_FIELDS = [
    "variant",
    "question_id",
    "question",
    "source_modality",
    "expected_document",
    "retrieval_hit",
    "status",
    "correctness",
    "faithfulness",
    "hallucination_count",
    "input_tokens",
    "output_tokens",
    "latency_ms",
    "answer",
    "error",
]


def setup_logging(verbose: bool = False):
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def make_progress(label: str, total: int) -> Callable[[int], None]:
    """Print 'label done/total | elapsed | ETA' at most every 10 seconds, and at the end."""
    started = last_print = time.time()

    def tick(done: int) -> None:
        nonlocal last_print
        if time.time() - last_print >= 10 or done == total:
            elapsed = time.time() - started
            eta = elapsed / done * (total - done) if done else 0
            print(
                f"  {label} {done}/{total} ({done / total:.0%}) "
                f"| elapsed {elapsed:.0f}s | ETA {eta:.0f}s",
                flush=True,
            )
            last_print = time.time()

    return tick


def validate_prompts(prompts: Dict, variants: List[str]) -> Optional[str]:
    """Fill every template once, with and without metadata, so a mistake in prompts.yaml
    stops the run now and not after the slow steps. Returns an error message or None."""
    samples = [
        {"document_types": [], "topics": []},
        {"document_types": ["text"], "topics": ["example"]},
    ]
    for variant in variants:
        for metadata in samples:
            try:
                render_prompt(prompts, variant, "a question", "some context", metadata)
            except ValueError as e:
                return str(e)
    return None


def retrieve_for_questions(
    retriever, questions: List[Dict], ontology: Dict
) -> List[Dict]:
    """Retrieve once per question; every variant then uses the same chunks and context."""
    items = []
    for question in questions:
        try:
            chunks = retriever.retrieve(question["question"], top_k=TOP_K)
        except Exception as e:
            logging.getLogger(__name__).warning(
                f"Retrieval failed for {question.get('question_id')}: {e}"
            )
            chunks = []
        items.append(
            {
                "question": question,
                "chunks": chunks,
                "context": format_context(chunks),
                "metadata": template_metadata(question["question"], chunks, ontology),
                "retrieval_hit": bool(
                    recall_at_k(chunks, question["source_document_id"], k=TOP_K)
                ),
            }
        )
    return items


def generate_answers(
    generator: AnswerGenerator,
    items: List[Dict],
    prompts: Dict,
    variants: List[str],
    settings: Dict,
) -> List[Dict]:
    """One record per question and variant, with the model's answer to that variant's prompt."""
    total = len(items) * len(variants)
    tick = make_progress("Generated", total)
    records = []

    for item in items:
        question = item["question"]
        for variant in variants:
            prompt = render_prompt(
                prompts,
                variant,
                question["question"],
                item["context"],
                item["metadata"],
            )
            output = generator.generate_from_prompt(prompt, **settings)
            records.append(
                {
                    "variant": variant,
                    "question_id": question.get("question_id"),
                    "item": item,
                    "prompt": prompt,
                    "raw_response": output["text"],
                    "answer": extract_final_answer(output["text"]),
                    "input_tokens": output["input_tokens"],
                    "output_tokens": output["output_tokens"],
                    "latency_ms": output["latency_ms"],
                    "generation_error": output["error"],
                }
            )
            tick(len(records))
    return records


def judge_answers(judge: OllamaLLMJudge, records: List[Dict]) -> None:
    """Add the judge's scores to every record whose generation worked."""
    pending = [r for r in records if not r["generation_error"]]
    tick = make_progress("Judged", len(pending))

    for done, record in enumerate(pending, 1):
        question = record["item"]["question"]
        record["judgement"] = judge.judge_answer(
            question["question"],
            question["expected_answer"],
            record["answer"],
            record["item"]["chunks"],
        )
        tick(done)


def record_status(record: Dict) -> str:
    if record["generation_error"]:
        return "generation_failed"
    if record["judgement"]["error"]:
        return "judge_failed"
    return "ok"


def summarise(
    records: List[Dict], questions_count: int, variants: List[str]
) -> List[Dict]:
    """Average the scored answers of each variant; failures are counted, not averaged."""
    rows = []
    for variant in variants:
        mine = [r for r in records if r["variant"] == variant]
        scored = [r for r in mine if record_status(r) == "ok"]

        row = {
            "variant": variant,
            "questions": questions_count,
            "scored": len(scored),
            "generation_failures": sum(r["generation_error"] is not None for r in mine),
            "judge_failures": sum(record_status(r) == "judge_failed" for r in mine),
        }
        if scored:
            latencies = [r["latency_ms"] for r in scored]
            row.update(
                {
                    "avg_correctness": round(
                        float(np.mean([r["judgement"]["correctness"] for r in scored])),
                        3,
                    ),
                    "avg_faithfulness": round(
                        float(
                            np.mean([r["judgement"]["faithfulness"] for r in scored])
                        ),
                        3,
                    ),
                    "avg_input_tokens": round(
                        float(np.mean([r["input_tokens"] for r in scored])), 1
                    ),
                    "avg_output_tokens": round(
                        float(np.mean([r["output_tokens"] for r in scored])), 1
                    ),
                    "avg_total_tokens": round(
                        float(
                            np.mean(
                                [r["input_tokens"] + r["output_tokens"] for r in scored]
                            )
                        ),
                        1,
                    ),
                    "p50_latency_ms": round(float(np.percentile(latencies, 50)), 1),
                    "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1),
                }
            )
        rows.append(row)
    return rows


def question_rows(records: List[Dict]) -> List[Dict]:
    rows = []
    for r in records:
        question = r["item"]["question"]
        judgement = r.get("judgement") or {}
        rows.append(
            {
                "variant": r["variant"],
                "question_id": r["question_id"],
                "question": question["question"],
                "source_modality": question.get("source_modality"),
                "expected_document": question["source_document_id"],
                "retrieval_hit": int(r["item"]["retrieval_hit"]),
                "status": record_status(r),
                "correctness": judgement.get("correctness"),
                "faithfulness": judgement.get("faithfulness"),
                "hallucination_count": len(judgement.get("hallucinations") or []),
                "input_tokens": r["input_tokens"],
                "output_tokens": r["output_tokens"],
                "latency_ms": (
                    round(r["latency_ms"], 1) if r["latency_ms"] is not None else None
                ),
                "answer": r["answer"],
                "error": r["generation_error"] or judgement.get("error"),
            }
        )
    return rows


def write_csv(path: Path, rows: List[Dict], fields: List[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(
    output_dir: Path, records: List[Dict], summary: List[Dict], run_info: Dict
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / paths.RESULTS_CSV, summary, SUMMARY_FIELDS)
    write_csv(
        output_dir / paths.PER_QUESTION_CSV, question_rows(records), QUESTION_FIELDS
    )

    detailed = {
        **run_info,
        "summary": summary,
        "per_question": [
            {
                "variant": r["variant"],
                "question_id": r["question_id"],
                "question": r["item"]["question"]["question"],
                "expected_answer": r["item"]["question"]["expected_answer"],
                "retrieval_hit": r["item"]["retrieval_hit"],
                "retrieved_chunks": [
                    {
                        "document_id": c.get("document_id"),
                        "page": c.get("page"),
                        "modality": c.get("modality"),
                    }
                    for c in r["item"]["chunks"]
                ],
                "prompt": r["prompt"],
                "raw_response": r["raw_response"],
                "answer": r["answer"],
                "status": record_status(r),
                "generation_error": r["generation_error"],
                "judgement": r.get("judgement"),
                "input_tokens": r["input_tokens"],
                "output_tokens": r["output_tokens"],
                "latency_ms": r["latency_ms"],
            }
            for r in records
        ],
    }
    with open(output_dir / DETAILED_JSON, "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2, default=str)


def print_summary(summary: List[Dict], run_info: Dict, output_dir: Path) -> None:
    def cell(value, width=9) -> str:
        return f"{'-' if value is None else value:<{width}}"

    print("\n" + "=" * 86)
    print("PROMPT ABLATION")
    print("=" * 86)
    print(
        f"{run_info['questions']} questions | generation: {run_info['generation_model']} | "
        f"judge: {run_info['judge_model']} | retrieval hit rate: "
        f"{run_info['retrieval_hit_rate']}%\n"
    )
    print(
        f"{'Variant':<12} {'Scored':<8} {'Correct':<9} {'Faithful':<9} "
        f"{'In tok':<8} {'Out tok':<8} {'p50 ms':<9} {'p95 ms'}"
    )
    print("-" * 86)
    for r in summary:
        print(
            f"{r['variant']:<12} {str(r['scored']) + '/' + str(r['questions']):<8} "
            f"{cell(r.get('avg_correctness'))} {cell(r.get('avg_faithfulness'))} "
            f"{cell(r.get('avg_input_tokens'), 8)} {cell(r.get('avg_output_tokens'), 8)} "
            f"{cell(r.get('p50_latency_ms'))} {cell(r.get('p95_latency_ms'), 1)}"
        )
    print(f"\nSaved: {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare prompt variants on the golden set with an LLM judge"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only the first N answerable questions (default: all)",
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
    output_dir = Path(paths.resolve(paths.PROMPT_ABLATION_DIR, domain))

    prompting = config.get("prompting", {})
    generation_model = prompting.get("model_name")
    judge_model = config.get("evaluation", {}).get("judge_model", DEFAULT_JUDGE_MODEL)
    settings = {
        "temperature": float(prompting.get("temperature", 0.0)),
        "seed": int(prompting.get("seed", 42)),
    }
    prompts = config.get("prompts") or {}
    ontology = config.get("ontology") or {}
    variants = list_prompt_variants(prompts)
    prompts_file = f"config/{domain}/prompts.yaml"

    print("\n" + "=" * 70)
    print("PROMPT ABLATION PIPELINE")
    print("=" * 70)
    print(f"Golden set: {golden_set_path}")
    print(f"Indexes:    {indexes_dir}")
    print(f"Output:     {output_dir}")
    print(f"Prompts:    {prompts_file} -> {', '.join(variants) or 'no templates'}")
    print(f"Generation: {generation_model} | Judge: {judge_model}")

    if not variants:
        print(f"\nERROR: no prompt templates found in {prompts_file}")
        return 1
    problem = validate_prompts(prompts, variants)
    if problem:
        print(f"\nERROR: {prompts_file}: {problem}")
        return 1
    if not generation_model:
        print("\nERROR: prompting.model_name is missing from config/default.yaml")
        return 1
    if not golden_set_path.exists():
        print(f"\nERROR: golden set not found: {golden_set_path}")
        return 1
    for role, model in (("generation", generation_model), ("judge", judge_model)):
        if not ollama_model_available(model):
            print(
                f"\nERROR: the {role} model '{model}' is not available in Ollama "
                f"(start Ollama and run 'ollama pull {model}')"
            )
            return 1
    if generation_model == judge_model:
        print(
            "WARNING: the generator and the judge are the same model; it will tend to "
            "favour its own answers."
        )

    try:
        encoder = EmbeddingEncoder.load_pipeline_encoder(indexes_dir)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"\nERROR: {e}")
        return 1

    with open(golden_set_path, "r", encoding="utf-8") as f:
        golden_set = json.load(f)
    questions = select_answerable_questions(
        golden_set, {c.get("document_id") for c in encoder.chunks}
    )
    if not questions:
        print("\nERROR: no golden-set questions match the indexed documents")
        return 1
    if args.limit:
        questions = questions[: args.limit]
    print(
        f"Questions:  {len(questions)} of {len(golden_set)} golden-set questions "
        f"x {len(variants)} variants"
    )

    retriever = HybridRetriever(encoder=encoder, config=config, indexes_dir=indexes_dir)
    print("\n[1/3] Retrieving context")
    items = retrieve_for_questions(retriever, questions, ontology)
    hit_rate = round(sum(i["retrieval_hit"] for i in items) / len(items) * 100, 1)
    print(f"  retrieval hit rate: {hit_rate}%")

    print(f"\n[2/3] Generating answers with {generation_model}")
    generator = AnswerGenerator(model=generation_model)
    records = generate_answers(generator, items, prompts, variants, settings)

    print(f"\n[3/3] Judging answers with {judge_model}")
    judge = OllamaLLMJudge(model=judge_model, timeout=180)
    judge_answers(judge, records)

    for record in records:
        record.setdefault(
            "judgement", {"correctness": None, "faithfulness": None, "error": None}
        )
    summary = summarise(records, len(questions), variants)
    run_info = {
        "timestamp": datetime.now().isoformat(),
        "domain": domain,
        "questions": len(questions),
        "prompts_file": prompts_file,
        "variants": variants,
        "generation_model": generation_model,
        "judge_model": judge_model,
        "temperature": settings["temperature"],
        "seed": settings["seed"],
        "top_k": TOP_K,
        "embedding_model": encoder.model_name,
        "index_chunks": len(encoder.chunks),
        "retrieval_hit_rate": hit_rate,
    }
    write_outputs(output_dir, records, summary, run_info)
    print_summary(summary, run_info, output_dir)

    if not any(r["scored"] for r in summary):
        print("\nERROR: no answer could be scored; see per_question.csv for the errors")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
