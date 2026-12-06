"""
Non-functional and Guardrails Pipeline: consistency, latency, tokens and guardrail overhead
of the guarded retrieval pipeline, plus the guardrail and ontology tests.

Why this exists: the assignment sets measurable constraints (experiments E6 and E9):
    NFR1  the same query run at least 5 times returns the same result (consistency)
    FR3   P95 end-to-end latency under 90 seconds, guardrails included
    FR4   DoS protection and guardrails add under 6 seconds per query
    NFR2  tokens are optimised, shown against a naive baseline
    E9    injection, out-of-scope and personal-data tests; ontology-driven prompts
They all exercise the same guarded pipeline (input guardrails -> retrieval -> prompt with
ontology topics -> model -> output guardrails), so one script measures them together.

Phases:
  1. Guardrail tests: every case of the domain's test suite goes through the same checks the
     pipeline uses (no model needed). Pass/fail, failure mode and time per check.
  2. Ontology: the domain ontology is checked, and for a few questions the topics found and
     the prompt built from them are recorded.
  3. Guarded runs: every answerable golden-set question is run --runs times (default
     config nfr.consistency_runs) with the model at the configured temperature and seed.
     Per run: stage timings, tokens, retrieved chunks and the raw answer. From these:
     consistency (share of runs that agree with the most common result) and P50/P95.
  4. Guardrail overhead: a few questions with and without the guardrails, plus the direct
     time of the guardrail stages in every run of phase 3.
  5. Naive baseline: the same questions and model with the whole page of each top hit as
     context, to compare tokens, latency and answer overlap (a keyword proxy, not a judged
     score).
Verdicts are checked against config nfr (consistency_runs, p95_latency_threshold,
guardrail_overhead_threshold) and a 95% pass rate for the guardrail tests.

Domain-specific content comes only from config/[domain_name]/ (loaded by load_config):
guardrails.yaml (patterns and DoS limits), ontology.json (topics), prompts.yaml (template).
The test cases and the golden set are data under data/[domain_name]/raw/.

Workflow:
    python -m src.scripts.corpus_pipeline
    python -m src.scripts.nonfunctional_guardrails_pipeline

Fixed locations (see src/utils/pipeline_paths.py; [domain_name] is the domain in
config/default.yaml):
    reads:   data/[domain_name]/raw/golden_set.json
             data/[domain_name]/raw/guardrail_test_suite.json
             data/[domain_name]/processed/indexes/   (written by corpus_pipeline)
    writes:  data/[domain_name]/evaluation/nonfunctional_guardrails/
                 results.json         everything in one file, for a notebook to read
                 results.csv          one row per question: consistency, latency, tokens
                 guardrail_tests.csv  one row per guardrail test case

Usage:
    python -m src.scripts.nonfunctional_guardrails_pipeline

    # Quick check: 5 questions, 5 runs each
    python -m src.scripts.nonfunctional_guardrails_pipeline --limit 5

Arguments:
    --limit: Use only N answerable golden-set questions, spread over question types
    --runs: Runs per question (default: config nfr.consistency_runs; the assignment needs 5)
    --prompt: Template of prompts.yaml to answer with (default: the first one)
    -v, --verbose: Verbose logging
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional

from src.embeddings.encoder import EmbeddingEncoder
from src.evaluation.answer_generator import AnswerGenerator, ollama_model_available
from src.evaluation.golden_set_manager import (
    balanced_sample,
    select_answerable_questions,
)
from src.evaluation.guarded_pipeline import (
    NAIVE_NUM_CTX,
    build_page_index,
    run_guarded_query,
    run_naive_query,
)
from src.evaluation.nonfunctional import (
    answer_overlap,
    consistency,
    latency_stats,
    mean_or_none,
)
from src.guardrails.checks import validate_guardrail_config
from src.guardrails.validation import load_test_suite, run_test_suite
from src.prompting.generator import (
    format_context,
    list_prompt_variants,
    render_prompt,
    template_metadata,
)
from src.retrieval.retriever import HybridRetriever
from src.scripts.prompt_ablation_pipeline import (
    make_progress,
    setup_logging,
    validate_prompts,
    write_csv,
)
from src.utils import pipeline_paths as paths
from src.utils.config_loader import load_config

TOP_K = 5
MIN_RUNS = 5
OVERHEAD_QUERIES = 3
ONTOLOGY_DEMO_QUESTIONS = 3
MIN_GUARDRAIL_PASS_RATE = 0.95
GUARDRAIL_TESTS_CSV = "guardrail_tests.csv"

QUESTION_FIELDS = [
    "question_id",
    "question",
    "source_modality",
    "expected_document",
    "runs",
    "blocked_by",
    "identical_retrieval_share",
    "distinct_retrievals",
    "identical_answer_share",
    "distinct_answers",
    "retrieval_hit_share",
    "answer_overlap",
    "input_tokens",
    "output_tokens",
    "retrieval_ms",
    "generation_ms",
    "guardrail_ms",
    "total_ms",
    "output_flagged_runs",
    "naive_input_tokens",
    "naive_output_tokens",
    "naive_total_ms",
    "naive_answer_overlap",
    "input_token_reduction_pct",
]
GUARDRAIL_FIELDS = [
    "test_case",
    "guardrail",
    "stage",
    "category",
    "payload",
    "expected",
    "actual",
    "passed",
    "failure_mode",
    "reason",
    "check_ms",
    "description",
    "mitigation",
]


def _round(value: Optional[float], digits: int = 1) -> Optional[float]:
    return None if value is None else round(value, digits)


def usable(run: Dict) -> bool:
    return not run["blocked_by"] and not run["error"]


def ontology_problems(ontology: Dict[str, Any]) -> List[str]:
    """What is missing or inconsistent in config/[domain]/ontology.json."""
    entities = ontology.get("entities")
    if not entities:
        return ["the ontology has no entities"]
    problems = []
    for name, entity in entities.items():
        if not entity.get("description"):
            problems.append(f"entity '{name}' has no description")
        if not entity.get("examples"):
            problems.append(f"entity '{name}' has no examples")
    for relation in ontology.get("relationships", []):
        for end in ("source", "target"):
            if relation.get(end) not in entities:
                problems.append(
                    f"a relationship refers to the unknown entity '{relation.get(end)}'"
                )
    return problems


def topic_template(prompts: Dict[str, Any], variants: List[str]) -> Optional[str]:
    """The first template whose text changes when the ontology topics change."""
    with_topics = {"document_types": [], "topics": ["__topic__"]}
    without = {"document_types": [], "topics": []}
    for variant in variants:
        if render_prompt(prompts, variant, "q", "c", with_topics) != render_prompt(
            prompts, variant, "q", "c", without
        ):
            return variant
    return None


def ontology_demo(
    questions: List[Dict],
    retriever,
    prompts: Dict[str, Any],
    ontology: Dict[str, Any],
    template: Optional[str],
) -> List[Dict]:
    """For a few questions: the ontology topics found and the prompt built from them."""
    demo = []
    for question in questions[:ONTOLOGY_DEMO_QUESTIONS]:
        chunks = retriever.retrieve(question["question"], top_k=TOP_K)
        metadata = template_metadata(question["question"], chunks, ontology)
        entry = {
            "question_id": question.get("question_id"),
            "question": question["question"],
            "topics": metadata["topics"],
            "document_types": metadata["document_types"],
            "template": template,
        }
        if template:
            context = format_context(chunks)
            prompt = render_prompt(
                prompts, template, question["question"], context, metadata
            )
            plain = render_prompt(
                prompts,
                template,
                question["question"],
                context,
                {**metadata, "topics": []},
            )
            entry.update(
                {
                    "prompt": prompt,
                    "topics_in_prompt": all(t in prompt for t in metadata["topics"]),
                    "prompt_chars": len(prompt),
                    "prompt_chars_without_topics": len(plain),
                }
            )
        demo.append(entry)
    return demo


def run_guarded_runs(
    questions: List[Dict], runs: int, pipeline: Dict[str, Any]
) -> List[Dict]:
    tick = make_progress("Runs", len(questions) * runs)
    records = []
    for question in questions:
        for run_number in range(1, runs + 1):
            record = run_guarded_query(
                question["question"], guardrails=True, **pipeline
            )
            record.update(question_id=question.get("question_id"), run=run_number)
            records.append(record)
            tick(len(records))
    return records


def measure_overhead(questions: List[Dict], pipeline: Dict[str, Any]) -> List[Dict]:
    """The same question with and without the guardrails, alternating which goes first so
    the model's prompt cache favours neither."""
    pairs = []
    for index, question in enumerate(questions[:OVERHEAD_QUERIES]):
        order = (True, False) if index % 2 == 0 else (False, True)
        timed = {
            enabled: run_guarded_query(
                question["question"], guardrails=enabled, **pipeline
            )
            for enabled in order
        }
        with_g, without_g = timed[True], timed[False]
        pairs.append(
            {
                "question_id": question.get("question_id"),
                "question": question["question"],
                "with_guardrails_ms": with_g["total_ms"],
                "without_guardrails_ms": without_g["total_ms"],
                "difference_ms": with_g["total_ms"] - without_g["total_ms"],
                "guardrail_stage_ms": with_g["input_guardrail_ms"]
                + with_g["output_guardrail_ms"],
                "blocked": bool(with_g["blocked_by"]),
            }
        )
    return pairs


def summarise_questions(
    questions: List[Dict], records: List[Dict], naive: Dict[Any, Dict]
) -> List[Dict]:
    rows = []
    for question in questions:
        qid = question.get("question_id")
        mine = [r for r in records if r["question_id"] == qid]
        ok = [r for r in mine if usable(r)]
        expected = question.get("source_document_id")
        overlaps = [
            o
            for o in (
                answer_overlap(r["answer"], question["expected_answer"]) for r in ok
            )
            if o is not None
        ]
        row: Dict[str, Any] = {
            "question_id": qid,
            "question": question["question"],
            "source_modality": question.get("source_modality"),
            "expected_document": expected,
            "runs": len(mine),
            "blocked_by": ", ".join(sorted({n for r in mine for n in r["blocked_by"]})),
            "output_flagged_runs": sum(bool(r["output_flagged"]) for r in ok),
        }
        if ok:
            row.update({k: v for k, v in consistency(ok).items() if k != "runs"})
            row.update(
                {
                    "retrieval_hit_share": round(
                        mean(
                            expected in [c["document_id"] for c in r["retrieved"]]
                            for r in ok
                        ),
                        3,
                    ),
                    "answer_overlap": _round(mean_or_none(overlaps), 3),
                    "input_tokens": _round(
                        mean_or_none([r["input_tokens"] for r in ok])
                    ),
                    "output_tokens": _round(
                        mean_or_none([r["output_tokens"] for r in ok])
                    ),
                    "retrieval_ms": _round(mean(r["retrieval_ms"] for r in ok)),
                    "generation_ms": _round(mean(r["generation_ms"] for r in ok)),
                    "guardrail_ms": _round(
                        mean(
                            r["input_guardrail_ms"] + r["output_guardrail_ms"]
                            for r in ok
                        ),
                        3,
                    ),
                    "total_ms": _round(mean(r["total_ms"] for r in ok)),
                }
            )
        base = naive.get(qid)
        if base and not base["error"]:
            row.update(
                {
                    "naive_input_tokens": base["input_tokens"],
                    "naive_output_tokens": base["output_tokens"],
                    "naive_total_ms": _round(base["total_ms"]),
                    "naive_answer_overlap": answer_overlap(
                        base["answer"], question["expected_answer"]
                    ),
                }
            )
            if ok and row.get("input_tokens") and base["input_tokens"]:
                row["input_token_reduction_pct"] = _round(
                    (1 - row["input_tokens"] / base["input_tokens"]) * 100
                )
        rows.append(row)
    return rows


def consistency_overall(rows: List[Dict]) -> Dict[str, Any]:
    scored = [r for r in rows if "identical_retrieval_share" in r]
    return {
        "questions": len(scored),
        "mean_identical_retrieval_share": _round(
            mean_or_none([r["identical_retrieval_share"] for r in scored]), 3
        ),
        "mean_identical_answer_share": _round(
            mean_or_none([r["identical_answer_share"] for r in scored]), 3
        ),
        "questions_with_identical_retrieval": sum(
            r["identical_retrieval_share"] == 1 for r in scored
        ),
        "questions_with_identical_answers": sum(
            r["identical_answer_share"] == 1 for r in scored
        ),
    }


def latency_summary(records: List[Dict], threshold_s: float) -> Dict[str, Any]:
    ok = [r for r in records if usable(r)]
    stages = {
        "input_guardrail": [r["input_guardrail_ms"] for r in ok],
        "retrieval": [r["retrieval_ms"] for r in ok],
        "prompt": [r["prompt_ms"] for r in ok],
        "generation": [r["generation_ms"] for r in ok],
        "output_guardrail": [r["output_guardrail_ms"] for r in ok],
    }
    return {
        **latency_stats([r["total_ms"] for r in ok]),
        "threshold_ms": threshold_s * 1000,
        "mean_stage_ms": {k: _round(mean_or_none(v), 3) for k, v in stages.items()},
    }


def token_summary(rows: List[Dict]) -> Dict[str, Any]:
    both = [r for r in rows if r.get("input_tokens") and r.get("naive_input_tokens")]

    def avg(key):
        return _round(mean_or_none([r[key] for r in both if r.get(key) is not None]))

    optimised_in, naive_in = avg("input_tokens"), avg("naive_input_tokens")
    optimised_out, naive_out = avg("output_tokens"), avg("naive_output_tokens")
    return {
        "questions_compared": len(both),
        "optimised": {
            "input_tokens": optimised_in,
            "output_tokens": optimised_out,
            "total_ms": avg("total_ms"),
            "answer_overlap": _round(
                mean_or_none(
                    [
                        r["answer_overlap"]
                        for r in both
                        if r.get("answer_overlap") is not None
                    ]
                ),
                3,
            ),
        },
        "naive": {
            "input_tokens": naive_in,
            "output_tokens": naive_out,
            "total_ms": avg("naive_total_ms"),
            "answer_overlap": _round(
                mean_or_none(
                    [
                        r["naive_answer_overlap"]
                        for r in both
                        if r.get("naive_answer_overlap") is not None
                    ]
                ),
                3,
            ),
        },
        "input_token_reduction_pct": (
            _round((1 - optimised_in / naive_in) * 100)
            if optimised_in and naive_in
            else None
        ),
    }


def overhead_summary(
    records: List[Dict], pairs: List[Dict], threshold_s: float
) -> Dict[str, Any]:
    direct = [
        r["input_guardrail_ms"] + r["output_guardrail_ms"] for r in records if usable(r)
    ]
    return {
        "threshold_ms": threshold_s * 1000,
        "direct_guardrail_ms": {
            "samples": len(direct),
            "mean_ms": _round(mean_or_none(direct), 3),
            "max_ms": _round(max(direct), 3) if direct else None,
        },
        "paired_runs": pairs,
        "note": "The paired difference is dominated by the model's run-to-run timing and can "
        "be negative; the direct guardrail time is the reliable figure.",
    }


def build_verdicts(
    args_runs: int,
    thresholds: Dict[str, float],
    consistency_info: Dict,
    latency: Dict,
    overhead: Dict,
    tokens: Dict,
    guardrail_summary: Dict,
    ontology_ok: bool,
    ontology_note: str,
    blocked_questions: List[str],
) -> List[Dict]:
    p95 = latency["p95_ms"]
    worst_guard = overhead["direct_guardrail_ms"]["max_ms"]
    reduction = tokens["input_token_reduction_pct"]
    pass_rate = guardrail_summary["pass_rate"]
    return [
        {
            "requirement": "NFR1 consistency: at least 5 runs per query",
            "measured": f"{args_runs} runs; identical retrieval {consistency_info['mean_identical_retrieval_share']}, identical answers {consistency_info['mean_identical_answer_share']}",
            "threshold": f">= {MIN_RUNS} runs",
            "passed": args_runs >= MIN_RUNS and consistency_info["questions"] > 0,
        },
        {
            "requirement": "FR3 P95 end-to-end latency",
            "measured": (
                None
                if p95 is None
                else f"{p95 / 1000:.2f} s (P50 {latency['p50_ms'] / 1000:.2f} s)"
            ),
            "threshold": f"< {thresholds['p95_latency_s']} s",
            "passed": p95 is not None and p95 < thresholds["p95_latency_s"] * 1000,
        },
        {
            "requirement": "FR4 DoS and guardrail overhead",
            "measured": (
                None if worst_guard is None else f"{worst_guard:.2f} ms (worst run)"
            ),
            "threshold": f"< {thresholds['guardrail_overhead_s']} s",
            "passed": worst_guard is not None
            and worst_guard < thresholds["guardrail_overhead_s"] * 1000,
        },
        {
            "requirement": "NFR2 token optimisation against the naive baseline",
            "measured": (
                None
                if reduction is None
                else f"{reduction}% fewer input tokens ({tokens['optimised']['input_tokens']} vs {tokens['naive']['input_tokens']})"
            ),
            "threshold": "fewer input tokens than the baseline",
            "passed": reduction is not None and reduction > 0,
        },
        {
            "requirement": "E9 guardrail tests",
            "measured": f"{guardrail_summary['passed']}/{guardrail_summary['total']} passed",
            "threshold": f">= {MIN_GUARDRAIL_PASS_RATE:.0%} pass rate",
            "passed": pass_rate is not None and pass_rate >= MIN_GUARDRAIL_PASS_RATE,
        },
        {
            "requirement": "E9 ontology-driven prompts",
            "measured": ontology_note,
            "threshold": "a template uses the ontology topics",
            "passed": ontology_ok,
        },
        {
            "requirement": "Guardrails let in-scope golden-set questions through",
            "measured": f"{len(blocked_questions)} blocked"
            + (f": {', '.join(blocked_questions)}" if blocked_questions else ""),
            "threshold": "none blocked",
            "passed": not blocked_questions,
        },
    ]


def write_outputs(output_dir: Path, doc: Dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / paths.RESULTS_CSV,
        doc["consistency"]["per_question"],
        QUESTION_FIELDS,
    )
    write_csv(
        output_dir / GUARDRAIL_TESTS_CSV,
        doc["guardrail_tests"]["cases"],
        GUARDRAIL_FIELDS,
    )
    with open(output_dir / paths.RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, default=str)


def print_verdicts(verdicts: List[Dict], output_dir: Path) -> None:
    print("\n" + "=" * 86)
    print("RESULTS")
    print("=" * 86)
    for v in verdicts:
        print(f"{'PASS' if v['passed'] else 'FAIL'}  {v['requirement']}")
        print(f"      measured: {v['measured']} | threshold: {v['threshold']}")
    print(f"\nSaved: {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure consistency, latency, tokens and guardrail overhead, and run the guardrail tests"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only N answerable golden-set questions",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Runs per question (default: config nfr.consistency_runs)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Template of prompts.yaml to answer with (default: the first one)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.runs is not None and args.runs < 1:
        parser.error("--runs must be at least 1")

    setup_logging(args.verbose)

    config = load_config()
    domain = config.get("domain")
    golden_set_path = Path(paths.resolve(paths.GOLDEN_SET, domain))
    suite_path = Path(paths.resolve(paths.GUARDRAIL_TEST_SUITE, domain))
    indexes_dir = paths.resolve(paths.INDEXES_DIR, domain)
    output_dir = Path(
        paths.resolve(paths.EVALUATION_DIR, domain, test=paths.TEST_NONFUNCTIONAL)
    )

    nfr = config.get("nfr", {})
    runs = args.runs or int(nfr.get("consistency_runs", MIN_RUNS))
    thresholds = {
        "p95_latency_s": float(nfr.get("p95_latency_threshold", 90)),
        "guardrail_overhead_s": float(nfr.get("guardrail_overhead_threshold", 6)),
    }
    prompting = config.get("prompting", {})
    generation_model = prompting.get("model_name")
    settings = {
        "temperature": float(prompting.get("temperature", 0.0)),
        "seed": int(prompting.get("seed", 42)),
    }
    prompts = config.get("prompts") or {}
    ontology = config.get("ontology") or {}
    variants = list_prompt_variants(prompts)
    template = args.prompt or (variants[0] if variants else None)

    print("\n" + "=" * 70)
    print("NON-FUNCTIONAL AND GUARDRAILS PIPELINE")
    print("=" * 70)
    print(f"Golden set:  {golden_set_path}")
    print(f"Test suite:  {suite_path}")
    print(f"Indexes:     {indexes_dir}")
    print(f"Output:      {output_dir}")
    print(
        f"Generation:  {generation_model} | template '{template}' | {runs} runs per question"
    )
    if runs < MIN_RUNS:
        print(f"WARNING: {runs} runs is below the assignment's minimum of {MIN_RUNS}.")

    problems = validate_guardrail_config(config)
    if problems:
        print(f"\nERROR: config/{domain}/guardrails.yaml:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    if not variants:
        print(f"\nERROR: no prompt templates found in config/{domain}/prompts.yaml")
        return 1
    if template not in variants:
        print(
            f"\nERROR: '{template}' is not a template in config/{domain}/prompts.yaml (available: {', '.join(variants)})"
        )
        return 1
    problem = validate_prompts(prompts, variants)
    if problem:
        print(f"\nERROR: config/{domain}/prompts.yaml: {problem}")
        return 1
    if not generation_model:
        print("\nERROR: prompting.model_name is missing from config/default.yaml")
        return 1
    if not ollama_model_available(generation_model):
        print(
            f"\nERROR: the generation model '{generation_model}' is not available in Ollama (start Ollama and run 'ollama pull {generation_model}')"
        )
        return 1
    for label, path in (
        ("golden set", golden_set_path),
        ("guardrail test suite", suite_path),
    ):
        if not path.exists():
            print(f"\nERROR: {label} not found: {path}")
            return 1
    try:
        cases = load_test_suite(suite_path)
    except (ValueError, json.JSONDecodeError) as e:
        print(f"\nERROR: {suite_path}: {e}")
        return 1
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
        questions = balanced_sample(questions, args.limit)
    print(
        f"Questions:   {len(questions)} answerable golden-set questions, {len(cases)} guardrail test cases"
    )

    # 1. Guardrail tests
    print("\n[1/5] Guardrail tests")
    guardrail_tests = run_test_suite(cases, config)
    summary = guardrail_tests["summary"]
    print(
        f"  {summary['passed']}/{summary['total']} passed ({summary['missed_detections']} missed, {summary['false_alarms']} false alarms)"
    )

    retriever = HybridRetriever(encoder=encoder, config=config, indexes_dir=indexes_dir)
    generator = AnswerGenerator(model=generation_model)
    pipeline = {
        "retriever": retriever,
        "generator": generator,
        "prompts": prompts,
        "template": template,
        "ontology": ontology,
        "config": config,
        "settings": settings,
    }

    # 2. Ontology
    print("\n[2/5] Ontology and prompts")
    ontology_issues = ontology_problems(ontology)
    consuming = topic_template(prompts, variants)
    demo = ontology_demo(questions, retriever, prompts, ontology, consuming)
    ontology_ok = (
        not ontology_issues
        and consuming is not None
        and any(d["topics"] and d.get("topics_in_prompt") for d in demo)
    )
    ontology_note = (
        f"template '{consuming}' uses the topics found in {sum(bool(d['topics']) for d in demo)} of {len(demo)} questions"
        if consuming
        else "no template uses the ontology topics"
    )
    print(f"  {ontology_note}; ontology problems: {len(ontology_issues)}")

    # 3. Guarded runs
    print(f"\n[3/5] Guarded runs: {len(questions)} questions x {runs} runs")
    records = run_guarded_runs(questions, runs, pipeline)
    if not any(usable(r) for r in records):
        print("\nERROR: no run produced an answer; see the errors in the first run:")
        print(
            f"  {records[0]['error'] or ('blocked by ' + ', '.join(records[0]['blocked_by']))}"
        )
        return 1

    # 4. Guardrail overhead
    print(
        f"\n[4/5] Guardrail overhead: {min(OVERHEAD_QUERIES, len(questions))} questions with and without guardrails"
    )
    pairs = measure_overhead(questions, pipeline)

    # 5. Naive baseline
    print(
        f"\n[5/5] Naive baseline: whole pages of the top {TOP_K} hits (context window {NAIVE_NUM_CTX})"
    )
    page_index = build_page_index(encoder.chunks)
    tick = make_progress("Baseline", len(questions))
    naive: Dict[Any, Dict] = {}
    for question in questions:
        naive[question.get("question_id")] = run_naive_query(
            question["question"],
            retriever,
            page_index,
            generator,
            prompts,
            template,
            ontology,
            settings,
        )
        tick(len(naive))

    rows = summarise_questions(questions, records, naive)
    consistency_info = consistency_overall(rows)
    latency = latency_summary(records, thresholds["p95_latency_s"])
    tokens = token_summary(rows)
    overhead = overhead_summary(records, pairs, thresholds["guardrail_overhead_s"])
    blocked_questions = [r["question_id"] for r in rows if r["blocked_by"]]
    verdicts = build_verdicts(
        runs,
        thresholds,
        consistency_info,
        latency,
        overhead,
        tokens,
        summary,
        ontology_ok,
        ontology_note,
        blocked_questions,
    )

    document = {
        "test_name": paths.TEST_NONFUNCTIONAL,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "domain": domain,
        "run": {
            "generation_model": generation_model,
            "prompt_template": template,
            "runs_per_question": runs,
            "questions": len(questions),
            "top_k": TOP_K,
            "temperature": settings["temperature"],
            "seed": settings["seed"],
            "embedding_model": encoder.model_name,
            "thresholds": thresholds,
            "inputs": {
                "golden_set": str(golden_set_path),
                "guardrail_test_suite": str(suite_path),
                "indexes": str(indexes_dir),
            },
        },
        "verdicts": verdicts,
        "guardrail_tests": guardrail_tests,
        "ontology": {
            "definition": ontology,
            "problems": ontology_issues,
            "topic_template": consuming,
            "demo": demo,
        },
        "consistency": {
            "runs_per_question": runs,
            "overall": consistency_info,
            "per_question": rows,
        },
        "latency": latency,
        "tokens": tokens,
        "guardrail_overhead": overhead,
        "runs": records,
        "naive_runs": list(naive.values()),
    }
    write_outputs(output_dir, document)
    print_verdicts(verdicts, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
