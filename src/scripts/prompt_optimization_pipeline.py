"""
Prompt Optimization Pipeline: improve a prompt template over several iterations, then check
the result on questions it was never optimised on.

How it works:
  1. The golden set (answerable questions only) is split, reproducibly and spread over
     question types, into a development set and a held-out set (the sizes come from
     config evaluation.dev_split_ratio and heldout_split_ratio).
  2. The baseline template (a template of config/[domain_name]/prompts.yaml) is scored on
     the development set: the generation model answers each question from the same
     retrieved passages and a judge model scores correctness (against the expected answer)
     and faithfulness (against the passages), 0-10 each.
  3. For each iteration the lowest-scoring development answers, with the judge's reasons,
     go to a critic model that rewrites the template. The rewrite is checked (it must fill
     without error and keep the question, context and domain fields), scored on the
     development set and accepted only if it beats the best prompt so far on the questions
     both could be scored on. Otherwise it is rejected and the best prompt stays.
  4. Only then is the held-out set used: the baseline and the final prompt are scored on
     it, giving a before/after comparison on questions that never influenced a rewrite.

Domain-specific content comes only from config/[domain_name]/ (loaded by load_config):
prompts.yaml (the baseline template, domain_role, domain_expertise) and ontology.json (the
domain concepts shown to the critic). Optimised templates keep the {domain_role} and
{domain_expertise} fields, so the domain's wording still comes from that file.
Guardrails (guardrails.yaml) are not used.

Models: generation = config prompting.model_name; judge and critic = config
evaluation.judge_model (default mistral). The generator and the judge are run one after the
other (all answers, then all scores), so the two models are not swapped for every question.
A failed generation or judge call is reported and left out of the averages, never scored as 0.

Workflow:
    python -m src.scripts.corpus_pipeline
    python -m src.scripts.prompt_ablation_pipeline      (pick a baseline template)
    python -m src.scripts.prompt_optimization_pipeline

Fixed locations (see src/utils/pipeline_paths.py; [domain_name] is the domain in
config/default.yaml):
    reads:   data/[domain_name]/raw/golden_set.json
             data/[domain_name]/processed/indexes/   (written by corpus_pipeline)
    writes:  data/[domain_name]/evaluation/prompt_optimization/
                 results.csv            one row per prompt version (the iteration table)
                 per_question.csv       one row per prompt version and question
                 optimization_log.json  every prompt version with its change, scores and
                                        the questions used, plus the held-out comparison
                 optimized_prompt.txt   the final template, ready for prompts.yaml

Usage:
    python -m src.scripts.prompt_optimization_pipeline

    # Another baseline, five iterations
    python -m src.scripts.prompt_optimization_pipeline --baseline few_shot --iterations 5

    # Use only 10 answerable questions, to check the setup quickly
    python -m src.scripts.prompt_optimization_pipeline --limit 10 --iterations 1

Arguments:
    --baseline: Template of prompts.yaml to start from (default: the first one)
    --iterations: Number of rewrites to try (default: 3)
    --limit: Use only N answerable questions, spread over the question types (default: all)
    -v, --verbose: Verbose logging
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from src.embeddings.encoder import EmbeddingEncoder
from src.evaluation.answer_generator import AnswerGenerator, ollama_model_available
from src.evaluation.golden_set_manager import (
    balanced_sample,
    select_answerable_questions,
    split_dev_heldout,
)
from src.evaluation.llm_judge import OllamaLLMJudge
from src.prompting.generator import list_prompt_variants
from src.prompting.optimizer import (
    MAX_TRIED,
    build_critique_prompt,
    paired_means,
    propose_template,
    required_fields,
    template_diff,
    worst_cases,
)
from src.retrieval.retriever import HybridRetriever
from src.scripts.prompt_ablation_pipeline import (
    DEFAULT_JUDGE_MODEL,
    QUESTION_FIELDS,
    TOP_K,
    generate_answers,
    judge_answers,
    question_rows,
    retrieve_for_questions,
    setup_logging,
    summarise,
    validate_prompts,
    write_csv,
)
from src.utils import pipeline_paths as paths
from src.utils.config_loader import load_config

LOG_JSON = "optimization_log.json"
FINAL_PROMPT_TXT = "optimized_prompt.txt"

RESULT_FIELDS = [
    "iteration",
    "status",
    "dev_scored",
    "dev_correctness",
    "dev_faithfulness",
    "dev_score",
    "change_vs_best",
    "heldout_score",
    "change",
    "reason",
]
PER_QUESTION_FIELDS = ["split"] + QUESTION_FIELDS


def evaluate(
    label: str,
    template: str,
    items: List[Dict],
    split: str,
    prompts: Dict,
    generator: AnswerGenerator,
    judge: OllamaLLMJudge,
    settings: Dict,
) -> Dict:
    """Answer every item with this template, judge the answers and summarise them."""
    trial = {**prompts, label: template}
    records = generate_answers(generator, items, trial, [label], settings)
    judge_answers(judge, records)
    for record in records:
        record["split"] = split
        record.setdefault(
            "judgement", {"correctness": None, "faithfulness": None, "error": None}
        )

    row = summarise(records, len(items), [label])[0]
    correctness, faithfulness = row.get("avg_correctness"), row.get("avg_faithfulness")
    return {
        "records": records,
        "summary": row,
        "correctness": correctness,
        "faithfulness": faithfulness,
        "score": (
            round((correctness + faithfulness) / 2, 3)
            if correctness is not None
            else None
        ),
    }


def fmt(value, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def optimise(
    baseline_name: str,
    prompts: Dict,
    ontology: Dict,
    domain: str,
    dev_items: List[Dict],
    iterations: int,
    generator: AnswerGenerator,
    judge: OllamaLLMJudge,
    critic: AnswerGenerator,
    settings: Dict,
) -> Dict:
    """Run the baseline and the rewrite iterations on the development set only."""
    baseline = prompts[baseline_name]
    print(f"\nBaseline '{baseline_name}' on {len(dev_items)} development questions")
    best = {
        "iteration": 0,
        "template": baseline,
        **evaluate(
            "baseline", baseline, dev_items, "dev", prompts, generator, judge, settings
        ),
    }
    print(
        f"  dev score {fmt(best['score'])} "
        f"(correctness {fmt(best['correctness'])}, faithfulness {fmt(best['faithfulness'])})"
    )

    log = [
        {
            "iteration": 0,
            "status": "baseline",
            "template": baseline,
            "dev_scored": best["summary"]["scored"],
            "dev_correctness": best["correctness"],
            "dev_faithfulness": best["faithfulness"],
            "dev_score": best["score"],
            "change": f"prompts.yaml template '{baseline_name}'",
            "reason": "starting point",
            "records": best["records"],
        }
    ]
    tried: List[Dict] = []

    for iteration in range(1, iterations + 1):
        print(f"\nIteration {iteration}/{iterations}")
        entry = {
            "iteration": iteration,
            "template": None,
            "status": "",
            "change": "",
            "reason": "",
            "records": [],
        }
        log.append(entry)

        cases = worst_cases(best["records"])
        if not cases:
            entry["status"] = "skipped"
            entry["reason"] = (
                "no development answer scored below the improvement threshold"
            )
            print(f"  {entry['reason']}")
            continue

        request = build_critique_prompt(
            domain,
            ontology,
            best["template"],
            required_fields(prompts, best["template"]),
            best["score"],
            cases,
            tried[-MAX_TRIED:],
        )
        proposal, problem = propose_template(
            critic,
            request,
            prompts,
            best["template"],
            seed=settings["seed"] + iteration * 10,
        )
        if proposal is None:
            entry["status"] = "invalid"
            entry["reason"] = problem
            print(f"  no usable proposal: {problem}")
            continue

        entry["template"] = proposal["template"]
        entry["change"] = proposal["change"]
        entry["diff"] = template_diff(best["template"], proposal["template"])
        print(f"  change: {proposal['change'] or '(none given)'}")

        candidate = evaluate(
            f"iteration_{iteration}",
            proposal["template"],
            dev_items,
            "dev",
            prompts,
            generator,
            judge,
            settings,
        )
        entry["records"] = candidate["records"]
        entry.update(
            dev_scored=candidate["summary"]["scored"],
            dev_correctness=candidate["correctness"],
            dev_faithfulness=candidate["faithfulness"],
            dev_score=candidate["score"],
        )

        best_mean, new_mean, compared = paired_means(
            best["records"], candidate["records"]
        )
        if compared == 0:
            entry["status"] = "rejected"
            entry["reason"] = "no question could be scored for both prompts"
        else:
            entry["change_vs_best"] = round(new_mean - best_mean, 3)
            entry["compared_questions"] = compared
            if new_mean > best_mean:
                entry["status"] = "accepted"
                entry["reason"] = (
                    f"beat the best prompt on {compared} questions "
                    f"({best_mean:.2f} -> {new_mean:.2f})"
                )
                best = {
                    "iteration": iteration,
                    "template": proposal["template"],
                    **candidate,
                }
            else:
                entry["status"] = "rejected"
                entry["reason"] = (
                    f"did not beat the best prompt on {compared} questions "
                    f"({best_mean:.2f} -> {new_mean:.2f})"
                )
                tried.append({"template": proposal["template"]})
        print(f"  {entry['status']}: {entry['reason']}")

    return {"best": best, "log": log}


def write_outputs(
    output_dir: Path, run: Dict, heldout: Dict, run_info: Dict, split_ids: Dict
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    best, log = run["best"], run["log"]
    baseline_held = heldout["baseline"]
    final_held = heldout["optimized"]

    rows = []
    for entry in log:
        held = None
        if entry["iteration"] == 0:
            held = baseline_held["score"]
        elif entry["iteration"] == best["iteration"]:
            held = final_held["score"]
        rows.append({**entry, "heldout_score": held})
    write_csv(output_dir / paths.RESULTS_CSV, rows, RESULT_FIELDS)

    records = [r for e in log for r in e["records"]]
    records += baseline_held["records"]
    if final_held is not baseline_held:
        records += final_held["records"]
    per_question = [
        {"split": r["split"], **row} for r, row in zip(records, question_rows(records))
    ]
    write_csv(output_dir / paths.PER_QUESTION_CSV, per_question, PER_QUESTION_FIELDS)

    def trimmed(entry: Dict) -> Dict:
        return {k: v for k, v in entry.items() if k != "records"}

    detailed = {
        **run_info,
        "questions": split_ids,
        "best_iteration": best["iteration"],
        "iterations": [trimmed(e) for e in log],
        "heldout": {
            "baseline": {k: v for k, v in baseline_held.items() if k != "records"},
            "optimized": {k: v for k, v in final_held.items() if k != "records"},
            "change": heldout["change"],
            "compared_questions": heldout["compared_questions"],
        },
        "answers": [
            {
                "prompt_version": r["variant"],
                "split": r["split"],
                "question_id": r["question_id"],
                "prompt": r["prompt"],
                "raw_response": r["raw_response"],
                "answer": r["answer"],
                "generation_error": r["generation_error"],
                "judgement": r["judgement"],
            }
            for r in records
        ],
    }
    with open(output_dir / LOG_JSON, "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2, default=str)
    (output_dir / FINAL_PROMPT_TXT).write_text(
        best["template"].strip() + "\n", encoding="utf-8"
    )


def print_summary(run: Dict, heldout: Dict, run_info: Dict, output_dir: Path) -> None:
    print("\n" + "=" * 78)
    print("PROMPT OPTIMIZATION")
    print("=" * 78)
    print(
        f"{run_info['dev_questions']} development / {run_info['heldout_questions']} held-out "
        f"questions | generation: {run_info['generation_model']} | "
        f"judge and critic: {run_info['judge_model']}\n"
    )
    print(f"{'Iter':<6} {'Status':<10} {'Dev score':<10} {'vs best':<9} Change")
    print("-" * 78)
    for entry in run["log"]:
        change = (entry.get("change") or "")[:44]
        delta = entry.get("change_vs_best")
        print(
            f"{entry['iteration']:<6} {entry['status']:<10} {fmt(entry.get('dev_score')):<10} "
            f"{'-' if delta is None else f'{delta:+.2f}':<9} {change}"
        )

    before, after = heldout["baseline"]["score"], heldout["optimized"]["score"]
    print(f"\nHeld-out score (never used to choose a prompt):")
    print(f"  baseline : {fmt(before)}")
    if run["best"]["iteration"] == 0:
        print("  no rewrite was accepted, so the final prompt is the baseline")
    else:
        change = heldout["change"]
        print(
            f"  iteration {run['best']['iteration']} : {fmt(after)} "
            f"({'-' if change is None else f'{change:+.2f}'} on {heldout['compared_questions']} questions)"
        )
    print(f"\nSaved: {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Improve a prompt template over several iterations and check it on held-out questions"
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="Template of prompts.yaml to start from (default: the first one)",
    )
    parser.add_argument(
        "--iterations", type=int, default=3, help="Number of rewrites to try"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only N answerable questions, spread over the question types (default: all)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    setup_logging(args.verbose)

    config = load_config()
    domain = config.get("domain")
    golden_set_path = Path(paths.resolve(paths.GOLDEN_SET, domain))
    indexes_dir = paths.resolve(paths.INDEXES_DIR, domain)
    output_dir = Path(paths.resolve(paths.PROMPT_OPTIMIZATION_DIR, domain))

    prompting = config.get("prompting", {})
    evaluation = config.get("evaluation", {})
    generation_model = prompting.get("model_name")
    judge_model = evaluation.get("judge_model", DEFAULT_JUDGE_MODEL)
    settings = {
        "temperature": float(prompting.get("temperature", 0.0)),
        "seed": int(prompting.get("seed", 42)),
    }
    dev_ratio = float(evaluation.get("dev_split_ratio", 0.2))
    heldout_ratio = float(evaluation.get("heldout_split_ratio", 0.2))
    prompts = config.get("prompts") or {}
    ontology = config.get("ontology") or {}
    variants = list_prompt_variants(prompts)
    prompts_file = f"config/{domain}/prompts.yaml"
    baseline_name = args.baseline or (variants[0] if variants else None)

    print("\n" + "=" * 70)
    print("PROMPT OPTIMIZATION PIPELINE")
    print("=" * 70)
    print(f"Golden set: {golden_set_path}")
    print(f"Indexes:    {indexes_dir}")
    print(f"Output:     {output_dir}")
    print(f"Prompts:    {prompts_file} -> baseline '{baseline_name}'")
    print(f"Generation: {generation_model} | Judge and critic: {judge_model}")

    if not variants:
        print(f"\nERROR: no prompt templates found in {prompts_file}")
        return 1
    if baseline_name not in variants:
        print(
            f"\nERROR: '{baseline_name}' is not a template in {prompts_file} "
            f"(available: {', '.join(variants)})"
        )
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
    if args.limit:
        questions = balanced_sample(questions, args.limit)
    try:
        dev_questions, heldout_questions = split_dev_heldout(
            questions, dev_ratio, heldout_ratio, settings["seed"]
        )
    except ValueError as e:
        print(f"\nERROR: {e} (found {len(questions)} usable golden-set questions)")
        return 1
    print(
        f"Questions:  {len(dev_questions)} development + {len(heldout_questions)} held-out "
        f"of {len(questions)} usable ({len(golden_set)} in the golden set)"
    )

    retriever = HybridRetriever(encoder=encoder, config=config, indexes_dir=indexes_dir)
    print("\nRetrieving context")
    items = retrieve_for_questions(
        retriever, dev_questions + heldout_questions, ontology
    )
    dev_items, heldout_items = items[: len(dev_questions)], items[len(dev_questions) :]

    generator = AnswerGenerator(model=generation_model)
    judge = OllamaLLMJudge(model=judge_model, timeout=180)
    critic = AnswerGenerator(model=judge_model)

    run = optimise(
        baseline_name,
        prompts,
        ontology,
        domain,
        dev_items,
        args.iterations,
        generator,
        judge,
        critic,
        settings,
    )
    best = run["best"]
    if best["score"] is None:
        print("\nERROR: no baseline answer could be scored; nothing was written")
        return 1

    print(f"\nHeld-out check ({len(heldout_items)} questions)")
    baseline_held = evaluate(
        "baseline_heldout",
        prompts[baseline_name],
        heldout_items,
        "heldout",
        prompts,
        generator,
        judge,
        settings,
    )
    if best["iteration"] == 0:
        final_held = baseline_held
        change, compared = None, 0
    else:
        final_held = evaluate(
            f"iteration_{best['iteration']}_heldout",
            best["template"],
            heldout_items,
            "heldout",
            prompts,
            generator,
            judge,
            settings,
        )
        before, after, compared = paired_means(
            baseline_held["records"], final_held["records"]
        )
        change = round(after - before, 3) if compared else None
    heldout = {
        "baseline": baseline_held,
        "optimized": final_held,
        "change": change,
        "compared_questions": compared,
    }

    run_info = {
        "timestamp": datetime.now().isoformat(),
        "domain": domain,
        "prompts_file": prompts_file,
        "baseline_template": baseline_name,
        "iterations_requested": args.iterations,
        "generation_model": generation_model,
        "judge_model": judge_model,
        "temperature": settings["temperature"],
        "seed": settings["seed"],
        "top_k": TOP_K,
        "dev_split_ratio": dev_ratio,
        "heldout_split_ratio": heldout_ratio,
        "dev_questions": len(dev_questions),
        "heldout_questions": len(heldout_questions),
        "embedding_model": encoder.model_name,
        "index_chunks": len(encoder.chunks),
    }
    split_ids = {
        "development": [q.get("question_id") for q in dev_questions],
        "heldout": [q.get("question_id") for q in heldout_questions],
    }
    write_outputs(output_dir, run, heldout, run_info, split_ids)
    print_summary(run, heldout, run_info, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
