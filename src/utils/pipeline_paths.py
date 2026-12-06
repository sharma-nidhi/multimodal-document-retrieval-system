"""
Where corpus_pipeline, benchmark_pipeline and evaluation_pipeline read and write files.

Every path is written once here. [domain_name] is replaced with the domain from
config/default.yaml; [name] (chunk preset or embedding model) and [testname] are filled
in by the script that uses the path. Call resolve() to get a real path.

    data/[domain_name]/
        raw/
            corpus/                       full corpus (PDF / PPTX)
            benchmark_corpus/             hand-picked documents for benchmark_pipeline
            golden_set.json               full golden set
            benchmark_golden_set.json     golden set for benchmark_pipeline
            multiturn_memory_demo.json    demo conversations for multiturn_memory_pipeline
            guardrail_test_suite.json     test cases for nonfunctional_guardrails_pipeline
        processed/
            extracted_images/             corpus_pipeline
            chunk_cache.json              corpus_pipeline
            indexes/                      corpus_pipeline
            benchmark_extracted_images/   benchmark_pipeline
            chunking_[name]/              benchmark_pipeline, one per chunk preset
            embedding_[name]/             benchmark_pipeline, one per embedding model
        evaluation/
            [testname]/                   benchmark_pipeline, multiturn_memory_pipeline,
                                          nonfunctional_guardrails_pipeline: results.*
            golden_set_evaluation/        evaluation_pipeline
            prompt_ablation/              prompt_ablation_pipeline
            prompt_optimization/          prompt_optimization_pipeline
"""

from pathlib import Path
from typing import Optional

DOMAIN_TOKEN = "[domain_name]"
NAME_TOKEN = "[name]"
TEST_TOKEN = "[testname]"

_ROOT = f"data/{DOMAIN_TOKEN}"

# ---- inputs ----------------------------------------------------------------
CORPUS_DIR = f"{_ROOT}/raw/corpus"
BENCHMARK_CORPUS_DIR = f"{_ROOT}/raw/benchmark_corpus"
GOLDEN_SET = f"{_ROOT}/raw/golden_set.json"
BENCHMARK_GOLDEN_SET = f"{_ROOT}/raw/benchmark_golden_set.json"
MULTI_TURN_CONVERSATIONS = f"{_ROOT}/raw/multiturn_memory_demo.json"
GUARDRAIL_TEST_SUITE = f"{_ROOT}/raw/guardrail_test_suite.json"

# ---- corpus_pipeline outputs -----------------------------------------------
EXTRACTED_IMAGES_DIR = f"{_ROOT}/processed/extracted_images"
CHUNK_CACHE = f"{_ROOT}/processed/chunk_cache.json"
INDEXES_DIR = f"{_ROOT}/processed/indexes"
CORPUS_PIPELINE_STATS = f"{_ROOT}/processed/corpus_pipeline_stats.json"

# ---- benchmark_pipeline outputs --------------------------------------------
BENCHMARK_EXTRACTED_IMAGES_DIR = f"{_ROOT}/processed/benchmark_extracted_images"
CHUNKING_DIR = f"{_ROOT}/processed/chunking_{NAME_TOKEN}"
EMBEDDING_DIR = f"{_ROOT}/processed/embedding_{NAME_TOKEN}"

# ---- evaluation outputs ----------------------------------------------------
EVALUATION_DIR = f"{_ROOT}/evaluation/{TEST_TOKEN}"  # benchmark_pipeline
GOLDEN_EVAL_DIR = f"{_ROOT}/evaluation/golden_set_evaluation"  # evaluation_pipeline
PROMPT_ABLATION_DIR = f"{_ROOT}/evaluation/prompt_ablation"  # prompt_ablation_pipeline
PROMPT_OPTIMIZATION_DIR = (
    f"{_ROOT}/evaluation/prompt_optimization"  # prompt_optimization_pipeline
)

# Test names (folders under evaluation/) and the files written into them
TEST_CHUNKING = "chunking_comparison"
TEST_EMBEDDING = "embedding_comparison"
TEST_STRATEGIES = "retrieval_strategies"
TEST_MULTI_TURN = "multi_turn_memory"
TEST_NONFUNCTIONAL = "nonfunctional_guardrails"
RESULTS_CSV = "results.csv"
RESULTS_JSON = "results.json"
PER_QUESTION_CSV = "per_question.csv"


def resolve(
    template: str,
    domain: str,
    name: Optional[str] = None,
    test: Optional[str] = None,
) -> str:
    """Fill the placeholders of a path template from this module."""
    if not domain:
        raise ValueError("'domain' is missing from config/default.yaml")

    path = template.replace(DOMAIN_TOKEN, domain)
    if name is not None:
        path = path.replace(NAME_TOKEN, name)
    if test is not None:
        path = path.replace(TEST_TOKEN, test)

    for token in (NAME_TOKEN, TEST_TOKEN):
        if token in path:
            raise ValueError(f"{token} was not filled in: {path}")
    return path


def evaluation_file(domain: str, test: str, filename: str) -> str:
    """data/[domain_name]/evaluation/[testname]/filename"""
    return str(Path(resolve(EVALUATION_DIR, domain, test=test)) / filename)


def corpus_problem(corpus_dir: str) -> Optional[str]:
    """A message if the folder is missing or holds no PDF/PPTX files, otherwise None."""
    folder = Path(corpus_dir)
    if not folder.is_dir():
        return f"Corpus folder not found: {corpus_dir}\nCreate it and put the PDF/PPTX documents inside."
    if not (list(folder.glob("*.pdf")) or list(folder.glob("*.pptx"))):
        return f"No PDF or PPTX files in {corpus_dir}"
    return None
