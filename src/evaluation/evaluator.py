"""
Main Evaluation Orchestrator

Runs complete evaluation pipeline:
1. Retrieval metrics on golden set
2. Answer generation + LLM-as-judge scoring (correctness, faithfulness)
3. Grounded / correct grouping of the answers
4. Failure analysis
"""

import time
from typing import Callable, Dict, List, Optional

from src.embeddings.encoder import EmbeddingEncoder
from src.retrieval.retriever import HybridRetriever
from src.evaluation.answer_generator import AnswerGenerator
from src.evaluation.llm_judge import get_llm_judge
from src.evaluation.metrics_calculator import (
    recall_at_k,
    mrr_at_k,
    precision_at_k,
)
from src.prompting.generator import (
    extract_final_answer,
    format_context,
    list_prompt_variants,
    render_prompt,
    template_metadata,
)

GROUNDED_MIN = 7  # faithfulness at or above this counts as grounded
CORRECT_MIN = 7  # correctness at or above this counts as correct
UNGROUNDED_MAX = 6  # faithfulness at or below this is reported as a hallucination
INCORRECT_MAX = 4  # correctness at or below this is reported as an answer mismatch


class GoldenSetEvaluator:
    """Complete evaluation pipeline for golden set"""

    def __init__(
        self,
        encoder: EmbeddingEncoder,
        indexes_dir: str,
        config: Dict = None,
        generation_model: str = "qwen2.5:0.5b",
        judge_model: str = "mistral",
        prompt_template: Optional[str] = None,
    ):
        """
        Initialize evaluator.

        Args:
            encoder: EmbeddingEncoder instance
            indexes_dir: Path to FAISS + BM25 indexes
            config: Configuration dict
            generation_model: Ollama model that generates the answers
            judge_model: Ollama model that scores them (use a different one than the generator)
            prompt_template: Template of config/[domain]/prompts.yaml that builds the answer
                prompt (default: the first template in the file)
        """
        self.encoder = encoder
        self.indexes_dir = indexes_dir
        self.config = config or {}

        # Initialize retriever
        self.retriever = HybridRetriever(
            encoder=encoder, config=config, indexes_dir=indexes_dir
        )

        # Initialize answer generator and judge
        self.answer_generator = AnswerGenerator(model=generation_model)
        self.llm_judge = get_llm_judge(model=judge_model)
        prompting = self.config.get("prompting", {})
        self.temperature = float(prompting.get("temperature", 0.0))
        self.seed = int(prompting.get("seed", 42))
        self.prompts = self.config.get("prompts") or {}
        self.ontology = self.config.get("ontology") or {}
        templates = list_prompt_variants(self.prompts)
        self.prompt_template = prompt_template or (templates[0] if templates else None)

        # Store results
        self.results = {
            "generation": {
                "model": generation_model,
                "judge_model": judge_model,
                "prompt_template": self.prompt_template,
                "temperature": self.temperature,
                "seed": self.seed,
            },
            "retrieval_results": [],
            "answer_results": [],
            "errors": [],  # failed calls; these questions are left out of the answer scores
            "agreement_analysis": {},
            "failure_analysis": [],
        }

    def evaluate_golden_set(
        self,
        golden_set: List[Dict],
        top_k: int = 5,
        generate_answers: bool = True,
        progress: Optional[Callable[[int], None]] = None,
        judge_progress: Optional[Callable[[int, int], None]] = None,
    ) -> Dict:
        """
        Run complete evaluation on golden set.

        Retrieval and answer generation run for every question first, then the judge scores
        all answers, so the generation and judge models are not swapped in and out of
        memory for each question.

        Args:
            golden_set: List of golden set questions with expected answers
            top_k: Number of retrieval results to consider
            generate_answers: Whether to generate and score answers
            progress: Called with the number of questions retrieved and answered so far
            judge_progress: Called with (answers judged so far, answers to judge); first called
                with 0 before judging starts

        Returns:
            Dict with all evaluation results
        """
        pending = []  # (question_data, retrieved_chunks, generated_answer)

        for idx, question_data in enumerate(golden_set, 1):
            question = question_data["question"]
            expected_doc_id = question_data["source_document_id"]

            try:
                # Step 1: Retrieve chunks
                start_time = time.time()
                retrieved_chunks = self.retriever.retrieve(question, top_k=top_k)
                retrieval_latency = (time.time() - start_time) * 1000

                # Step 2: Calculate retrieval metrics
                hit = recall_at_k(retrieved_chunks, expected_doc_id, k=top_k)
                mrr = mrr_at_k(retrieved_chunks, expected_doc_id, k=top_k)
                precision = precision_at_k(retrieved_chunks, expected_doc_id, k=top_k)

                retrieval_result = {
                    "question_id": question_data["question_id"],
                    "question": question,
                    "expected_doc_id": expected_doc_id,
                    "recall_at_5": hit,
                    "mrr_at_5": mrr,
                    "precision_at_5": precision,
                    "query_latency_ms": retrieval_latency,
                    "num_retrieved": len(retrieved_chunks),
                }
                self.results["retrieval_results"].append(retrieval_result)

                # Step 3: Generate the answer (judged below, after all answers exist)
                if generate_answers:
                    answer = self._generate(question_data, retrieved_chunks)
                    if answer:
                        pending.append((question_data, retrieved_chunks, answer))

            except Exception as e:
                self._record_error(question_data["question_id"], "evaluation", str(e))
                continue
            finally:
                if progress:
                    progress(idx)

        # Step 4: Judge every answer
        if judge_progress and generate_answers:
            judge_progress(0, len(pending))
        for idx, (question_data, retrieved_chunks, answer) in enumerate(pending, 1):
            self._score(question_data, retrieved_chunks, answer)
            if judge_progress:
                judge_progress(idx, len(pending))

        # Step 5: Analyze agreement
        self._analyze_agreement()

        # Step 6: Analyze failures
        self._analyze_failures()

        return self.results

    def _record_error(self, question_id: str, stage: str, error: str) -> None:
        self.results["errors"].append(
            {"question_id": question_id, "stage": stage, "error": error}
        )

    def _generate(
        self, question_data: Dict, retrieved_chunks: List[Dict]
    ) -> Optional[str]:
        """The generated answer, or None after recording why generation failed.

        The prompt is built exactly as in prompt_ablation_pipeline: a prompts.yaml template
        filled with the question, the retrieved context and the ontology topics found.
        """
        question = question_data["question"]
        prompt = render_prompt(
            self.prompts,
            self.prompt_template,
            question,
            format_context(retrieved_chunks),
            template_metadata(question, retrieved_chunks, self.ontology),
        )
        output = self.answer_generator.generate_from_prompt(
            prompt, temperature=self.temperature, seed=self.seed
        )
        if output["error"]:
            self._record_error(
                question_data["question_id"], "generation", output["error"]
            )
            return None
        return extract_final_answer(output["text"])

    def _score(
        self, question_data: Dict, retrieved_chunks: List[Dict], generated_answer: str
    ):
        """Judge one answer with the same judge call as prompt_ablation_pipeline.

        A failed call is retried once (a busy Ollama server times out, and the judge
        sometimes replies in the wrong format). If it fails again it is recorded in
        results['errors'] and the question is left out of the answer scores, never scored
        as 0."""
        question_id = question_data["question_id"]
        question = question_data["question"]
        expected_answer = question_data.get("expected_answer", "")

        for _ in range(2):
            verdict = self.llm_judge.judge_answer(
                question, expected_answer, generated_answer, retrieved_chunks
            )
            if not verdict["error"]:
                break
        if verdict["error"]:
            self._record_error(question_id, "judging", verdict["error"])
            return

        self.results["answer_results"].append(
            {
                "question_id": question_id,
                "question": question,
                "generated_answer": generated_answer,
                "expected_answer": expected_answer,
                "correctness_score": verdict["correctness"],
                "correctness_reasoning": verdict["correctness_reasoning"],
                "faithfulness_score": verdict["faithfulness"],
                "faithfulness_reasoning": verdict["faithfulness_reasoning"],
                "hallucinations": verdict["hallucinations"],
            }
        )

    def _analyze_agreement(self):
        """Group the scored answers by whether they are grounded in the retrieved context
        (faithfulness) and whether they match the expected answer (correctness)."""
        answers = self.results["answer_results"]
        if not answers:
            self.results["agreement_analysis"] = {
                "note": "No answer results to analyze",
            }
            return

        cells = {
            "grounded_and_correct": (
                "The answer is supported by the retrieved context and matches the expected answer",
                [],
            ),
            "grounded_but_incorrect": (
                "The answer is supported by the retrieved context but does not match the expected answer "
                "(the context or the model's reading of it was not enough)",
                [],
            ),
            "ungrounded_but_correct": (
                "The answer matches the expected answer but is not supported by the retrieved context",
                [],
            ),
            "ungrounded_and_incorrect": (
                "The answer is neither supported by the retrieved context nor correct",
                [],
            ),
        }
        for a in answers:
            grounded = a["faithfulness_score"] >= GROUNDED_MIN
            correct = a["correctness_score"] >= CORRECT_MIN
            if grounded:
                key = "grounded_and_correct" if correct else "grounded_but_incorrect"
            else:
                key = "ungrounded_but_correct" if correct else "ungrounded_and_incorrect"
            cells[key][1].append(a["question_id"])

        total = len(answers)
        self.results["agreement_analysis"] = {
            "total_answers": total,
            "agreement_categories": {
                name: {
                    "count": len(ids),
                    "pct": len(ids) / total * 100,
                    "meaning": meaning,
                    "question_ids": ids,
                }
                for name, (meaning, ids) in cells.items()
            },
            "metrics": {
                "avg_correctness": round(
                    sum(a["correctness_score"] for a in answers) / total, 3
                ),
                "avg_faithfulness": round(
                    sum(a["faithfulness_score"] for a in answers) / total, 3
                ),
                "grounded_threshold": f"faithfulness >= {GROUNDED_MIN}",
                "correct_threshold": f"correctness >= {CORRECT_MIN}",
            },
        }

    def _analyze_failures(self, num_top_failures: int = 3):
        """Give every failing question one label, checked in this order:

        1. retrieval_failure: the expected document is not in the top 5
        2. hallucination: faithfulness at or below UNGROUNDED_MAX
        3. answer_mismatch: correctness at or below INCORRECT_MAX although the document
           was retrieved
        """
        severity = {
            "retrieval_failure": "high",
            "hallucination": "high",
            "answer_mismatch": "medium",
        }
        metric = {
            "retrieval_failure": "Expected document not in the top 5 retrieved chunks",
            "hallucination": f"Faithfulness at or below {UNGROUNDED_MAX}",
            "answer_mismatch": f"Expected document retrieved, correctness at or below {INCORRECT_MAX}",
        }
        scores = {a["question_id"]: a for a in self.results["answer_results"]}

        failures = []
        for r in self.results["retrieval_results"]:
            answer = scores.get(r["question_id"])
            if not r["recall_at_5"]:
                kind = "retrieval_failure"
            elif answer and answer["faithfulness_score"] <= UNGROUNDED_MAX:
                kind = "hallucination"
            elif answer and answer["correctness_score"] <= INCORRECT_MAX:
                kind = "answer_mismatch"
            else:
                continue
            case = {
                "question_id": r["question_id"],
                "question": r["question"],
                "type": kind,
                "severity": severity[kind],
                "metric": metric[kind],
            }
            if answer:
                case["correctness_score"] = answer["correctness_score"]
                case["faithfulness_score"] = answer["faithfulness_score"]
            failures.append(case)

        failures.sort(
            key=lambda c: (0 if c["severity"] == "high" else 1, c["question_id"])
        )
        distribution = {kind: 0 for kind in severity}
        for case in failures:
            distribution[case["type"]] += 1

        top_failures = failures[:num_top_failures]
        for case in top_failures:
            case["root_cause_analysis"] = self._diagnose_failure(case)
            case["proposed_fix"] = self._propose_fix(case)

        self.results["failure_analysis"] = {
            "total_failures": len(failures),
            "failure_distribution": distribution,
            "top_failures": top_failures,
            "all_failures": [
                {"question_id": c["question_id"], "type": c["type"]} for c in failures
            ],
        }

    def _diagnose_failure(self, failure: Dict) -> str:
        """Diagnose root cause of failure"""
        failure_type = failure.get("type", "unknown")

        if failure_type == "retrieval_failure":
            return (
                "Query may not have matching keywords with source document. "
                "Possible causes: (1) Query uses different terminology than source, "
                "(2) Source document not properly indexed, (3) Embedding model doesn't capture semantic similarity"
            )
        elif failure_type == "hallucination":
            return (
                "LLM generated facts not supported by retrieved chunks. "
                "Possible causes: (1) Retrieved chunks insufficient for complete answer, "
                "(2) LLM over-confident and generating plausible but false information, "
                "(3) Context window too small to capture all relevant information"
            )
        elif failure_type == "answer_mismatch":
            return (
                "Retrieved correct document but answer doesn't match expected. "
                "Possible causes: (1) Expected answer incomplete or incorrect, "
                "(2) Multiple valid answers exist but LLM chose different formulation, "
                "(3) Prompt doesn't sufficiently guide LLM to focus on key points"
            )
        elif failure_type == "low_combined_score":
            return (
                "Failed at both retrieval and answer generation. "
                "Possible causes: (1) Question too complex or out-of-domain, "
                "(2) Corpus doesn't contain sufficient information, "
                "(3) Query formulation significantly different from document content"
            )
        else:
            return "Unknown failure type"

    def _propose_fix(self, failure: Dict) -> str:
        """Propose fix for failure"""
        failure_type = failure.get("type", "unknown")

        if failure_type == "retrieval_failure":
            return (
                "Proposed fixes: (1) Use query expansion to include synonyms and related terms, "
                "(2) Reindex corpus with improved chunking/metadata, "
                "(3) Fine-tune embedding model on domain-specific vocabulary, "
                "(4) Add query rewriting to standardize terminology"
            )
        elif failure_type == "hallucination":
            return (
                "Proposed fixes: (1) Implement retrieved-augmented generation (RAG) with stricter grounding, "
                "(2) Add constraint checking to verify all facts are in context, "
                "(3) Use smaller, more focused context windows, "
                "(4) Post-process answer to remove unsupported claims"
            )
        elif failure_type == "answer_mismatch":
            return (
                "Proposed fixes: (1) Refine prompt to emphasize key concepts from expected answer, "
                "(2) Add few-shot examples of desired answer format, "
                "(3) Post-process to verify answer contains expected key terms, "
                "(4) Re-evaluate if expected answer is the best answer"
            )
        elif failure_type == "low_combined_score":
            return (
                "Proposed fixes: (1) Manual review if question should be in golden set, "
                "(2) Add more relevant documents to corpus, "
                "(3) Decompose complex question into sub-questions, "
                "(4) Consider question out-of-scope for this corpus"
            )
        else:
            return "Unknown failure type, manual investigation needed"
