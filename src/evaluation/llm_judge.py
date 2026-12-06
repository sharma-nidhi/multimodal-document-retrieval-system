"""
LLM-as-Judge: score a generated answer

- correctness: compared with the expected answer
- faithfulness: compared with the retrieved chunks (no expected answer), plus the
  statements the chunks do not support
"""

import requests
import json
import logging
from typing import Dict, Optional, Tuple
import re

logger = logging.getLogger(__name__)


class OllamaLLMJudge:
    """Judge answer quality using Ollama server.

    Ollama is the inference server infrastructure.
    Specific model (e.g., qwen2.5, mistral) is passed to __init__.

    For evaluation, typically uses: qwen2.5, mistral, or similar models.
    Uses deterministic temperature=0 for scoring consistency.

    Usage:
        judge = OllamaLLMJudge(model="qwen2.5:0.5b")
        score, reasoning = judge.score_correctness(generated, expected)
    """

    def __init__(
        self,
        model: str = "mistral",
        base_url: str = "http://localhost:11434",
        timeout: int = 180,
    ):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.temperature = 0  # Deterministic scoring
        self.seed = 42
        # Why the last call failed (None if it worked); a score of 0 alone cannot say
        self.last_error: Optional[str] = None

    def _call_ollama(self, prompt: str) -> Optional[str]:
        """Call Ollama generation endpoint"""
        self.last_error = None
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    # Ollama only reads sampling settings from 'options'
                    "options": {
                        "temperature": self.temperature,
                        "seed": self.seed,
                        "num_ctx": 4096,
                        "num_predict": 900,
                    },
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            text = response.json().get("response", "").strip()
            if not text:
                self.last_error = "empty response"
            return text
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return None

    def score_correctness(
        self, generated_answer: str, expected_answer: str, question: str = ""
    ) -> Tuple[float, str]:
        """
        Score answer correctness: Does generated answer match expected answer?

        Returns:
            (score, reasoning): Score 0-10 and explanation
        """

        prompt = f"""Score this answer's correctness on a 0-10 scale.

Question: {question}

Expected Answer: {expected_answer}

Generated Answer: {generated_answer}

Scoring rubric:
- 9-10: Answer perfectly matches expected answer
- 7-8: Answer is largely correct with minor gaps
- 5-6: Answer partially correct but has significant gaps
- 3-4: Answer is mostly incorrect but touches on some correct points
- 1-2: Answer is mostly incorrect or off-topic
- 0: Answer is completely wrong or empty

Provide response as JSON:
{{"score": <0-10>, "reasoning": "<brief explanation>"}}"""

        response = self._call_ollama(prompt)
        if not response:
            return 0.0, "Error calling LLM"

        # Parse JSON response
        try:
            # Find JSON in response
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                score = float(result.get("score", 0))
                reasoning = result.get("reasoning", "")
                return min(10.0, max(0.0, score)), reasoning
        except (json.JSONDecodeError, ValueError) as e:
            logger.debug(f"Failed to parse LLM response: {e}")

        self.last_error = "could not parse the judge's JSON response"
        return 0.0, response

    def score_faithfulness(
        self,
        generated_answer: str,
        retrieved_chunks: list,
        max_chars_per_chunk: int = 1000,
    ) -> Tuple[float, str, list]:
        """
        Score answer faithfulness: Is answer grounded in retrieved chunks?

        Returns:
            (score, reasoning, hallucinations): Score 0-10, explanation, list of hallucinated statements
        """

        # Prepare context from chunks
        context = "\n---\n".join(
            [
                f"Chunk {i+1}: {chunk.get('text', '')[:max_chars_per_chunk]}"
                for i, chunk in enumerate(retrieved_chunks[:5])
            ]
        )

        prompt = f"""Score this answer's faithfulness on a 0-10 scale.

Your task: Determine if the answer is grounded in and supported by the provided chunks.

Retrieved Context:
{context}

Generated Answer: {generated_answer}

Scoring rubric:
- 9-10: Answer is fully grounded in context, no hallucinations
- 7-8: Answer is mostly grounded with minimal speculation
- 5-6: Answer has some grounding but includes speculative statements
- 3-4: Answer is partially grounded but has significant unsupported claims
- 1-2: Answer is mostly unsupported by context, significant hallucinations
- 0: Answer completely contradicts or is unsupported by context

Identify hallucinated statements (claims not in context).

Provide response as JSON:
{{"score": <0-10>, "reasoning": "<explanation>", "hallucinations": ["<claim 1>", "<claim 2>", ...]}}"""

        response = self._call_ollama(prompt)
        if not response:
            return 0.0, "Error calling LLM", []

        # Parse JSON response
        try:
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                score = float(result.get("score", 0))
                reasoning = result.get("reasoning", "")
                hallucinations = result.get("hallucinations", [])
                return min(10.0, max(0.0, score)), reasoning, hallucinations
        except (json.JSONDecodeError, ValueError) as e:
            logger.debug(f"Failed to parse LLM response: {e}")

        self.last_error = "could not parse the judge's JSON response"
        return 0.0, response, []

    def judge_answer(
        self,
        question: str,
        expected_answer: str,
        answer: str,
        retrieved_chunks: list,
        max_chars_per_chunk: int = 1000,
    ) -> Dict:
        """Score one answer for correctness (against the expected answer) and faithfulness
        (against the retrieved chunks).

        A failed judge call is reported in 'error' with the scores left as None, instead of
        being counted as a score of 0.
        """
        result = {
            "correctness": None,
            "correctness_reasoning": "",
            "faithfulness": None,
            "faithfulness_reasoning": "",
            "hallucinations": [],
            "error": None,
        }

        score, reasoning = self.score_correctness(answer, expected_answer, question)
        if self.last_error:
            result["error"] = f"correctness: {self.last_error}"
            return result
        result["correctness"], result["correctness_reasoning"] = score, reasoning

        score, reasoning, hallucinations = self.score_faithfulness(
            answer, retrieved_chunks, max_chars_per_chunk
        )
        if self.last_error:
            result["error"] = f"faithfulness: {self.last_error}"
            return result
        result["faithfulness"], result["faithfulness_reasoning"] = score, reasoning
        result["hallucinations"] = hallucinations
        return result


def get_llm_judge(model: str = "mistral") -> OllamaLLMJudge:
    """Factory function to get LLM judge instance"""
    return OllamaLLMJudge(model=model)
