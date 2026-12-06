"""
Answer Generation from Retrieved Chunks

Generates answers from retrieved chunks using Ollama server.

Note: Ollama is the inference server infrastructure.
Actual model (e.g., qwen2.5, mistral) is specified in model parameter.
"""

import requests
import logging
import time
from typing import Dict, Optional

logger = logging.getLogger(__name__)


def ollama_model_available(name: str, base_url: str = "http://localhost:11434") -> bool:
    """True if the Ollama server lists this model ('mistral' matches 'mistral:latest')."""
    for _ in range(2):  # a busy server can miss a short timeout
        try:
            response = requests.get(f"{base_url}/api/tags", timeout=15)
            models = [m["name"] for m in response.json()["models"]]
            break
        except Exception:
            continue
    else:
        return False
    return any(m == name or m.startswith(name + ":") for m in models)


class AnswerGenerator:
    """Send prompts to the Ollama server and return the model's answer.

    Ollama is the inference server infrastructure.
    Specific model (e.g., qwen2.5, mistral) is passed to __init__.

    Usage:
        generator = AnswerGenerator(model="qwen2.5:0.5b")
        output = generator.generate_from_prompt(prompt)
    """

    def __init__(
        self, model: str = "mistral", base_url: str = "http://localhost:11434"
    ):
        self.model = model
        self.base_url = base_url

    def generate_from_prompt(
        self,
        prompt: str,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 400,
        num_ctx: int = 4096,
        timeout: int = 180,
    ) -> Dict:
        """Send a prompt to Ollama exactly as given and return the answer with its measurements.

        Returns {'text', 'input_tokens', 'output_tokens', 'latency_ms', 'error'}; 'error' is
        None on success. Token counts are Ollama's own; the input count falls back to about
        4 characters per token when Ollama leaves it out (it can for a cached prompt).
        """
        result = {
            "text": "",
            "input_tokens": None,
            "output_tokens": None,
            "latency_ms": None,
            "error": None,
        }
        started = time.perf_counter()
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "seed": seed,
                        "num_predict": max_tokens,
                        "num_ctx": num_ctx,
                    },
                },
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
            return result

        result["latency_ms"] = (time.perf_counter() - started) * 1000
        result["text"] = (data.get("response") or "").strip()
        if not result["text"]:
            result["error"] = "empty response"
            return result

        result["input_tokens"] = data.get("prompt_eval_count") or max(
            1, len(prompt) // 4
        )
        result["output_tokens"] = data.get("eval_count") or max(
            1, len(result["text"]) // 4
        )
        return result
