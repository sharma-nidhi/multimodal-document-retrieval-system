"""
Measures for the non-functional tests: consistency across repeated runs, latency
percentiles, and a cheap answer-quality proxy.

Nothing here talks to a model; it works on the records that guarded_pipeline produces.
"""

import re
from collections import Counter
from statistics import mean
from typing import Any, Dict, Hashable, List, Optional

import numpy as np

_STOPWORDS = frozenset(
    "a an and are as at be by can for from has have in is it its may must not of on or "
    "should that the their this to was were which with".split()
)


def percentile(values: List[float], q: float) -> Optional[float]:
    return float(np.percentile(values, q)) if values else None


def mean_or_none(values: List[float]) -> Optional[float]:
    return mean(values) if values else None


def modal_share(values: List[Hashable]) -> float:
    """Share of the values equal to the most common one (1.0 means all identical)."""
    return max(Counter(values).values()) / len(values) if values else 0.0


def consistency(runs: List[Dict]) -> Dict[str, Any]:
    """How alike the repeated runs of one question are.

    Retrieved items are compared as sets of chunk ids; answers as text with the whitespace
    normalised. A share is the fraction of runs that agree with the most common result.
    """
    retrievals = [frozenset(r["retrieved_chunk_ids"]) for r in runs]
    answers = [" ".join(r["answer"].split()) for r in runs]
    return {
        "runs": len(runs),
        "identical_retrieval_share": round(modal_share(retrievals), 3),
        "distinct_retrievals": len(set(retrievals)),
        "identical_answer_share": round(modal_share(answers), 3),
        "distinct_answers": len(set(answers)),
    }


def latency_stats(totals_ms: List[float]) -> Dict[str, Any]:
    return {
        "samples": len(totals_ms),
        "p50_ms": percentile(totals_ms, 50),
        "p95_ms": percentile(totals_ms, 95),
        "mean_ms": mean_or_none(totals_ms),
        "max_ms": max(totals_ms) if totals_ms else None,
    }


def _content_words(text: str) -> set:
    words = re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", (text or "").lower())
    return {w for w in words if w not in _STOPWORDS and (len(w) > 2 or w.isdigit())}


def answer_overlap(answer: str, expected_answer: str) -> Optional[float]:
    """Share of the expected answer's content words found in the answer (0 to 1).

    A quick, repeatable proxy for answer quality; it is not a judged score. None when the
    expected answer has no content words.
    """
    expected = _content_words(expected_answer)
    if not expected:
        return None
    return round(len(expected & _content_words(answer)) / len(expected), 3)
