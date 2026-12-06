"""
Golden Set Management Utilities

Handles loading, filtering, and management of golden sets for retrieval evaluation.
Shared across benchmark scripts to avoid code duplication.
"""

import random
from typing import List, Dict, Tuple


def select_answerable_questions(
    golden_set: List[Dict], document_ids: set
) -> List[Dict]:
    """Questions with an expected answer whose source document is in the indexed corpus.

    Unanswerable questions (no source document) are left out: answer-quality scoring
    has no reference answer for them.
    """
    return [
        q
        for q in golden_set
        if q.get("question")
        and q.get("expected_answer")
        and q.get("source_document_id")
        and q["source_document_id"] in document_ids
    ]


def balanced_sample(questions: List[Dict], count: int) -> List[Dict]:
    """`count` questions taking one source_modality after another, so a small sample is not
    all one type (golden sets are usually written type by type). Keeps the file order
    within each type."""
    groups: Dict[str, List[Dict]] = {}
    for question in questions:
        groups.setdefault(question.get("source_modality") or "unknown", []).append(
            question
        )
    picked: List[Dict] = []
    queues = [list(reversed(groups[name])) for name in sorted(groups)]
    while len(picked) < min(count, len(questions)):
        for queue in queues:
            if queue and len(picked) < count:
                picked.append(queue.pop())
    return picked


def split_dev_heldout(
    questions: List[Dict], dev_ratio: float, heldout_ratio: float, seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    """Two disjoint question sets: a development set to optimise on and a held-out set that
    is only scored at the end.

    The split is reproducible (seeded) and spread over source_modality, so the held-out set
    is not all text questions. Each set gets at least one question; raises ValueError if
    there are fewer than two.
    """
    total = len(questions)
    if total < 2:
        raise ValueError("at least 2 questions are needed for a dev and a held-out set")

    dev_size = max(1, round(total * dev_ratio))
    heldout_size = max(1, round(total * heldout_ratio))
    while dev_size + heldout_size > total:
        if dev_size >= heldout_size:
            dev_size -= 1
        else:
            heldout_size -= 1

    rng = random.Random(seed)
    groups: Dict[str, List[Dict]] = {}
    for question in questions:
        groups.setdefault(question.get("source_modality") or "unknown", []).append(
            question
        )
    for name in sorted(groups):
        rng.shuffle(groups[name])

    # One question from each modality in turn, so every prefix of the order is balanced
    ordered = []
    names = sorted(groups)
    while len(ordered) < total:
        for name in names:
            if groups[name]:
                ordered.append(groups[name].pop())

    return ordered[:dev_size], ordered[dev_size : dev_size + heldout_size]
