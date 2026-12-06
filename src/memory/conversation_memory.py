"""
Conversation memory for follow-up questions (used by multiturn_memory_pipeline).

Short-term memory keeps the last few turns: the question, the query that was sent to
retrieval, the answer, the sources it came from and the topics it touched. A follow-up
question ("What are its main components?") is recognised from how it is written, and its
retrieval query is made standalone by adding the question that opened the topic and the
previous question, so BM25 and the vector search both see what "its" refers to. A
question that does not look like a follow-up is sent unchanged, so a change of topic
does not carry the old topic along.

When the window is full the oldest turn leaves it, but the topics it touched stay in
topic memory. Topics are the entities of the domain's ontology (config/[domain]/
ontology.json), passed in by the caller; nothing about a domain is written here.
The recognition rules below are about English wording only.
"""

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

from src.prompting.generator import ontology_topics

# Words that point back at something said earlier
REFERENCE_WORDS = frozenset(
    {
        "it", "its", "itself", "they", "them", "their", "theirs",
        "this", "that", "these", "those", "such", "same",
        "former", "latter", "above", "previous", "earlier",
    }
)  # fmt: skip
# Openings that continue the previous answer
CONTINUATION_CUES = (
    "and ", "also ", "what about", "how about", "tell me more", "more about",
    "what else", "go on", "elaborate", "can you elaborate",
)  # fmt: skip
SHORT_QUESTION_WORDS = 2  # "Why?" or "How so?" cannot stand alone
SHORT_OPENERS = frozenset(
    {"why", "how", "what", "which", "who", "when", "where", "and", "so", "then", "more"}
)
MAX_FOLLOW_UP_WORDS = 12  # a longer question carries its own subject


def detect_follow_up(question: str, has_history: bool) -> Tuple[bool, str]:
    """Whether the question depends on earlier turns, and the rule that decided it."""
    if not has_history:
        return False, "first question of the conversation"

    text = question.lower().strip()
    words = re.findall(r"[a-z0-9']+", text)
    if len(words) <= SHORT_QUESTION_WORDS and words and words[0] in SHORT_OPENERS:
        return True, "very short question"
    if len(words) > MAX_FOLLOW_UP_WORDS:
        return False, "long question that carries its own subject"
    for cue in CONTINUATION_CUES:
        if text.startswith(cue):
            return True, f"starts with '{cue.strip()}'"
    referring = [w for w in words if w in REFERENCE_WORDS]
    if referring:
        return True, f"refers back with '{referring[0]}'"
    return False, "no reference to earlier turns"


def _clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass
class Turn:
    number: int
    question: str
    query: str  # what was sent to retrieval
    follow_up: bool
    anchor: str  # the question that opened the topic this turn belongs to
    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    topics: List[str] = field(default_factory=list)


class ConversationMemory:
    """One conversation's memory: a window of recent turns plus the topics seen so far."""

    def __init__(
        self,
        max_turns: int = 4,
        history_turns: int = 2,
        max_answer_chars: int = 300,
        ontology: Optional[Dict[str, Any]] = None,
    ):
        self.max_turns = max(1, max_turns)
        self.history_turns = max(1, history_turns)
        self.max_answer_chars = max_answer_chars
        self.ontology = ontology or {}
        self.turns: Deque[Turn] = deque()
        self.evicted: List[Dict[str, Any]] = []
        self.topic_last_turn: Dict[str, int] = {}
        self.turn_count = 0

    def analyse(self, question: str) -> Dict[str, Any]:
        """How the question will be handled: follow-up or not, why, and the retrieval query."""
        follow_up, reason = detect_follow_up(question, bool(self.turns))
        if not follow_up:
            return {
                "follow_up": False,
                "reason": reason,
                "anchor": question,
                "query": question,
            }

        last = self.turns[-1]
        parts = [question, last.anchor]
        if last.question != last.anchor:
            parts.append(last.question)
        return {
            "follow_up": True,
            "reason": reason,
            "anchor": last.anchor,
            "query": " ".join(parts),
        }

    def prompt_question(self, question: str, analysis: Dict[str, Any]) -> str:
        """The question as the model should see it: a follow-up comes with the recent turns."""
        if not analysis["follow_up"] or not self.turns:
            return question
        recent = list(self.turns)[-self.history_turns :]
        history = "\n".join(
            f"Q: {t.question}\nA: {_clip(t.answer, self.max_answer_chars)}"
            for t in recent
        )
        return (
            f"Earlier in this conversation:\n{history}\n\n"
            f"Answer only the current question below; do not repeat the earlier answers.\n"
            f"Current question: {question}"
        )

    def add_turn(
        self,
        question: str,
        analysis: Dict[str, Any],
        answer: str,
        chunks: List[Dict[str, Any]],
    ) -> Optional[Turn]:
        """Remember a finished turn. Returns the turn pushed out of the window, if any."""
        self.turn_count += 1
        sources, seen = [], set()
        for chunk in chunks:
            key = (chunk.get("document_id"), chunk.get("page"))
            if key not in seen:
                seen.add(key)
                sources.append(
                    {
                        "document_id": chunk.get("document_id"),
                        "page": chunk.get("page"),
                        "modality": chunk.get("modality"),
                    }
                )

        topics = ontology_topics(f"{question} {answer}", self.ontology)
        turn = Turn(
            number=self.turn_count,
            question=question,
            query=analysis["query"],
            follow_up=analysis["follow_up"],
            anchor=analysis["anchor"],
            answer=_clip(answer, self.max_answer_chars),
            sources=sources,
            topics=topics,
        )
        self.turns.append(turn)
        for topic in topics:
            self.topic_last_turn[topic] = turn.number

        if len(self.turns) > self.max_turns:
            old = self.turns.popleft()
            self.evicted.append(
                {"turn": old.number, "question": old.question, "topics": old.topics}
            )
            return old
        return None

    def conversation_topics(self) -> List[str]:
        """Topics seen anywhere in the conversation, most recent first, including turns that
        have left the window."""
        return sorted(self.topic_last_turn, key=lambda t: -self.topic_last_turn[t])

    def snapshot(self) -> Dict[str, Any]:
        """The memory's state, for the transcript."""
        return {
            "turns_in_window": [t.number for t in self.turns],
            "turns_evicted": [e["turn"] for e in self.evicted],
            "topics": self.conversation_topics(),
        }
