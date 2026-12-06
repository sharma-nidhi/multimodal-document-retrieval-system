"""
Multi-turn Memory Pipeline: demonstrate conversation memory and follow-up handling.

Why this exists: the assignment asks for conversation memory feeding follow-up query
handling (task A2, experiment E4: a multi-turn demonstration with follow-up queries,
delivered as a transcript plus a design note). This script runs scripted conversations
through the memory design and writes both deliverables.

For every turn:
  1. The memory decides whether the question is a follow-up ("What are its main
     components?") or stands alone, and builds the retrieval query. A follow-up gets the
     question that opened the topic and the previous question added; a standalone question
     is sent unchanged, so a change of topic does not carry the old topic along.
  2. Hybrid retrieval runs with that query. When the turn is a follow-up, retrieval and
     answering also run on the raw question as it was asked, without memory, so the results
     show what memory changed: whether the expected document is retrieved, at what rank,
     and how the answer differs.
  3. A prompts.yaml template is filled in and sent to the generation model. A follow-up
     goes with the last few turns of the conversation; a standalone question goes alone.
  4. The turn (question, query, answer, sources, topics) is added to memory. Turns that
     leave the window keep their topics in topic memory.

Domain-specific content comes only from config/[domain_name]/ (loaded by load_config):
prompts.yaml for the prompt (domain_role, domain_expertise, templates) and ontology.json
for the topics that memory tracks. Memory sizes are config memory.*; the model, temperature
and seed are config prompting.*. The conversations themselves are data, like the golden
set. Guardrails (guardrails.yaml) are not part of this demonstration.

Workflow:
    python -m src.scripts.corpus_pipeline
    python -m src.scripts.multiturn_memory_pipeline

Fixed locations (see src/utils/pipeline_paths.py; [domain_name] is the domain in
config/default.yaml):
    reads:   data/[domain_name]/raw/multiturn_memory_demo.json
             data/[domain_name]/processed/indexes/   (written by corpus_pipeline)
    writes:  data/[domain_name]/evaluation/multi_turn_memory/
                 results.json    everything below in one file, for a notebook to read
                 results.csv     one row per turn
                 results.md      the conversation as a transcript with the findings
                 design_note.md  the memory design and what this run showed

The questions are asked one by one, in order, and nothing is typed in. Input layout:
    {"description": ..., "conversations": [{"conversation_id": ..., "title": ...,
       "turns": [{"question": ..., "kind": "new" | "follow_up",
                  "expected_document": <document id>, "note": ...}]}]}

results.json layout (it repeats the input fields, so it can be used on its own):
    test_name, timestamp, domain, input_file, input_description, run{models, template,
    top_k, memory sizes}, summary{recognition, retrieval with and without memory,
    carryover_cases}, findings[sentences], conversations[{conversation_id, title,
    turns[{turn, question, note, expected_kind, expected_document, handled_as, rule,
    memory_effect, finding, with_memory{query, retrieved[{rank, document_id, page,
    modality, score}], expected_document_rank, expected_document_chunks,
    found_expected_document, prompt, answer},
    without_memory{same fields}, memory_state}]}]

Usage:
    python -m src.scripts.multiturn_memory_pipeline

    # First conversation only
    python -m src.scripts.multiturn_memory_pipeline --limit 1

Arguments:
    --limit: Use only the first N conversations (default: all)
    --prompt: Template of prompts.yaml to answer with (default: the first one)
    -v, --verbose: Verbose logging
"""

import argparse
import difflib
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.embeddings.encoder import EmbeddingEncoder
from src.evaluation.answer_generator import AnswerGenerator, ollama_model_available
from src.memory.conversation_memory import (
    CONTINUATION_CUES,
    MAX_FOLLOW_UP_WORDS,
    REFERENCE_WORDS,
    ConversationMemory,
)
from src.prompting.generator import (
    extract_final_answer,
    format_context,
    list_prompt_variants,
    render_prompt,
    template_metadata,
)
from src.retrieval.retriever import HybridRetriever
from src.scripts.prompt_ablation_pipeline import (
    setup_logging,
    validate_prompts,
    write_csv,
)
from src.utils import pipeline_paths as paths
from src.utils.config_loader import load_config

TOP_K = 5
REPEAT_SIMILARITY = 0.9  # answers this alike (first 300 characters) count as a repeat
RESULTS_MD = "results.md"
DESIGN_NOTE_MD = "design_note.md"

TURN_FIELDS = [
    "conversation_id",
    "turn",
    "question",
    "expected_kind",
    "handled_as",
    "rule",
    "expected_document",
    "retrieval_query",
    "found_with_memory",
    "rank_with_memory",
    "found_without_memory",
    "rank_without_memory",
    "chunks_with_memory",
    "chunks_without_memory",
    "memory_effect",
    "sources_with_memory",
    "sources_without_memory",
    "answer_with_memory",
    "answer_without_memory",
    "finding",
]


def load_conversations(path: Path) -> Dict:
    """The scripted conversations and their description, checked so a typo fails now and
    not mid-run."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        data = {"conversations": data}
    conversations = data.get("conversations")
    if not conversations:
        raise ValueError("no conversations found")

    for conversation in conversations:
        name = conversation.get("conversation_id", "?")
        turns = conversation.get("turns") or []
        if not turns:
            raise ValueError(f"conversation {name} has no turns")
        for number, turn in enumerate(turns, 1):
            if not str(turn.get("question", "")).strip():
                raise ValueError(f"conversation {name}, turn {number} has no question")
            if turn.get("kind") not in (None, "new", "follow_up"):
                raise ValueError(
                    f"conversation {name}, turn {number}: kind must be 'new' or 'follow_up'"
                )
    return {"description": data.get("description", ""), "conversations": conversations}


def first_rank(chunks: List[Dict], document_id: Optional[str]) -> Optional[int]:
    """Position (1 = best) of the first chunk from the document, or None if it is absent."""
    if not document_id:
        return None
    for position, chunk in enumerate(chunks, 1):
        if chunk.get("document_id") == document_id:
            return position
    return None


def retrieve(retriever, query: str) -> List[Dict]:
    try:
        return retriever.retrieve(query, top_k=TOP_K)
    except Exception as e:
        logging.getLogger(__name__).warning(f"Retrieval failed: {e}")
        return []


def retrieval_view(chunks: List[Dict], expected: Optional[str]) -> Dict:
    """What a retrieval returned and whether it contained the expected document."""
    rank = first_rank(chunks, expected)
    return {
        "retrieved": [
            {
                "rank": position,
                "document_id": chunk.get("document_id"),
                "page": chunk.get("page"),
                "modality": chunk.get("modality"),
                "score": (
                    round(chunk["_retrieval_score"], 4)
                    if chunk.get("_retrieval_score") is not None
                    else None
                ),
            }
            for position, chunk in enumerate(chunks, 1)
        ],
        "expected_document_rank": rank,
        "expected_document_chunks": (
            sum(chunk.get("document_id") == expected for chunk in chunks)
            if expected
            else None
        ),
        "found_expected_document": (rank is not None) if expected else None,
    }


def answer_from(
    question: str,
    shown_question: str,
    chunks: List[Dict],
    topics: List[str],
    generator: AnswerGenerator,
    prompts: Dict,
    template: str,
    ontology: Dict,
    settings: Dict,
) -> Dict:
    """Fill the prompts.yaml template for these chunks and ask the model."""
    metadata = template_metadata(question, chunks, ontology)
    metadata["topics"] = list(dict.fromkeys(metadata["topics"] + topics))
    prompt = render_prompt(
        prompts, template, shown_question, format_context(chunks), metadata
    )
    output = generator.generate_from_prompt(prompt, **settings)
    return {
        "prompt": prompt,
        "answer": "" if output["error"] else extract_final_answer(output["text"]),
        "raw_response": output["text"],
        "error": output["error"],
        "input_tokens": output["input_tokens"],
        "output_tokens": output["output_tokens"],
        "latency_ms": output["latency_ms"],
    }


def memory_effect(
    follow_up: bool,
    expected: Optional[str],
    rank_with: Optional[int],
    rank_without: Optional[int],
) -> Tuple[str, str]:
    """What memory did to retrieval on this turn: a code and a sentence to read."""
    if not follow_up:
        return (
            "unchanged",
            "Standalone question: sent as asked, so memory made no difference.",
        )
    if not expected:
        return "not_measured", "No expected document was given for this turn."
    if rank_with and not rank_without:
        return (
            "found_only_with_memory",
            f"Without memory the expected document was not in the top {TOP_K}; "
            f"with memory it ranked {rank_with}.",
        )
    if rank_with and rank_without and rank_with < rank_without:
        return (
            "ranked_higher",
            f"Memory moved the expected document from rank {rank_without} to rank {rank_with}.",
        )
    if rank_with and rank_with == rank_without:
        return (
            "same",
            f"The expected document ranked {rank_with} with and without memory.",
        )
    if not rank_with and not rank_without:
        return (
            "not_found_in_either",
            f"The expected document was not in the top {TOP_K} with or without memory.",
        )
    return (
        "ranked_lower",
        f"Memory made retrieval worse: rank {rank_without} without memory, "
        f"{rank_with or 'not found'} with memory.",
    )


def run_turn(
    question: str,
    turn_spec: Dict,
    conversation_id: str,
    memory: ConversationMemory,
    retriever,
    generator: AnswerGenerator,
    prompts: Dict,
    template: str,
    ontology: Dict,
    settings: Dict,
) -> Dict:
    """One question, handled with memory and (for a follow-up) also without it, then
    remembered."""
    analysis = memory.analyse(question)
    expected = turn_spec.get("expected_document")
    shared = dict(
        generator=generator,
        prompts=prompts,
        template=template,
        ontology=ontology,
        settings=settings,
    )

    chunks = retrieve(retriever, analysis["query"])
    with_memory = {
        "memory_used": analysis["follow_up"],
        "query": analysis["query"],
        **retrieval_view(chunks, expected),
        **answer_from(
            question,
            memory.prompt_question(question, analysis),
            chunks,
            memory.conversation_topics(),
            **shared,
        ),
    }
    if analysis["follow_up"]:
        raw_chunks = retrieve(retriever, question)
        without_memory = {
            "memory_used": False,
            "query": question,
            **retrieval_view(raw_chunks, expected),
            **answer_from(question, question, raw_chunks, [], **shared),
        }
    else:
        without_memory = {**with_memory, "memory_used": False}

    effect, finding = memory_effect(
        analysis["follow_up"],
        expected,
        with_memory["expected_document_rank"],
        without_memory["expected_document_rank"],
    )
    memory.add_turn(question, analysis, with_memory["answer"], chunks)
    return {
        "conversation_id": conversation_id,
        "turn": memory.turn_count,
        "question": question,
        "note": turn_spec.get("note"),
        "expected_kind": turn_spec.get("kind"),
        "expected_document": expected,
        "handled_as": "follow_up" if analysis["follow_up"] else "new",
        "rule": analysis["reason"],
        "anchor": analysis["anchor"],
        "memory_effect": effect,
        "finding": finding,
        "with_memory": with_memory,
        "without_memory": without_memory,
        "memory_state": memory.snapshot(),
    }


def _short(text: str, limit: int = 300) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _answer_text(branch: Dict) -> str:
    return branch["answer"] or f"(no answer: {branch['error']})"


def _rank_text(rank: Optional[int]) -> str:
    return f"rank {rank}" if rank else "not found"


def print_turn(record: Dict) -> None:
    with_memory, without_memory = record["with_memory"], record["without_memory"]
    follow_up = record["handled_as"] == "follow_up"
    print(
        f"\n[{record['conversation_id']} turn {record['turn']}] User: {record['question']}"
    )
    print(
        f"  Handled as: {'follow-up' if follow_up else 'new question'} ({record['rule']})"
    )
    if follow_up:
        print(f"  Retrieval query with memory: {with_memory['query']}")
    if record["expected_document"]:
        line = f"  Expected document {record['expected_document']}: "
        if follow_up:
            line += (
                f"{_rank_text(with_memory['expected_document_rank'])} with memory, "
                f"{_rank_text(without_memory['expected_document_rank'])} without memory"
            )
        else:
            line += _rank_text(with_memory["expected_document_rank"])
        print(line)
        if follow_up:
            print(
                f"  Chunks from the expected document in the top {TOP_K}: "
                f"{with_memory['expected_document_chunks']} with memory, "
                f"{without_memory['expected_document_chunks']} without memory",
                flush=True,
            )


def new_memory(config: Dict, ontology: Dict) -> ConversationMemory:
    settings = config.get("memory", {})
    return ConversationMemory(
        max_turns=int(settings.get("max_turns", 4)),
        history_turns=int(settings.get("history_turns", 2)),
        max_answer_chars=int(settings.get("max_answer_chars", 300)),
        ontology=ontology,
    )


def run_conversation(
    conversation: Dict,
    config: Dict,
    ontology: Dict,
    **pipeline,
) -> Dict:
    memory = new_memory(config, ontology)
    name = conversation["conversation_id"]
    print(f"\n=== {name}: {conversation.get('title', '')} ===")
    records = []
    for spec in conversation["turns"]:
        record = run_turn(
            spec["question"],
            spec,
            name,
            memory,
            ontology=ontology,
            **pipeline,
        )
        print_turn(record)
        records.append(record)
    return {
        "conversation_id": name,
        "title": conversation.get("title", ""),
        "turns": records,
        "memory_state": memory.snapshot(),
    }


def _better(with_memory: Optional[int], without: Optional[int]) -> bool:
    return with_memory is not None and (without is None or with_memory < without)


def repeats_answer(previous: str, current: str) -> bool:
    """Whether a follow-up's answer is the previous answer again."""
    a, b = " ".join(previous.split())[:300], " ".join(current.split())[:300]
    return (
        bool(a and b)
        and difflib.SequenceMatcher(None, a, b).ratio() >= REPEAT_SIMILARITY
    )


def _rank(record: Dict, branch: str) -> Optional[int]:
    return record[branch]["expected_document_rank"]


def _is_follow_up(record: Dict) -> bool:
    return record["handled_as"] == "follow_up"


def retrieval_counts(records: List[Dict]) -> Dict:
    """How often the expected document was retrieved on follow-ups, with and without memory."""
    measured = [
        r
        for r in records
        if r["expected_kind"] == "follow_up" and r["expected_document"]
    ]

    def reciprocal(rank):
        return 1 / rank if rank else 0.0

    def mean_reciprocal(branch):
        if not measured:
            return None
        return round(
            sum(reciprocal(_rank(r, branch)) for r in measured) / len(measured), 3
        )

    def mean_chunks(branch):
        if not measured:
            return None
        return round(
            sum(r[branch]["expected_document_chunks"] for r in measured)
            / len(measured),
            2,
        )

    return {
        "measured_follow_ups": len(measured),
        "found_with_memory": sum(_rank(r, "with_memory") is not None for r in measured),
        "found_without_memory": sum(
            _rank(r, "without_memory") is not None for r in measured
        ),
        "mrr_with_memory": mean_reciprocal("with_memory"),
        "mrr_without_memory": mean_reciprocal("without_memory"),
        "mean_expected_chunks_with_memory": mean_chunks("with_memory"),
        "mean_expected_chunks_without_memory": mean_chunks("without_memory"),
        "memory_better": sum(
            _better(_rank(r, "with_memory"), _rank(r, "without_memory"))
            for r in measured
        ),
        "memory_worse": sum(
            _better(_rank(r, "without_memory"), _rank(r, "with_memory"))
            for r in measured
        ),
    }


def summarise(records: List[Dict]) -> Dict:
    """What the run showed: how well follow-ups were recognised and what memory did to retrieval."""
    labelled = [r for r in records if r["expected_kind"]]
    follow_ups = [r for r in labelled if r["expected_kind"] == "follow_up"]
    standalone = [r for r in labelled if r["expected_kind"] == "new"]

    carryover = []
    for index, r in enumerate(records):
        previous = records[index - 1] if index else None
        if (
            _is_follow_up(r)
            and previous
            and previous["conversation_id"] == r["conversation_id"]
            and repeats_answer(
                previous["with_memory"]["answer"], r["with_memory"]["answer"]
            )
        ):
            carryover.append(
                {**_ref(r), "problem": "the answer repeats the previous answer"}
            )
        if r["expected_kind"] == "new" and _is_follow_up(r):
            carryover.append(
                {
                    **_ref(r),
                    "problem": "a standalone question was treated as a follow-up",
                }
            )
        if _is_follow_up(r) and _better(
            _rank(r, "without_memory"), _rank(r, "with_memory")
        ):
            carryover.append(
                {**_ref(r), "problem": "memory ranked the expected document lower"}
            )

    names = list(dict.fromkeys(r["conversation_id"] for r in records))
    return {
        "turns": len(records),
        "labelled_turns": len(labelled),
        "follow_up_recognised": sum(_is_follow_up(r) for r in follow_ups),
        "follow_up_total": len(follow_ups),
        "standalone_kept": sum(not _is_follow_up(r) for r in standalone),
        "standalone_total": len(standalone),
        **retrieval_counts(records),
        "answer_failures": sum(1 for r in records if r["with_memory"]["error"]),
        "carryover_cases": carryover,
        "by_conversation": [
            {
                "conversation_id": name,
                "turns": sum(r["conversation_id"] == name for r in records),
                **retrieval_counts(
                    [r for r in records if r["conversation_id"] == name]
                ),
            }
            for name in names
        ],
    }


def ranking_rows(records: List[Dict]) -> List[Dict]:
    """One row per follow-up with an expected document: where it ranked and how many of the
    top results came from it, with and without memory."""
    return [
        {
            "conversation_id": r["conversation_id"],
            "turn": r["turn"],
            "question": r["question"],
            "rank_with": _rank(r, "with_memory"),
            "rank_without": _rank(r, "without_memory"),
            "chunks_with": r["with_memory"]["expected_document_chunks"],
            "chunks_without": r["without_memory"]["expected_document_chunks"],
        }
        for r in records
        if _is_follow_up(r) and r["expected_document"]
    ]


def print_ranking_table(records: List[Dict], summary: Dict) -> None:
    """Console table of what memory did to the ranking of the expected document."""
    rows = ranking_rows(records)
    if not rows:
        return
    print(
        f"\nRanking of the expected document on follow-ups (rank 1 = best, top {TOP_K})"
    )
    print(
        f"  {'conversation':<24}{'turn':>4}  {'rank with':>10}  {'rank without':>12}  "
        f"{'chunks with':>11}  {'chunks without':>14}"
    )
    for row in rows:
        print(
            f"  {row['conversation_id']:<24}{row['turn']:>4}  "
            f"{row['rank_with'] or '-':>10}  {row['rank_without'] or 'not found':>12}  "
            f"{row['chunks_with']:>8}/{TOP_K}  {row['chunks_without']:>11}/{TOP_K}"
        )
    print(
        f"  Found: {summary['found_with_memory']}/{summary['measured_follow_ups']} with memory, "
        f"{summary['found_without_memory']}/{summary['measured_follow_ups']} without | "
        f"MRR: {summary['mrr_with_memory']} vs {summary['mrr_without_memory']} | "
        f"average chunks from the expected document: "
        f"{summary['mean_expected_chunks_with_memory']} vs "
        f"{summary['mean_expected_chunks_without_memory']}"
    )


def ranking_markdown(records: List[Dict], summary: Dict) -> List[str]:
    """The same table for results.md."""
    rows = ranking_rows(records)
    if not rows:
        return []
    lines = [
        "",
        "## Retrieval ranking on follow-ups",
        "",
        f"Rank of the expected document in the top {TOP_K} (1 = best), and how many of the "
        f"{TOP_K} retrieved chunks come from it.",
        "",
        "| Conversation | Turn | Question | Rank with memory | Rank without memory | Chunks with memory | Chunks without memory |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['conversation_id']} | {row['turn']} | {row['question']} | "
            f"{row['rank_with'] or 'not found'} | {row['rank_without'] or 'not found'} | "
            f"{row['chunks_with']}/{TOP_K} | {row['chunks_without']}/{TOP_K} |"
        )
    lines += [
        "",
        f"Expected document found: **{summary['found_with_memory']}/{summary['measured_follow_ups']}** "
        f"with memory, **{summary['found_without_memory']}/{summary['measured_follow_ups']}** without. "
        f"Mean reciprocal rank: **{summary['mrr_with_memory']}** vs **{summary['mrr_without_memory']}**. "
        f"Average chunks from the expected document: "
        f"**{summary['mean_expected_chunks_with_memory']}** vs "
        f"**{summary['mean_expected_chunks_without_memory']}**.",
    ]
    return lines


def findings(records: List[Dict]) -> List[str]:
    """One sentence per follow-up on what memory did, for a report or notebook to print."""
    return [
        f"{r['conversation_id']} turn {r['turn']} (\"{r['question']}\"): {r['finding']}"
        for r in records
        if _is_follow_up(r)
    ]


def _ref(record: Dict) -> Dict:
    return {
        "conversation_id": record["conversation_id"],
        "turn": record["turn"],
        "question": record["question"],
    }


def _quote(text: str) -> str:
    return "\n> ".join((text or "(no answer)").splitlines())


def _top_results(branch: Dict) -> str:
    return (
        "; ".join(
            f"{item['rank']}. {item['document_id']} p.{item['page']}"
            for item in branch["retrieved"]
        )
        or "nothing"
    )


def render_results(
    run_info: Dict, summary: Dict, conversations: List[Dict], findings_list: List[str]
) -> str:
    lines = [
        f"# Multi-turn memory results ({run_info['domain']})",
        "",
        f"Run: {run_info['timestamp']} | answers: {run_info['generation_model']} with "
        f"prompt template `{run_info['prompt_template']}` | retrieval: hybrid, top {TOP_K}",
        "",
        f"Memory: last {run_info['memory']['max_turns']} turns kept; "
        f"{run_info['memory']['history_turns']} shown to the model with a follow-up.",
        "A rank is the position of the expected document in the retrieved list (1 = best). "
        "Without memory means the follow-up asked as it was typed, with no earlier turns.",
        "",
        "## Findings",
        "",
        *(
            [f"- {text}" for text in findings_list]
            or ["- No follow-up questions in this run."]
        ),
        *ranking_markdown([r for c in conversations for r in c["turns"]], summary),
    ]
    for conversation in conversations:
        lines += ["", f"## {conversation['title'] or conversation['conversation_id']}"]
        for r in conversation["turns"]:
            follow_up = _is_follow_up(r)
            with_memory, without_memory = r["with_memory"], r["without_memory"]
            lines += [
                "",
                f"### Turn {r['turn']}",
                "",
                f"> **User:** {r['question']}",
                "",
            ]
            lines.append(
                f"- Handled as: **{'follow-up' if follow_up else 'new question'}** ({r['rule']})"
            )
            if r["note"]:
                lines.append(f"- Why this turn: {r['note']}")
            lines.append(f"- Retrieval query with memory: `{with_memory['query']}`")
            if r["expected_document"]:
                text = (
                    f"- Expected document `{r['expected_document']}`: "
                    f"{_rank_text(with_memory['expected_document_rank'])}"
                )
                if follow_up:
                    text += (
                        f" with memory, {_rank_text(without_memory['expected_document_rank'])}"
                        " without memory"
                    )
                lines.append(text)
            lines.append(f"- Top results with memory: {_top_results(with_memory)}")
            if follow_up:
                lines.append(
                    f"- Top results without memory: {_top_results(without_memory)}"
                )
                lines.append(f"- Finding: {r['finding']}")
            state = r["memory_state"]
            lines.append(
                f"- Memory after the turn: turns in window {state['turns_in_window']}, "
                f"turns that left the window {state['turns_evicted'] or 'none'}, "
                f"topics {state['topics'] or 'none'}"
            )
            lines += [
                "",
                f"> **Answer{' with memory' if follow_up else ''}:** {_quote(_answer_text(with_memory))}",
            ]
            if follow_up:
                lines += [
                    "",
                    f"> **Answer without memory:** {_quote(_answer_text(without_memory))}",
                ]
    return "\n".join(lines) + "\n"


def render_design_note(run_info: Dict, summary: Dict) -> str:
    memory = run_info["memory"]
    s = summary
    results = [
        "No labelled turns in this run, so recognition and retrieval were not scored."
    ]
    if s["labelled_turns"]:
        results = [
            f"- Follow-ups recognised: {s['follow_up_recognised']} of {s['follow_up_total']}",
            f"- Standalone questions left unchanged: {s['standalone_kept']} of {s['standalone_total']}",
        ]
        if s["measured_follow_ups"]:
            results += [
                f"- Follow-ups where the expected document was in the top {TOP_K}: "
                f"{s['found_with_memory']} of {s['measured_follow_ups']} with memory, "
                f"{s['found_without_memory']} without",
                f"- Mean reciprocal rank of the expected document on follow-ups: "
                f"{s['mrr_with_memory']} with memory, {s['mrr_without_memory']} without",
                f"- Average number of the {TOP_K} retrieved chunks that came from the expected "
                f"document: {s['mean_expected_chunks_with_memory']} with memory, "
                f"{s['mean_expected_chunks_without_memory']} without",
                f"- Memory ranked the expected document higher on {s['memory_better']} follow-ups "
                f"and lower on {s['memory_worse']}",
            ]
    carryover = [
        f"- Conversation {c['conversation_id']} turn {c['turn']} (\"{c['question']}\"): {c['problem']}"
        for c in s["carryover_cases"]
    ] or ["None observed in this run."]

    return f"""# Memory design note ({run_info['domain']})

Written by multiturn_memory_pipeline on {run_info['timestamp']}. The numbers below are measured on the run that wrote this file.

## What memory has to do

A follow-up such as "What are its main components?" cannot be answered, or even retrieved for, without the earlier turns. The memory keeps what is needed to turn it into a standalone request, and leaves a new topic alone.

## Memory tiers

- **Short-term memory:** the last {memory['max_turns']} turns. Each turn stores the question, the query sent to retrieval, the answer (kept to {memory['max_answer_chars']} characters), the sources it was drawn from (document, page, content type) and the topics it touched.
- **Topic memory:** when a turn leaves the window, its topics stay. Topics are the entities of the domain ontology (config/{run_info['domain']}/ontology.json) found in the question and answer. They are passed to prompt templates that use a `topics` field.
- **Not included:** long-term memory across conversations and a semantic cache of earlier answers. Each conversation starts empty.

## Follow-up handling

1. A question is a follow-up when it is not the first of the conversation and either (a) it is one or two words opening with a question word, (b) it starts with a continuation such as {", ".join(f"'{c.strip()}'" for c in CONTINUATION_CUES[:5])}, or (c) it has at most {MAX_FOLLOW_UP_WORDS} words and contains a reference word ({", ".join(sorted(REFERENCE_WORDS)[:8])}, ...). Longer questions are treated as carrying their own subject.
2. The retrieval query of a follow-up is the question, then the question that opened the topic, then the previous question. The query of any other question is the question unchanged, so a new topic does not inherit the old one.
3. Retrieval runs on that query. For a follow-up, retrieval and answering also run on the question as typed, so the results can show what memory changed.
4. The model receives a follow-up together with the last {memory['history_turns']} turns (question and answer). A standalone question is sent alone.

Rules are used instead of a language model to rewrite queries because they are fast, can be explained turn by turn, and can be checked against the labels in the conversations file.

## What this run showed

{chr(10).join(results)}

## Incorrect context carryover

{chr(10).join(carryover)}

## Limits

- Recognition depends on wording. A follow-up with no reference word and more than {MAX_FOLLOW_UP_WORDS} words is treated as standalone; a short standalone question containing a word such as "that" is treated as a follow-up.
- Adding earlier questions to the query pulls retrieval towards the earlier topic, which helps when the follow-up is about the same subject and hurts when it is not.
- A follow-up is only as good as the earlier answer shown to the model; a wrong answer is carried into the next turn.
- A small model can copy the earlier answer shown in the history instead of answering the new question. The carryover list above reports answers that are almost identical to the previous one; a reworded copy is not caught, so read the answers too.
"""


def write_outputs(
    output_dir: Path,
    run_info: Dict,
    conversations: List[Dict],
    summary: Dict,
    findings_list: List[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = [r for c in conversations for r in c["turns"]]

    def sources(branch: Dict) -> str:
        return "; ".join(
            f"{i['document_id']} p.{i['page']} ({i['modality']})"
            for i in branch["retrieved"][:3]
        )

    rows = [
        {
            "conversation_id": r["conversation_id"],
            "turn": r["turn"],
            "question": r["question"],
            "expected_kind": r["expected_kind"],
            "handled_as": r["handled_as"],
            "rule": r["rule"],
            "expected_document": r["expected_document"],
            "retrieval_query": r["with_memory"]["query"],
            "found_with_memory": r["with_memory"]["found_expected_document"],
            "rank_with_memory": r["with_memory"]["expected_document_rank"],
            "found_without_memory": r["without_memory"]["found_expected_document"],
            "rank_without_memory": r["without_memory"]["expected_document_rank"],
            "chunks_with_memory": r["with_memory"]["expected_document_chunks"],
            "chunks_without_memory": r["without_memory"]["expected_document_chunks"],
            "memory_effect": r["memory_effect"],
            "sources_with_memory": sources(r["with_memory"]),
            "sources_without_memory": sources(r["without_memory"]),
            "answer_with_memory": r["with_memory"]["answer"],
            "answer_without_memory": r["without_memory"]["answer"],
            "finding": r["finding"],
        }
        for r in records
    ]
    write_csv(output_dir / paths.RESULTS_CSV, rows, TURN_FIELDS)

    document = {
        "test_name": paths.TEST_MULTI_TURN,
        "timestamp": run_info["timestamp"],
        "domain": run_info["domain"],
        "input_file": run_info["input_file"],
        "input_description": run_info["input_description"],
        "run": {
            k: v
            for k, v in run_info.items()
            if k not in ("timestamp", "domain", "input_file", "input_description")
        },
        "summary": summary,
        "findings": findings_list,
        "conversations": conversations,
    }
    with open(output_dir / paths.RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(document, f, indent=2, default=str)
    (output_dir / RESULTS_MD).write_text(
        render_results(run_info, summary, conversations, findings_list),
        encoding="utf-8",
    )
    (output_dir / DESIGN_NOTE_MD).write_text(
        render_design_note(run_info, summary), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Demonstrate conversation memory and follow-up handling"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only the first N conversations (default: all)",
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

    setup_logging(args.verbose)

    config = load_config()
    domain = config.get("domain")
    conversations_path = Path(paths.resolve(paths.MULTI_TURN_CONVERSATIONS, domain))
    indexes_dir = paths.resolve(paths.INDEXES_DIR, domain)
    output_dir = Path(
        paths.resolve(paths.EVALUATION_DIR, domain, test=paths.TEST_MULTI_TURN)
    )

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
    prompts_file = f"config/{domain}/prompts.yaml"

    print("\n" + "=" * 70)
    print("MULTI-TURN MEMORY PIPELINE")
    print("=" * 70)
    print(f"Conversations: {conversations_path}")
    print(f"Indexes:       {indexes_dir}")
    print(f"Output:        {output_dir}")
    print(f"Prompts:       {prompts_file} -> template '{template}'")
    print(f"Generation:    {generation_model}")

    if not variants:
        print(f"\nERROR: no prompt templates found in {prompts_file}")
        return 1
    if template not in variants:
        print(
            f"\nERROR: '{template}' is not a template in {prompts_file} "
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
    if not ollama_model_available(generation_model):
        print(
            f"\nERROR: the generation model '{generation_model}' is not available in Ollama "
            f"(start Ollama and run 'ollama pull {generation_model}')"
        )
        return 1

    if not conversations_path.exists():
        print(f"\nERROR: conversations not found: {conversations_path}")
        return 1
    try:
        script = load_conversations(conversations_path)
    except (ValueError, json.JSONDecodeError) as e:
        print(f"\nERROR: {conversations_path}: {e}")
        return 1
    scripted = script["conversations"]
    if args.limit:
        scripted = scripted[: args.limit]

    try:
        encoder = EmbeddingEncoder.load_pipeline_encoder(indexes_dir)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"\nERROR: {e}")
        return 1

    pipeline = {
        "retriever": HybridRetriever(
            encoder=encoder, config=config, indexes_dir=indexes_dir
        ),
        "generator": AnswerGenerator(model=generation_model),
        "prompts": prompts,
        "template": template,
        "settings": settings,
    }
    conversations = [
        run_conversation(c, config, ontology, **pipeline) for c in scripted
    ]

    records = [r for c in conversations for r in c["turns"]]
    memory_settings = config.get("memory", {})
    run_info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "domain": domain,
        "input_file": str(conversations_path),
        "input_description": script["description"],
        "prompts_file": prompts_file,
        "prompt_template": template,
        "generation_model": generation_model,
        "temperature": settings["temperature"],
        "seed": settings["seed"],
        "top_k": TOP_K,
        "embedding_model": encoder.model_name,
        "memory": {
            "max_turns": int(memory_settings.get("max_turns", 4)),
            "history_turns": int(memory_settings.get("history_turns", 2)),
            "max_answer_chars": int(memory_settings.get("max_answer_chars", 300)),
        },
    }
    summary = summarise(records)
    findings_list = findings(records)
    write_outputs(output_dir, run_info, conversations, summary, findings_list)

    print("\n" + "=" * 70)
    print("MEMORY DEMONSTRATION")
    print("=" * 70)
    print(f"{len(records)} turns in {len(conversations)} conversation(s)")
    print_ranking_table(records, summary)
    if summary["follow_up_total"]:
        print(
            f"Follow-ups recognised: {summary['follow_up_recognised']}/{summary['follow_up_total']} | "
            f"standalone kept: {summary['standalone_kept']}/{summary['standalone_total']}"
        )
    for case in summary["carryover_cases"]:
        print(
            f"Carryover: {case['conversation_id']} turn {case['turn']}: {case['problem']}"
        )
    print(f"\nSaved: {output_dir}")

    if summary["answer_failures"] == len(records):
        print("\nERROR: no answer could be generated; see results.csv for the errors")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
