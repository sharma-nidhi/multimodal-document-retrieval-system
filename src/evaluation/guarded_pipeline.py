"""
One question through the whole guarded pipeline, timed stage by stage, and the naive
baseline it is compared with.

Guarded pipeline:  input guardrails -> hybrid retrieval -> prompt (prompts.yaml template and
ontology topics) -> generation model -> output guardrails.
A question that an input guardrail fires on is blocked: nothing after it runs.

Naive baseline: the same retrieval, but the context is the whole page of every hit instead of
the retrieved chunk, with the same model, template and settings and no guardrails.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

from src.evaluation.answer_generator import AnswerGenerator
from src.guardrails.checks import run_input_checks, run_output_checks
from src.prompting.generator import (
    extract_final_answer,
    format_context,
    render_prompt,
    template_metadata,
)

NAIVE_NUM_CTX = 16384  # whole pages do not fit the default 4096-token window


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def _retrieve(retriever, question: str, top_k: int) -> Tuple[List[Dict], Optional[str]]:
    try:
        return retriever.retrieve(question, top_k=top_k), None
    except Exception as e:
        return [], f"retrieval failed: {type(e).__name__}: {e}"


def run_guarded_query(
    question: str,
    retriever,
    generator: AnswerGenerator,
    prompts: Dict[str, Any],
    template: str,
    ontology: Dict[str, Any],
    config: Dict[str, Any],
    settings: Dict[str, Any],
    guardrails: bool = True,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Answer one question and time every stage. guardrails=False skips both guardrail
    stages, which is how the overhead of the guardrails is measured."""
    started = time.perf_counter()
    record: Dict[str, Any] = {
        "question": question,
        "guardrails": guardrails,
        "blocked_by": [],
        "output_flagged": [],
        "input_guardrail_ms": 0.0,
        "retrieval_ms": None,
        "prompt_ms": None,
        "generation_ms": None,
        "output_guardrail_ms": 0.0,
        "total_ms": None,
        "retrieved_chunk_ids": [],
        "retrieved": [],
        "answer": "",
        "error": None,
        "input_tokens": None,
        "output_tokens": None,
    }

    if guardrails:
        checked = run_input_checks(question, config)
        record["input_guardrail_ms"] = checked["ms"]
        if checked["flagged"]:
            record["blocked_by"] = checked["flagged"]
            record["total_ms"] = _elapsed_ms(started)
            return record

    stage = time.perf_counter()
    chunks, error = _retrieve(retriever, question, top_k)
    record["retrieval_ms"] = _elapsed_ms(stage)
    record["retrieved_chunk_ids"] = [c.get("chunk_id") for c in chunks]
    record["retrieved"] = [
        {
            "chunk_id": c.get("chunk_id"),
            "document_id": c.get("document_id"),
            "page": c.get("page"),
            "modality": c.get("modality"),
        }
        for c in chunks
    ]

    stage = time.perf_counter()
    prompt = render_prompt(
        prompts,
        template,
        question,
        format_context(chunks),
        template_metadata(question, chunks, ontology),
    )
    record["prompt_ms"] = _elapsed_ms(stage)

    stage = time.perf_counter()
    output = generator.generate_from_prompt(prompt, **settings)
    record["generation_ms"] = _elapsed_ms(stage)
    record["input_tokens"] = output["input_tokens"]
    record["output_tokens"] = output["output_tokens"]
    record["error"] = error or output["error"]
    if not output["error"]:
        record["answer"] = extract_final_answer(output["text"])

    if guardrails and record["answer"]:
        checked = run_output_checks(record["answer"], chunks, config)
        record["output_guardrail_ms"] = checked["ms"]
        record["output_flagged"] = checked["flagged"]

    record["total_ms"] = _elapsed_ms(started)
    return record


def build_page_index(chunks: List[Dict]) -> Dict[Tuple[Any, Any], List[Dict]]:
    """The indexed chunks grouped by (document, page), in index order."""
    pages: Dict[Tuple[Any, Any], List[Dict]] = {}
    for chunk in chunks:
        pages.setdefault((chunk.get("document_id"), chunk.get("page")), []).append(
            chunk
        )
    return pages


def merge_overlapping(texts: List[str], window: int = 400) -> str:
    """Join consecutive chunk texts, dropping the overlap each chunk repeats from the one
    before it."""
    if not texts:
        return ""
    merged = texts[0]
    for text in texts[1:]:
        probe = text[:40]
        position = (
            merged.rfind(probe, max(0, len(merged) - window - len(probe)))
            if len(probe) >= 20
            else -1
        )
        if position != -1 and text.startswith(merged[position:]):
            merged += text[len(merged) - position :]
        else:
            merged += "\n" + text
    return merged


def page_context(
    page_index: Dict[Tuple[Any, Any], List[Dict]], hits: List[Dict]
) -> Tuple[str, List[Tuple[Any, Any]]]:
    """The whole page of each hit (page text plus the OCR text of its images), once per
    page, in the order the hits ranked."""
    pages: List[Tuple[Any, Any]] = []
    for hit in hits:
        key = (hit.get("document_id"), hit.get("page"))
        if key not in pages:
            pages.append(key)

    parts = []
    for number, (document, page) in enumerate(pages, 1):
        members = page_index.get((document, page), [])
        text = merge_overlapping(
            [c["text"] for c in members if c.get("modality") == "text"]
        )
        ocr = [c["text"] for c in members if c.get("modality") == "image"]
        body = text + ("\n" + "\n".join(ocr) if ocr else "")
        parts.append(f"[{number}] ({document}, page {page}, whole page)\n{body}")
    return "\n\n".join(parts), pages


def run_naive_query(
    question: str,
    retriever,
    page_index: Dict[Tuple[Any, Any], List[Dict]],
    generator: AnswerGenerator,
    prompts: Dict[str, Any],
    template: str,
    ontology: Dict[str, Any],
    settings: Dict[str, Any],
    top_k: int = 5,
) -> Dict[str, Any]:
    """The naive baseline: retrieve as usual, then give the model the whole page of each hit."""
    started = time.perf_counter()
    chunks, error = _retrieve(retriever, question, top_k)
    context, pages = page_context(page_index, chunks)
    prompt = render_prompt(
        prompts,
        template,
        question,
        context,
        template_metadata(question, chunks, ontology),
    )
    output = generator.generate_from_prompt(
        prompt, num_ctx=NAIVE_NUM_CTX, timeout=600, **settings
    )
    return {
        "question": question,
        "pages": [{"document_id": d, "page": p} for d, p in pages],
        "context_chars": len(context),
        "answer": "" if output["error"] else extract_final_answer(output["text"]),
        "error": error or output["error"],
        "input_tokens": output["input_tokens"],
        "output_tokens": output["output_tokens"],
        "total_ms": _elapsed_ms(started),
    }
