"""
Helpers for prompt_optimization_pipeline: asking a model to improve a prompt template and
checking what it proposes.

Nothing here is specific to a domain. The domain's role, expertise and ontology are read from
config/[domain]/ by the caller and passed in; templates are filled with render_prompt, so a
proposal is checked exactly the way it will later be used.
"""

import difflib
import re
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

from src.prompting.generator import PROMPT_SETTING_KEYS, render_prompt

# An answer whose correctness/faithfulness average is below this is shown to the critic
LOW_SCORE = 9.0
MAX_CASES = 5
MAX_TRIED = 2
MAX_ATTEMPTS = 2
CRITIC_TEMPERATURE = 0.7

_QUESTION = "@@QUESTION@@"
_CONTEXT = "@@CONTEXT@@"
_METADATA_VARIANTS = (
    {"document_types": [], "topics": []},
    {"document_types": ["@@TYPE@@"], "topics": ["@@TOPIC@@"]},
)


def record_score(record: Dict) -> Optional[float]:
    """Average of correctness and faithfulness (0-10), or None if the answer was not scored."""
    judgement = record.get("judgement") or {}
    if (
        record.get("generation_error")
        or judgement.get("error")
        or judgement.get("correctness") is None
        or judgement.get("faithfulness") is None
    ):
        return None
    return (judgement["correctness"] + judgement["faithfulness"]) / 2


def paired_means(
    first: List[Dict], second: List[Dict]
) -> Tuple[Optional[float], Optional[float], int]:
    """Mean score of each record list over the questions both could be scored on, so a
    failed call in one of them cannot make it look better or worse. Returns (first,
    second, number of questions compared)."""
    a = {r["question_id"]: record_score(r) for r in first}
    b = {r["question_id"]: record_score(r) for r in second}
    common = [q for q in a if a[q] is not None and b.get(q) is not None]
    if not common:
        return None, None, 0
    return mean(a[q] for q in common), mean(b[q] for q in common), len(common)


def worst_cases(
    records: List[Dict], limit: int = MAX_CASES, below: float = LOW_SCORE
) -> List[Dict]:
    """The lowest-scoring answers, worst first, among those scoring under `below`."""
    scored = [(record_score(r), r) for r in records]
    low = [(s, r) for s, r in scored if s is not None and s < below]
    return [r for _, r in sorted(low, key=lambda pair: pair[0])[:limit]]


def _fill(prompts: Dict[str, Any], template: str, metadata: Dict) -> str:
    """Render a template with a recognisable marker for every field."""
    trial = {key: f"@@{key.upper()}@@" for key in PROMPT_SETTING_KEYS if key in prompts}
    trial["__template__"] = template
    return render_prompt(trial, "__template__", _QUESTION, _CONTEXT, metadata)


def _marker(field: str) -> str:
    return {"question": _QUESTION, "context": _CONTEXT}.get(
        field, f"@@{field.upper()}@@"
    )


def required_fields(prompts: Dict[str, Any], current: str) -> List[str]:
    """Fields the current template always fills in: question, context and the prompts.yaml
    settings it uses (such as domain_role). A replacement prompt must keep all of them.
    """
    filled = _fill(prompts, current, _METADATA_VARIANTS[0])
    names = ["question", "context", *(k for k in PROMPT_SETTING_KEYS if k in prompts)]
    return [name for name in names if _marker(name) in filled]


def check_template(
    prompts: Dict[str, Any], template: str, current: str
) -> Optional[str]:
    """Why `template` cannot replace `current`, or None if it can.

    It must fill without error and still contain every field the current prompt always
    uses, so the domain's own values keep flowing in from config.
    """
    required = required_fields(prompts, current)
    for metadata in _METADATA_VARIANTS:
        try:
            filled = _fill(prompts, template, metadata)
        except ValueError as e:
            return str(e)
        for field in required:
            if _marker(field) not in filled:
                return f"the prompt no longer uses the field '{field}'"
    return None


def template_diff(old: str, new: str) -> str:
    """The exact change between two templates, as a unified diff."""
    return "\n".join(
        difflib.unified_diff(
            old.splitlines(), new.splitlines(), "current", "proposed", lineterm="", n=1
        )
    )


def _clip(text: Any, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def build_critique_prompt(
    domain: str,
    ontology: Dict[str, Any],
    template: str,
    fields: List[str],
    dev_score: Optional[float],
    cases: List[Dict],
    tried: List[Dict],
) -> str:
    """The request sent to the critic model: the current template, the answers that scored
    low and what the judge said about them, and earlier proposals that did not help."""
    concepts = "\n".join(
        f"- {name}: {_clip(entity.get('description'), 160)}"
        for name, entity in ontology.get("entities", {}).items()
    )
    failures = []
    for number, record in enumerate(cases, 1):
        question = record["item"]["question"]
        judgement = record["judgement"]
        unsupported = "; ".join(
            _clip(h, 120) for h in judgement.get("hallucinations") or []
        )
        failures.append(
            f"Case {number}\n"
            f"Question: {_clip(question['question'], 300)}\n"
            f"Expected answer: {_clip(question['expected_answer'], 300)}\n"
            f"Model answer: {_clip(record['answer'], 400)}\n"
            f"Correctness {judgement['correctness']}/10: {_clip(judgement['correctness_reasoning'], 250)}\n"
            f"Faithfulness {judgement['faithfulness']}/10: {_clip(judgement['faithfulness_reasoning'], 250)}"
            + (f"\nUnsupported claims: {unsupported}" if unsupported else "")
        )

    history = ""
    if tried:
        history = (
            "\n\nEarlier proposals that did NOT improve the score (do something different):\n"
            + "\n".join(f"<tried>\n{t['template'].strip()}\n</tried>" for t in tried)
        )

    score = f"{dev_score:.1f}/10" if dev_score is not None else "unknown"
    return f"""You are a prompt engineer improving the prompt of a {domain} question-answering assistant. The assistant answers from passages retrieved from {domain} documents; a small language model reads the prompt.

Domain concepts:
{concepts or '- (none listed)'}

Current prompt template (text in curly braces or {{{{ }}}} is filled in by the program):
<prompt>
{template.strip()}
</prompt>

Its average score on the development questions is {score}. These answers scored lowest:

{chr(10).join(failures)}{history}

Rewrite the prompt so the model avoids these kinds of failures on any question, not only these. Rules:
- Keep these fields, written exactly as in the current prompt: {', '.join(fields)}. The program fills them in, so never write a field's value or your own wording in its place.
- Do not add curly braces for anything else.
- Do not copy facts, questions or answers from the cases into the prompt.
- Change the instructions, structure or wording; keep it short enough for a small model.

Reply in exactly this form:
Change: <one sentence saying what you changed and why>
<prompt>
<the complete new prompt>
</prompt>"""


def parse_proposal(response: str) -> Tuple[str, Optional[str]]:
    """(change description, new template) from the critic's reply; template is None when the
    reply has no complete <prompt> block."""
    change = re.search(r"^\s*Change:\s*(.+)$", response, re.IGNORECASE | re.MULTILINE)
    block = re.search(r"<prompt>(.*?)</prompt>", response, re.IGNORECASE | re.DOTALL)
    if not block:
        return (change.group(1).strip() if change else ""), None

    template = block.group(1).strip()
    template = re.sub(r"^```\w*\n|\n```$", "", template).strip()
    return (change.group(1).strip() if change else ""), (template or None)


def propose_template(
    critic,
    request: str,
    prompts: Dict[str, Any],
    current: str,
    seed: int,
) -> Tuple[Optional[Dict], Optional[str]]:
    """Ask the critic for a new template, retrying once with the reason if the first
    reply cannot be used. Returns ({'change', 'template', 'attempts'}, None) or
    (None, why it failed)."""
    problem = "no reply"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        prompt = request
        if attempt > 1:
            prompt += f"\n\nYour previous reply was rejected: {problem}. Reply again in the required form."

        output = critic.generate_from_prompt(
            prompt,
            temperature=CRITIC_TEMPERATURE,
            seed=seed + attempt,
            max_tokens=800,
            num_ctx=6144,
            timeout=300,
        )
        if output["error"]:
            return None, f"the critic model failed: {output['error']}"

        change, template = parse_proposal(output["text"])
        if template is None:
            problem = "the reply had no complete <prompt>...</prompt> block"
        elif template.strip() == current.strip():
            problem = "the prompt is identical to the current one"
        else:
            problem = check_template(prompts, template, current)
        if problem is None:
            return {"change": change, "template": template, "attempts": attempt}, None
    return None, problem
