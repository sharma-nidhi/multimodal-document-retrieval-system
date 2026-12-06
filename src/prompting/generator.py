"""Prompt templates and ontology topics, read from config/[domain]/prompts.yaml and ontology.json.

The config holds both files (load_config); no domain wording is built into the code.
"""

import jinja2
import re
from typing import Dict, Any, List, Optional

# Keys of prompts.yaml that fill the templates but are not templates themselves
PROMPT_SETTING_KEYS = ("domain_role", "domain_expertise")


def list_prompt_variants(prompts: Dict[str, Any]) -> List[str]:
    """Template names in prompts.yaml, in file order."""
    return [
        name
        for name, value in prompts.items()
        if name not in PROMPT_SETTING_KEYS and isinstance(value, str)
    ]


def render_prompt(
    prompts: Dict[str, Any],
    variant: str,
    question: str,
    context: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Fill one prompts.yaml template.

    Templates containing {{ }} or {% %} are rendered with Jinja2, the others with
    str.format. Values available to a template: the settings in prompts.yaml
    (domain_role, domain_expertise), question, context, and the metadata given.
    Raises ValueError for an unknown template or a field that has no value; it never
    falls back to wording of its own.
    """
    template = prompts.get(variant)
    if variant in PROMPT_SETTING_KEYS or not isinstance(template, str):
        raise ValueError(f"There is no prompt template '{variant}' in prompts.yaml")

    values = {key: prompts[key] for key in PROMPT_SETTING_KEYS if key in prompts}
    values.update(metadata or {})
    values.update(question=question, context=context)

    try:
        if "{{" in template or "{%" in template:
            return jinja2.Template(template, undefined=jinja2.StrictUndefined).render(
                **values
            )
        return template.format(**values)
    except (KeyError, IndexError, ValueError, jinja2.TemplateError) as e:
        raise ValueError(
            f"Prompt template '{variant}' cannot be filled: {type(e).__name__}: {e}"
        ) from e


def ontology_topics(text: str, ontology: Dict[str, Any]) -> List[str]:
    """Ontology entities (ontology.json) that the text mentions by name or by an example."""
    lowered = text.lower()
    found = []
    for name, entity in ontology.get("entities", {}).items():
        terms = [name, *entity.get("examples", [])]
        if any(
            re.search(rf"(?<!\w){re.escape(str(term).lower())}(?!\w)", lowered)
            for term in terms
        ):
            found.append(name)
    return found


def template_metadata(
    question: str, chunks: List[Dict], ontology: Dict[str, Any]
) -> Dict[str, List[str]]:
    """Values for a template's optional fields, taken from what was retrieved: the content
    types of the passages and the ontology topics they and the question mention."""
    text = " ".join([question] + [chunk.get("text", "") for chunk in chunks])
    return {
        "document_types": sorted({chunk.get("modality", "text") for chunk in chunks}),
        "topics": ontology_topics(text, ontology),
    }


def format_context(chunks: List[Dict], max_chunks: int = 5) -> str:
    """Numbered passages with their document, page and type, ready for a prompt."""
    passages = [
        f"[{i}] ({chunk.get('document_id', 'unknown')}, page {chunk.get('page', '?')}, "
        f"{chunk.get('modality', 'text')})\n{chunk.get('text', '')}"
        for i, chunk in enumerate(chunks[:max_chunks], 1)
    ]
    return "\n\n".join(passages) if passages else "[No relevant context found]"


def extract_final_answer(response: str) -> str:
    """The text after the last 'Final Answer:' (ReAct-style output), else the whole response."""
    parts = re.split(r"final answer\s*:", response, flags=re.IGNORECASE)
    if len(parts) > 1 and parts[-1].strip():
        return parts[-1].strip()
    return response.strip()
