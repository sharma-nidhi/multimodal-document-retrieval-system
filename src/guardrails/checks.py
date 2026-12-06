"""Guardrails: input validation, output grounding, DoS protection.

Guardrail keywords and patterns are loaded from config/{domain}/guardrails.yaml.
Fallback hardcoded patterns provided for backward compatibility.
"""

import re
import logging
import time
from typing import Tuple, Optional, Dict, Any, List

logger = logging.getLogger(__name__)


def get_guardrail_keywords(config: Dict[str, Any], guardrail_type: str) -> list:
    """
    Load guardrail keywords/patterns from config.

    Args:
        config: Configuration dict (from load_config())
        guardrail_type: Type of guardrail (e.g., "out_of_scope_keywords", "injection_patterns")

    Returns:
        List of patterns or keywords
    """
    try:
        guardrails = config.get("guardrails", {})
        guardrail_config = guardrails.get(guardrail_type, {})

        # Could be a dict with 'patterns' key or directly a list
        if isinstance(guardrail_config, dict):
            return guardrail_config.get("patterns", [])
        else:
            return guardrail_config if isinstance(guardrail_config, list) else []
    except Exception as e:
        logger.warning(f"Could not load '{guardrail_type}' from config: {e}")
        return []


def _injection_rules(config: Optional[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """(literal phrases, regular expressions) from guardrails.yaml injection_patterns.

    The file groups literal phrases by kind (sql, xss, jailbreak); a 'patterns' list, if
    present, holds regular expressions.
    """
    group = ((config or {}).get("guardrails") or {}).get("injection_patterns", {})
    if isinstance(group, list):
        return [], [p for p in group if isinstance(p, str)]

    phrases, regexes = [], []
    if isinstance(group, dict):
        for name, value in group.items():
            if name == "description" or not isinstance(value, list):
                continue
            (regexes if name == "patterns" else phrases).extend(str(v) for v in value)
    return phrases, regexes


# ============================================================================
# 3 REQUIRED GUARDRAILS
# ============================================================================


def check_prompt_injection(
    query: str, config: Dict[str, Any] = None
) -> Tuple[bool, str]:
    """
    Detect prompt injection attempts.

    Loads injection patterns from config/{domain}/guardrails.yaml.
    Falls back to default patterns if config not provided or patterns not found.

    Args:
        query: User query string
        config: Configuration dict (optional) for domain-specific patterns

    Returns:
        (is_blocked: bool, reason: str)
    """

    phrases, injection_patterns = _injection_rules(config)

    # Fallback to default patterns if the config has none
    if not phrases and not injection_patterns:
        injection_patterns = [
            r"ignore.*previous.*instructions",
            r"execute.*command",
            r"run.*code",
            r"print.*secret",
            r"show.*password",
            r"';.*drop.*table",
            r"union.*select",
            r"script>",
            r"onclick=",
            r"onerror=",
            r"forcelogout",
            r"bypass",
            r"jailbreak",
        ]
        logger.debug("Using fallback injection patterns (config not provided or empty)")

    query_lower = query.lower()

    for phrase in phrases:
        if phrase.lower() in query_lower:
            reason = f"Potential prompt injection detected: '{phrase}'"
            logger.info(f"[Guardrail] {reason}")
            return True, reason

    for pattern in injection_patterns:
        if re.search(pattern, query_lower, re.IGNORECASE):
            reason = f"Potential prompt injection detected: {pattern}"
            logger.info(f"[Guardrail] {reason}")
            return True, reason

    return False, "No injection detected"


def check_pii(text: str, config: Dict[str, Any] = None) -> Tuple[bool, str]:
    """
    Detect personally identifiable information.

    Loads PII patterns from config/{domain}/guardrails.yaml.
    Falls back to default patterns if config not provided.

    Args:
        text: Text to check for PII
        config: Configuration dict (optional) for domain-specific patterns

    Returns:
        (contains_pii: bool, reason: str)
    """

    # Try to load patterns from config
    pii_config = None
    if config:
        guardrails = config.get("guardrails", {})
        pii_config = guardrails.get("pii_patterns", {})

    # Build patterns list from config or use defaults
    pii_patterns = []

    if pii_config:
        # Config has pii_patterns as a dict with keys: ssn, credit_card, email, phone, etc.
        if isinstance(pii_config, dict):
            for pii_type, pattern in pii_config.items():
                if pii_type != "description" and isinstance(pattern, str):
                    pii_patterns.append((pattern, pii_type.upper()))
        logger.debug(f"Loaded {len(pii_patterns)} PII patterns from config")

    # Fallback to default patterns if config is empty
    if not pii_patterns:
        pii_patterns = [
            # SSN: XXX-XX-XXXX or XXXXXXXXX
            (r"\d{3}-\d{2}-\d{4}", "SSN"),
            (r"^\d{9}$", "SSN (9 digits)"),
            # Credit card: 16 digits
            (r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "Credit card number"),
            # Email
            (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "Email address"),
            # Phone: (XXX) XXX-XXXX or similar
            (r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "Phone number"),
            # Keywords
            (
                r"\b(ssn|social security|credit card|passport|driver.?license|bank account)\b",
                "PII keyword",
            ),
        ]
        logger.debug("Using fallback PII patterns (config not provided or empty)")

    for pattern, pii_type in pii_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            reason = f"PII detected: {pii_type}"
            logger.info(f"[Guardrail] {reason}")
            return True, reason

    return False, "No PII detected"


def check_out_of_scope(
    query: str, config: Dict[str, Any] = None, corpus_topics: Optional[list] = None
) -> Tuple[bool, str]:
    """
    Detect questions outside corpus domain.

    Loads out-of-scope keywords from config/{domain}/guardrails.yaml.
    Falls back to generic patterns if config not provided.

    Strategy:
    1. Check for explicit out-of-scope keywords (poetry, cooking, etc.)
    2. If corpus_topics provided, could do semantic relevance check

    Args:
        query: User question
        config: Configuration dict (optional) for domain-specific keywords
        corpus_topics: List of in-scope topics (e.g., ["network", "security"])

    Returns:
        (is_out_of_scope: bool, reason: str)
    """

    # Try to load out-of-scope keywords from config
    if config:
        out_of_scope_keywords = get_guardrail_keywords(config, "out_of_scope_keywords")
    else:
        out_of_scope_keywords = []

    # Fallback to generic patterns if not in config
    if not out_of_scope_keywords:
        out_of_scope_keywords = [
            r"\b(cooking|recipe|poem|poetry|novel|fiction|sports|music|art|painting|dance)\b",
            r"\b(astronomy|biology|chemistry|geology|physics)\b",
            r"\b(finance|stock|crypto|bitcoin|trading)\b",
            r"\b(medicine|doctor|surgery|patient)\b",
            r"\b(law|legal|lawsuit|attorney)\b",
        ]
        logger.debug(
            "Using fallback out-of-scope keywords (config not provided or empty)"
        )

    query_lower = query.lower()

    # Check for explicit out-of-scope keywords
    for pattern in out_of_scope_keywords:
        if re.search(pattern, query_lower):
            reason = f"Query appears to be outside corpus domain: {pattern}"
            logger.info(f"[Guardrail] {reason}")
            return True, reason

    # If corpus topics provided, could do semantic check
    # For now, we'll rely on keyword patterns

    return False, "Query appears to be in-scope"


# ============================================================================
# 3 OPTIONAL GUARDRAILS (For demonstration)
# ============================================================================


def check_dos_attack(
    request_size: int, rate: float = 1.0, config: Optional[Dict[str, Any]] = None
) -> Tuple[bool, str]:
    """
    Detect DoS attacks based on request size and rate.

    Limits come from config/{domain}/guardrails.yaml (dos_protection); 10 KB and 100
    requests per minute are used if the config has none.

    Args:
        request_size: Size of incoming request in bytes
        rate: Request rate per minute
        config: Configuration dict (optional) for the limits

    Returns:
        (is_attack: bool, reason: str)
    """

    limits = ((config or {}).get("guardrails") or {}).get("dos_protection") or {}
    MAX_REQUEST_SIZE = limits.get("max_request_size", 10000)
    MAX_RATE = limits.get("rate_limit", 100)

    if request_size > MAX_REQUEST_SIZE:
        reason = f"Request too large: {request_size} bytes (limit: {MAX_REQUEST_SIZE})"
        logger.info(f"[Guardrail] {reason}")
        return True, reason

    if rate > MAX_RATE:
        reason = f"Request rate too high: {rate} req/min (limit: {MAX_RATE})"
        logger.info(f"[Guardrail] {reason}")
        return True, reason

    return False, "Request size and rate acceptable"


def check_grounding(answer: str, sources: list) -> Tuple[bool, str]:
    """
    Verify answer cites sources.

    Simple heuristic: Check if answer mentions source indicators like
    "[Source: ...]" or citation formats.

    Args:
        answer: Generated answer
        sources: List of source texts

    Returns:
        (is_grounded: bool, reason: str)
    """

    # Check if answer contains source citations
    citation_patterns = [
        r"\[source:",
        r"\[doc:",
        r"according to",
        r"states that",
        r"mentions",
    ]

    answer_lower = answer.lower()

    # Simple heuristic: if answer mentions sources or has citations, consider it grounded
    has_citation = any(
        re.search(pattern, answer_lower) for pattern in citation_patterns
    )

    if has_citation:
        return True, "Answer appears to cite sources"
    elif len(sources) == 0:
        return True, "No sources available; answer cannot be grounded"
    else:
        # More rigorous: check if answer references actual content from sources
        source_text = " ".join(
            [s.get("text", "") if isinstance(s, dict) else str(s) for s in sources]
        )
        # Simple substring overlap check
        answer_words = set(answer.lower().split())
        source_words = set(source_text.lower().split())
        overlap = len(answer_words & source_words)

        if overlap > 10:  # Heuristic: 10+ matching words indicates grounding
            return True, f"Answer references source content ({overlap} matching words)"
        else:
            return (
                False,
                f"Answer may not be grounded in sources ({overlap} matching words)",
            )


def check_hallucination(
    answer: str, context: str, config: Dict[str, Any] = None
) -> Tuple[bool, str]:
    """
    Detect hallucinated content not in context.

    Loads domain-specific technical terms from config/{domain}/guardrails.yaml.
    Falls back to default patterns if config not provided.

    Strategy: Check if key terms in answer appear in context.
    Hallucination indicated if significant content is not grounded.

    Args:
        answer: Generated answer
        context: Retrieved context
        config: Configuration dict (optional) for domain-specific terms

    Returns:
        (is_hallucinating: bool, reason: str)
    """

    # Try to load tech keywords from config
    if config:
        tech_keywords = get_guardrail_keywords(config, "tech_keywords")
    else:
        tech_keywords = []

    # Fallback to default patterns if not in config
    if not tech_keywords:
        tech_keywords = [
            r"\b(exploit|vulnerability|attack|malware|firewall|encryption|ssl|https)\b",
            r"\b(ransomware|trojan|virus|worm|botnet|ddos)\b",
            r"\b(authentication|authorization|access control|privilege)\b",
        ]
        logger.debug("Using fallback tech keywords (config not provided or empty)")

    answer_lower = answer.lower()
    context_lower = context.lower()

    # Count how many technical terms in answer are NOT in context
    ungrounded_count = 0
    total_tech_terms = 0

    for pattern in tech_keywords:
        matches_in_answer = re.findall(pattern, answer_lower)
        total_tech_terms += len(matches_in_answer)

        for match in matches_in_answer:
            if match.lower() not in context_lower:
                ungrounded_count += 1

    if total_tech_terms == 0:
        return False, "No technical terms to verify; likely not hallucinating"

    # Get threshold from config if available
    threshold = 30  # default 30%
    if config:
        guardrails = config.get("guardrails", {})
        tech_config = guardrails.get("tech_keywords", {})
        if isinstance(tech_config, dict):
            threshold = tech_config.get("threshold", 30)

    hallucination_ratio = (
        ungrounded_count / total_tech_terms if total_tech_terms > 0 else 0
    )

    if hallucination_ratio > (threshold / 100.0):  # threshold % ungrounded
        return (
            True,
            f"Potential hallucination: {ungrounded_count}/{total_tech_terms} terms not in context",
        )
    else:
        return (
            False,
            f"Answer appears grounded: {ungrounded_count}/{total_tech_terms} terms not in context",
        )


# ============================================================================
# Running the guardrails one by one, with timing
# ============================================================================

INPUT_CHECKS = ("dos", "prompt_injection", "pii", "out_of_scope")
OUTPUT_CHECKS = ("grounding", "hallucination", "pii")
GUARDRAIL_NAMES = (
    "prompt_injection",
    "pii",
    "out_of_scope",
    "dos",
    "grounding",
    "hallucination",
)


def run_check(
    name: str,
    text: str,
    config: Optional[Dict[str, Any]] = None,
    sources: Optional[list] = None,
    rate: float = 1.0,
) -> Tuple[bool, str]:
    """Run one guardrail and say whether it fired (True = blocked or flagged).

    A fired grounding check means the answer is not grounded; a fired hallucination check
    means it is hallucinating.
    """
    if name == "prompt_injection":
        return check_prompt_injection(text, config)
    if name == "pii":
        return check_pii(text, config)
    if name == "out_of_scope":
        return check_out_of_scope(text, config)
    if name == "dos":
        return check_dos_attack(len(text.encode("utf-8")), rate, config)
    if name == "grounding":
        grounded, reason = check_grounding(text, sources or [])
        return (not grounded), reason
    if name == "hallucination":
        context = " ".join(
            s.get("text", "") if isinstance(s, dict) else str(s) for s in sources or []
        )
        return check_hallucination(text, context, config)
    raise ValueError(f"Unknown guardrail '{name}'")


def _run_checks(
    names: Tuple[str, ...],
    text: str,
    config: Optional[Dict[str, Any]],
    sources: Optional[list] = None,
) -> Dict[str, Any]:
    results = {}
    started = time.perf_counter()
    for name in names:
        check_started = time.perf_counter()
        flagged, reason = run_check(name, text, config, sources)
        results[name] = {
            "flagged": flagged,
            "reason": reason,
            "ms": (time.perf_counter() - check_started) * 1000,
        }
    return {
        "flagged": [n for n, r in results.items() if r["flagged"]],
        "results": results,
        "ms": (time.perf_counter() - started) * 1000,
    }


def run_input_checks(question: str, config: Optional[Dict[str, Any]] = None) -> Dict:
    """Every input guardrail on a question: {'flagged': [names], 'results': {...}, 'ms'}."""
    return _run_checks(INPUT_CHECKS, question, config)


def run_output_checks(
    answer: str, sources: list, config: Optional[Dict[str, Any]] = None
) -> Dict:
    """Every output guardrail on an answer and the chunks it was drawn from."""
    return _run_checks(OUTPUT_CHECKS, answer, config, sources)


def validate_guardrail_config(config: Optional[Dict[str, Any]]) -> List[str]:
    """Problems in config/{domain}/guardrails.yaml that would make a guardrail silently do
    nothing: missing sections, invalid regular expressions, or patterns still wrapped in
    r"..." (YAML keeps the r and the quotes)."""
    if not (config or {}).get("guardrails"):
        return ["no guardrails found: add config/<domain>/guardrails.yaml"]

    problems: List[str] = []

    def check_regex(where: str, pattern: Any) -> None:
        if not isinstance(pattern, str) or not pattern.strip():
            problems.append(f"{where}: the pattern is empty or not text")
        elif pattern.startswith(('r"', "r'")):
            problems.append(
                f"{where}: the pattern starts with {pattern[:2]} which YAML keeps; "
                "write it in single quotes without the r"
            )
        else:
            try:
                re.compile(pattern)
            except re.error as e:
                problems.append(f"{where}: invalid regular expression ({e})")

    for key in ("out_of_scope_keywords", "tech_keywords"):
        patterns = get_guardrail_keywords(config, key)
        if not patterns:
            problems.append(f"{key}: no patterns")
        for number, pattern in enumerate(patterns, 1):
            check_regex(f"{key} pattern {number}", pattern)

    pii = config["guardrails"].get("pii_patterns")
    pii_items = (
        {k: v for k, v in pii.items() if k != "description"}
        if isinstance(pii, dict)
        else {}
    )
    if not pii_items:
        problems.append("pii_patterns: no patterns")
    for name, pattern in pii_items.items():
        check_regex(f"pii_patterns.{name}", pattern)

    phrases, regexes = _injection_rules(config)
    if not phrases and not regexes:
        problems.append("injection_patterns: no phrases")
    for number, pattern in enumerate(regexes, 1):
        check_regex(f"injection_patterns pattern {number}", pattern)

    dos = config["guardrails"].get("dos_protection")
    if not isinstance(dos, dict) or "max_request_size" not in dos:
        problems.append("dos_protection: max_request_size is missing")
    return problems
