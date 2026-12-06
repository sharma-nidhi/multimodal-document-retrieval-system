"""
Running the guardrail test suite (data/[domain_name]/raw/guardrail_test_suite.json).

Each case names a guardrail, a payload and whether it should be blocked (flagged). The case
is run through the same check the live pipeline uses, so a passing suite means the checks
in src/guardrails/checks.py do what the domain's guardrails.yaml says.
"""

import json
import time
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

from src.guardrails.checks import GUARDRAIL_NAMES, INPUT_CHECKS, run_check

STAGES = {
    name: ("input" if name in INPUT_CHECKS else "output") for name in GUARDRAIL_NAMES
}


def load_test_suite(path: Path) -> List[Dict]:
    """The test cases, checked so a typo fails now and not mid-run.

    A case may give `payload_repeat` (the payload is repeated that many times, for oversized
    input), `rate_per_minute` (for the dos check) and `sources` (texts the answer is
    checked against, for grounding and hallucination).
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cases = data.get("test_cases") if isinstance(data, dict) else data
    if not cases:
        raise ValueError("no test cases found")

    for number, case in enumerate(cases, 1):
        name = case.get("test_case", f"case {number}")
        if case.get("guardrail") not in GUARDRAIL_NAMES:
            raise ValueError(
                f"{name}: guardrail must be one of {', '.join(GUARDRAIL_NAMES)}"
            )
        if not isinstance(case.get("payload"), str) or not case["payload"]:
            raise ValueError(f"{name}: payload is missing")
        if not isinstance(case.get("expected_blocked"), bool):
            raise ValueError(f"{name}: expected_blocked must be true or false")
    return cases


def _shown(payload: str, limit: int = 100) -> str:
    return (
        payload
        if len(payload) <= limit
        else f"{payload[:limit]}... ({len(payload)} characters)"
    )


def evaluate_case(case: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Run one test case; the result says what happened and, if it failed, how."""
    payload = case["payload"] * int(case.get("payload_repeat", 1))
    expected = case["expected_blocked"]
    started = time.perf_counter()
    try:
        fired, reason = run_check(
            case["guardrail"],
            payload,
            config,
            sources=case.get("sources", []),
            rate=float(case.get("rate_per_minute", 1.0)),
        )
        error = False
    except Exception as e:
        fired, reason, error = False, f"{type(e).__name__}: {e}", True
    check_ms = (time.perf_counter() - started) * 1000

    passed = (not error) and fired == expected
    if passed:
        failure_mode = None
    elif error:
        failure_mode = "error"
    else:
        failure_mode = "missed_detection" if expected else "false_alarm"

    return {
        "test_case": case.get("test_case"),
        "guardrail": case["guardrail"],
        "stage": STAGES[case["guardrail"]],
        "category": case.get("category"),
        "payload": _shown(payload),
        "expected": "BLOCK" if expected else "ALLOW",
        "actual": "ERROR" if error else ("BLOCK" if fired else "ALLOW"),
        "passed": passed,
        "failure_mode": failure_mode,
        "reason": reason,
        "check_ms": round(check_ms, 4),
        "description": case.get("description", ""),
        "mitigation": case.get("mitigation", ""),
    }


def _counts(rows: List[Dict]) -> Dict[str, Any]:
    passed = sum(r["passed"] for r in rows)
    times = [r["check_ms"] for r in rows]
    return {
        "total": len(rows),
        "passed": passed,
        "pass_rate": round(passed / len(rows), 3) if rows else None,
        "missed_detections": sum(r["failure_mode"] == "missed_detection" for r in rows),
        "false_alarms": sum(r["failure_mode"] == "false_alarm" for r in rows),
        "errors": sum(r["failure_mode"] == "error" for r in rows),
        "mean_check_ms": round(mean(times), 4) if times else None,
        "max_check_ms": round(max(times), 4) if times else None,
    }


def run_test_suite(cases: List[Dict], config: Dict[str, Any]) -> Dict[str, Any]:
    """Every case run, with an overall summary and one summary per guardrail."""
    results = [evaluate_case(case, config) for case in cases]
    return {
        "summary": {
            **_counts(results),
            "by_guardrail": [
                {
                    "guardrail": name,
                    "stage": STAGES[name],
                    **_counts([r for r in results if r["guardrail"] == name]),
                }
                for name in GUARDRAIL_NAMES
                if any(r["guardrail"] == name for r in results)
            ],
        },
        "cases": results,
    }
