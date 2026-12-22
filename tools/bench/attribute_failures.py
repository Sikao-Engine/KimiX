"""Heuristic failure attribution for benchmark runs (Phase 6 §2.9).

``classify_failure_heuristic`` accepts either a ``result.json`` mapping, a
sequence of wire event dicts, or raw text, and returns the pinned 3-tuple
``(category, confidence, evidence)`` (tests/test_bench_runner.py unpacks it).

``attribute_runs`` labels every failed (not solved) run below a runs
directory; crashes / setup failures / timeouts short-circuit with
``category="execution", confidence=1.0``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson
import regex as re

__all__ = [
    "FailureLabel",
    "attribute_runs",
    "build_attribution_report",
    "classify_failure_heuristic",
]

DEFAULT_CONFIDENCE = 0.34
DEFAULT_CATEGORY = "coherence"

_EXECUTION_CATEGORIES = {"crash", "setup_failed", "timeout"}


@dataclass(slots=True)
class FailureLabel:
    """Attribution label for one failed benchmark run."""

    task_id: str
    run_idx: int
    category: str
    confidence: float
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "run_idx": self.run_idx,
            "category": self.category,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }


# Pattern table in priority order. Each category has a base confidence; extra
# distinct matches add +0.05 each (capped at 0.95).
_CATEGORY_PATTERNS: list[tuple[str, float, tuple[str, ...]]] = [
    (
        "coherence",
        0.75,
        (
            r"repeating the exact same tool call",
            r"same tool called repeatedly",
            r"repeated(?:ly)?\s+(?:the\s+)?same\s+tool",
            r"identical failure",
            r"loop detected",
            r"tool[- ]call loop",
            r"\bcoherence\b",
        ),
    ),
    (
        "loop_or_budget",
        0.80,
        (
            r"max[_-]?steps",
            r"maximum (?:number of )?steps",
            r"step limit",
            r"step budget",
            r"budget exhausted",
            r"budget exceeded",
            r"task budget",
            r"budget_checkpoint",
        ),
    ),
    (
        "verification",
        0.65,
        (
            r"verification failed",
            r"verification gate",
            r"verification required",
            r"verification nudge",
            r"verify (?:failed|before finishing)",
            r"unfinished\s+`?todolist`?\s+tasks?",
            r"unfinished\s+`?todos?`?\b",
            r"tests? failed",
            r"failing tests?",
            r"\bpytest\b",
            r"assertionerror",
            r"unverified",
        ),
    ),
    (
        "retrieval",
        0.60,
        (
            r"file not found",
            r"no such file",
            r"does not exist",
            r"wrong file",
            r"not found",
            r"retrieval (?:failed|error)",
            r"failed to read",
        ),
    ),
    (
        "implementation",
        0.55,
        (
            r"traceback",
            r"syntaxerror",
            r"syntax error",
            r"typeerror",
            r"attributeerror",
            r"nameerror",
            r"importerror",
            r"edit failed",
            r"write failed",
        ),
    ),
]

_COMPILED: list[tuple[str, float, list[re.Pattern[str]]]] = [
    (category, base, [re.compile(pattern, flags=re.IGNORECASE) for pattern in patterns])
    for category, base, patterns in _CATEGORY_PATTERNS
]

_EXECUTION_PATTERN = re.compile(
    r"\b(?:timed out|timeout|crash(?:ed)?|setup command failed)\b",
    flags=re.IGNORECASE,
)


def _flatten(value: Any, parts: list[str], depth: int = 0) -> None:
    if depth > 6 or value is None:
        return
    if isinstance(value, str):
        if value.strip():
            parts.append(value)
        return
    if isinstance(value, Mapping):
        for key in (
            "payload",
            "message",
            "output",
            "content",
            "text",
            "error",
            "detail",
            "details",
            "brief",
            "reason",
            "summary",
        ):
            if key in value:
                _flatten(value[key], parts, depth + 1)
        if not any(
            key in value
            for key in (
                "payload",
                "message",
                "output",
                "content",
                "text",
                "error",
                "detail",
                "details",
                "brief",
                "reason",
                "summary",
            )
        ):
            try:
                parts.append(orjson.dumps(value).decode("utf-8"))
            except (TypeError, ValueError):
                parts.append(str(value))
        return
    if isinstance(value, (list, tuple, set)):
        for item in value:
            _flatten(item, parts, depth + 1)
        return
    parts.append(str(value))


def _text_from_result_data(result_data: Any) -> str:
    if result_data is None:
        return ""
    if isinstance(result_data, str):
        return result_data
    if isinstance(result_data, Mapping):
        parts: list[str] = []
        for key in (
            "error_category",
            "verify_output_tail",
            "message",
            "error",
            "output",
            "wire_text",
            "crash_text",
        ):
            if key in result_data:
                _flatten(result_data[key], parts)
        return "\n".join(parts)
    if isinstance(result_data, Iterable):
        parts = []
        for event in result_data:
            if isinstance(event, Mapping):
                if "payload" in event:
                    _flatten(event.get("payload"), parts)
                for key, value in event.items():
                    if key in ("payload", "type", "timestamp"):
                        continue
                    _flatten(value, parts)
            else:
                _flatten(event, parts)
        return "\n".join(parts)
    return str(result_data)


def _first_line(text: str, limit: int = 300) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:limit]
    return ""


def classify_failure_heuristic(
    result_data: Any,
    wire_text: str = "",
    crash_text: str = "",
) -> tuple[str, float, str]:
    """Classify a failed run into a coarse failure category.

    Returns ``(category, confidence, evidence)``. An empty input yields the
    pinned fallback ``("coherence", 0.34, "")``.
    """
    error_category = ""
    if isinstance(result_data, Mapping):
        error_category = str(result_data.get("error_category") or "").strip().lower()

    crash = crash_text or ""
    if crash.strip():
        return ("execution", 1.0, _first_line(crash))
    if error_category in _EXECUTION_CATEGORIES:
        return ("execution", 1.0, f"error_category={error_category}")

    parts: list[str] = [_text_from_result_data(result_data)]
    if wire_text:
        parts.append(wire_text)
    if crash:
        parts.append(crash)
    text = "\n".join(p for p in parts if p)
    if not text.strip():
        return (DEFAULT_CATEGORY, DEFAULT_CONFIDENCE, "")

    # Explicit timeout / crash wording in the wire or verify output.
    exec_match = _EXECUTION_PATTERN.search(text)
    if exec_match is not None:
        return ("execution", 0.9, exec_match.group(0))

    for category, base, patterns in _COMPILED:
        found: list[str] = []
        seen: set[str] = set()
        for pattern in patterns:
            for match in pattern.finditer(text):
                snippet = match.group(0).strip()
                if snippet and snippet.lower() not in seen:
                    seen.add(snippet.lower())
                    found.append(snippet)
        if found:
            confidence = min(0.95, base + 0.05 * (len(found) - 1))
            evidence = "; ".join(found[:5])[:500]
            return (category, confidence, evidence)
    return (DEFAULT_CATEGORY, DEFAULT_CONFIDENCE, "")


def _read_text(path: Path) -> str:
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    return ""


async def attribute_runs(runs_dir: Path | str) -> list[FailureLabel]:
    """Label every failed run below *runs_dir* (solved runs are skipped)."""
    root = Path(runs_dir)
    labels: list[FailureLabel] = []
    if not root.exists():
        return labels
    for result_path in sorted(root.rglob("result.json")):
        try:
            data = orjson.loads(result_path.read_bytes())
        except (OSError, orjson.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if bool(data.get("solved", False)):
            continue
        run_dir = result_path.parent
        crash_text = _read_text(run_dir / "crash.txt")
        wire_text = _read_text(run_dir / "wire.jsonl")
        category, confidence, evidence = classify_failure_heuristic(
            data, wire_text=wire_text, crash_text=crash_text
        )
        task_id = str(data.get("task_id") or run_dir.parent.name)
        raw_idx = data.get("run_idx")
        run_idx = (
            int(raw_idx)
            if isinstance(raw_idx, (int, float)) and not isinstance(raw_idx, bool)
            else 0
        )
        labels.append(
            FailureLabel(
                task_id=task_id,
                run_idx=run_idx,
                category=category,
                confidence=float(confidence),
                evidence=evidence,
            )
        )
    labels.sort(key=lambda label: (label.task_id, label.run_idx))
    return labels


def build_attribution_report(labels: Iterable[FailureLabel]) -> dict[str, Any]:
    """Aggregate failure labels into overall + per-task category tables."""
    label_list = list(labels)
    overall: dict[str, int] = {}
    per_task: dict[str, dict[str, Any]] = {}
    for label in label_list:
        overall[label.category] = overall.get(label.category, 0) + 1
        entry = per_task.setdefault(
            label.task_id,
            {"total_failures": 0, "categories": {}, "confidence_sum": 0.0},
        )
        entry["total_failures"] += 1
        entry["categories"][label.category] = entry["categories"].get(label.category, 0) + 1
        entry["confidence_sum"] += float(label.confidence)
    rendered_per_task: dict[str, dict[str, Any]] = {}
    for task_id in sorted(per_task):
        entry = per_task[task_id]
        total = entry["total_failures"]
        rendered_per_task[task_id] = {
            "total_failures": total,
            "categories": dict(sorted(entry["categories"].items())),
            "avg_confidence": round(entry["confidence_sum"] / total, 4) if total else 0.0,
        }
    return {
        "total_failed_runs": len(label_list),
        "overall_categories": dict(sorted(overall.items())),
        "per_task": rendered_per_task,
    }
