"""Benchmark reporting, aggregation, and §2.9 evaluation analytics.

Public API pinned by ``tests/test_bench_runner.py``::

    RunRecord, AggregateReport, load_run_records(runs_dir),
    stratified_bootstrap_ci(records, *, n_boot=1000, seed=0, alpha=0.05),
    count_feature_triggers(runs_dir), aggregate(records, *, runs_dir=None, seed=0),
    compare_groups(groups, *, seed=0), build_config_matrix(records)

Plus Phase 6 §2.9 analytics::

    build_budget_curve(records, budgets), stratify_records(records, by="difficulty")
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson
import regex as re

__all__ = [
    "AggregateReport",
    "FEATURE_TRIGGERS",
    "RunRecord",
    "aggregate",
    "build_budget_curve",
    "build_config_matrix",
    "compare_groups",
    "count_feature_triggers",
    "load_run_records",
    "record_total_tokens",
    "stratified_bootstrap_ci",
    "stratify_records",
]

STRATIFICATION_FIELDS = ("difficulty", "category", "language", "repo_size", "ambiguity")

#: Runtime feature markers counted by :func:`count_feature_triggers`.
#: Each entry is a combined regex (longest alternative first) so one textual
#: occurrence is never double counted.
FEATURE_TRIGGERS: dict[str, str] = {
    "repeat_reminder": (
        r"repeating the exact same tool call"
        r"|same tool called repeatedly"
        r"|repeated tool call"
        r"|repeat reminder"
    ),
    "todo_reminder": (
        r"unfinished\s+`?todolist`?(?:\s+(?:tasks?|items?))?"
        r"|unfinished\s+`?todos?`?\b"
        r"|todo reminder"
    ),
    "verification_nudge": (
        r"verification failed"
        r"|verification gate"
        r"|verification required"
        r"|verification nudge"
        r"|unverified (?:code|change|edit|changes|implementation)"
        r"|run (?:the )?tests before (?:finishing|ending)"
    ),
    "compaction": (
        r"compactionbegin"
        r"|compactionend"
        r"|async_compaction"
        r"|compaction (?:started|completed|applied)"
        r"|\bcompaction\b"
    ),
    "budget_warning": (
        r"task budget warning"
        r"|budget warning"
        r"|budget exhausted"
        r"|budget exceeded"
        r"|budget_checkpoint"
    ),
    "cache_dedup": (
        r"deduplicated read"
        r"|duplicate_read_saved"
        r"|unchanged since turn"
        r"|cache dedup"
        r"|\bdeduplicated\b"
    ),
    "escalation": (
        r"escalate_blocker"
        r"|capability escalation"
        r"|\bescalat(?:e|ed|es|ing|ion)\b"
    ),
}

_COMPILED_TRIGGERS: dict[str, re.Pattern[str]] = {
    name: re.compile(pattern, flags=re.IGNORECASE)
    for name, pattern in FEATURE_TRIGGERS.items()
}


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RunRecord:
    """One benchmark run outcome loaded from ``result.json``."""

    task_id: str
    run_idx: int
    solved: bool = False
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_s: float = 0.0
    error_category: str | None = None
    cost_usd: float = 0.0
    total_tokens: int | None = None
    config_snapshot: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


@dataclass(slots=True)
class AggregateReport:
    """Aggregate benchmark metrics."""

    n_runs: int
    n_tasks: int
    solve_rate: float
    ci_low: float
    ci_high: float
    avg_steps: float
    avg_input_tokens: float
    avg_output_tokens: float
    avg_total_tokens: float
    total_cost_usd: float
    verified_success_per_mtok: float
    cost_adjusted_solve_rate: float
    feature_triggers: dict[str, int] = field(default_factory=dict)
    n_solved: int = 0
    avg_elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_runs": self.n_runs,
            "n_tasks": self.n_tasks,
            "n_solved": self.n_solved,
            "solve_rate": self.solve_rate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "avg_steps": self.avg_steps,
            "avg_input_tokens": self.avg_input_tokens,
            "avg_output_tokens": self.avg_output_tokens,
            "avg_total_tokens": self.avg_total_tokens,
            "avg_elapsed_s": self.avg_elapsed_s,
            "total_cost_usd": self.total_cost_usd,
            "verified_success_per_mtok": self.verified_success_per_mtok,
            "cost_adjusted_solve_rate": self.cost_adjusted_solve_rate,
            "feature_triggers": dict(self.feature_triggers),
        }


def record_total_tokens(record: RunRecord) -> int:
    """Total tokens for *record* (explicit ``total_tokens`` or input+output)."""
    if record.total_tokens is not None:
        try:
            return max(0, int(record.total_tokens))
        except (TypeError, ValueError):
            pass
    return max(0, int(record.input_tokens or 0)) + max(0, int(record.output_tokens or 0))


def _as_int(raw: Any, default: int = 0) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    return int(raw)


def _as_float(raw: Any, default: float = 0.0) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    return float(raw)


def load_run_records(runs_dir: Path | str) -> list[RunRecord]:
    """Load every ``result.json`` below *runs_dir* into :class:`RunRecord`."""
    root = Path(runs_dir)
    if not root.exists():
        return []
    records: list[RunRecord] = []
    for result_path in sorted(root.rglob("result.json")):
        try:
            data = orjson.loads(result_path.read_bytes())
        except (OSError, orjson.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        input_tokens = _as_int(data.get("input_tokens"))
        output_tokens = _as_int(data.get("output_tokens"))
        total_raw = data.get("total_tokens")
        total_tokens = (
            _as_int(total_raw)
            if isinstance(total_raw, (int, float)) and not isinstance(total_raw, bool)
            else input_tokens + output_tokens
        )
        task_id = str(data.get("task_id") or result_path.parent.parent.name)
        snapshot = data.get("config_snapshot")
        metadata = data.get("metadata")
        records.append(
            RunRecord(
                task_id=task_id,
                run_idx=_as_int(data.get("run_idx")),
                solved=bool(data.get("solved", False)),
                steps=_as_int(data.get("steps")),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                elapsed_s=_as_float(data.get("elapsed_s")),
                error_category=(
                    str(data["error_category"])
                    if data.get("error_category") is not None
                    else None
                ),
                cost_usd=_as_float(data.get("cost_usd")),
                total_tokens=total_tokens,
                config_snapshot=dict(snapshot) if isinstance(snapshot, dict) else None,
                metadata=dict(metadata) if isinstance(metadata, dict) else None,
            )
        )
    records.sort(key=lambda r: (r.task_id, r.run_idx))
    return records


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    q = min(max(q, 0.0), 1.0)
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def _bootstrap_ci(
    records: Sequence[RunRecord], *, n_boot: int, seed: int, alpha: float
) -> tuple[float, float]:
    n = len(records)
    if n == 0:
        return (0.0, 0.0)
    if n_boot <= 0:
        rate = sum(1 for r in records if r.solved) / n
        return (rate, rate)
    # Task-stratified resampling: within each task, draw len(stratum) runs with
    # replacement so between-task difficulty variance is preserved.
    strata: dict[str, list[bool]] = {}
    for record in records:
        strata.setdefault(record.task_id, []).append(bool(record.solved))
    ordered = [(task_id, strata[task_id]) for task_id in sorted(strata)]
    rng = random.Random(seed)
    rates: list[float] = []
    for _ in range(n_boot):
        solved_total = 0
        count_total = 0
        for _, flags in ordered:
            size = len(flags)
            if size == 0:
                continue
            for _ in range(size):
                if rng.choice(flags):
                    solved_total += 1
            count_total += size
        rates.append(solved_total / count_total if count_total else 0.0)
    rates.sort()
    lo = _quantile(rates, alpha / 2.0)
    hi = _quantile(rates, 1.0 - alpha / 2.0)
    lo = min(max(lo, 0.0), 1.0)
    hi = min(max(hi, 0.0), 1.0)
    return (min(lo, hi), max(lo, hi))


def stratified_bootstrap_ci(
    records: Sequence[RunRecord],
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Deterministic task-stratified bootstrap CI on solve rate."""
    return _bootstrap_ci(list(records), n_boot=n_boot, seed=seed, alpha=alpha)


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _cost_adjusted(solve_rate: float, avg_total_tokens: float) -> float:
    """Efficiency score: solve rate normalized by >=1K-token cost unit.

    At equal token cost the score is strictly monotonic in ``solve_rate`` so a
    higher solve rate always ranks strictly higher.
    """
    return solve_rate / max(1.0, avg_total_tokens / 1000.0)


def _group_summary(records: Sequence[RunRecord], *, seed: int = 0) -> dict[str, Any]:
    n = len(records)
    n_solved = sum(1 for r in records if r.solved)
    solve_rate = n_solved / n if n else 0.0
    ci_low, ci_high = _bootstrap_ci(records, n_boot=1000, seed=seed, alpha=0.05)
    totals = [record_total_tokens(r) for r in records]
    avg_total = _mean([float(t) for t in totals])
    total_tokens = sum(totals)
    return {
        "n_runs": n,
        "n_tasks": len({r.task_id for r in records}),
        "n_solved": n_solved,
        "solve_rate": solve_rate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "avg_steps": _mean([float(r.steps) for r in records]),
        "avg_input_tokens": _mean([float(r.input_tokens) for r in records]),
        "avg_output_tokens": _mean([float(r.output_tokens) for r in records]),
        "avg_total_tokens": avg_total,
        "avg_tokens": avg_total,
        "avg_elapsed_s": _mean([float(r.elapsed_s) for r in records]),
        "total_tokens": total_tokens,
        "total_cost_usd": round(sum(float(r.cost_usd) for r in records), 10),
        "verified_success_per_mtok": (
            n_solved / (total_tokens / 1_000_000.0) if total_tokens > 0 else 0.0
        ),
        "cost_adjusted_solve_rate": _cost_adjusted(solve_rate, avg_total),
    }


# ---------------------------------------------------------------------------
# Feature triggers
# ---------------------------------------------------------------------------


def count_feature_triggers(runs_dir: Path | str) -> dict[str, int]:
    """Scan every ``wire.jsonl`` below *runs_dir* for runtime feature markers."""
    counts: dict[str, int] = dict.fromkeys(FEATURE_TRIGGERS, 0)
    root = Path(runs_dir)
    if not root.exists():
        return counts
    for wire_path in sorted(root.rglob("wire.jsonl")):
        try:
            with wire_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line:
                        continue
                    for name, pattern in _COMPILED_TRIGGERS.items():
                        matches = pattern.findall(line)
                        if matches:
                            counts[name] += len(matches)
        except OSError:
            continue
    return counts


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate(
    records: Sequence[RunRecord],
    *,
    runs_dir: Path | str | None = None,
    seed: int = 0,
) -> AggregateReport:
    """Compute the aggregate benchmark report over *records*."""
    record_list = list(records)
    n_runs = len(record_list)
    n_tasks = len({r.task_id for r in record_list})
    n_solved = sum(1 for r in record_list if r.solved)
    solve_rate = n_solved / n_runs if n_runs else 0.0
    ci_low, ci_high = _bootstrap_ci(record_list, n_boot=1000, seed=seed, alpha=0.05)
    totals = [record_total_tokens(r) for r in record_list]
    avg_total = _mean([float(t) for t in totals])
    total_tokens = sum(totals)
    triggers = (
        count_feature_triggers(runs_dir)
        if runs_dir is not None
        else dict.fromkeys(FEATURE_TRIGGERS, 0)
    )
    return AggregateReport(
        n_runs=n_runs,
        n_tasks=n_tasks,
        solve_rate=solve_rate,
        ci_low=ci_low,
        ci_high=ci_high,
        avg_steps=_mean([float(r.steps) for r in record_list]),
        avg_input_tokens=_mean([float(r.input_tokens) for r in record_list]),
        avg_output_tokens=_mean([float(r.output_tokens) for r in record_list]),
        avg_total_tokens=avg_total,
        total_cost_usd=round(sum(float(r.cost_usd) for r in record_list), 10),
        verified_success_per_mtok=(
            n_solved / (total_tokens / 1_000_000.0) if total_tokens > 0 else 0.0
        ),
        cost_adjusted_solve_rate=_cost_adjusted(solve_rate, avg_total),
        feature_triggers=triggers,
        n_solved=n_solved,
        avg_elapsed_s=_mean([float(r.elapsed_s) for r in record_list]),
    )


def compare_groups(
    groups: Mapping[str, Sequence[RunRecord]],
    *,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Compare benchmark groups (profiles / models / ablations)."""
    table: dict[str, dict[str, Any]] = {}
    for name, records in groups.items():
        table[str(name)] = _group_summary(list(records), seed=seed)
    return table


# ---------------------------------------------------------------------------
# Config matrix (feature ablations)
# ---------------------------------------------------------------------------


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (str, int, float)) or value is None:
        return str(value)
    try:
        return orjson.dumps(value, option=orjson.OPT_SORT_KEYS).decode("utf-8")
    except (TypeError, ValueError):
        return str(value)


def config_signature(snapshot: Mapping[str, Any] | None) -> str:
    """Canonical signature for a ``config_snapshot`` mapping."""
    snap = dict(snapshot) if isinstance(snapshot, Mapping) else {}
    parts: list[str] = []
    model = snap.get("model")
    parts.append(f"model={_format_value(model)}" if model not in (None, "") else "model=default")
    overrides = snap.get("loop_control_overrides")
    if isinstance(overrides, Mapping):
        for key in sorted(overrides):
            parts.append(f"loop_control_overrides.{key}={_format_value(overrides[key])}")
    features = snap.get("features")
    if isinstance(features, Mapping):
        for key in sorted(features):
            parts.append(f"features.{key}={_format_value(features[key])}")
    for key in sorted(snap):
        if key in ("model", "loop_control_overrides", "features"):
            continue
        parts.append(f"{key}={_format_value(snap[key])}")
    return "|".join(parts)


def build_config_matrix(records: Sequence[RunRecord]) -> dict[str, dict[str, Any]]:
    """Group records by canonical config signature for feature ablations."""
    grouped: dict[str, list[RunRecord]] = {}
    for record in records:
        signature = config_signature(record.config_snapshot)
        grouped.setdefault(signature, []).append(record)
    matrix: dict[str, dict[str, Any]] = {}
    for signature in sorted(grouped):
        summary = _group_summary(grouped[signature], seed=0)
        summary["signature"] = signature
        matrix[signature] = summary
    return matrix


# ---------------------------------------------------------------------------
# §2.9 analytics: success-at-budget curves + stratification
# ---------------------------------------------------------------------------


def build_budget_curve(
    records: Sequence[RunRecord],
    budgets: Iterable[int],
) -> list[dict[str, Any]]:
    """Success-at-budget curve.

    A run counts as solved-at-budget iff ``record.solved`` and its total token
    usage is <= the ceiling. The denominator is all runs (unsolved and
    over-budget runs count as failures).
    """
    record_list = list(records)
    n_runs = len(record_list)
    tokens = [record_total_tokens(r) for r in record_list]
    curve: list[dict[str, Any]] = []
    for raw_budget in budgets:
        budget = int(raw_budget)
        solved_at = sum(
            1
            for record, used in zip(record_list, tokens)
            if record.solved and used <= budget
        )
        curve.append(
            {
                "budget": budget,
                "solved": solved_at,
                "n_runs": n_runs,
                "solve_rate": (solved_at / n_runs) if n_runs else 0.0,
            }
        )
    return curve


def stratify_records(
    records: Sequence[RunRecord],
    by: str = "difficulty",
) -> dict[str, dict[str, Any]]:
    """Per-stratum solve rate, avg tokens, and verified-success-per-token."""
    if by not in STRATIFICATION_FIELDS:
        raise ValueError(
            f"unknown stratification field {by!r}; expected one of {', '.join(STRATIFICATION_FIELDS)}"
        )
    grouped: dict[str, list[RunRecord]] = {}
    for record in records:
        metadata = record.metadata if isinstance(record.metadata, Mapping) else {}
        raw_value = metadata.get(by)
        key = str(raw_value) if raw_value not in (None, "") else "unknown"
        grouped.setdefault(key, []).append(record)
    result: dict[str, dict[str, Any]] = {}
    for stratum in sorted(grouped):
        stratum_records = grouped[stratum]
        n = len(stratum_records)
        n_solved = sum(1 for r in stratum_records if r.solved)
        tokens = [record_total_tokens(r) for r in stratum_records]
        total_tokens = sum(tokens)
        avg_tokens = (sum(tokens) / n) if n else 0.0
        result[stratum] = {
            "n_runs": n,
            "n_solved": n_solved,
            "solve_rate": (n_solved / n) if n else 0.0,
            "avg_tokens": avg_tokens,
            "avg_total_tokens": avg_tokens,
            "avg_steps": _mean([float(r.steps) for r in stratum_records]),
            "total_tokens": total_tokens,
            "total_cost_usd": round(sum(float(r.cost_usd) for r in stratum_records), 10),
            "verified_success_per_token": (
                n_solved / total_tokens if total_tokens > 0 else 0.0
            ),
            "verified_success_per_mtok": (
                n_solved / (total_tokens / 1_000_000.0) if total_tokens > 0 else 0.0
            ),
        }
    return result
