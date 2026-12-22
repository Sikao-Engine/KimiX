"""Heuristic + historical task budget forecasting.

``forecast_task_budget`` classifies a task prompt (with optional repo stats and
historical completed-task ledgers under ``<work_dir>/.kimix_cache``) into one
of four tiers — ``trivial``, ``standard``, ``complex``,
``multi_file_refactor`` — and returns P50/P90 token & cost estimates plus
recommended soft/hard budgets.

Historical samples come from ``_task_outcome`` records written by
:meth:`TaskTokenLedger.record_task_outcome` into per-session
``token_ledger.jsonl`` files; when at least three same-tier samples exist the
median / P90 of those samples is used (``basis="historical"``), otherwise the
tier's conservative heuristic table is adjusted by repo size
(``basis="heuristic"``).
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import orjson
import regex as re

from kimi_cli.soul.pricing import ModelPricing, estimate_cost_usd

__all__ = [
    "BudgetForecast",
    "RepoStats",
    "classify_task_complexity",
    "collect_repo_stats",
    "discover_history_ledgers",
    "forecast_task_budget",
]

TaskTier = Literal["trivial", "standard", "complex", "multi_file_refactor"]

#: Base heuristic token estimates (prompt + likely repo exploration + output).
_HEURISTIC_TOKENS: dict[str, tuple[int, int]] = {
    "trivial": (8_000, 20_000),
    "standard": (40_000, 120_000),
    "complex": (120_000, 400_000),
    "multi_file_refactor": (250_000, 800_000),
}

#: Blended USD / 1M tokens used when no model pricing is available.
_FALLBACK_USD_PER_MTOK = 3.0

_TRIVIAL_MARKERS = (
    "typo",
    "what is",
    "explain",
    "rename",
    "one-liner",
    "one line",
    "simple question",
    "how do i",
    "list files",
    "what does",
    "show me",
)
_REFACTOR_MARKERS = (
    "refactor",
    "migrate",
    "across the repo",
    "across all",
    "all files",
    "entire codebase",
    "whole codebase",
    "redesign",
    "split into modules",
    "multi-file",
    "multi file",
    "rename across",
)
_COMPLEX_MARKERS = (
    "implement",
    "integrate",
    "architecture",
    "build a",
    "add support",
    "debug",
    "investigate",
    "design",
    "optimize",
    "end-to-end",
    "feature",
    "fix the bug",
    "write tests",
)

_FILE_MENTION_RE = re.compile(
    r"(?:[A-Za-z]:)?[\w./\\-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|kt|c|cc|cpp|h|hpp|cs|rb|php|swift|md|json|toml|yaml|yml|sql|sh|ps1)\b"
)


@dataclass(frozen=True, slots=True)
class RepoStats:
    """Lightweight repository size signals for budget forecasting."""

    file_count: int = 0
    total_bytes: int = 0
    total_lines: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "total_lines": self.total_lines,
        }


@dataclass(frozen=True, slots=True)
class BudgetForecast:
    """Estimated task token/cost budget."""

    tier: str
    estimated_tokens_p50: int
    estimated_tokens_p90: int
    estimated_cost_usd_p50: float
    recommended_soft_budget: int
    recommended_hard_budget: int
    basis: Literal["historical", "heuristic"] = "heuristic"
    estimated_cost_usd_p90: float = 0.0
    sample_count: int = 0
    repo_stats: RepoStats | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "estimated_tokens_p50": self.estimated_tokens_p50,
            "estimated_tokens_p90": self.estimated_tokens_p90,
            "estimated_cost_usd_p50": self.estimated_cost_usd_p50,
            "estimated_cost_usd_p90": self.estimated_cost_usd_p90,
            "recommended_soft_budget": self.recommended_soft_budget,
            "recommended_hard_budget": self.recommended_hard_budget,
            "basis": self.basis,
            "sample_count": self.sample_count,
            "repo_stats": self.repo_stats.to_dict() if self.repo_stats is not None else None,
        }


# ---------------------------------------------------------------------------
# Repo stats
# ---------------------------------------------------------------------------

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".kimix_cache",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        "bench_runs",
    }
)
_MAX_SCAN_FILES = 20_000
_MAX_STAT_BYTES = 2_000_000


def collect_repo_stats(work_dir: str | Path | Any | None = None, *, max_files: int = _MAX_SCAN_FILES) -> RepoStats:
    """Walk *work_dir* (bounded) and count files / bytes / lines."""
    root = Path(str(work_dir)) if work_dir is not None else Path.cwd()
    if not root.is_dir():
        return RepoStats()
    file_count = 0
    total_bytes = 0
    total_lines = 0
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _IGNORED_DIRS]
            for filename in filenames:
                if file_count >= max_files:
                    break
                path = Path(dirpath) / filename
                try:
                    stat = path.stat()
                    size = int(stat.st_size)
                except OSError:
                    continue
                file_count += 1
                total_bytes += size
                if size <= _MAX_STAT_BYTES and filename.rsplit(".", 1)[-1].lower() in {
                    "py",
                    "ts",
                    "tsx",
                    "js",
                    "jsx",
                    "go",
                    "rs",
                    "java",
                    "kt",
                    "c",
                    "cc",
                    "cpp",
                    "h",
                    "hpp",
                    "cs",
                    "rb",
                    "php",
                    "swift",
                    "md",
                    "json",
                    "toml",
                    "yaml",
                    "yml",
                    "sql",
                    "sh",
                    "ps1",
                    "html",
                    "css",
                }:
                    try:
                        data = path.read_bytes()
                        total_lines += data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
                    except OSError:
                        pass
            if file_count >= max_files:
                break
    except OSError:
        pass
    return RepoStats(file_count=file_count, total_bytes=total_bytes, total_lines=total_lines)


# ---------------------------------------------------------------------------
# Tier classification
# ---------------------------------------------------------------------------


def classify_task_complexity(
    prompt: str, repo_stats: RepoStats | None = None
) -> TaskTier:
    """Heuristically classify a task prompt into a budget tier."""
    text = (prompt or "").strip().lower()
    if not text:
        return "standard"
    score = 0
    length = len(text)
    if length < 120:
        score -= 1
    elif length > 500:
        score += 1
    if length > 1500:
        score += 1
    if any(marker in text for marker in _TRIVIAL_MARKERS):
        score -= 2
    refactor_hits = sum(1 for marker in _REFACTOR_MARKERS if marker in text)
    if refactor_hits:
        score += 2 * min(refactor_hits, 3)
    if any(marker in text for marker in _COMPLEX_MARKERS):
        score += 1
    mentioned = {m.lower() for m in _FILE_MENTION_RE.findall(prompt or "")}
    if len(mentioned) >= 3:
        score += 2
    elif len(mentioned) == 2:
        score += 1
    if repo_stats is not None:
        if repo_stats.file_count > 500:
            score += 1
        if repo_stats.file_count > 2000:
            score += 1
    if score >= 4:
        return "multi_file_refactor"
    if score >= 2:
        return "complex"
    if score <= -1:
        return "trivial"
    return "standard"


# ---------------------------------------------------------------------------
# Historical ledgers
# ---------------------------------------------------------------------------


def discover_history_ledgers(
    work_dir: str | Path | Any, *, limit: int = 300
) -> list[Path]:
    """Discover ``token_ledger.jsonl`` files under ``<work_dir>/.kimix_cache``."""
    root = Path(str(work_dir)) / ".kimix_cache"
    if not root.is_dir():
        return []
    found: list[Path] = []
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in {"tmp", "node_modules"}]
            if "token_ledger.jsonl" in filenames:
                found.append(Path(dirpath) / "token_ledger.jsonl")
                if len(found) >= limit:
                    break
    except OSError:
        pass
    # Newest first keeps a bounded scan focused on recent task behaviour.
    def _mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    found.sort(key=_mtime, reverse=True)
    return found[:limit]


def _historical_samples(
    history_ledgers: Iterable[str | Path], tier: str
) -> list[tuple[int, float]]:
    samples: list[tuple[int, float]] = []
    for ledger_path in history_ledgers:
        try:
            path = Path(ledger_path)
            if not path.is_file():
                continue
            raw = path.read_bytes()
        except OSError:
            continue
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                data = orjson.loads(line)
            except (orjson.JSONDecodeError, ValueError):
                continue
            if not isinstance(data, dict) or data.get("kind") != "_task_outcome":
                continue
            record_tier = data.get("task_tier")
            if record_tier is not None and record_tier != tier:
                continue
            totals = data.get("totals")
            if not isinstance(totals, dict):
                continue
            tokens = totals.get("total_tokens")
            cost = totals.get("total_cost_usd", 0.0)
            try:
                tokens_int = int(tokens or 0)
                cost_float = float(cost or 0.0)
            except (TypeError, ValueError):
                continue
            if tokens_int <= 0:
                continue
            samples.append((tokens_int, max(cost_float, 0.0)))
    return samples


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    index = max(0, min(len(sorted_values) - 1, math.ceil(quantile * len(sorted_values)) - 1))
    return float(sorted_values[index])


def _median(sorted_values: Sequence[float]) -> float:
    if not sorted_values:
        return 0.0
    n = len(sorted_values)
    mid = n // 2
    if n % 2:
        return float(sorted_values[mid])
    return (float(sorted_values[mid - 1]) + float(sorted_values[mid])) / 2.0


def _round_up(value: float, step: int = 1_000) -> int:
    if value <= 0:
        return 0
    return int(math.ceil(value / step) * step)


def _heuristic_cost(
    tokens: int,
    *,
    model: str | None,
    pricing_overrides: dict[str, ModelPricing] | None,
) -> tuple[float, bool]:
    if not model:
        return round(tokens / 1_000_000 * _FALLBACK_USD_PER_MTOK, 6), False
    # Assume a blended 70% input / 30% output token mix.
    input_tokens = int(tokens * 0.7)
    output_tokens = max(0, int(tokens) - input_tokens)
    cost, known = estimate_cost_usd(
        model,
        input_other=input_tokens,
        output=output_tokens,
        overrides=pricing_overrides,
    )
    if not known:
        cost = tokens / 1_000_000 * _FALLBACK_USD_PER_MTOK
    return round(cost, 6), known


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------


def forecast_task_budget(
    prompt: str,
    repo_stats: RepoStats | None = None,
    history_ledgers: Sequence[str | Path] | None = None,
    *,
    work_dir: str | Path | Any | None = None,
    model: str | None = None,
    pricing_overrides: dict[str, ModelPricing] | None = None,
) -> BudgetForecast:
    """Forecast the token/cost budget for *prompt*.

    Args:
        prompt: The user task prompt.
        repo_stats: Optional repository size stats (collected when *work_dir*
            is given and *repo_stats* is omitted? No — callers pass it
            explicitly; omitted stats simply skip the repo-size adjustment).
        history_ledgers: Explicit list of ``token_ledger.jsonl`` paths. When
            omitted and *work_dir* is given, ledgers are discovered under
            ``<work_dir>/.kimix_cache``.
        work_dir: Working directory used for historical ledger discovery.
        model: Optional model name for cost estimation.
        pricing_overrides: Optional pricing overrides for cost estimation.
    """
    tier = classify_task_complexity(prompt, repo_stats)
    if history_ledgers is None and work_dir is not None:
        history_ledgers = discover_history_ledgers(work_dir)
    samples = (
        _historical_samples(history_ledgers, tier)
        if history_ledgers is not None
        else []
    )

    if len(samples) >= 3:
        token_values = sorted(s[0] for s in samples)
        cost_values = sorted(s[1] for s in samples)
        p50_tokens = int(round(_median(token_values)))
        p90_tokens = int(round(_percentile(token_values, 0.9)))
        p50_cost = round(_median(cost_values), 6)
        p90_cost = round(_percentile(cost_values, 0.9), 6)
        # If historical cost is all zero (unknown pricing), fall back to the
        # model-based estimate for the historical token counts.
        known_costs = any(c > 0 for c in cost_values)
        if not known_costs:
            p50_cost, _ = _heuristic_cost(
                p50_tokens, model=model, pricing_overrides=pricing_overrides
            )
            p90_cost, _ = _heuristic_cost(
                p90_tokens, model=model, pricing_overrides=pricing_overrides
            )
        basis: Literal["historical", "heuristic"] = "historical"
        sample_count = len(samples)
    else:
        base_p50, base_p90 = _HEURISTIC_TOKENS[tier]
        factor = 1.0
        if repo_stats is not None:
            if repo_stats.file_count > 500:
                factor *= 1.3
            if repo_stats.file_count > 2_000:
                factor *= 1.25
            if repo_stats.total_bytes > 5_000_000:
                factor *= 1.15
            if repo_stats.total_bytes > 50_000_000:
                factor *= 1.2
        p50_tokens = int(round(base_p50 * factor))
        p90_tokens = int(round(base_p90 * factor))
        p50_cost, _ = _heuristic_cost(
            p50_tokens, model=model, pricing_overrides=pricing_overrides
        )
        p90_cost, _ = _heuristic_cost(
            p90_tokens, model=model, pricing_overrides=pricing_overrides
        )
        basis = "heuristic"
        sample_count = len(samples)

    p50_tokens = max(1_000, p50_tokens)
    p90_tokens = max(p50_tokens, p90_tokens)
    soft_budget = _round_up(p50_tokens)
    hard_budget = _round_up(max(p90_tokens, p50_tokens * 1.25))
    return BudgetForecast(
        tier=tier,
        estimated_tokens_p50=p50_tokens,
        estimated_tokens_p90=p90_tokens,
        estimated_cost_usd_p50=float(p50_cost),
        estimated_cost_usd_p90=float(p90_cost),
        recommended_soft_budget=soft_budget,
        recommended_hard_budget=hard_budget,
        basis=basis,
        sample_count=sample_count,
        repo_stats=repo_stats,
    )
