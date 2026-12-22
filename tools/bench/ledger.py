"""Shared ``token_ledger.jsonl`` aggregation for the benchmark tools."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import orjson

__all__ = [
    "read_token_ledger",
    "summarize_ledger_entries",
]


def summarize_ledger_entries(entries: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize ``token_ledger.jsonl`` entries incl. abandoned retry spend."""
    totals: dict[str, Any] = {
        "entries": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "retry_tokens": 0,
        "failed_tokens": 0,
        "abandoned_retry_tokens": 0,
        "subagent_tokens": 0,
        "compaction_tokens": 0,
        "abandoned_retry_spend_ratio": 0.0,
    }

    def _num(raw: Any) -> float:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return 0.0
        return float(raw)

    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        kind = entry.get("kind")
        if kind not in (None, "llm_call"):
            continue
        input_other = int(_num(entry.get("input_other")))
        cache_read = int(_num(entry.get("input_cache_read")))
        cache_creation = int(_num(entry.get("input_cache_creation")))
        output = int(_num(entry.get("output")))
        reasoning = int(_num(entry.get("reasoning")))
        input_tokens = input_other + cache_read + cache_creation
        total = input_tokens + output
        call_kind = str(entry.get("call_kind") or "main")
        attempt = _num(entry.get("attempt"))
        failed = entry.get("success") is False
        is_retry = call_kind == "retry" or attempt > 1
        totals["entries"] += 1
        totals["input_tokens"] += input_tokens
        totals["output_tokens"] += output
        totals["cache_read_tokens"] += cache_read
        totals["cache_creation_tokens"] += cache_creation
        totals["reasoning_tokens"] += reasoning
        totals["total_tokens"] += total
        if call_kind == "subagent" or entry.get("agent_id") is not None:
            totals["subagent_tokens"] += total
        if call_kind in {"compaction", "async_compaction", "summarizer"}:
            totals["compaction_tokens"] += total
        if is_retry:
            totals["retry_tokens"] += total
        if failed:
            totals["failed_tokens"] += total
        if is_retry or failed:
            totals["abandoned_retry_tokens"] += total
    if totals["total_tokens"] > 0:
        ratio = totals["abandoned_retry_tokens"] / totals["total_tokens"]
        totals["abandoned_retry_spend_ratio"] = min(max(ratio, 0.0), 1.0)
    return totals


def read_token_ledger(path: Path | str) -> dict[str, Any]:
    """Summarize a ``token_ledger.jsonl`` file into total-attempt counters.

    Consumes every ``llm_call`` entry regardless of ``call_kind`` so retries,
    compaction, subagents, reviewers, and abandoned attempts all count toward
    the totals. Returns ``{"entries": 0, ...}`` when the file is missing.
    """
    ledger_path = Path(path)
    if not ledger_path.is_file():
        return summarize_ledger_entries(())
    try:
        raw = ledger_path.read_bytes()
    except OSError:
        return summarize_ledger_entries(())
    entries: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = orjson.loads(line)
        except (orjson.JSONDecodeError, ValueError):
            continue
        if isinstance(data, dict):
            entries.append(data)
    return summarize_ledger_entries(entries)
