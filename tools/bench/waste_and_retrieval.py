"""Retrieval quality metrics and waste detectors (Phase 6 §2.9).

Consumes the per-run artifacts emitted by the agent runtime:

* ``wire.jsonl`` — tool calls / results (both legacy envelope
  ``{"timestamp": ..., "message": {...}}`` and direct ``{"type", "payload"}``
  shapes are accepted).
* ``retrieval_metrics.jsonl`` — Phase 3 per-session retrieval telemetry
  (``retrieval_call`` / ``turn_summary`` records).
* ``token_ledger.jsonl`` — Phase 1 total-attempt spend ledger.

Retrieval quality:
    precision = |files_retrieved ∩ files_edited| / |files_retrieved|
    recall    = |files_edited ∩ files_retrieved| / |files_edited|
    tokens_per_useful_file, duplicate_read_rate, expansion_rounds

Waste detectors:
    * duplicate unchanged reads
    * repeated identical tool errors (> 2 occurrences of the same signature)
    * oversized unfiltered tool outputs (> 16 KB, no truncation marker)
    * whole-file rewrites (> 70 % unchanged lines sent back)
    * unproductive subagents (crashed / errored / no referenced findings)
    * abandoned retry spend ratio (retry / failed-call token share)
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson
import regex as re

__all__ = [
    "ABANDONED_RETRY_RATIO_THRESHOLD",
    "DEFAULT_OVERSIZED_OUTPUT_BYTES",
    "DEFAULT_REPEATED_ERROR_THRESHOLD",
    "DEFAULT_WHOLE_FILE_REWRITE_RATIO",
    "ToolCallRecord",
    "analyze_run",
    "analyze_runs",
    "analyze_wire_events",
    "compute_retrieval_quality",
    "load_jsonl",
    "load_wire_events",
    "main",
    "pair_tool_events",
    "summarize_ledger_entries",
]

DEFAULT_OVERSIZED_OUTPUT_BYTES = 16 * 1024
DEFAULT_REPEATED_ERROR_THRESHOLD = 2  # flag when an identical error occurs > 2 times
DEFAULT_WHOLE_FILE_REWRITE_RATIO = 0.70
ABANDONED_RETRY_RATIO_THRESHOLD = 0.10

READ_TOOL_NAMES = {"read", "readfile", "read_file", "read_text_file"}
WRITE_TOOL_NAMES = {"write", "writefile", "write_file", "create_file"}
EDIT_TOOL_NAMES = {
    "edit",
    "edit_file",
    "str_replace",
    "multiedit",
    "multi_edit",
    "apply_patch",
    "replace",
}
SUBAGENT_TOOL_NAMES = {"subagent", "agent", "task", "spawn_agent", "dispatch_agent", "agent_tool"}

_PATH_KEYS = ("file_path", "path", "file", "filename", "target_file")
_CONTENT_KEYS = ("content", "text", "new_content", "file_text")

_LINE_NO_RE = re.compile(r"^\s*\d+\t")
_WS_RE = re.compile(r"\s+")
_FINDING_PATTERN = re.compile(
    r"[A-Za-z0-9_./\\-]+\.(?:py|js|ts|tsx|jsx|go|rs|java|c|cc|cpp|h|hpp|md|json|yaml|yml|toml|sh|sql|txt)\b"
    r"|:\d+\b"
    r"|\b(?:found|summary|conclusion|verified|implemented|fixed|changed|result|evidence|finding|completed)\b",
    flags=re.IGNORECASE,
)
_TRUNCATION_MARKERS = (
    "truncated",
    "[omitted",
    "omitted ",
    "filtered output",
    "output filtered",
    "compacted output",
)


# ---------------------------------------------------------------------------
# JSONL / wire parsing
# ---------------------------------------------------------------------------


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dict records (skips bad lines)."""
    path = Path(path)
    if not path.is_file():
        return []
    try:
        raw = path.read_bytes()
    except OSError:
        return []
    records: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = orjson.loads(line)
        except orjson.JSONDecodeError:
            continue
        if isinstance(data, dict):
            records.append(data)
    return records


def load_wire_events(wire_path: Path | str) -> list[dict[str, Any]]:
    """Load and normalize wire events from a ``wire.jsonl`` path or run dir."""
    path = Path(wire_path)
    if path.is_dir():
        path = path / "wire.jsonl"
    events: list[dict[str, Any]] = []
    for record in load_jsonl(path):
        if record.get("type") == "metadata" and "message" not in record:
            continue
        message = record.get("message")
        if isinstance(message, Mapping) and "type" in message:
            payload = message.get("payload")
            events.append(
                {
                    "type": str(message.get("type")),
                    "payload": dict(payload) if isinstance(payload, Mapping) else {},
                    "timestamp": record.get("timestamp"),
                }
            )
            continue
        if "type" in record:
            payload = record.get("payload")
            events.append(
                {
                    "type": str(record.get("type")),
                    "payload": dict(payload) if isinstance(payload, Mapping) else {},
                    "timestamp": record.get("timestamp"),
                }
            )
    return events


@dataclass(slots=True)
class ToolCallRecord:
    """Normalized tool call extracted from a ``ToolCall`` wire event."""

    id: str
    name: str
    norm_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""


def _text_of_output(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    if isinstance(output, Mapping):
        text = output.get("text")
        if isinstance(text, str):
            return text
        try:
            return orjson.dumps(output).decode("utf-8")
        except (TypeError, ValueError):
            return str(output)
    if isinstance(output, (list, tuple)):
        parts: list[str] = []
        for item in output:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                else:
                    try:
                        parts.append(orjson.dumps(item).decode("utf-8"))
                    except (TypeError, ValueError):
                        parts.append(str(item))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(parts)
    return str(output)


def _parse_arguments(raw: Any) -> tuple[dict[str, Any], str]:
    if isinstance(raw, Mapping):
        return dict(raw), ""
    if isinstance(raw, str):
        text = raw
        try:
            data = orjson.loads(raw) if raw.strip() else {}
        except orjson.JSONDecodeError:
            data = {}
        return (dict(data) if isinstance(data, Mapping) else {}), text
    return {}, ""


def _extract_call(payload: Mapping[str, Any]) -> ToolCallRecord | None:
    function = payload.get("function")
    name = ""
    raw_args: Any = payload.get("arguments")
    if isinstance(function, Mapping):
        name = str(function.get("name") or "")
        if "arguments" in function:
            raw_args = function.get("arguments")
    if not name:
        name = str(payload.get("name") or payload.get("tool_name") or "")
    if not name:
        return None
    call_id = str(payload.get("id") or payload.get("tool_call_id") or payload.get("call_id") or "")
    arguments, raw_text = _parse_arguments(raw_args)
    return ToolCallRecord(
        id=call_id,
        name=name,
        norm_name=name.strip().lower(),
        arguments=arguments,
        raw_arguments=raw_text,
    )


def _extract_result(payload: Mapping[str, Any]) -> dict[str, Any]:
    return_value = payload.get("return_value")
    rv: Mapping[str, Any] = return_value if isinstance(return_value, Mapping) else payload
    is_error = bool(rv.get("is_error", payload.get("is_error", False)))
    output = _text_of_output(rv.get("output", payload.get("output", "")))
    message_raw = rv.get("message", payload.get("message", ""))
    message = str(message_raw) if message_raw is not None else ""
    call_id = str(payload.get("tool_call_id") or payload.get("id") or "")
    return {
        "tool_call_id": call_id,
        "is_error": is_error,
        "output": output,
        "message": message,
    }


def pair_tool_events(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Pair ``ToolCall`` events with their matching ``ToolResult`` events."""
    pairs: list[dict[str, Any]] = []
    pending: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        event_type = event.get("type")
        payload = event.get("payload")
        if not isinstance(payload, Mapping):
            payload = {}
        if event_type == "ToolCall":
            call = _extract_call(payload)
            if call is None:
                continue
            pair: dict[str, Any] = {"call": call, "result": None}
            pairs.append(pair)
            key = call.id or f"__anon_{len(pairs)}"
            pending.setdefault(key, []).append(pair)
        elif event_type == "ToolResult":
            result = _extract_result(payload)
            key = result["tool_call_id"]
            queue = pending.get(key) if key else None
            if queue:
                pair = queue.pop(0)
                pair["result"] = result
            else:
                pairs.append({"call": None, "result": result})
    return pairs


# ---------------------------------------------------------------------------
# Argument / output helpers
# ---------------------------------------------------------------------------


def _normalize_path(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    text = raw.strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _arg_path(arguments: Mapping[str, Any]) -> str:
    for key in _PATH_KEYS:
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return _normalize_path(value)
    return ""


def _arg_content(arguments: Mapping[str, Any]) -> str | None:
    for key in _CONTENT_KEYS:
        value = arguments.get(key)
        if isinstance(value, str):
            return value
    return None


def _is_expansion_read(arguments: Mapping[str, Any]) -> bool:
    if arguments.get("outline") is True or arguments.get("symbol"):
        return True
    for key in ("line_offset", "offset", "start_line"):
        raw = arguments.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 1:
            return True
    return False


def _strip_line_numbers(text: str) -> str:
    lines = text.splitlines()
    if not lines:
        return text
    numbered = sum(1 for line in lines if _LINE_NO_RE.match(line))
    if numbered and numbered >= max(1, len(lines) // 2):
        return "\n".join(_LINE_NO_RE.sub("", line) for line in lines)
    return text


def _looks_truncated(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _TRUNCATION_MARKERS)


def _unchanged_line_ratio(old: str, new: str) -> float:
    old_lines = [line.strip() for line in old.splitlines() if line.strip()]
    new_lines = [line.strip() for line in new.splitlines() if line.strip()]
    if not old_lines or not new_lines:
        return 0.0
    remaining = Counter(old_lines)
    unchanged = 0
    for line in new_lines:
        if remaining[line] > 0:
            unchanged += 1
            remaining[line] -= 1
    return unchanged / len(new_lines)


def _error_signature(name: str, result: Mapping[str, Any]) -> str:
    raw = str(result.get("message") or "") or str(result.get("output") or "")
    normalized = _WS_RE.sub(" ", raw.strip().lower())[:200]
    return f"{name}|{normalized}"


def _is_error_result(result: Mapping[str, Any]) -> bool:
    if result.get("is_error"):
        return True
    text = str(result.get("message") or "").strip().lower()
    output = str(result.get("output") or "").strip().lower()
    return text.startswith(("error:", "tool call failed")) or output.startswith("error:")


def _subagent_productive(result: Mapping[str, Any] | None) -> bool:
    if result is None:
        return False
    if result.get("is_error"):
        return False
    text = (str(result.get("output") or "") + "\n" + str(result.get("message") or "")).strip()
    if not text or len(text) < 20:
        return False
    if len(text) >= 200:
        return True
    return bool(_FINDING_PATTERN.search(text))


# ---------------------------------------------------------------------------
# Wire detectors
# ---------------------------------------------------------------------------


def analyze_wire_events(
    events: Sequence[Mapping[str, Any]],
    *,
    oversized_threshold: int = DEFAULT_OVERSIZED_OUTPUT_BYTES,
    repeated_error_threshold: int = DEFAULT_REPEATED_ERROR_THRESHOLD,
    whole_file_rewrite_ratio: float = DEFAULT_WHOLE_FILE_REWRITE_RATIO,
) -> dict[str, Any]:
    """Run all wire-level retrieval/waste detectors over normalized events."""
    pairs = pair_tool_events(events)
    reads_seen: set[str] = set()
    read_contents: dict[str, str] = {}
    duplicate_read_files: list[str] = []
    edited_files: list[str] = []
    rewritten_files: list[str] = []
    oversized_tools: list[str] = []
    error_counts: dict[str, int] = {}
    tool_calls_by_name: dict[str, int] = {}
    unproductive_subagent_ids: list[str] = []

    read_calls = 0
    expansion_reads = 0
    duplicate_unchanged_reads = 0
    whole_file_rewrites = 0
    max_unchanged_ratio = 0.0
    oversized_outputs = 0
    max_output_bytes = 0
    subagent_calls = 0
    unproductive_subagents = 0
    total_tool_calls = 0

    for pair in pairs:
        call: ToolCallRecord | None = pair.get("call")
        result: Mapping[str, Any] | None = pair.get("result")
        if result is not None:
            output_text = str(result.get("output") or "")
            message_text = str(result.get("message") or "")
            combined = output_text or message_text
            size = len(
                (output_text + (f"\n{message_text}" if message_text and message_text != output_text else ""))
                .encode("utf-8", errors="replace")
            )
            if size > max_output_bytes:
                max_output_bytes = size
            if size > oversized_threshold and not _looks_truncated(combined):
                oversized_outputs += 1
                call_name = call.norm_name if call is not None else "unknown"
                if call_name not in oversized_tools:
                    oversized_tools.append(call_name)
            if _is_error_result(result):
                call_name = call.norm_name if call is not None else "unknown"
                signature = _error_signature(call_name, result)
                error_counts[signature] = error_counts.get(signature, 0) + 1
        if call is None:
            continue

        total_tool_calls += 1
        name = call.norm_name
        tool_calls_by_name[name] = tool_calls_by_name.get(name, 0) + 1
        arguments = call.arguments
        path = _arg_path(arguments)

        if name in READ_TOOL_NAMES:
            read_calls += 1
            if _is_expansion_read(arguments):
                expansion_reads += 1
            message_lower = str(result.get("message") or "").lower() if result else ""
            cache_hit = (
                "deduplicated read" in message_lower or "unchanged since turn" in message_lower
            )
            if path:
                if path in reads_seen or cache_hit:
                    duplicate_unchanged_reads += 1
                    if path not in duplicate_read_files:
                        duplicate_read_files.append(path)
                reads_seen.add(path)
                if (
                    result is not None
                    and not result.get("is_error")
                    and result.get("output")
                    and not cache_hit
                ):
                    content = _strip_line_numbers(str(result.get("output") or ""))
                    if content.strip():
                        read_contents[path] = content
            elif cache_hit:
                duplicate_unchanged_reads += 1
        elif name in WRITE_TOOL_NAMES:
            content = _arg_content(arguments)
            if path:
                if path not in edited_files:
                    edited_files.append(path)
                old = read_contents.get(path)
                if old is not None and content is not None:
                    ratio = _unchanged_line_ratio(old, content)
                    if ratio > max_unchanged_ratio:
                        max_unchanged_ratio = ratio
                    if ratio > whole_file_rewrite_ratio and content.strip():
                        whole_file_rewrites += 1
                        if path not in rewritten_files:
                            rewritten_files.append(path)
                if content is not None:
                    read_contents[path] = content
                reads_seen.discard(path)
        elif name in EDIT_TOOL_NAMES:
            if path:
                if path not in edited_files:
                    edited_files.append(path)
                reads_seen.discard(path)
                content = _arg_content(arguments)
                if content is not None:
                    read_contents[path] = content
                else:
                    old_string = arguments.get("old_string")
                    new_string = arguments.get("new_string")
                    old = read_contents.get(path)
                    if (
                        old is not None
                        and isinstance(old_string, str)
                        and isinstance(new_string, str)
                        and old_string
                    ):
                        read_contents[path] = old.replace(old_string, new_string, 1)
        elif name in SUBAGENT_TOOL_NAMES:
            subagent_calls += 1
            if not _subagent_productive(result):
                unproductive_subagents += 1
                unproductive_subagent_ids.append(call.id or f"subagent-{subagent_calls}")

    repeated_signatures = {
        signature: count
        for signature, count in error_counts.items()
        if count > repeated_error_threshold
    }
    return {
        "total_tool_calls": total_tool_calls,
        "tool_calls_by_name": dict(sorted(tool_calls_by_name.items())),
        "paired_tool_results": sum(1 for pair in pairs if pair.get("result") is not None),
        "read_calls": read_calls,
        "expansion_reads": expansion_reads,
        "edited_files": edited_files,
        "duplicate_unchanged_reads": duplicate_unchanged_reads,
        "duplicate_read_files": duplicate_read_files,
        "repeated_tool_errors": len(repeated_signatures),
        "repeated_error_calls": sum(repeated_signatures.values()),
        "repeated_error_signatures": dict(sorted(repeated_signatures.items())),
        "error_counts": dict(sorted(error_counts.items())),
        "oversized_outputs": oversized_outputs,
        "oversized_tools": oversized_tools,
        "max_output_bytes": max_output_bytes,
        "whole_file_rewrites": whole_file_rewrites,
        "rewritten_files": rewritten_files,
        "max_unchanged_line_ratio": round(max_unchanged_ratio, 4),
        "subagent_calls": subagent_calls,
        "unproductive_subagents": unproductive_subagents,
        "unproductive_subagent_ids": unproductive_subagent_ids,
    }


# ---------------------------------------------------------------------------
# Retrieval quality
# ---------------------------------------------------------------------------


def compute_retrieval_quality(
    retrieval_records: Sequence[Mapping[str, Any]],
    wire_events: Sequence[Mapping[str, Any]] | None = None,
    *,
    wire_analysis: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute retrieval precision / recall / cost metrics for one run."""
    retrieved: set[str] = set()
    edited: set[str] = set()
    tokens_returned = 0
    bytes_returned = 0
    duplicate_read_saved_tokens = 0
    calls_by_tool: dict[str, int] = {}
    metric_reads = 0
    metric_duplicate_reads = 0
    metric_expansion = 0

    for record in retrieval_records:
        if not isinstance(record, Mapping):
            continue
        record_type = record.get("type")
        if record_type == "turn_summary":
            for raw in record.get("files_retrieved") or []:
                norm = _normalize_path(raw)
                if norm:
                    retrieved.add(norm)
            for raw in record.get("files_subsequently_edited") or []:
                norm = _normalize_path(raw)
                if norm:
                    edited.add(norm)
            continue
        if record_type != "retrieval_call":
            continue
        tool = str(record.get("tool") or "unknown").strip().lower()
        calls_by_tool[tool] = calls_by_tool.get(tool, 0) + 1
        raw_tokens = record.get("tokens_returned")
        raw_bytes = record.get("bytes_returned")
        raw_saved = record.get("duplicate_read_saved_tokens")
        if isinstance(raw_tokens, (int, float)) and not isinstance(raw_tokens, bool):
            tokens_returned += int(raw_tokens)
        if isinstance(raw_bytes, (int, float)) and not isinstance(raw_bytes, bool):
            bytes_returned += int(raw_bytes)
        saved = (
            int(raw_saved)
            if isinstance(raw_saved, (int, float)) and not isinstance(raw_saved, bool)
            else 0
        )
        duplicate_read_saved_tokens += max(0, saved)
        for raw in record.get("files_retrieved") or []:
            norm = _normalize_path(raw)
            if norm:
                retrieved.add(norm)
        for raw in record.get("files_subsequently_edited") or []:
            norm = _normalize_path(raw)
            if norm:
                edited.add(norm)
        extra = record.get("extra") if isinstance(record.get("extra"), Mapping) else {}
        is_expansion = bool(
            extra.get("expansion")
            or extra.get("outline")
            or extra.get("symbol")
            or extra.get("progressive")
        )
        offset = extra.get("offset") or extra.get("line_offset")
        if isinstance(offset, (int, float)) and not isinstance(offset, bool) and offset > 0:
            is_expansion = True
        if tool == "read":
            metric_reads += 1
            if saved > 0:
                metric_duplicate_reads += 1
            if is_expansion:
                metric_expansion += 1
        elif tool in {"code_intel", "outline", "symbol"} or is_expansion:
            metric_expansion += 1

    wire = dict(wire_analysis) if wire_analysis is not None else (
        analyze_wire_events(wire_events) if wire_events else {}
    )
    wire_dup_reads = int(wire.get("duplicate_unchanged_reads", 0) or 0)
    wire_reads = int(wire.get("read_calls", 0) or 0)
    wire_expansion = int(wire.get("expansion_reads", 0) or 0)
    for path in wire.get("edited_files", []) or []:
        norm = _normalize_path(path)
        if norm:
            edited.add(norm)

    useful = retrieved & edited
    precision = (len(useful) / len(retrieved)) if retrieved else 0.0
    recall = (len(useful) / len(edited)) if edited else 0.0
    tokens_per_useful_file = (
        (tokens_returned / len(useful)) if useful and tokens_returned else 0.0
    )
    read_calls = max(metric_reads, wire_reads)
    duplicate_reads = max(metric_duplicate_reads, wire_dup_reads)
    read_calls = max(read_calls, duplicate_reads)
    duplicate_read_rate = (duplicate_reads / read_calls) if read_calls else 0.0
    expansion_rounds = max(metric_expansion, wire_expansion)
    return {
        "files_retrieved": sorted(retrieved),
        "files_edited": sorted(edited),
        "useful_files": sorted(useful),
        "files_retrieved_count": len(retrieved),
        "files_edited_count": len(edited),
        "useful_file_count": len(useful),
        "precision": precision,
        "recall": recall,
        "tokens_returned": tokens_returned,
        "bytes_returned": bytes_returned,
        "tokens_per_useful_file": tokens_per_useful_file,
        "calls_by_tool": dict(sorted(calls_by_tool.items())),
        "read_calls": read_calls,
        "duplicate_reads": duplicate_reads,
        "duplicate_read_saved_tokens": duplicate_read_saved_tokens,
        "duplicate_read_rate": duplicate_read_rate,
        "expansion_rounds": expansion_rounds,
    }


# ---------------------------------------------------------------------------
# Ledger waste (abandoned retry spend)
# ---------------------------------------------------------------------------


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
        "cost_usd": 0.0,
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
        totals["cost_usd"] += _num(entry.get("cost_usd"))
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
    totals["cost_usd"] = round(totals["cost_usd"], 10)
    if totals["total_tokens"] > 0:
        ratio = totals["abandoned_retry_tokens"] / totals["total_tokens"]
        totals["abandoned_retry_spend_ratio"] = min(max(ratio, 0.0), 1.0)
    return totals


# ---------------------------------------------------------------------------
# Run / runs analysis
# ---------------------------------------------------------------------------


def analyze_run(run_dir: Path | str) -> dict[str, Any]:
    """Analyze a single run directory's wire/retrieval/ledger artifacts."""
    root = Path(run_dir)
    wire_events = load_wire_events(root / "wire.jsonl")
    retrieval_records = load_jsonl(root / "retrieval_metrics.jsonl")
    ledger_entries = load_jsonl(root / "token_ledger.jsonl")

    wire_analysis = analyze_wire_events(wire_events)
    retrieval = compute_retrieval_quality(
        retrieval_records, wire_events, wire_analysis=wire_analysis
    )
    ledger = summarize_ledger_entries(ledger_entries)

    waste: dict[str, Any] = {
        "duplicate_unchanged_reads": int(retrieval["duplicate_reads"]),
        "repeated_tool_errors": int(wire_analysis["repeated_tool_errors"]),
        "repeated_tool_error_calls": int(wire_analysis["repeated_error_calls"]),
        "repeated_error_signatures": dict(wire_analysis["repeated_error_signatures"]),
        "oversized_outputs": int(wire_analysis["oversized_outputs"]),
        "oversized_tools": list(wire_analysis["oversized_tools"]),
        "max_output_bytes": int(wire_analysis["max_output_bytes"]),
        "whole_file_rewrites": int(wire_analysis["whole_file_rewrites"]),
        "rewritten_files": list(wire_analysis["rewritten_files"]),
        "max_unchanged_line_ratio": float(wire_analysis["max_unchanged_line_ratio"]),
        "subagent_calls": int(wire_analysis["subagent_calls"]),
        "unproductive_subagents": int(wire_analysis["unproductive_subagents"]),
        "abandoned_retry_spend_ratio": float(ledger["abandoned_retry_spend_ratio"]),
        "abandoned_retry_tokens": int(ledger["abandoned_retry_tokens"]),
    }
    flags: dict[str, bool] = {
        "duplicate_unchanged_reads": waste["duplicate_unchanged_reads"] > 0,
        "repeated_tool_errors": waste["repeated_tool_errors"] > 0,
        "oversized_outputs": waste["oversized_outputs"] > 0,
        "whole_file_rewrites": waste["whole_file_rewrites"] > 0,
        "unproductive_subagents": waste["unproductive_subagents"] > 0,
        "abandoned_retry_spend": (
            waste["abandoned_retry_spend_ratio"] >= ABANDONED_RETRY_RATIO_THRESHOLD
        ),
    }
    has_waste = any(flags.values())
    waste["waste_flags"] = flags
    waste["has_waste"] = has_waste
    return {
        "run_dir": str(root),
        "retrieval": retrieval,
        "waste": waste,
        "waste_flags": flags,
        "has_waste": has_waste,
        "ledger": ledger,
        "wire": {
            "total_tool_calls": wire_analysis["total_tool_calls"],
            "tool_calls_by_name": wire_analysis["tool_calls_by_name"],
            "read_calls": wire_analysis["read_calls"],
            "expansion_reads": wire_analysis["expansion_reads"],
        },
    }


def _discover_run_dirs(root: Path) -> list[Path]:
    markers = ("wire.jsonl", "retrieval_metrics.jsonl", "token_ledger.jsonl", "result.json")
    dirs: set[Path] = set()
    for marker in markers:
        for path in root.rglob(marker):
            dirs.add(path.parent)
    if root.is_dir() and any((root / marker).is_file() for marker in markers):
        dirs.add(root)
    return sorted(dirs)


def analyze_runs(runs_dir: Path | str) -> dict[str, Any]:
    """Analyze every run below *runs_dir* and aggregate retrieval/waste stats."""
    root = Path(runs_dir)
    if not root.exists():
        return {
            "n_runs": 0,
            "runs": [],
            "retrieval": {},
            "waste": {
                "runs_with_waste": 0,
                "waste_rate": 0.0,
                "duplicate_unchanged_reads": 0,
                "repeated_tool_errors": 0,
                "oversized_outputs": 0,
                "whole_file_rewrites": 0,
                "unproductive_subagents": 0,
                "max_abandoned_retry_spend_ratio": 0.0,
                "by_flag": {},
            },
        }
    run_dirs = _discover_run_dirs(root)
    per_run = [analyze_run(run_dir) for run_dir in run_dirs]
    n_runs = len(per_run)

    flag_names = (
        "duplicate_unchanged_reads",
        "repeated_tool_errors",
        "oversized_outputs",
        "whole_file_rewrites",
        "unproductive_subagents",
        "abandoned_retry_spend",
    )
    by_flag = {name: 0 for name in flag_names}
    for run in per_run:
        for name in flag_names:
            if run["waste_flags"].get(name):
                by_flag[name] += 1

    def _mean(values: Sequence[float]) -> float:
        return (sum(values) / len(values)) if values else 0.0

    precisions = [float(r["retrieval"]["precision"]) for r in per_run]
    recalls = [float(r["retrieval"]["recall"]) for r in per_run]
    tokens_per_useful = [float(r["retrieval"]["tokens_per_useful_file"]) for r in per_run]
    duplicate_rates = [float(r["retrieval"]["duplicate_read_rate"]) for r in per_run]
    expansion_rounds = sum(int(r["retrieval"]["expansion_rounds"]) for r in per_run)
    tokens_returned = sum(int(r["retrieval"]["tokens_returned"]) for r in per_run)

    runs_with_waste = sum(1 for r in per_run if r["has_waste"])
    waste_summary = {
        "runs_with_waste": runs_with_waste,
        "waste_rate": (runs_with_waste / n_runs) if n_runs else 0.0,
        "duplicate_unchanged_reads": sum(
            int(r["waste"]["duplicate_unchanged_reads"]) for r in per_run
        ),
        "repeated_tool_errors": sum(int(r["waste"]["repeated_tool_errors"]) for r in per_run),
        "oversized_outputs": sum(int(r["waste"]["oversized_outputs"]) for r in per_run),
        "whole_file_rewrites": sum(int(r["waste"]["whole_file_rewrites"]) for r in per_run),
        "unproductive_subagents": sum(
            int(r["waste"]["unproductive_subagents"]) for r in per_run
        ),
        "max_abandoned_retry_spend_ratio": max(
            (float(r["waste"]["abandoned_retry_spend_ratio"]) for r in per_run), default=0.0
        ),
        "by_flag": by_flag,
    }
    retrieval_summary = {
        "precision": _mean(precisions),
        "recall": _mean(recalls),
        "avg_tokens_per_useful_file": _mean(tokens_per_useful),
        "duplicate_read_rate": _mean(duplicate_rates),
        "expansion_rounds": expansion_rounds,
        "tokens_returned": tokens_returned,
    }
    return {
        "n_runs": n_runs,
        "runs": per_run,
        "retrieval": retrieval_summary,
        "waste": waste_summary,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute retrieval-quality and waste metrics for benchmark runs."
    )
    parser.add_argument("runs_dir", type=Path, help="Directory containing benchmark run outputs")
    parser.add_argument("--output", type=Path, help="Optional JSON output file")
    args = parser.parse_args(argv)
    if not args.runs_dir.exists():
        print(f"runs directory not found: {args.runs_dir}")
        return 2
    summary = analyze_runs(args.runs_dir)
    payload = orjson.dumps(summary, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload + b"\n")
    print(payload.decode("utf-8"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
