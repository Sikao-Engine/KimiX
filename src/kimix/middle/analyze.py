"""Traffic analyzer for the middle-end (agent research instrumentation).

The analyzer is deliberately *passive*: it observes the OpenAI chat-completions
traffic that flows through the middle-end and never changes routing, request
translation or response translation.  Every hook is failure-isolated by the
caller so an analyzer bug can never break the relay.
"""

from __future__ import annotations

import logging
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson
import regex as re
import xxhash

from .stream_log import SessionStreamLogger
from .translate import is_emitted_chunk, reported_reasoning_tokens

logger = logging.getLogger("kimix.middle.analyze")

ANALYZE_SCHEMA = 1
ANALYZE_FORMATS = ("json", "markdown", "auto")

TOKEN_CATEGORIES = (
    "system",
    "user",
    "assistant_text",
    "reasoning",
    "tool_arguments",
    "tool_result",
    "tool_definitions",
    "other",
)

_REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")
_SYSTEM_WRAP_RE = re.compile(r"(?is)^\s*<system>\s*(.*?)\s*</system>\s*$")
_SYSTEM_ERROR_RE = re.compile(r"(?is)<system>\s*ERROR:")
_TRAILING_EXIT_CODE_RE = re.compile(r"Exit code:\s*(-?\d+)")

try:  # light import: stdlib + orjson + native_loader
    from kimi_cli.utils.io import atomic_write_bytes
except Exception:  # pragma: no cover - defensive fallback for partial envs
    def atomic_write_bytes(path: Path, data: bytes, *, preserve_mode: bool = True) -> None:
        path = Path(path)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)


# ── token estimation ────────────────────────────────────────────────────────


def estimate_tokens(text: str) -> int:
    """Language-aware character heuristic compatible with KimiX token estimates.

    - ASCII / English: ~4 chars per token
    - CJK-dominant text: ~1 token per character
    - Mixed / code: ~3.5 chars per token
    """
    if not text:
        return 0
    if text.isascii():
        return max(1, (len(text) + 3) // 4)
    sample = text[:2000]
    non_ascii = 0
    for ch in sample:
        if ord(ch) >= 0x2E80:
            non_ascii += 1
    ratio = non_ascii / len(sample)
    if ratio >= 0.15:
        return max(1, len(text))
    if ratio == 0:
        return max(1, (len(text) + 3) // 4)
    return max(1, int(len(text) / 3.5))


# ── message / content helpers ───────────────────────────────────────────────


def flatten_content(value: Any) -> str:
    """Flatten an OpenAI message content field (string or content-part list)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                    continue
                for key in ("content", *_REASONING_KEYS):
                    nested = item.get(key)
                    if isinstance(nested, str):
                        parts.append(nested)
                        break
        return "\n".join(part for part in parts if part)
    if isinstance(value, dict):
        for key in ("text", "content", *_REASONING_KEYS):
            nested = value.get(key)
            if isinstance(nested, str):
                return nested
        return ""
    return str(value)


def reasoning_text(message: object) -> str:
    """Extract reasoning/thinking text from an assistant message."""
    if not isinstance(message, dict):
        return ""
    for key in _REASONING_KEYS:
        value = message.get(key)
        if value is None:
            continue
        text = flatten_content(value)
        if text:
            return text
    details = message.get("reasoning_details")
    if isinstance(details, list):
        parts: list[str] = []
        for item in details:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                for key in ("text", "content", "summary"):
                    value = item.get(key)
                    if isinstance(value, str):
                        parts.append(value)
                        break
        return "".join(parts)
    return ""


def extract_tool_calls(message: object) -> list[dict[str, str]]:
    """Return normalized ``{index, id, name, arguments}`` for an assistant message."""
    if not isinstance(message, dict):
        return []
    raw_calls = message.get("tool_calls")
    if not isinstance(raw_calls, list):
        return []
    result: list[dict[str, str]] = []
    for index, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            continue
        call_id = item.get("id")
        function = item.get("function")
        if not isinstance(function, dict):
            function = {}
        name = function.get("name") or item.get("name") or ""
        arguments = function.get("arguments")
        if arguments is None:
            arguments = item.get("arguments")
        if isinstance(arguments, str):
            arguments_text = arguments
        elif arguments is None:
            arguments_text = ""
        else:
            try:
                arguments_text = orjson.dumps(arguments).decode("utf-8")
            except Exception:
                arguments_text = str(arguments)
        result.append(
            {
                "index": str(index),
                "id": call_id if isinstance(call_id, str) else "",
                "name": name if isinstance(name, str) else "",
                "arguments": arguments_text,
            }
        )
    return result


def message_fingerprint(message: object) -> str:
    """Fingerprint a message, ignoring reasoning echo policy differences."""
    if not isinstance(message, dict):
        return ""
    role = message.get("role")
    tool_call_id = message.get("tool_call_id")
    name = message.get("name")
    calls = [
        [call["id"], call["name"], call["arguments"]]
        for call in extract_tool_calls(message)
    ]
    payload = [
        role if isinstance(role, str) else "",
        flatten_content(message.get("content")),
        tool_call_id if isinstance(tool_call_id, str) else "",
        name if isinstance(name, str) else "",
        calls,
    ]
    return xxhash.xxh3_64(orjson.dumps(payload)).hexdigest()


def _profile_cache_key(message: object) -> str:
    if not isinstance(message, dict):
        return ""
    role = message.get("role")
    tool_call_id = message.get("tool_call_id")
    name = message.get("name")
    calls = [
        [call["id"], call["name"], call["arguments"]]
        for call in extract_tool_calls(message)
    ]
    payload = [
        role if isinstance(role, str) else "",
        flatten_content(message.get("content")),
        reasoning_text(message),
        tool_call_id if isinstance(tool_call_id, str) else "",
        name if isinstance(name, str) else "",
        calls,
    ]
    return xxhash.xxh3_64(orjson.dumps(payload)).hexdigest()


def message_token_profile(message: object) -> dict[str, int]:
    """Estimate tokens in *message* split by semantic category."""
    counts = {category: 0 for category in TOKEN_CATEGORIES}
    if not isinstance(message, dict):
        return counts
    role = message.get("role")
    if role in ("system", "developer"):
        counts["system"] = estimate_tokens(flatten_content(message.get("content")))
    elif role == "user":
        counts["user"] = estimate_tokens(flatten_content(message.get("content")))
    elif role == "assistant":
        counts["assistant_text"] = estimate_tokens(flatten_content(message.get("content")))
        counts["reasoning"] = estimate_tokens(reasoning_text(message))
        counts["tool_arguments"] = sum(
            estimate_tokens(call["arguments"]) for call in extract_tool_calls(message)
        )
    elif role in ("tool", "function"):
        counts["tool_result"] = estimate_tokens(flatten_content(message.get("content")))
    else:
        counts["other"] = estimate_tokens(flatten_content(message.get("content")))
    return counts


def _primary_kind(profile: dict[str, int]) -> str:
    for category in TOKEN_CATEGORIES:
        if profile.get(category, 0) > 0:
            return category
    return "empty"


def _category_total(profile: dict[str, int]) -> int:
    return sum(int(value) for value in profile.values())


# ── tool schema validation / result classification ──────────────────────────


def build_tool_index(tools: Any) -> dict[str, dict[str, Any]]:
    """Index declared tool schemas by name."""
    index: dict[str, dict[str, Any]] = {}
    if not isinstance(tools, list):
        return index
    for item in tools:
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        if not isinstance(function, dict):
            function = item if isinstance(item.get("name"), str) else None
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        parameters = function.get("parameters")
        index[name] = parameters if isinstance(parameters, dict) else {}
    return index


def _type_matches(value: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return any(_type_matches(value, item) for item in expected)
    if not isinstance(expected, str):
        return True
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "null":
        return value is None
    return True


def validate_tool_call(
    name: str, arguments_text: str, tool_index: dict[str, dict[str, Any]]
) -> tuple[bool, str | None]:
    """Validate a tool call against the request's declared tool schemas.

    Returns ``(ok, error_code)``.  ``error_code`` is a stable snake_case tag
    suitable for aggregation across sessions.
    """
    schema: dict[str, Any] | None = None
    if tool_index:
        if name not in tool_index:
            return False, "unknown_tool"
        schema = tool_index[name]
    raw = (arguments_text or "").strip()
    if raw == "":
        arguments: Any = {}
    else:
        try:
            arguments = orjson.loads(raw)
        except Exception:
            return False, "invalid_json"
    if not isinstance(arguments, dict):
        return False, "arguments_not_object"
    if schema is not None:
        required = schema.get("required")
        if isinstance(required, list):
            for key in required:
                if isinstance(key, str) and key not in arguments:
                    return False, "missing_required_argument"
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for key, value in arguments.items():
                prop = properties.get(key)
                if not isinstance(prop, dict):
                    continue
                if "type" in prop and not _type_matches(value, prop.get("type")):
                    return False, "invalid_argument_type"
                enum = prop.get("enum")
                if isinstance(enum, list) and value not in enum:
                    return False, "invalid_enum_value"
    return True, None


def detect_tool_result_error(text: str) -> str | None:
    """Classify a tool result as an error, returning a stable kind or ``None``."""
    if not text:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    candidates = [stripped]
    match = _SYSTEM_WRAP_RE.match(stripped)
    if match:
        inner = match.group(1).strip()
        if inner:
            candidates.append(inner)
    for candidate in candidates:
        if candidate[:6].upper() == "ERROR:":
            return "tool_error_marker"
    if _SYSTEM_ERROR_RE.search(text):
        return "tool_error_marker"
    _last_line = stripped.rsplit("\n", 1)[-1].strip()
    _m_exit = _TRAILING_EXIT_CODE_RE.fullmatch(_last_line)
    if _m_exit and int(_m_exit.group(1)) != 0:
        return "tool_error_exit_code"
    try:
        payload = orjson.loads(stripped)
    except Exception:
        payload = None
    if isinstance(payload, dict):
        if (
            payload.get("is_error") is True
            or payload.get("ok") is False
            or payload.get("success") is False
        ):
            return "tool_error_result"
        exit_code = payload.get("exit_code", payload.get("returncode"))
        if isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0:
            return "tool_error_exit_code"
    if stripped.startswith("Traceback (most recent call last)"):
        return "tool_error_traceback"
    return None


# ── usage helpers ───────────────────────────────────────────────────────────


def _to_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return 0
    return 0


def normalize_usage(usage: Any) -> dict[str, int] | None:
    """Normalize an OpenAI usage payload; returns ``None`` when absent."""
    if not isinstance(usage, dict) or not usage:
        return None
    prompt_tokens = _to_int(usage.get("prompt_tokens"))
    completion_tokens = _to_int(usage.get("completion_tokens"))
    total_raw = usage.get("total_tokens")
    total_tokens = _to_int(total_raw) if total_raw is not None else prompt_tokens + completion_tokens
    cached_tokens = 0
    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, dict) and "cached_tokens" in prompt_details:
        cached_tokens = _to_int(prompt_details.get("cached_tokens"))
    elif usage.get("cached_tokens") is not None:
        cached_tokens = _to_int(usage.get("cached_tokens"))
    counters = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
    }
    reasoning = reported_reasoning_tokens(usage)
    if reasoning is not None and reasoning <= completion_tokens:
        counters["reasoning_tokens"] = reasoning
    return counters


def extract_response_message(payload: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Extract ``(message, finish_reason)`` from a chat completion payload."""
    if not isinstance(payload, dict):
        return None, None
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None, None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None, None
    message = choice.get("message")
    finish_reason = choice.get("finish_reason")
    return (
        message if isinstance(message, dict) else None,
        finish_reason if isinstance(finish_reason, str) else None,
    )


# ── streaming accumulator ───────────────────────────────────────────────────


class StreamAccumulator:
    """Reassemble an assistant message from translated stream chunks."""

    def __init__(self) -> None:
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None

    def feed(self, chunk: Any) -> None:
        if not isinstance(chunk, dict):
            return
        usage = chunk.get("usage")
        if isinstance(usage, dict) and usage:
            self.usage = usage
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            return
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            finish = choice.get("finish_reason")
            if isinstance(finish, str) and finish:
                self.finish_reason = finish
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            content = delta.get("content")
            if isinstance(content, str) and content:
                self.content_parts.append(content)
            elif isinstance(content, list):
                flattened = flatten_content(content)
                if flattened:
                    self.content_parts.append(flattened)
            for key in _REASONING_KEYS:
                reasoning = delta.get(key)
                if isinstance(reasoning, str) and reasoning:
                    self.reasoning_parts.append(reasoning)
                    break
                if isinstance(reasoning, list):
                    flattened = flatten_content(reasoning)
                    if flattened:
                        self.reasoning_parts.append(flattened)
                        break
            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list):
                self._feed_tool_calls(tool_calls)

    def _feed_tool_calls(self, tool_calls: list[Any]) -> None:
        for position, item in enumerate(tool_calls):
            if not isinstance(item, dict):
                continue
            raw_index = item.get("index")
            index = (
                raw_index
                if isinstance(raw_index, int) and not isinstance(raw_index, bool)
                else position
            )
            entry = self.tool_calls.setdefault(
                index, {"id": "", "name": "", "arguments_parts": []}
            )
            call_id = item.get("id")
            if isinstance(call_id, str) and call_id and not entry["id"]:
                entry["id"] = call_id
            function = item.get("function")
            if not isinstance(function, dict):
                function = {}
            name = function.get("name")
            if isinstance(name, str) and name and not entry["name"]:
                entry["name"] = name
            arguments = function.get("arguments")
            if isinstance(arguments, str) and arguments:
                entry["arguments_parts"].append(arguments)
            elif isinstance(arguments, dict):
                try:
                    entry["arguments_parts"].append(orjson.dumps(arguments).decode("utf-8"))
                except Exception:
                    pass

    def build_message(self) -> dict[str, Any]:
        content = "".join(self.content_parts)
        message: dict[str, Any] = {
            "role": "assistant",
            "content": content if content else None,
        }
        reasoning = "".join(self.reasoning_parts)
        if reasoning:
            message["reasoning_content"] = reasoning
        tool_calls: list[dict[str, Any]] = []
        for index in sorted(self.tool_calls):
            entry = self.tool_calls[index]
            tool_calls.append(
                {
                    "id": entry["id"] or f"call_{index}",
                    "type": "function",
                    "function": {
                        "name": entry["name"],
                        "arguments": "".join(entry["arguments_parts"]),
                    },
                }
            )
        if tool_calls:
            message["tool_calls"] = tool_calls
        return message


# ── analyzer state ──────────────────────────────────────────────────────────


def _new_tool_stats() -> dict[str, Any]:
    return {
        "calls": 0,
        "completed": 0,
        "success": 0,
        "failure": 0,
        "failure_causes": {"tool_error": 0, "llm_schema_error": 0},
        "schema_errors": {},
        "result_error_kinds": {},
        "argument_tokens_estimated": 0,
        "result_tokens_estimated": 0,
    }


def _token_counts() -> Counter[str]:
    return Counter(dict.fromkeys(TOKEN_CATEGORIES, 0))


@dataclass
class _TokenTotals:
    """Use the same counting rules for the whole run and each session."""

    unique: Counter[str] = field(default_factory=_token_counts)
    context: Counter[str] = field(default_factory=_token_counts)
    output: Counter[str] = field(default_factory=_token_counts)
    usage: Counter[str] = field(
        default_factory=lambda: Counter(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            cached_tokens=0,
            reasoning_tokens=0,
        )
    )
    responses_with_usage: int = 0
    responses_with_reasoning_usage: int = 0
    usage_latency_ms: int = 0

    def add_response(
        self, profile: dict[str, int], usage: dict[str, int] | None, latency_ms: int
    ) -> None:
        self.output.update(profile)
        self.unique.update(profile)
        if usage is not None:
            self.usage.update(usage)
            self.responses_with_usage += 1
            if "reasoning_tokens" in usage:
                self.responses_with_reasoning_usage += 1
            self.usage_latency_ms += latency_ms

    def report(self) -> dict[str, Any]:
        return {
            "upstream_usage": dict(self.usage),
            "responses_with_usage": self.responses_with_usage,
            "responses_with_reasoning_usage": self.responses_with_reasoning_usage,
            "cached_prompt_fraction": (
                round(self.usage["cached_tokens"] / self.usage["prompt_tokens"], 4)
                if self.usage["prompt_tokens"]
                else None
            ),
            "completion_tokens_per_second": (
                round(1000 * self.usage["completion_tokens"] / self.usage_latency_ms, 2)
                if self.usage_latency_ms
                else None
            ),
            "estimated": {
                "unique_conversation": dict(self.unique),
                "unique_conversation_total": self.unique.total(),
                "context_total": dict(self.context),
                "context_total_tokens": self.context.total(),
                "output_total": dict(self.output),
                "output_total_tokens": self.output.total(),
            },
        }


@dataclass
class _Timing:
    count: int = 0
    total: int = 0
    minimum: int | None = None
    maximum: int | None = None
    slowest_request: int | None = None

    def observe(self, ms: int, index: int) -> None:
        self.count += 1
        self.total += ms
        if self.minimum is None or ms < self.minimum:
            self.minimum = ms
        if self.maximum is None or ms > self.maximum:
            self.maximum = ms
            self.slowest_request = index

    def report(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "total": self.total,
            "min": self.minimum,
            "avg": round(self.total / self.count, 2) if self.count else None,
            "max": self.maximum,
            "slowest_request_index": self.slowest_request,
        }


@dataclass
class _SessionState:
    session_id: str
    first_seen: float
    last_seen: float
    requests: int = 0
    stream_requests: int = 0
    failed_requests: int = 0
    fallback_successes: int = 0
    models: Counter[str] = field(default_factory=Counter)
    providers_used: Counter[str] = field(default_factory=Counter)
    error_providers: Counter[str] = field(default_factory=Counter)
    finish_reasons: Counter[str] = field(default_factory=Counter)
    error_kinds: Counter[str] = field(default_factory=Counter)
    error_statuses: Counter[str] = field(default_factory=Counter)
    latency_ms: _Timing = field(default_factory=_Timing)
    first_output_ms: _Timing = field(default_factory=_Timing)
    tokens: _TokenTotals = field(default_factory=_TokenTotals)
    first_context: int = 0
    peak_context: int = 0
    last_context: int = 0
    history_rewrites: int = 0
    user_messages: int = 0
    agent_loops: int = 0
    tool_call_rounds: int = 0
    tools: dict[str, dict[str, Any]] = field(default_factory=lambda: defaultdict(_new_tool_stats))
    orphan_tool_results: int = 0
    reasoning_blocks: int = 0
    history: list[str] = field(default_factory=list)
    seen_fps: set[str] = field(default_factory=set)
    synthesized: set[str] = field(default_factory=set)
    pending_calls: dict[str, dict[str, Any]] = field(default_factory=dict)
    tool_sigs: set[str] = field(default_factory=set)


@dataclass
class _RequestRecord:
    index: int
    request_id: str
    timestamp: float
    started_monotonic: float
    model: str
    stream: bool
    session_id: str
    status: str = "pending"
    provider: str | None = None
    error_kind: str | None = None
    error_status: int | None = None
    finish_reason: str | None = None
    usage: dict[str, int] | None = None
    latency_ms: int | None = None
    first_output_ms: int | None = None
    reasoning_blocks: int = 0
    estimated_input: dict[str, int] = field(default_factory=dict)
    estimated_output: dict[str, int] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    new_messages: list[dict[str, Any]] = field(default_factory=list)
    new_messages_truncated: bool = False
    attempts: int = 0
    tool_index: dict[str, dict[str, Any]] = field(default_factory=dict)


class MiddleAnalyzer:
    """Accumulates agent-research metrics from observed middle-end traffic."""

    def __init__(
        self,
        *,
        output_path: Path | None = None,
        format: str = "json",
        max_requests: int = 200,
        config_hash: str = "",
        max_new_messages: int = 50,
        stream_log_dir: Path | str | None = None,
    ) -> None:
        self.stream_logger = SessionStreamLogger(stream_log_dir) if stream_log_dir is not None else None
        self.output_path = Path(output_path) if output_path is not None else None
        self.format = format if format in ("json", "markdown") else "json"
        self.max_requests = max(1, int(max_requests))
        self.max_new_messages = max(1, int(max_new_messages))
        self.config_hash = config_hash
        self.started_at = time.time()
        self.updated_at = self.started_at

        self.requests: list[_RequestRecord] = []
        self.sessions: dict[str, _SessionState] = {}
        self.tools: dict[str, dict[str, Any]] = defaultdict(_new_tool_stats)
        self._active: dict[str, _RequestRecord] = {}
        self._next_index = 1
        self._call_seq = 0
        self._profile_cache: dict[str, dict[str, int]] = {}
        self._write_failure_logged = False
        self.last_write_error: str | None = None

        self.totals: dict[str, int] = {
            "requests": 0,
            "requests_ok": 0,
            "requests_failed": 0,
            "requests_stream": 0,
            "requests_non_stream": 0,
            "agent_loops": 0,
            "tool_call_rounds": 0,
            "tool_calls": 0,
            "tool_success": 0,
            "tool_failure": 0,
            "reasoning_blocks": 0,
            "reasoning_tokens_estimated": 0,
            "orphan_tool_results": 0,
        }
        self.tokens = _TokenTotals()
        self.providers_used: dict[str, int] = {}

    # ── public state controls ────────────────────────────────────────────

    def reset(self) -> None:
        """Clear all accumulated metrics (used by ``DELETE /middle/analyze``)."""
        self.started_at = time.time()
        self.updated_at = self.started_at
        self.requests.clear()
        self.sessions.clear()
        self.tools.clear()
        self._active.clear()
        self._next_index = 1
        self._call_seq = 0
        self._profile_cache.clear()
        for key in self.totals:
            self.totals[key] = 0
        self.tokens = _TokenTotals()
        self.providers_used.clear()

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _add_categories(target: dict[str, int], source: dict[str, int]) -> None:
        for category in TOKEN_CATEGORIES:
            value = source.get(category)
            if value:
                target[category] = target.get(category, 0) + int(value)

    def _profile(self, message: dict[str, Any]) -> dict[str, int]:
        key = _profile_cache_key(message)
        if not key:
            return message_token_profile(message)
        cached = self._profile_cache.get(key)
        if cached is not None:
            return cached
        profile = message_token_profile(message)
        if len(self._profile_cache) >= 8192:
            self._profile_cache.clear()
        self._profile_cache[key] = profile
        return profile

    @staticmethod
    def _tools_tokens(tools: Any) -> int:
        if not isinstance(tools, list) or not tools:
            return 0
        try:
            raw = orjson.dumps(tools).decode("utf-8", errors="ignore")
        except Exception:
            return 0
        return estimate_tokens(raw)

    @staticmethod
    def _tools_signature(tools: Any) -> str:
        if not isinstance(tools, list) or not tools:
            return ""
        try:
            raw = orjson.dumps(tools, option=orjson.OPT_SORT_KEYS)
        except Exception:
            return ""
        return xxhash.xxh3_64(raw).hexdigest()

    @staticmethod
    def _session_id(session_key: str | None, body: Any) -> str:
        if isinstance(session_key, str) and session_key:
            digest = xxhash.xxh3_64(session_key.encode("utf-8")).hexdigest()[:12]
            return f"session-{digest}"
        messages = body.get("messages") if isinstance(body, dict) else None
        if isinstance(messages, list):
            parts: list[str] = []
            for message in messages:
                if not isinstance(message, dict):
                    continue
                role = message.get("role")
                if role in ("system", "user"):
                    parts.append(flatten_content(message.get("content")))
                if role == "user":
                    break
            if parts:
                digest = xxhash.xxh3_64("\x00".join(parts).encode("utf-8")).hexdigest()[:12]
                return f"anon-{digest}"
        return "anonymous"

    # ── ingestion ────────────────────────────────────────────────────────

    def on_request(
        self,
        *,
        request_id: str,
        body: dict[str, Any],
        model: str,
        stream: bool,
        session_key: str | None,
    ) -> None:
        now = time.time()
        session_id = self._session_id(session_key, body)
        session = self.sessions.get(session_id)
        if session is None:
            session = _SessionState(session_id=session_id, first_seen=now, last_seen=now)
            self.sessions[session_id] = session
        session.last_seen = now
        session.requests += 1
        session.models[model] += 1
        self.totals["requests"] += 1
        if stream:
            session.stream_requests += 1
            self.totals["requests_stream"] += 1
        else:
            self.totals["requests_non_stream"] += 1

        record = _RequestRecord(
            index=self._next_index,
            request_id=request_id,
            timestamp=now,
            started_monotonic=time.monotonic(),
            model=model,
            stream=bool(stream),
            session_id=session_id,
        )
        self._next_index += 1
        self.requests.append(record)
        if len(self.requests) > self.max_requests:
            del self.requests[: len(self.requests) - self.max_requests]
        self._active[request_id] = record
        self.updated_at = now
        if self.stream_logger is not None:
            self.stream_logger.record_request(
                request_id=request_id,
                session_id=session_id,
                body=body,
                model=model,
                stream=stream,
                ts=now,
            )

        tools = body.get("tools") if isinstance(body, dict) else None
        record.tool_index = build_tool_index(tools)

        messages = body.get("messages") if isinstance(body, dict) else None
        if not isinstance(messages, list):
            messages = []

        # Full-context estimate for this request (repeated history included).
        context = {category: 0 for category in TOKEN_CATEGORIES}
        for message in messages:
            if not isinstance(message, dict):
                continue
            self._add_categories(context, self._profile(message))
        tools_tokens = self._tools_tokens(tools)
        context["tool_definitions"] = tools_tokens
        record.estimated_input = context
        self.tokens.context.update(context)
        session.tokens.context.update(context)
        session.last_context = _category_total(context)
        if session.requests == 1:
            session.first_context = session.last_context
        session.peak_context = max(session.peak_context, session.last_context)

        tools_sig = self._tools_signature(tools)
        if tools_tokens and tools_sig not in session.tool_sigs:
            session.tool_sigs.add(tools_sig)
            self.tokens.unique["tool_definitions"] += tools_tokens
            session.tokens.unique["tool_definitions"] += tools_tokens

        self._ingest_history(session, record, messages)

    def _ingest_history(
        self,
        session: _SessionState,
        record: _RequestRecord,
        messages: list[Any],
    ) -> None:
        entries: list[tuple[dict[str, Any], str]] = []
        for message in messages:
            if isinstance(message, dict):
                entries.append((message, message_fingerprint(message)))
        fingerprints = [fp for _, fp in entries]

        history = session.history
        lcp = 0
        limit = min(len(history), len(fingerprints))
        while lcp < limit and history[lcp] == fingerprints[lcp]:
            lcp += 1
        rewritten = lcp < len(history)
        if rewritten:
            session.history_rewrites += 1

        for message, fingerprint in entries[lcp:]:
            if fingerprint in session.synthesized:
                session.seen_fps.add(fingerprint)
                continue
            if rewritten and fingerprint in session.seen_fps:
                continue
            self._ingest_message(session, record, message, fingerprint)
            session.seen_fps.add(fingerprint)
        session.history = fingerprints

    def _ingest_message(
        self,
        session: _SessionState,
        record: _RequestRecord,
        message: dict[str, Any],
        fingerprint: str,
    ) -> None:
        profile = self._profile(message)
        self.tokens.unique.update(profile)
        session.tokens.unique.update(profile)
        role = message.get("role")
        role_name = role if isinstance(role, str) else "other"
        if len(record.new_messages) < self.max_new_messages:
            record.new_messages.append(
                {
                    "role": role_name,
                    "kind": _primary_kind(profile),
                    "estimated_tokens": _category_total(profile),
                }
            )
        else:
            record.new_messages_truncated = True

        if role == "user":
            session.user_messages += 1
        elif role == "assistant":
            for call in extract_tool_calls(message):
                self._register_tool_call(
                    session, record, call, source="history"
                )
        elif role in ("tool", "function"):
            tool_call_id = message.get("tool_call_id")
            if isinstance(tool_call_id, str) and tool_call_id:
                outcome = self._resolve_tool_result(session, tool_call_id, message)
                if outcome is not None:
                    record.tool_results.append(outcome)

    def _register_tool_call(
        self,
        session: _SessionState,
        record: _RequestRecord,
        call: dict[str, str],
        *,
        source: str,
    ) -> dict[str, Any]:
        name = call["name"] or "<unknown>"
        schema_ok, schema_error = validate_tool_call(
            call["name"], call["arguments"], record.tool_index
        )
        argument_tokens = estimate_tokens(call["arguments"])
        for stats in (self.tools[name], session.tools[name]):
            stats["calls"] += 1
            stats["argument_tokens_estimated"] += argument_tokens
        self.totals["tool_calls"] += 1
        call_id = call["id"]
        if not call_id:
            self._call_seq += 1
            call_id = f"__missing_id_{self._call_seq}"
        summary = {
            "id": call_id,
            "name": name,
            "schema_ok": schema_ok,
            "schema_error": schema_error,
            "source": source,
        }
        record.tool_calls.append(summary)
        session.pending_calls[call_id] = {
            "name": name,
            "schema_ok": schema_ok,
            "schema_error": schema_error,
            "source": source,
            "arguments_tokens": argument_tokens,
        }
        return summary

    def _resolve_tool_result(
        self,
        session: _SessionState,
        tool_call_id: str,
        message: dict[str, Any],
    ) -> dict[str, Any] | None:
        pending = session.pending_calls.pop(tool_call_id, None)
        if pending is None:
            self.totals["orphan_tool_results"] += 1
            session.orphan_tool_results += 1
            return None
        name = pending["name"]
        result_text = flatten_content(message.get("content"))
        result_tokens = estimate_tokens(result_text)
        error_kind = detect_tool_result_error(result_text)

        if not pending["schema_ok"]:
            cause = "llm_schema_error"
        elif error_kind is not None:
            cause = "tool_error"
        else:
            cause = None
        outcome = "failure" if cause else "success"
        self.totals[f"tool_{outcome}"] += 1
        for stats in (self.tools[name], session.tools[name]):
            stats["completed"] += 1
            stats["result_tokens_estimated"] += result_tokens
            stats[outcome] += 1
            if cause:
                stats["failure_causes"][cause] += 1
                if cause == "llm_schema_error":
                    errors = stats["schema_errors"]
                    code = pending["schema_error"] or "invalid_arguments"
                else:
                    errors = stats["result_error_kinds"]
                    code = error_kind
                errors[code] = errors.get(code, 0) + 1

        return {
            "id": tool_call_id,
            "tool": name,
            "outcome": outcome,
            "cause": cause,
            "schema_error": pending["schema_error"],
            "result_error_kind": error_kind,
        }

    # ── completion hooks ─────────────────────────────────────────────────

    def on_chunk(self, *, request_id: str, chunk: Any) -> None:
        """Record one translated stream chunk emitted toward the client."""
        record = self._active.get(request_id)
        if (
            record is not None
            and record.stream
            and record.first_output_ms is None
            and isinstance(chunk, dict)
            and is_emitted_chunk(chunk)
        ):
            record.first_output_ms = int((time.monotonic() - record.started_monotonic) * 1000)
            self.sessions[record.session_id].first_output_ms.observe(
                record.first_output_ms, record.index
            )
        if self.stream_logger is not None:
            self.stream_logger.record_chunk(request_id=request_id, chunk=chunk)

    def close(self) -> None:
        """Close stream log handles (called on shutdown)."""
        if self.stream_logger is not None:
            self.stream_logger.close()

    def _finish_request(
        self, record: _RequestRecord, status: str, provider: str | None, attempts: int | None
    ) -> _SessionState:
        session = self.sessions[record.session_id]
        self.updated_at = session.last_seen = time.time()
        record.status = status
        record.provider = provider
        record.attempts = attempts or 0
        record.latency_ms = int((time.monotonic() - record.started_monotonic) * 1000)
        session.latency_ms.observe(record.latency_ms, record.index)
        return session

    def on_response(
        self,
        *,
        request_id: str,
        message: dict[str, Any] | None,
        usage: Any = None,
        finish_reason: str | None = None,
        provider: str | None = None,
        reasoning: str | None = None,
        attempts: int | None = None,
    ) -> None:
        if self.stream_logger is not None:
            self.stream_logger.record_response(
                request_id=request_id,
                status="ok",
                message=message if isinstance(message, dict) else {"role": "assistant", "content": ""},
                usage=usage,
                finish_reason=finish_reason,
                provider=provider,
            )
        record = self._active.pop(request_id, None)
        if record is None:
            return
        session = self._finish_request(record, "ok", provider, attempts)
        record.finish_reason = finish_reason
        self.totals["requests_ok"] += 1
        if provider:
            self.providers_used[provider] = self.providers_used.get(provider, 0) + 1
            session.providers_used[provider] += 1
        if finish_reason:
            session.finish_reasons[finish_reason] += 1
        # The relay records only failed/skipped candidates in ctx.attempts.
        if record.attempts:
            session.fallback_successes += 1

        record.usage = normalize_usage(usage)
        session.agent_loops += 1
        self.totals["agent_loops"] += 1

        if not isinstance(message, dict):
            message = {"role": "assistant", "content": ""}
        elif reasoning is not None and not reasoning_text(message):
            message = dict(message)
            message["reasoning_content"] = reasoning

        profile = self._profile(message)
        record.estimated_output = profile
        for tokens in (self.tokens, session.tokens):
            tokens.add_response(profile, record.usage, record.latency_ms or 0)

        reasoning_body = reasoning if reasoning is not None else reasoning_text(message)
        blocks = 1 if reasoning_body.strip() else 0
        record.reasoning_blocks = blocks
        if blocks:
            self.totals["reasoning_blocks"] += blocks
            session.reasoning_blocks += blocks
            self.totals["reasoning_tokens_estimated"] += int(profile.get("reasoning", 0))

        calls = extract_tool_calls(message)
        if calls:
            self.totals["tool_call_rounds"] += 1
            session.tool_call_rounds += 1
        for call in calls:
            self._register_tool_call(session, record, call, source="response")

        fingerprint = message_fingerprint(message)
        session.synthesized.add(fingerprint)
        session.seen_fps.add(fingerprint)
        self.write()

    def on_error(
        self,
        *,
        request_id: str,
        error_kind: str | None = None,
        status: int | None = None,
        provider: str | None = None,
        attempts: int | None = None,
    ) -> None:
        if self.stream_logger is not None:
            self.stream_logger.record_response(
                request_id=request_id,
                status="error",
                provider=provider,
                error_kind=error_kind,
                error_status=status,
            )
        record = self._active.pop(request_id, None)
        if record is None:
            return
        session = self._finish_request(record, "error", provider, attempts)
        record.error_kind = error_kind
        record.error_status = status
        self.totals["requests_failed"] += 1
        session.failed_requests += 1
        if provider:
            session.error_providers[provider] += 1
        if error_kind:
            session.error_kinds[error_kind] += 1
        if status is not None:
            session.error_statuses[str(status)] += 1
        self.write()

    # ── report / output ──────────────────────────────────────────────────

    @staticmethod
    def _tools_report(
        tools: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        tools_out: dict[str, Any] = {}
        total_calls = 0
        total_completed = 0
        total_success = 0
        total_failure = 0
        causes = {"tool_error": 0, "llm_schema_error": 0}
        for name, stats in sorted(tools.items()):
            calls = int(stats["calls"])
            completed = int(stats["completed"])
            success = int(stats["success"])
            failure = int(stats["failure"])
            total_calls += calls
            total_completed += completed
            total_success += success
            total_failure += failure
            for cause, value in stats["failure_causes"].items():
                causes[cause] = causes.get(cause, 0) + int(value)
            tools_out[name] = {
                "calls": calls,
                "completed": completed,
                "success": success,
                "failure": failure,
                "pending": max(0, calls - completed),
                "success_rate": round(success / completed, 4) if completed else 0.0,
                "failure_rate": round(failure / completed, 4) if completed else 0.0,
                "failure_causes": dict(stats["failure_causes"]),
                "schema_errors": dict(stats["schema_errors"]),
                "result_error_kinds": dict(stats["result_error_kinds"]),
                "argument_tokens_estimated": int(stats["argument_tokens_estimated"]),
                "result_tokens_estimated": int(stats["result_tokens_estimated"]),
            }
        summary = {
            "total_calls": total_calls,
            "completed": total_completed,
            "success": total_success,
            "failure": total_failure,
            "pending": max(0, total_calls - total_completed),
            "success_rate": round(total_success / total_completed, 4) if total_completed else 0.0,
            "failure_rate": round(total_failure / total_completed, 4) if total_completed else 0.0,
            "failure_causes": causes,
        }
        return tools_out, summary

    def _session_report(self, session: _SessionState) -> dict[str, Any]:
        tools, tool_summary = self._tools_report(session.tools)
        completed = session.agent_loops + session.failed_requests
        return {
            "requests": session.requests,
            "agent_loops": session.agent_loops,
            "tool_calls": tool_summary["total_calls"],
            "tool_success": tool_summary["success"],
            "tool_failure": tool_summary["failure"],
            "reasoning_blocks": session.reasoning_blocks,
            "pending_tool_calls": len(session.pending_calls),
            "first_seen": round(session.first_seen, 3),
            "last_seen": round(session.last_seen, 3),
            "duration_ms": max(0, round((session.last_seen - session.first_seen) * 1000)),
            "request_stats": {
                "ok": session.agent_loops,
                "failed": session.failed_requests,
                "in_flight": session.requests - completed,
                "stream": session.stream_requests,
                "non_stream": session.requests - session.stream_requests,
                "success_rate": round(session.agent_loops / completed, 4) if completed else None,
                "fallback_successes": session.fallback_successes,
            },
            "models": dict(session.models),
            "providers_used": dict(session.providers_used),
            "error_providers": dict(session.error_providers),
            "finish_reasons": dict(session.finish_reasons),
            "error_kinds": dict(session.error_kinds),
            "error_statuses": dict(session.error_statuses),
            "latency_ms": session.latency_ms.report(),
            "first_output_ms": session.first_output_ms.report(),
            "tokens": session.tokens.report(),
            "context": {
                "first_tokens": session.first_context,
                "last_tokens": session.last_context,
                "peak_tokens": session.peak_context,
                "history_rewrites": session.history_rewrites,
                "user_messages": session.user_messages,
            },
            "tool_call_rounds": session.tool_call_rounds,
            "orphan_tool_results": session.orphan_tool_results,
            "tools": tools,
        }

    def report(self) -> dict[str, Any]:
        tools_out, tools_summary = self._tools_report(self.tools)
        agent_loops = int(self.totals["agent_loops"])
        requests = []
        for record in self.requests:
            requests.append(
                {
                    "index": record.index,
                    "id": record.request_id,
                    "timestamp": round(record.timestamp, 3),
                    "model": record.model,
                    "provider": record.provider,
                    "stream": record.stream,
                    "status": record.status,
                    "error_kind": record.error_kind,
                    "error_status": record.error_status,
                    "finish_reason": record.finish_reason,
                    "latency_ms": record.latency_ms,
                    "first_output_ms": record.first_output_ms,
                    "attempts": record.attempts,
                    "session": record.session_id,
                    "usage": record.usage,
                    "estimated_input_tokens": _category_total(record.estimated_input),
                    "estimated_input_by_kind": dict(record.estimated_input),
                    "estimated_output_tokens": _category_total(record.estimated_output),
                    "estimated_output_by_kind": dict(record.estimated_output),
                    "reasoning_blocks": record.reasoning_blocks,
                    "tool_calls": list(record.tool_calls),
                    "tool_results": list(record.tool_results),
                    "new_messages": list(record.new_messages),
                    "new_messages_truncated": record.new_messages_truncated,
                }
            )
        sessions = {
            session_id: self._session_report(session)
            for session_id, session in sorted(self.sessions.items())
        }
        return {
            "schema": ANALYZE_SCHEMA,
            "kind": "kimix-middle-analyze",
            "enabled": True,
            "config_hash": self.config_hash,
            "started_at": round(self.started_at, 3),
            "updated_at": round(self.updated_at, 3),
            "generated_at": round(time.time(), 3),
            "output": {
                "path": str(self.output_path) if self.output_path is not None else None,
                "format": self.format,
            },
            "notes": {
                "token_estimation": "language-aware character heuristic (ASCII ~4 chars/token, CJK ~1 token/char)",
                "unique_conversation": "each distinct conversation message counted once per session",
                "context_total": "per-request full prompt context summed over all requests",
                "output_total": "per-response generated output summed over all responses",
                "upstream_usage": (
                    "Only responses with usage contribute to provider totals. Reasoning "
                    "totals include only responses with a reported breakdown."
                ),
                "completion_tokens_per_second": (
                    "Reported completion tokens divided by the summed request time of "
                    "responses with usage."
                ),
                "latency_ms": (
                    "Includes successful and failed requests. Duration spans the first "
                    "to last observed request or completion, including gaps."
                ),
                "first_output_ms": (
                    "Time to the first stream chunk with content, reasoning or tool calls. "
                    "Missing samples are excluded."
                ),
                "history_rewrites": (
                    "Requests that replace or shorten input history, including edits "
                    "and possible compaction."
                ),
                "requests_retained": self.max_requests,
            },
            "summary": {
                "requests": {
                    "total": int(self.totals["requests"]),
                    "ok": int(self.totals["requests_ok"]),
                    "failed": int(self.totals["requests_failed"]),
                    "in_flight": len(self._active),
                    "stream": int(self.totals["requests_stream"]),
                    "non_stream": int(self.totals["requests_non_stream"]),
                },
                "agent": {
                    "agent_loops": agent_loops,
                    "tool_call_rounds": int(self.totals["tool_call_rounds"]),
                    "tool_calls": int(tools_summary["total_calls"]),
                    "tool_calls_pending": int(tools_summary["pending"]),
                    "avg_tool_calls_per_loop": (
                        round(tools_summary["total_calls"] / agent_loops, 3)
                        if agent_loops
                        else 0.0
                    ),
                },
                "tokens": self.tokens.report(),
                "tools": tools_summary,
                "reasoning": {
                    "blocks": int(self.totals["reasoning_blocks"]),
                    "estimated_tokens": int(self.totals["reasoning_tokens_estimated"]),
                    "usage_reasoning_tokens": self.tokens.usage["reasoning_tokens"],
                },
                "other": {
                    "orphan_tool_results": int(self.totals["orphan_tool_results"]),
                    "providers_used": dict(self.providers_used),
                    "sessions": len(self.sessions),
                },
            },
            "tools": tools_out,
            "sessions": sessions,
            "requests": requests,
        }

    def render_markdown(self, report: dict[str, Any] | None = None) -> str:
        data = report if report is not None else self.report()
        summary = data["summary"]
        lines: list[str] = []
        lines.append("# Kimix Middle-End Analysis Report")
        lines.append("")
        lines.append(f"- Schema: `{data['schema']}`")
        lines.append(f"- Generated: `{data['generated_at']}`")
        lines.append(f"- Started: `{data['started_at']}`")
        lines.append(f"- Config hash: `{data.get('config_hash') or ''}`")
        lines.append(f"- Output format: `{data['output']['format']}`")
        lines.append("")

        lines.append("## Overview")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|---|---|")
        req = summary["requests"]
        agent = summary["agent"]
        tools = summary["tools"]
        reasoning = summary["reasoning"]
        other = summary["other"]
        overview_rows = [
            ("Requests total", req["total"]),
            ("Requests ok", req["ok"]),
            ("Requests failed", req["failed"]),
            ("Requests in flight", req["in_flight"]),
            ("Stream / non-stream", f"{req['stream']} / {req['non_stream']}"),
            ("Agent loops", agent["agent_loops"]),
            ("Tool call rounds", agent["tool_call_rounds"]),
            ("Tool calls", agent["tool_calls"]),
            ("Tool calls pending", agent["tool_calls_pending"]),
            ("Avg tool calls / loop", agent["avg_tool_calls_per_loop"]),
            ("Reasoning blocks", reasoning["blocks"]),
            ("Sessions", other["sessions"]),
            ("Orphan tool results", other["orphan_tool_results"]),
        ]
        for label, value in overview_rows:
            lines.append(f"| {label} | {value} |")
        lines.append("")

        usage = summary["tokens"]["upstream_usage"]
        lines.append("## Token Usage")
        lines.append("")
        lines.append("### Upstream-reported usage")
        lines.append("")
        lines.append(
            f"Usage reported for {summary['tokens']['responses_with_usage']} "
            f"of {req['ok']} successful responses. "
            f"Reasoning tokens reported for {summary['tokens']['responses_with_reasoning_usage']}."
        )
        lines.append("")
        lines.append("| prompt_tokens | completion_tokens | total_tokens | reasoning_tokens | cached_tokens |")
        lines.append("|---:|---:|---:|---:|---:|")
        lines.append(
            f"| {usage['prompt_tokens']} | {usage['completion_tokens']} | "
            f"{usage['total_tokens']} | {usage['reasoning_tokens']} | {usage['cached_tokens']} |"
        )
        lines.append("")

        estimated = summary["tokens"]["estimated"]
        lines.append("### Estimated tokens by kind")
        lines.append("")
        lines.append("| Kind | Unique conversation | Request context total | Response output total |")
        lines.append("|---|---:|---:|---:|")
        for category in TOKEN_CATEGORIES:
            lines.append(
                f"| {category} | {estimated['unique_conversation'].get(category, 0)} | "
                f"{estimated['context_total'].get(category, 0)} | "
                f"{estimated['output_total'].get(category, 0)} |"
            )
        lines.append(
            f"| **total** | **{estimated['unique_conversation_total']}** | "
            f"**{estimated['context_total_tokens']}** | **{estimated['output_total_tokens']}** |"
        )
        lines.append("")

        lines.append("## Tool Calls")
        lines.append("")
        lines.append(
            f"- Completed: {tools['completed']} / {tools['total_calls']} "
            f"(pending: {tools['pending']})"
        )
        lines.append(
            f"- Success: {tools['success']} ({_format_rate(tools['success_rate'])})"
        )
        lines.append(
            f"- Failure: {tools['failure']} ({_format_rate(tools['failure_rate'])})"
        )
        causes = tools["failure_causes"]
        lines.append(
            f"- Failure causes: tool_error={causes.get('tool_error', 0)}, "
            f"llm_schema_error={causes.get('llm_schema_error', 0)}"
        )
        lines.append("")
        lines.append("| Tool | Calls | Success | Failure | Pending | Success rate | Failure rate | Tool errors | LLM schema errors |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, stats in data["tools"].items():
            lines.append(
                f"| {_md_label(name)} | {stats['calls']} | {stats['success']} | {stats['failure']} | "
                f"{stats['pending']} | {_format_rate(stats['success_rate'])} | "
                f"{_format_rate(stats['failure_rate'])} | "
                f"{stats['failure_causes'].get('tool_error', 0)} | "
                f"{stats['failure_causes'].get('llm_schema_error', 0)} |"
            )
        lines.append("")

        if tools["failure"]:
            lines.append("### Tool failure detail")
            lines.append("")
            for name, stats in data["tools"].items():
                schema_errors = stats.get("schema_errors") or {}
                result_errors = stats.get("result_error_kinds") or {}
                if not schema_errors and not result_errors:
                    continue
                details = []
                for code, count in sorted(schema_errors.items()):
                    details.append(f"schema_error:{code}={count}")
                for kind, count in sorted(result_errors.items()):
                    details.append(f"result_error:{kind}={count}")
                lines.append(f"- **{_md_label(name)}**: {', '.join(details)}")
            lines.append("")

        lines.append("## Reasoning")
        lines.append("")
        lines.append(f"- Reasoning blocks: {reasoning['blocks']}")
        lines.append(
            f"- Estimated reasoning tokens: {reasoning['estimated_tokens']}"
        )
        lines.append(
            f"- Upstream-reported reasoning tokens: {reasoning['usage_reasoning_tokens']}"
        )
        lines.append("")

        lines.append("## Sessions")
        lines.append("")
        lines.append(
            "| Session | Requests | Failed | In flight | Agent loops | Tool calls | "
            "Tool success | Tool failure | Reasoning blocks |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for session_id, session in data["sessions"].items():
            counts = session["request_stats"]
            lines.append(
                f"| {session_id} | {session['requests']} | {counts['failed']} | "
                f"{counts['in_flight']} | {session['agent_loops']} | "
                f"{session['tool_calls']} | {session['tool_success']} | "
                f"{session['tool_failure']} | {session['reasoning_blocks']} |"
            )
        lines.append("")
        if data["sessions"]:
            lines.append("### Timing and usage")
            lines.append("")
            lines.append(
                "| Session | Duration ms | Avg latency ms | Max latency ms | "
                "Avg first output ms | Responses with usage / OK | Reported tokens | Completion tok/s |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for session_id, session in data["sessions"].items():
                latency = session["latency_ms"]
                tokens = session["tokens"]
                covered = tokens["responses_with_usage"]
                total = tokens["upstream_usage"]["total_tokens"] if covered else "-"
                lines.append(
                    f"| {session_id} | {session['duration_ms']} | {_value(latency['avg'])} | "
                    f"{_value(latency['max'])} | {_value(session['first_output_ms']['avg'])} | "
                    f"{covered} / {session['agent_loops']} | {total} | "
                    f"{_value(tokens['completion_tokens_per_second'])} |"
                )
            lines.append("")
            for session_id, session in data["sessions"].items():
                lines.extend(_session_markdown(session_id, session))

        lines.append("## Requests")
        lines.append("")
        lines.append(
            "| # | Session | Model | Provider | Stream | Status | Finish or error | "
            "Latency ms | First output ms |"
        )
        lines.append("|---:|---|---|---|---|---|---|---:|---:|")
        for record in data["requests"]:
            reason = record["finish_reason"] or record["error_kind"] or "-"
            lines.append(
                f"| {record['index']} | {record['session']} | {_md_label(record['model'])} | "
                f"{_md_label(record['provider'] or '-')} | "
                f"{'yes' if record['stream'] else 'no'} | {record['status']} | "
                f"{_md_label(reason)} | {_value(record['latency_ms'])} | "
                f"{_value(record['first_output_ms'])} |"
            )
        lines.append("")
        lines.append("### Tokens and tools by request")
        lines.append("")
        lines.append(
            "| # | Session | Prompt tok | Completion tok | Reasoning tok | "
            "Reasoning blocks | Tool calls | Tool results |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---|---|")
        for record in data["requests"]:
            usage_row = record.get("usage") or {}
            tool_names = ", ".join(_md_label(call["name"]) for call in record["tool_calls"])
            results = ", ".join(
                f"{_md_label(result['tool'])} ({result['cause'] or result['outcome']})"
                for result in record["tool_results"]
            )
            lines.append(
                f"| {record['index']} | {record['session']} | "
                f"{usage_row.get('prompt_tokens', '-')} | "
                f"{usage_row.get('completion_tokens', '-')} | "
                f"{usage_row.get('reasoning_tokens', '-')} | "
                f"{record['reasoning_blocks']} | {tool_names or '-'} | {results or '-'} |"
            )
        lines.append("")

        lines.append("## Notes")
        lines.append("")
        notes = data.get("notes", {})
        for key, value in notes.items():
            lines.append(f"- **{key}**: {value}")
        lines.append("")
        return "\n".join(lines)

    def write(self) -> None:
        """Write the current report to ``output_path`` (failure-isolated)."""
        if self.output_path is None:
            return
        try:
            if self.format == "markdown":
                payload = self.render_markdown().encode("utf-8")
            else:
                payload = orjson.dumps(self.report(), option=orjson.OPT_INDENT_2)
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(self.output_path, payload)
            self.last_write_error = None
        except Exception as exc:
            self.last_write_error = str(exc)
            if not self._write_failure_logged:
                self._write_failure_logged = True
                logger.warning(
                    "middle analyze report write failed for %s: %s", self.output_path, exc
                )


def _md_label(value: str) -> str:
    """Keep model, provider and tool names inside one Markdown cell."""
    return " ".join(value.splitlines()).replace("|", "&#124;").replace("<", "&lt;")


def _value(value: int | float | None) -> str:
    return str(value) if value is not None else "-"


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{_md_label(k)} × {v}" for k, v in sorted(counts.items())) or "-"


def _session_markdown(session_id: str, session: dict[str, Any]) -> list[str]:
    req = session["request_stats"]
    tokens = session["tokens"]
    estimated = tokens["estimated"]
    ctx = session["context"]
    outcome = (
        f"{_format_rate(req['success_rate'])} success"
        if req["success_rate"] is not None
        else "No completed requests"
    )
    lines = [
        f"### {session_id}",
        "",
        f"- **Requests** · {outcome}, {req['stream']} streamed, "
        f"{req['non_stream']} non-streamed, {req['fallback_successes']} succeeded after fallback",
        f"- **Requested models** · {_counts(session['models'])}",
    ]
    if session["providers_used"]:
        lines.append(
            f"- **Successful responses by provider** · {_counts(session['providers_used'])}"
        )
    if session["finish_reasons"]:
        lines.append(f"- **Finish reasons** · {_counts(session['finish_reasons'])}")
    if req["failed"]:
        statuses = session["error_statuses"]
        http = f" (HTTP {_counts(statuses)})" if statuses else ""
        lines.append(f"- **Request errors** · {_counts(session['error_kinds'])}{http}")
        if session["error_providers"]:
            lines.append(f"- **Errors by provider** · {_counts(session['error_providers'])}")
    latency = session["latency_ms"]
    if latency["count"]:
        lines.append(
            f"- **Slowest request** · #{latency['slowest_request_index']} ({latency['max']} ms)"
        )
    if req["stream"]:
        lines.append(
            f"- **Streams with output** · {session['first_output_ms']['count']} of {req['stream']}"
        )
    if tokens["responses_with_usage"]:
        usage = tokens["upstream_usage"]
        fraction = tokens["cached_prompt_fraction"]
        cache = _format_rate(fraction) if fraction is not None else "-"
        lines.append(
            f"- **Reported tokens** · {usage['prompt_tokens']} prompt "
            f"({usage['cached_tokens']} cached, {cache}), "
            f"{usage['completion_tokens']} completion ({usage['reasoning_tokens']} reasoning)"
        )
    lines.append(
        f"- **Context** · User messages {ctx['user_messages']}, "
        f"history rewrites {ctx['history_rewrites']}. Estimated prompt tokens "
        f"{ctx['first_tokens']} first, {ctx['last_tokens']} last, {ctx['peak_tokens']} peak."
    )
    lines.append(
        f"- **Estimated tokens** · {estimated['unique_conversation_total']} unique, "
        f"{estimated['context_total_tokens']} cumulative input, "
        f"{estimated['output_total_tokens']} output "
        f"({estimated['output_total']['reasoning']} reasoning)"
    )
    if session["tools"] or session["orphan_tool_results"]:
        lines.append(
            f"- **Tools** · Rounds {session['tool_call_rounds']}, "
            f"pending calls {session['pending_tool_calls']}, "
            f"unmatched results {session['orphan_tool_results']}"
        )
        for name, stats in session["tools"].items():
            failures = {**stats["schema_errors"], **stats["result_error_kinds"]}
            detail = f" ({_counts(failures)})" if failures else ""
            lines.append(
                f"  - {_md_label(name)} · {stats['success']} succeeded, "
                f"{stats['failure']} failed{detail}, {stats['pending']} pending. "
                f"Estimated tokens {stats['argument_tokens_estimated']} in arguments, "
                f"{stats['result_tokens_estimated']} in results."
            )
    lines.append("")
    return lines


def _format_rate(value: Any) -> str:
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "0.0%"


# ── option resolution ───────────────────────────────────────────────────────


def resolve_analyze_options(
    settings: Any,
    analyze: bool | None,
    analyze_output: str | Path | None,
    analyze_format: str | None,
    *,
    base_dir: Path | None = None,
) -> tuple[bool, Path | None, str]:
    """Resolve effective analyze mode settings (CLI overrides config).

    Returns ``(enabled, output_path, format)`` where ``format`` is either
    ``"json"`` or ``"markdown"``.
    """
    config_output = getattr(settings, "analyze_output", "") or ""
    if analyze is not None:
        enabled = bool(analyze) or bool(analyze_output)
    else:
        enabled = bool(analyze_output) or bool(getattr(settings, "analyze", False))
    if not enabled:
        return False, None, "json"
    output_raw = str(analyze_output) if analyze_output else str(config_output)
    fmt = (analyze_format or getattr(settings, "analyze_format", "auto") or "auto").lower()
    if fmt not in ("auto", "json", "markdown"):
        fmt = "auto"
    if output_raw:
        suffix = Path(output_raw).suffix.lower()
        if fmt == "auto":
            fmt = "markdown" if suffix in (".md", ".markdown") else "json"
    elif fmt == "auto":
        fmt = "json"
    if not output_raw:
        extension = "md" if fmt == "markdown" else "json"
        output_raw = f".kimix_cache/middle_analyze.{extension}"
    path = Path(output_raw)
    if not path.is_absolute():
        root = base_dir if base_dir is not None else Path.cwd()
        path = root / path
    return True, path, fmt
