"""Pure request/response translation helpers for the middle-end."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import regex as re
import xxhash

VALID_FINISH_REASONS = frozenset(
    {"stop", "length", "tool_calls", "content_filter", "function_call"}
)

_REASONING_ALIASES = ("reasoning_content", "reasoning", "thinking")
_REASONING_SCAN_KEYS = ("reasoning_content", "reasoning", "thinking", "reasoning_details")

_VALID_TOOL_CALL_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_TOOL_CALL_ID_MAX_LENGTH = 64

# Multimodal input content-part types -> required provider capability.
# Covers OpenAI Chat Completions (``image_url``, ``input_audio``), Kimi/kosong
# (``image_url``, ``video_url``, ``audio_url``), and common OpenAI-compatible
# multimodal servers (``input_image``, ``input_video``, ``video``, ``audio``).
MEDIA_PART_CAPABILITIES: dict[str, str] = {
    "image_url": "image_in",
    "input_image": "image_in",
    "video_url": "video_in",
    "input_video": "video_in",
    "video": "video_in",
    "input_audio": "audio_in",
    "audio_url": "audio_in",
    "audio": "audio_in",
}
_MEDIA_PAYLOAD_KEYS: dict[str, str] = {
    "image_url": "image_in",
    "video_url": "video_in",
    "input_video": "video_in",
    "input_audio": "audio_in",
    "audio_url": "audio_in",
}
_MEDIA_CAPABILITY_ORDER = ("image_in", "video_in", "audio_in")

_DROP_WITH_WARNING_FIELDS = (
    "store",
    "metadata",
    "service_tier",
    "modalities",
    "audio",
    "prediction",
    "web_search_options",
)

_KNOWN_INPUT_FIELDS = frozenset(
    {
        "model",
        "messages",
        "stream",
        "stream_options",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "stop",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "n",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "logit_bias",
        "logprobs",
        "top_logprobs",
        "user",
        "prompt_cache_key",
        "thinking",
        "reasoning",
        "chat_template_kwargs",
        "reasoning_effort",
        "verbosity",
        *_DROP_WITH_WARNING_FIELDS,
    }
)


class CapabilityMismatchError(Exception):
    """Raised when the request requires a capability the provider lacks."""


class UpstreamProtocolError(Exception):
    """Raised when an upstream response violates the chat-completions shape."""


# ── text helpers ────────────────────────────────────────────────────────────


def _value_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        found = False
        for item in value:
            if isinstance(item, str):
                parts.append(item)
                found = True
            elif isinstance(item, dict):
                for key in ("text", "content", "reasoning_content", "reasoning"):
                    if isinstance(item.get(key), str):
                        parts.append(item[key])
                        found = True
                        break
        return "".join(parts) if found else None
    if isinstance(value, dict):
        for key in ("text", "content", "reasoning_content", "reasoning"):
            if isinstance(value.get(key), str):
                return value[key]
        return None
    return None


def extract_reasoning_text(message: dict[str, Any]) -> str | None:
    """Extract reasoning text from the known alias fields.

    Returns ``None`` when no reasoning field is present, and ``""`` when a
    reasoning field is explicitly present but empty (Moonshot-style providers
    require the explicit empty value to be echoed back).
    """
    if not isinstance(message, dict):
        return None
    empty_seen = False
    for key in _REASONING_SCAN_KEYS:
        if key in message:
            text = _value_text(message.get(key))
            if text is None:
                continue
            if text != "":
                return text
            empty_seen = True
    return "" if empty_seen else None


def _content_to_string(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if part.get("type") in (None, "text", "input_text", "output_text") or "text" in part:
                    text = part.get("text")
                    if isinstance(text, str):
                        parts.append(text)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _is_effectively_empty_content(content: Any) -> bool:
    if content is None:
        return True
    if isinstance(content, str):
        return content.strip() == ""
    if isinstance(content, list):
        if not content:
            return True
        for part in content:
            if isinstance(part, str):
                if part.strip():
                    return False
            elif isinstance(part, dict):
                if part.get("type") not in (None, "text", "input_text", "output_text"):
                    return False
                text = part.get("text")
                if isinstance(text, str) and text.strip():
                    return False
                if text is not None and not isinstance(text, str):
                    return False
            else:
                return False
        return True
    return False


def normalize_finish_reason(value: Any) -> str | None:
    if isinstance(value, str) and value in VALID_FINISH_REASONS:
        return value
    return None


def reported_reasoning_tokens(usage: dict[str, Any]) -> int | None:
    """Read the nested breakdown first, preserving explicit zero."""
    details = usage.get("completion_tokens_details")
    value = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if value is None:
        value = usage.get("reasoning_tokens")
    if isinstance(value, str) and value.isdecimal():
        try:
            value = int(value)
        except ValueError:
            pass
    if type(value) is int and value >= 0:
        return value
    if value is not None:
        logging.getLogger(__name__).warning("Ignoring invalid reasoning_tokens in usage")
    return None


def normalize_usage(usage: Any) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None

    def _int_or_zero(value: Any) -> int:
        if isinstance(value, bool):
            return int(value)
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

    result: dict[str, Any] = dict(usage)
    prompt_tokens = _int_or_zero(usage.get("prompt_tokens"))
    completion_tokens = _int_or_zero(usage.get("completion_tokens"))
    result["prompt_tokens"] = prompt_tokens
    result["completion_tokens"] = completion_tokens
    if usage.get("total_tokens") is not None:
        result["total_tokens"] = _int_or_zero(usage.get("total_tokens"))
    else:
        result["total_tokens"] = prompt_tokens + completion_tokens

    raw_prompt_details = usage.get("prompt_tokens_details")
    prompt_details = dict(raw_prompt_details) if isinstance(raw_prompt_details, dict) else {}
    if "cached_tokens" in prompt_details:
        cached = _int_or_zero(prompt_details.get("cached_tokens"))
    elif usage.get("cached_tokens") is not None:
        cached = _int_or_zero(usage.get("cached_tokens"))
    elif usage.get("prompt_cache_hit_tokens") is not None:
        cached = _int_or_zero(usage.get("prompt_cache_hit_tokens"))
    else:
        cached = 0
    prompt_details["cached_tokens"] = cached
    result["prompt_tokens_details"] = prompt_details

    raw_completion_details = usage.get("completion_tokens_details")
    completion_details = (
        dict(raw_completion_details) if isinstance(raw_completion_details, dict) else {}
    )
    # Preserve the difference between an absent breakdown and a measured zero.
    reasoning = reported_reasoning_tokens(usage)
    if reasoning is not None:
        completion_details["reasoning_tokens"] = reasoning
    else:
        completion_details.pop("reasoning_tokens", None)
        result.pop("reasoning_tokens", None)
    result["completion_tokens_details"] = completion_details

    return result


def generate_chatcmpl_id(seed: Any) -> str:
    digest = xxhash.xxh3_64(str(seed).encode("utf-8")).hexdigest()
    return f"chatcmpl-mid-{digest}"


# ── request normalization ────────────────────────────────────────────


def _make_unique_id(base: str, used: set[str]) -> str:
    base = base[:_TOOL_CALL_ID_MAX_LENGTH] or "call"
    candidate = base
    if candidate not in used:
        used.add(candidate)
        return candidate
    n = 2
    while True:
        suffix = f"_{n}"
        candidate = base[: _TOOL_CALL_ID_MAX_LENGTH - len(suffix)] + suffix
        if candidate not in used:
            used.add(candidate)
            return candidate
        n += 1


def _is_valid_tool_call_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= _TOOL_CALL_ID_MAX_LENGTH
        and bool(_VALID_TOOL_CALL_ID_RE.match(value))
    )


def _rewrite_tool_call_ids(messages: list[dict[str, Any]], warnings: list[str]) -> list[dict[str, Any]]:
    # Collect all ids in encounter order.
    raw_string_ids: list[str] = []
    seen: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict):
                        raw_id = tc.get("id")
                        if isinstance(raw_id, str) and raw_id and raw_id not in seen:
                            seen.add(raw_id)
                            raw_string_ids.append(raw_id)
        elif role == "tool":
            raw_id = msg.get("tool_call_id")
            if isinstance(raw_id, str) and raw_id and raw_id not in seen:
                seen.add(raw_id)
                raw_string_ids.append(raw_id)

    used: set[str] = set()
    for raw_id in raw_string_ids:
        if _is_valid_tool_call_id(raw_id):
            used.add(raw_id)

    id_map: dict[str, str] = {}
    for raw_id in raw_string_ids:
        if _is_valid_tool_call_id(raw_id):
            continue
        base = "call_" + xxhash.xxh3_64(raw_id.encode("utf-8")).hexdigest()
        id_map[raw_id] = _make_unique_id(base[:64], used)

    synthetic_map: dict[tuple[int, int], str] = {}

    out: list[dict[str, Any]] = []
    for msg_idx, msg in enumerate(messages):
        new_msg = msg
        role = msg.get("role")
        if role == "assistant":
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                new_tcs: list[Any] = []
                changed = False
                for call_idx, tc in enumerate(tcs):
                    if not isinstance(tc, dict):
                        new_tcs.append(tc)
                        continue
                    raw_id = tc.get("id")
                    new_id: str
                    if _is_valid_tool_call_id(raw_id):
                        new_id = raw_id
                    elif isinstance(raw_id, str) and raw_id:
                        new_id = id_map[raw_id]
                    else:
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                        name = fn.get("name") if isinstance(fn.get("name"), str) else ""
                        base = "call_" + xxhash.xxh3_64(
                            f"{msg_idx}:{call_idx}:{name}".encode("utf-8")
                        ).hexdigest()
                        key = (msg_idx, call_idx)
                        if key not in synthetic_map:
                            synthetic_map[key] = _make_unique_id(base[:64], used)
                        new_id = synthetic_map[key]
                    if tc.get("id") != new_id:
                        tc_copy = dict(tc)
                        tc_copy["id"] = new_id
                        new_tcs.append(tc_copy)
                        changed = True
                    else:
                        new_tcs.append(tc)
                if changed:
                    new_msg = dict(msg)
                    new_msg["tool_calls"] = new_tcs
        elif role == "tool":
            raw_id = msg.get("tool_call_id")
            if isinstance(raw_id, str) and raw_id in id_map:
                new_msg = dict(msg)
                new_msg["tool_call_id"] = id_map[raw_id]
        out.append(new_msg)
    return out


def _repair_tool_pairing(
    messages: list[dict[str, Any]], warnings: list[str]
) -> list[dict[str, Any]]:
    tools_by_id: dict[str, list[int]] = {}
    total_tool_messages = 0
    for index, message in enumerate(messages):
        if message.get("role") == "tool":
            total_tool_messages += 1
            tc_id = message.get("tool_call_id")
            if isinstance(tc_id, str) and tc_id:
                tools_by_id.setdefault(tc_id, []).append(index)

    claimed: set[int] = set()
    output: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "tool":
            continue
        output.append(message)
        if message.get("role") != "assistant":
            continue
        tcs = message.get("tool_calls")
        if not isinstance(tcs, list):
            continue
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            tc_id = tc.get("id")
            indices = tools_by_id.get(tc_id) if isinstance(tc_id, str) else None
            tool_index = indices.pop(0) if indices else None
            if tool_index is None:
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = fn.get("name") if isinstance(fn.get("name"), str) else ""
                output.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": (
                            f"[Tool result missing: the call to '{name}' was interrupted "
                            "before its result was recorded. Treat the call as failed.]"
                        ),
                    }
                )
            else:
                claimed.add(tool_index)
                output.append(messages[tool_index])

    unclaimed = total_tool_messages - len(claimed)
    if unclaimed > 0:
        warnings.append(f"dropped {unclaimed} orphan/duplicate tool message(s)")
    return output


def normalize_messages(
    messages: Any,
    provider: Any,
    reasoning_echo_resolved: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")

    prepared: list[dict[str, Any]] = []
    for idx, raw in enumerate(messages):
        if not isinstance(raw, dict):
            warnings.append(f"dropped non-object message at index {idx}")
            continue
        msg = dict(raw)
        if isinstance(msg.get("content"), list):
            msg["content"] = list(msg["content"])
        role = msg.get("role")
        if role == "developer":
            msg["role"] = "system"
            role = "system"

        if role == "assistant" and msg.get("tool_calls"):
            if "content" in msg and _is_effectively_empty_content(msg.get("content")):
                msg.pop("content", None)

        has_tool_calls = bool(msg.get("tool_calls"))
        content = msg.get("content")
        if (content is None or "content" not in msg) and not has_tool_calls:
            warnings.append(
                f"dropped message with null content and no tool_calls (index {idx})"
            )
            continue

        if role == "tool":
            tc_id = msg.get("tool_call_id")
            if not isinstance(tc_id, str) or not tc_id:
                flat = _content_to_string(msg.get("content"))
                media_parts = _extract_media_parts(msg.get("content"))
                error_text = f"Error: Tool message is missing `tool_call_id`. Content: {flat}"
                msg = {
                    "role": "user",
                    "content": (
                        [{"type": "text", "text": error_text}, *media_parts]
                        if media_parts
                        else error_text
                    ),
                }
                warnings.append(
                    f"converted tool message with missing tool_call_id to user text (index {idx})"
                )
        prepared.append(msg)

    prepared = _rewrite_tool_call_ids(prepared, warnings)
    prepared = _repair_tool_pairing(prepared, warnings)

    if reasoning_echo_resolved in ("always", "never"):
        for msg in prepared:
            if msg.get("role") != "assistant":
                continue
            if reasoning_echo_resolved == "never":
                for alias in _REASONING_ALIASES:
                    msg.pop(alias, None)
            else:
                source = {
                    key: msg[key]
                    for key in _REASONING_ALIASES
                    if key in msg
                }
                reasoning_text = extract_reasoning_text(source)
                for alias in _REASONING_ALIASES:
                    msg.pop(alias, None)
                rkey = provider.reasoning_key
                if rkey:
                    msg[rkey] = reasoning_text if reasoning_text is not None else ""

    if getattr(provider, "system_only_start", False):
        sys_indices = [i for i, m in enumerate(prepared) if m.get("role") == "system"]
        if len(sys_indices) > 1:
            sys_contents = [prepared[i].get("content") for i in sys_indices]
            if any(_extract_media_parts(content) for content in sys_contents):
                merged: Any = _merge_contents_preserving_media(sys_contents)
            else:
                merged = "\n\n".join(_content_to_string(content) for content in sys_contents)
            first = sys_indices[0]
            new_list: list[dict[str, Any]] = []
            for i, msg in enumerate(prepared):
                if i == first:
                    nm = dict(msg)
                    nm["content"] = merged
                    new_list.append(nm)
                elif i in sys_indices:
                    continue
                else:
                    new_list.append(msg)
            prepared = new_list

    return prepared, warnings


def _part_media_capability(part: Any) -> str | None:
    if not isinstance(part, dict):
        return None
    part_type = part.get("type")
    if isinstance(part_type, str):
        capability = MEDIA_PART_CAPABILITIES.get(part_type)
        if capability is not None:
            return capability
    if part_type not in (None, "text", "input_text", "output_text"):
        return None
    for key, capability in _MEDIA_PAYLOAD_KEYS.items():
        if part.get(key) is not None:
            return capability
    return None


def _extract_media_parts(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    return [part for part in content if _part_media_capability(part) is not None]


def _merge_contents_preserving_media(contents: list[Any]) -> list[Any]:
    merged: list[Any] = []
    for index, content in enumerate(contents):
        if index > 0:
            merged.append({"type": "text", "text": "\n\n"})
        if isinstance(content, str):
            if content:
                merged.append({"type": "text", "text": content})
        elif isinstance(content, list):
            merged.extend(content)
        elif content is not None:
            merged.append({"type": "text", "text": str(content)})
    return merged


def required_media_capabilities(messages: list[dict[str, Any]]) -> set[str]:
    """Return the set of media capabilities (``image_in``/``video_in``/``audio_in``)
    required by the messages' content parts."""
    required: set[str] = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                capability = _part_media_capability(part)
                if capability is not None:
                    required.add(capability)
        if msg.get("image_url") is not None:
            required.add("image_in")
    return required


def messages_have_image_url(messages: list[dict[str, Any]]) -> bool:
    return "image_in" in required_media_capabilities(messages)


def history_has_reasoning_field(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for key in _REASONING_ALIASES:
            if key in msg and msg[key] is not None:
                return True
    return False


# ── thinking hints ──────────────────────────────────────────────────


def _norm_level(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    lowered = value.strip().lower()
    if lowered in ("", "no_think", "none", "off", "disabled"):
        return "off"
    if lowered in ("minimal", "low"):
        return "low"
    if lowered in ("medium", "high", "xhigh", "max"):
        return lowered
    return None


def resolve_desired_thinking(body: dict[str, Any], provider: Any) -> str:
    if "reasoning_effort" in body:
        level = _norm_level(body.get("reasoning_effort"))
        if level is not None:
            return level
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and "effort" in reasoning:
        level = _norm_level(reasoning.get("effort"))
        if level is not None:
            return level
    ctk = body.get("chat_template_kwargs")
    if isinstance(ctk, dict) and "reasoning_effort" in ctk:
        level = _norm_level(ctk.get("reasoning_effort"))
        if level is not None:
            return level
    if "thinking" in body:
        thinking = body.get("thinking")
        enabled: bool | None = None
        if isinstance(thinking, dict):
            t = thinking.get("type")
            if t in ("enabled", "on", True) or thinking.get("enabled") is True:
                enabled = True
            elif t in ("disabled", "off", False) or thinking.get("enabled") is False:
                enabled = False
        elif isinstance(thinking, bool):
            enabled = thinking
        elif isinstance(thinking, str):
            t = thinking.strip().lower()
            if t in ("enabled", "on", "true"):
                enabled = True
            elif t in ("disabled", "off", "false"):
                enabled = False
        if enabled is True:
            provider_level = _norm_level(provider.thinking_effort) if provider.thinking_effort else None
            return provider_level or "medium"
        if enabled is False:
            return "off"
    if provider.thinking_effort:
        level = _norm_level(provider.thinking_effort)
        if level is not None:
            return level
    return "off"


def apply_thinking_hints(
    upstream_body: dict[str, Any],
    desired: str,
    provider: Any,
    *,
    warned: set[str] | None = None,
) -> list[str]:
    warnings: list[str] = []
    for key in ("thinking", "reasoning", "chat_template_kwargs", "reasoning_effort", "verbosity"):
        upstream_body.pop(key, None)

    capable = "thinking" in (provider.capabilities or []) or provider.thinking_style in (
        "effort",
        "toggle",
    )
    if not capable:
        if desired != "off":
            key = f"thinking:{provider.alias}"
            if warned is None or key not in warned:
                if warned is not None:
                    warned.add(key)
                warnings.append(
                    f"provider '{provider.alias}' has no thinking capability; dropping thinking hint"
                )
        return warnings

    style = provider.thinking_style
    if style == "effort":
        upstream_body["reasoning_effort"] = desired if desired != "off" else "none"
    elif style == "toggle":
        field_name = provider.thinking_field or "enable_thinking"
        upstream_body[field_name] = desired != "off"
    else:
        effort_level = "no_think" if desired == "off" else desired
        upstream_body["thinking"] = {
            "type": "enabled" if desired != "off" else "disabled"
        }
        upstream_body["reasoning"] = {"effort": effort_level}
        upstream_body["chat_template_kwargs"] = {"reasoning_effort": effort_level}
        if desired != "off":
            upstream_body["reasoning_effort"] = desired
    return warnings


# ── request translation pipeline ──────────────────────────


def translate_request(
    body: dict[str, Any],
    provider: Any,
    *,
    reasoning_echo_resolved: str,
    stream: bool,
    settings: Any = None,
    param_memo: set[str] | None = None,
    warned: set[str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    warned_local: set[str] = set()

    def _warn(message: str, once_key: str | None = None) -> None:
        if once_key is not None:
            if once_key in warned_local:
                return
            warned_local.add(once_key)
            if warned is not None:
                if once_key in warned:
                    return
                warned.add(once_key)
        warnings.append(message)

    messages, msg_warnings = normalize_messages(
        body.get("messages", []), provider, reasoning_echo_resolved
    )
    warnings.extend(msg_warnings)

    out: dict[str, Any] = {}
    out["model"] = provider.model
    out["messages"] = messages
    out["stream"] = bool(stream)

    if stream:
        stream_options = body.get("stream_options")
        if isinstance(stream_options, dict):
            out["stream_options"] = dict(stream_options)

    max_tokens = body.get("max_tokens")
    max_completion_tokens = body.get("max_completion_tokens")
    chosen_value: Any = None
    preferred_field = "max_tokens"
    if max_tokens is not None and max_completion_tokens is not None:
        warnings.append(
            "both max_tokens and max_completion_tokens were provided; using max_completion_tokens"
        )
        chosen_value = max_completion_tokens
        preferred_field = "max_completion_tokens"
    elif max_completion_tokens is not None:
        chosen_value = max_completion_tokens
        preferred_field = "max_completion_tokens"
    elif max_tokens is not None:
        chosen_value = max_tokens
        preferred_field = "max_tokens"
    if chosen_value is not None:
        token_field = provider.token_field
        if token_field == "max_tokens":
            out["max_tokens"] = chosen_value
        elif token_field == "max_completion_tokens":
            out["max_completion_tokens"] = chosen_value
        else:
            out[preferred_field] = chosen_value

    for key in (
        "temperature",
        "top_p",
        "stop",
        "seed",
        "presence_penalty",
        "frequency_penalty",
    ):
        if key in body and body[key] is not None:
            out[key] = body[key]

    if "n" in body and body["n"] is not None:
        if body["n"] != 1:
            warnings.append("n>1 is not supported; clamped to 1")
        out["n"] = 1

    for key in ("tools", "tool_choice"):
        if key in body and body[key] is not None:
            out[key] = body[key]
    if "parallel_tool_calls" in body and body["parallel_tool_calls"] is not None:
        out["parallel_tool_calls"] = body["parallel_tool_calls"]
    for key in ("response_format", "logit_bias", "logprobs", "top_logprobs"):
        if key in body and body[key] is not None:
            out[key] = body[key]
    if provider.prompt_cache_key and "prompt_cache_key" in body and body["prompt_cache_key"] is not None:
        out["prompt_cache_key"] = body["prompt_cache_key"]

    for key in _DROP_WITH_WARNING_FIELDS:
        if key in body and body[key] is not None:
            _warn(f"dropped unsupported field '{key}'", f"drop:{key}")

    passthrough_unknown = bool(getattr(settings, "passthrough_unknown", False)) if settings else False
    for key, value in body.items():
        if key in _KNOWN_INPUT_FIELDS:
            continue
        if passthrough_unknown:
            out[key] = value
        else:
            _warn(f"dropped unknown request field '{key}'", f"unknown:{key}")

    desired = resolve_desired_thinking(body, provider)
    warnings.extend(apply_thinking_hints(out, desired, provider, warned=warned))

    deny = set(provider.deny_params or [])
    support = set(provider.support_params) if provider.support_params is not None else None
    memo = set(param_memo or ())
    protected = {"model", "messages", "stream"}
    for key in list(out.keys()):
        if key in protected:
            if key in deny:
                _warn(
                    f"provider '{provider.alias}': refusing to strip protected parameter '{key}'",
                    f"protected:{provider.alias}:{key}",
                )
            continue
        if key in deny or (support is not None and key not in support) or key in memo:
            out.pop(key, None)

    required_media = required_media_capabilities(messages)
    provider_caps = set(provider.capabilities or [])
    for capability in _MEDIA_CAPABILITY_ORDER:
        if capability in required_media and capability not in provider_caps:
            label = {
                "image_in": "image_url",
                "video_in": "video_url",
                "audio_in": "audio (input_audio/audio_url)",
            }[capability]
            raise CapabilityMismatchError(
                f"provider '{provider.alias}' does not support {label} input "
                f"(capability_mismatch: missing '{capability}' capability)"
            )

    return out, warnings


# ── response translation ─────────────────────────────────────────────

@dataclass
class StreamState:
    request_id_seed: str = ""
    requested_model: str = ""
    provider_alias: str = ""
    chunk_id: str | None = None
    created: int | None = None
    segment_ids: dict[int, str] = field(default_factory=dict)
    usage_seen: bool = False
    done_seen: bool = False
    finish_seen: bool = False


def translate_non_stream_response(
    upstream_payload: dict[str, Any],
    *,
    provider: Any,
    requested_model: str,
    request_id_seed: Any,
    received_usage: dict[str, Any] | None = None,
    config_hash: str | None = None,
) -> dict[str, Any]:
    if not isinstance(upstream_payload, dict):
        raise UpstreamProtocolError("upstream response is not a JSON object")
    raw_choices = upstream_payload.get("choices")
    if not isinstance(raw_choices, list) or not raw_choices:
        raise UpstreamProtocolError("upstream returned empty choices")

    out: dict[str, Any] = dict(upstream_payload)

    raw_id = upstream_payload.get("id")
    out["id"] = (
        raw_id if isinstance(raw_id, str) and raw_id else generate_chatcmpl_id(request_id_seed)
    )
    out["object"] = "chat.completion"
    created = upstream_payload.get("created")
    out["created"] = (
        int(created)
        if isinstance(created, int) and not isinstance(created, bool)
        else int(time.time())
    )
    out["model"] = requested_model

    choices_out: list[dict[str, Any]] = []
    for index, raw_choice in enumerate(raw_choices):
        if not isinstance(raw_choice, dict):
            raise UpstreamProtocolError("upstream choice is not a JSON object")
        choice = dict(raw_choice)
        raw_index = choice.get("index")
        choice["index"] = (
            raw_index
            if isinstance(raw_index, int) and not isinstance(raw_index, bool)
            else index
        )
        choice["finish_reason"] = normalize_finish_reason(choice.get("finish_reason"))
        message_raw = raw_choice.get("message")
        message = dict(message_raw) if isinstance(message_raw, dict) else {}
        if not isinstance(message.get("role"), str) or not message.get("role"):
            message["role"] = "assistant"
        if "content" not in message:
            message["content"] = None
        reasoning = extract_reasoning_text(message)
        rkey = provider.reasoning_key
        if reasoning is not None:
            if rkey:
                message[rkey] = reasoning
                for alias in _REASONING_SCAN_KEYS:
                    if alias != rkey:
                        message.pop(alias, None)
            else:
                for alias in _REASONING_SCAN_KEYS:
                    message.pop(alias, None)
            if "reasoning_details" in message and rkey != "reasoning_details":
                message.pop("reasoning_details", None)
        choice["message"] = message
        choices_out.append(choice)
    out["choices"] = choices_out

    usage_source = upstream_payload.get("usage")
    if not isinstance(usage_source, dict) or not usage_source:
        usage_source = received_usage
    normalized_usage = normalize_usage(usage_source)
    if normalized_usage is not None:
        out["usage"] = normalized_usage

    out["x_kimix_middle"] = {
        "provider": provider.alias,
        "upstream_model": provider.model,
        "config_hash": config_hash or "",
    }
    return out


def translate_stream_chunk(
    raw_payload: dict[str, Any],
    *,
    provider: Any,
    requested_model: str,
    state: StreamState,
) -> dict[str, Any]:
    if not isinstance(raw_payload, dict):
        raise UpstreamProtocolError("upstream chunk is not a JSON object")

    raw_id = raw_payload.get("id")
    if state.chunk_id is None and isinstance(raw_id, str) and raw_id:
        state.chunk_id = raw_id
    if state.chunk_id is None:
        state.chunk_id = generate_chatcmpl_id(
            state.request_id_seed or state.requested_model or "middle"
        )
    if state.created is None:
        raw_created = raw_payload.get("created")
        if isinstance(raw_created, int) and not isinstance(raw_created, bool):
            state.created = raw_created
        else:
            state.created = int(time.time())

    out: dict[str, Any] = {
        key: value
        for key, value in raw_payload.items()
        if key not in ("id", "object", "created", "model", "choices", "usage")
    }
    out["id"] = state.chunk_id
    out["object"] = "chat.completion.chunk"
    out["created"] = state.created
    out["model"] = requested_model

    raw_choices = raw_payload.get("choices")
    if not isinstance(raw_choices, list):
        raise UpstreamProtocolError("upstream chunk has no choices list")

    raw_usage = raw_payload.get("usage")
    has_top_usage = isinstance(raw_usage, dict)

    if not raw_choices:
        if has_top_usage:
            out["choices"] = []
            out["usage"] = normalize_usage(raw_usage)
            state.usage_seen = True
            return out
        raise UpstreamProtocolError("upstream chunk has empty choices without usage")

    nested_usage: dict[str, Any] | None = None
    choices_out: list[dict[str, Any]] = []
    rkey = provider.reasoning_key

    for raw_choice in raw_choices:
        if not isinstance(raw_choice, dict):
            raise UpstreamProtocolError("upstream chunk choice is not a JSON object")
        choice = dict(raw_choice)
        if "usage" in choice:
            maybe_usage = choice.pop("usage")
            if isinstance(maybe_usage, dict) and maybe_usage and nested_usage is None:
                nested_usage = maybe_usage
        raw_finish = choice.get("finish_reason")
        choice["finish_reason"] = normalize_finish_reason(raw_finish)
        if choice.get("finish_reason") is not None or raw_finish is not None:
            state.finish_seen = True

        delta_raw = raw_choice.get("delta")
        if isinstance(delta_raw, dict):
            delta = dict(delta_raw)
            reasoning = extract_reasoning_text(delta)
            for alias in _REASONING_SCAN_KEYS:
                if alias != rkey:
                    delta.pop(alias, None)
            if reasoning is not None:
                if rkey:
                    delta[rkey] = reasoning
                else:
                    for alias in _REASONING_SCAN_KEYS:
                        delta.pop(alias, None)
            if "reasoning_details" in delta and rkey != "reasoning_details":
                delta.pop("reasoning_details", None)

            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list):
                new_tcs: list[Any] = []
                for pos, item in enumerate(tool_calls):
                    if not isinstance(item, dict):
                        new_tcs.append(item)
                        continue
                    tc = dict(item)
                    raw_index = tc.get("index")
                    idx = (
                        raw_index
                        if isinstance(raw_index, int) and not isinstance(raw_index, bool)
                        else pos
                    )
                    tc_id = tc.get("id")
                    if isinstance(tc_id, str) and tc_id:
                        stored = state.segment_ids.get(idx)
                        if stored is None:
                            state.segment_ids[idx] = tc_id
                        elif stored != tc_id:
                            tc["id"] = stored
                    new_tcs.append(tc)
                delta["tool_calls"] = new_tcs
            choice["delta"] = delta
        choices_out.append(choice)

    out["choices"] = choices_out

    usage_source: dict[str, Any] | None = None
    if has_top_usage:
        usage_source = raw_usage
    elif nested_usage is not None:
        usage_source = nested_usage
    if usage_source is not None:
        normalized = normalize_usage(usage_source)
        if normalized is not None:
            out["usage"] = normalized
            state.usage_seen = True

    return out


def is_emitted_chunk(chunk: dict[str, Any]) -> bool:
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        content = delta.get("content")
        if isinstance(content, str) and content != "":
            return True
        if isinstance(content, list) and content:
            return True
        for key in _REASONING_SCAN_KEYS:
            value = delta.get(key)
            if isinstance(value, str) and value != "":
                return True
            if isinstance(value, list) and value:
                return True
        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            return True
    return False


@dataclass
class ThinkingSplitState:
    buffered: str = ""
    mode: str | None = None  # None (undecided) | "inside" | "content"
    done: bool = False


_THINKING_SPLIT_CAP = 64 * 1024


def translate_thinking_split(
    state: ThinkingSplitState, text: str, tag: str = "think"
) -> tuple[str, str]:
    """Buffer leading content to split ``<tag>...</tag>`` into reasoning.

    Returns ``(reasoning_text, content_text)``.  The state disables splitting
    for the rest of the stream once the leading text is not an opening tag or
    the buffer cap is exceeded.
    """
    if state.done:
        return "", text
    state.buffered += text

    opening = f"<{tag}>"
    closing = f"</{tag}>"

    if state.mode is None:
        stripped = state.buffered.lstrip()
        if not stripped:
            if len(state.buffered) > _THINKING_SPLIT_CAP:
                out = state.buffered
                state.buffered = ""
                state.done = True
                state.mode = "content"
                return "", out
            return "", ""
        if stripped.startswith(opening):
            state.mode = "inside"
        elif opening.startswith(stripped):
            # Partial opening tag: wait for more text.
            if len(state.buffered) > _THINKING_SPLIT_CAP:
                out = state.buffered
                state.buffered = ""
                state.done = True
                state.mode = "content"
                return "", out
            return "", ""
        else:
            out = state.buffered
            state.buffered = ""
            state.done = True
            state.mode = "content"
            return "", out

    # mode == "inside"
    close_idx = state.buffered.find(closing)
    if close_idx != -1:
        open_idx = state.buffered.find(opening)
        if open_idx != -1:
            reasoning = state.buffered[open_idx + len(opening) : close_idx]
        else:
            reasoning = state.buffered[:close_idx]
        remaining = state.buffered[close_idx + len(closing) :]
        state.buffered = ""
        state.done = True
        state.mode = "content"
        return reasoning, remaining

    if len(state.buffered) > _THINKING_SPLIT_CAP:
        out = state.buffered
        state.buffered = ""
        state.done = True
        state.mode = "content"
        return "", out
    return "", ""
