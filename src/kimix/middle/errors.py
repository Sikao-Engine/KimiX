"""Error classification, masking and OpenAI-shaped error payloads.

This module owns the middle's error tables and masking helpers.  It must not
import ``kimix.utils`` (or any of its submodules such as ``api_keys``).
"""

from __future__ import annotations

import asyncio
import math
import regex as re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import Enum
from typing import Any, Iterable, Mapping

import httpx
import orjson


class UpstreamIdleTimeout(Exception):
    """Raised when an upstream stream stalls past its idle timeout."""


class FailKind(Enum):
    ROTATE_AUTH = "auth"
    ROTATE_QUOTA = "quota"
    ROTATE_RATE = "rate_limit"
    ROTATE_SERVER = "server"
    ROTATE_NETWORK = "network"
    ROTATE_TIMEOUT = "timeout"
    DETERMINISTIC = "deterministic"
    CLIENT_ABORT = "client_abort"


ROTATE_KINDS = frozenset(
    {
        FailKind.ROTATE_AUTH,
        FailKind.ROTATE_QUOTA,
        FailKind.ROTATE_RATE,
        FailKind.ROTATE_SERVER,
        FailKind.ROTATE_NETWORK,
        FailKind.ROTATE_TIMEOUT,
    }
)

# Structured code/type hints (checked case-insensitively).
_STRUCTURED_CODE_MAP: dict[str, FailKind] = {
    "invalid_api_key": FailKind.ROTATE_AUTH,
    "authentication_error": FailKind.ROTATE_AUTH,
    "permission_error": FailKind.ROTATE_AUTH,
    "invalid_authentication": FailKind.ROTATE_AUTH,
    "account_deactivated": FailKind.ROTATE_AUTH,
    "insufficient_quota": FailKind.ROTATE_QUOTA,
    "insufficient_credits": FailKind.ROTATE_QUOTA,
    "insufficient_user_quota": FailKind.ROTATE_QUOTA,
    "billing_hard_limit_reached": FailKind.ROTATE_QUOTA,
    "quota_exceeded": FailKind.ROTATE_QUOTA,
    "credits_exhausted": FailKind.ROTATE_QUOTA,
    "rate_limit_exceeded": FailKind.ROTATE_RATE,
    "rate_limit_error": FailKind.ROTATE_RATE,
    "too_many_requests": FailKind.ROTATE_RATE,
    "server_error": FailKind.ROTATE_SERVER,
    "internal_error": FailKind.ROTATE_SERVER,
    "overloaded": FailKind.ROTATE_SERVER,
    "overloaded_error": FailKind.ROTATE_SERVER,
    "service_unavailable": FailKind.ROTATE_SERVER,
    "api_connection_error": FailKind.ROTATE_NETWORK,
    "timeout": FailKind.ROTATE_TIMEOUT,
    "request_timeout": FailKind.ROTATE_TIMEOUT,
}

_CONTEXT_OVERFLOW_CODES = frozenset({"context_length_exceeded"})

_CONTEXT_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "too many tokens",
    "prompt is too long",
    "input is too long",
    "context length",
)

QUOTA_TEXT_MARKERS = (
    "usage limit",
    "insufficient credit",
    "out of credits",
    "spending limit",
    "credits reach zero",
    "exceeded your usage",
    "quota exhausted",
    "insufficient_quota",
    "exceeded your current quota",
    "credit balance",
)

RATE_TEXT_MARKERS = (
    "rate limit",
    "too many requests",
    "rate_limit",
)

_UNSUPPORTED_PARAM_MARKERS = (
    "unrecognized request argument",
    "unknown field",
    "unknown parameter",
    "not supported",
    "unsupported",
    "unexpected keyword",
    "extra fields not permitted",
    "extra inputs are not permitted",
)

_REASONING_ALWAYS_RE = re.compile(
    r"reasoning_content\s+in\s+the\s+thinking\s+mode\s+must\s+be\s+passed\s+back\s+to\s+the\s+api",
    re.IGNORECASE,
)

_REASONING_NEVER_MARKERS = (
    "unknown field",
    "extra fields",
    "extra inputs",
    "not permitted",
    "unexpected",
)

# Common request parameter names used to pick a plausible name out of an
# upstream 400 message when the wording varies.
_KNOWN_PARAM_NAMES = (
    "stream_options",
    "parallel_tool_calls",
    "logit_bias",
    "reasoning_effort",
    "max_completion_tokens",
    "max_tokens",
    "response_format",
    "prompt_cache_key",
    "top_logprobs",
    "logprobs",
    "tool_choice",
    "presence_penalty",
    "frequency_penalty",
    "temperature",
    "top_p",
    "stop",
    "seed",
    "tools",
    "messages",
    "stream",
    "model",
    "user",
    "n",
)

_STOPWORD_IDENTIFIERS = frozenset(
    {
        "error",
        "the",
        "a",
        "an",
        "this",
        "that",
        "unknown",
        "unrecognized",
        "unsupported",
        "not",
        "supported",
        "field",
        "fields",
        "parameter",
        "parameters",
        "argument",
        "arguments",
        "input",
        "inputs",
        "request",
        "message",
        "type",
        "value",
        "extra",
        "unexpected",
        "permitted",
        "keyword",
        "supplied",
        "invalid",
        "api",
    }
)

_MAX_MESSAGE_CHARS = 2000


def mask_key(key: str | None) -> str:
    key = key or ""
    if not key:
        return "<empty>"
    if len(key) <= 12:
        return f"{key[:2]}***"
    return f"{key[:6]}...{key[-4:]}"


def _redact_with_secrets(text: str, secrets: Iterable[str]) -> str:
    result = text
    for secret in secrets:
        if not secret:
            continue
        result = result.replace(f"Bearer {secret}", mask_key(secret))
        result = result.replace(secret, mask_key(secret))
    return result


def redact(text: str, secrets: Iterable[str] = (), *, max_len: int = _MAX_MESSAGE_CHARS) -> str:
    result = _redact_with_secrets(text, secrets)
    if len(result) > max_len:
        result = result[:max_len]
    return result


def _header_get(headers: Mapping[str, Any] | None, name: str) -> str | None:
    if not headers:
        return None
    try:
        value = headers.get(name)
    except Exception:
        value = None
    if value is not None:
        return str(value)
    lowered = name.lower()
    for key, val in headers.items():
        if str(key).lower() == lowered:
            return str(val)
    return None


def parse_retry_after(headers: Mapping[str, Any] | None) -> float | None:
    raw = _header_get(headers, "retry-after")
    if raw is None:
        return None
    raw = raw.strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        try:
            dt = parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        value = (dt - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(value):
        return None
    return max(0.0, value)


# Friendly alias used in the specification prose.
retry_after_s = parse_retry_after


@dataclass
class ClassifiedError:
    kind: FailKind
    status: int | None = None
    code: str | None = None
    type: str | None = None
    message: str = ""
    param: str | None = None
    retry_after_s: float | None = None
    context_overflow: bool = False
    redirect_location: str | None = None
    unsupported_param: str | None = None
    reasoning_echo_hint: str | None = None
    excerpt: str = ""

    @property
    def kind_value(self) -> str:
        return self.kind.value


def _coerce_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    return None


def _extract_unsupported_param(message: str) -> str | None:
    # 1) Quoted / backticked identifiers.
    for match in re.finditer(r"['\"`]([A-Za-z_][A-Za-z0-9_]{1,63})['\"`]", message):
        candidate = match.group(1)
        if candidate.lower() not in _STOPWORD_IDENTIFIERS:
            return candidate
    # 2) "<argument|parameter|field|input|keyword> ... : name" forms.
    for match in re.finditer(
        r"(?:argument|arguments|parameter|parameters|field|fields|input|inputs|keyword)\b[^:\n]*:\s*['\"`]?([A-Za-z_][A-Za-z0-9_]{1,63})",
        message,
        re.IGNORECASE,
    ):
        candidate = match.group(1)
        if candidate.lower() not in _STOPWORD_IDENTIFIERS:
            return candidate
    # 3) Known parameter names mentioned as whole words (earliest wins).
    lower = message.lower()
    best: tuple[int, str] | None = None
    for name in _KNOWN_PARAM_NAMES:
        idx = lower.find(name.lower())
        if idx != -1:
            # ensure word-ish boundary
            before = lower[idx - 1] if idx > 0 else " "
            after_idx = idx + len(name)
            after = lower[after_idx] if after_idx < len(lower) else " "
            if (before.isalnum() or before == "_") or (after.isalnum() or after == "_"):
                continue
            if best is None or idx < best[0]:
                best = (idx, name)
    if best is not None:
        return best[1]
    # 4) Trailing bare identifier after a marker phrase.
    for match in re.finditer(
        r"(?:unrecognized request argument|unknown parameter|unknown field|unexpected keyword(?: argument)?|unsupported (?:parameter|argument)|extra (?:inputs|fields) (?:are|is) not permitted|not supported)\s*(?:supplied|provided|given)?\s*[:\-]?\s*([A-Za-z_][A-Za-z0-9_]{1,63})",
        message,
        re.IGNORECASE,
    ):
        candidate = match.group(1)
        if candidate.lower() not in _STOPWORD_IDENTIFIERS:
            return candidate
    return None


def _has_any_marker(lower_text: str, markers: Iterable[str]) -> bool:
    return any(marker in lower_text for marker in markers)


def classify_status_error(
    status: int | None,
    headers: Mapping[str, Any] | None,
    body: bytes | dict | None,
    *,
    secrets: Iterable[str] = (),
) -> ClassifiedError:
    secrets_tuple = tuple(s for s in secrets if s)
    retry_after = parse_retry_after(headers)

    raw_text = ""
    payload: dict[str, Any] | None = None
    if isinstance(body, bytes):
        raw_text = body.decode("utf-8", errors="replace")
        try:
            parsed = orjson.loads(body)
            if isinstance(parsed, dict):
                payload = parsed
        except Exception:
            payload = None
    elif isinstance(body, dict):
        payload = body
        try:
            raw_text = orjson.dumps(body).decode("utf-8", errors="replace")
        except Exception:
            raw_text = str(body)
    elif body is not None:
        raw_text = str(body)

    excerpt = redact(raw_text, secrets_tuple)

    code_raw: Any = None
    type_raw: Any = None
    msg_raw: Any = None
    param_raw: Any = None
    top_type_raw: Any = None

    if payload is not None:
        top_type_raw = payload.get("type")
        err = payload.get("error")
        if isinstance(err, dict):
            code_raw = err.get("code")
            type_raw = err.get("type")
            msg_raw = err.get("message")
            param_raw = err.get("param")
            if code_raw is None:
                code_raw = payload.get("code")
            if msg_raw is None:
                msg_raw = payload.get("message")
            if param_raw is None:
                param_raw = payload.get("param")
        elif isinstance(err, str):
            msg_raw = err
            code_raw = payload.get("code")
            type_raw = payload.get("type")
            param_raw = payload.get("param")
        else:
            code_raw = payload.get("code")
            type_raw = payload.get("type")
            msg_raw = payload.get("message")
            param_raw = payload.get("param")

    code_str = _coerce_str(code_raw)
    type_str = _coerce_str(type_raw)
    param_str = _coerce_str(param_raw)
    if isinstance(msg_raw, str):
        message = redact(msg_raw, secrets_tuple)
    elif msg_raw is not None:
        try:
            message = redact(orjson.dumps(msg_raw).decode("utf-8", errors="replace"), secrets_tuple)
        except Exception:
            message = redact(str(msg_raw), secrets_tuple)
    elif raw_text:
        message = redact(raw_text, secrets_tuple)
    else:
        message = f"upstream returned HTTP {status}" if status is not None else "upstream error"

    candidates: list[str] = []
    for value in (code_raw, type_raw, top_type_raw):
        if isinstance(value, str) and value.strip():
            candidates.append(value.strip().lower())

    lower_message = message.lower()
    message_no_backticks = message.replace("`", "")
    reasoning_always = bool(_REASONING_ALWAYS_RE.search(message_no_backticks))
    reasoning_never = "reasoning_content" in lower_message and _has_any_marker(
        lower_message, _REASONING_NEVER_MARKERS
    )
    reasoning_hint = "always" if reasoning_always else ("never" if reasoning_never else None)

    # 2. Structured code / type hints.
    for candidate in candidates:
        if candidate in _CONTEXT_OVERFLOW_CODES:
            return ClassifiedError(
                kind=FailKind.DETERMINISTIC,
                status=status,
                code="context_length_exceeded",
                type=type_str,
                message=message,
                param=param_str,
                retry_after_s=retry_after,
                context_overflow=True,
                reasoning_echo_hint=reasoning_hint,
                excerpt=excerpt,
            )
        if candidate in _STRUCTURED_CODE_MAP:
            return ClassifiedError(
                kind=_STRUCTURED_CODE_MAP[candidate],
                status=status,
                code=code_str or _coerce_str(type_raw),
                type=type_str,
                message=message,
                param=param_str,
                retry_after_s=retry_after,
                reasoning_echo_hint=reasoning_hint,
                excerpt=excerpt,
            )

    # 3. Status code checks.
    if status is not None:
        if 300 <= status <= 399:
            location = _header_get(headers, "location")
            if location is not None:
                location = redact(location, secrets_tuple)
            return ClassifiedError(
                kind=FailKind.DETERMINISTIC,
                status=status,
                code="upstream_redirect_refused",
                type=type_str,
                message=message or f"upstream redirect refused (HTTP {status})",
                param=param_str,
                retry_after_s=retry_after,
                redirect_location=location,
                reasoning_echo_hint=reasoning_hint,
                excerpt=excerpt,
            )
        if status in (401, 403):
            return ClassifiedError(
                kind=FailKind.ROTATE_AUTH,
                status=status,
                code=code_str,
                type=type_str,
                message=message,
                param=param_str,
                retry_after_s=retry_after,
                reasoning_echo_hint=reasoning_hint,
                excerpt=excerpt,
            )
        if status == 402:
            return ClassifiedError(
                kind=FailKind.ROTATE_QUOTA,
                status=status,
                code=code_str,
                type=type_str,
                message=message,
                param=param_str,
                retry_after_s=retry_after,
                reasoning_echo_hint=reasoning_hint,
                excerpt=excerpt,
            )
        if status == 429:
            return ClassifiedError(
                kind=FailKind.ROTATE_RATE,
                status=status,
                code=code_str,
                type=type_str,
                message=message,
                param=param_str,
                retry_after_s=retry_after,
                reasoning_echo_hint=reasoning_hint,
                excerpt=excerpt,
            )
        if status == 408:
            return ClassifiedError(
                kind=FailKind.ROTATE_TIMEOUT,
                status=status,
                code=code_str,
                type=type_str,
                message=message,
                param=param_str,
                retry_after_s=retry_after,
                reasoning_echo_hint=reasoning_hint,
                excerpt=excerpt,
            )
        if 500 <= status <= 599:
            return ClassifiedError(
                kind=FailKind.ROTATE_SERVER,
                status=status,
                code=code_str,
                type=type_str,
                message=message,
                param=param_str,
                retry_after_s=retry_after,
                reasoning_echo_hint=reasoning_hint,
                excerpt=excerpt,
            )

    # 4. Text scan of the redacted message.
    if _has_any_marker(lower_message, _CONTEXT_OVERFLOW_MARKERS):
        return ClassifiedError(
            kind=FailKind.DETERMINISTIC,
            status=status,
            code="context_length_exceeded",
            type=type_str,
            message=message,
            param=param_str,
            retry_after_s=retry_after,
            context_overflow=True,
            reasoning_echo_hint=reasoning_hint,
            excerpt=excerpt,
        )

    if _has_any_marker(lower_message, QUOTA_TEXT_MARKERS):
        return ClassifiedError(
            kind=FailKind.ROTATE_QUOTA,
            status=status,
            code=code_str,
            type=type_str,
            message=message,
            param=param_str,
            retry_after_s=retry_after,
            reasoning_echo_hint=reasoning_hint,
            excerpt=excerpt,
        )

    if _has_any_marker(lower_message, RATE_TEXT_MARKERS):
        return ClassifiedError(
            kind=FailKind.ROTATE_RATE,
            status=status,
            code=code_str,
            type=type_str,
            message=message,
            param=param_str,
            retry_after_s=retry_after,
            reasoning_echo_hint=reasoning_hint,
            excerpt=excerpt,
        )

    unsupported: str | None = None
    if _has_any_marker(lower_message, _UNSUPPORTED_PARAM_MARKERS):
        unsupported = _extract_unsupported_param(message)

    return ClassifiedError(
        kind=FailKind.DETERMINISTIC,
        status=status,
        code=code_str,
        type=type_str,
        message=message,
        param=param_str,
        retry_after_s=retry_after,
        unsupported_param=unsupported,
        reasoning_echo_hint=reasoning_hint,
        excerpt=excerpt,
    )


def classify_exception(exc: BaseException) -> ClassifiedError:
    message = redact(str(exc) or exc.__class__.__name__)
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException, UpstreamIdleTimeout)):
        return ClassifiedError(
            kind=FailKind.ROTATE_TIMEOUT,
            message=message or "upstream timeout",
            excerpt=message,
        )
    if isinstance(exc, (httpx.HTTPError, OSError)):
        return ClassifiedError(
            kind=FailKind.ROTATE_NETWORK,
            message=message or "upstream network error",
            excerpt=message,
        )
    return ClassifiedError(
        kind=FailKind.DETERMINISTIC,
        message=message,
        excerpt=message,
    )


def openai_error_payload(
    message: str,
    *,
    type_: str,
    code: str | None,
    param: str | None = None,
    middle: dict[str, Any] | None = None,
    error_detail: bool = True,
) -> dict[str, Any]:
    error: dict[str, Any] = {
        "message": message,
        "type": type_,
        "code": code,
        "param": param,
    }
    if error_detail and middle is not None:
        error["middle"] = middle
    return {"error": error}


def sse_error_frame(payload: dict[str, Any], *, include_done: bool = True) -> bytes:
    frame = b"data: " + orjson.dumps(payload) + b"\n\n"
    if include_done:
        frame += b"data: [DONE]\n\n"
    return frame


@dataclass
class AttemptRecord:
    provider: str
    key: str
    status: int | None
    kind: str
    code: str | None
    ms: int
    rotated: bool = False
    emitted: bool = False
    type: str | None = None
    message: str = ""
    param: str | None = None
    context_overflow: bool = False
    redirect_location: str | None = None
    unsupported_param: str | None = None
    reasoning_echo_hint: str | None = None
    adaptive_retries: int = 0

    @classmethod
    def from_classified(
        cls,
        *,
        provider: str,
        key: str,
        classified: ClassifiedError,
        ms: int,
        rotated: bool = False,
        emitted: bool = False,
        adaptive_retries: int = 0,
    ) -> "AttemptRecord":
        return cls(
            provider=provider,
            key=key,
            status=classified.status,
            kind=classified.kind.value,
            code=classified.code,
            ms=int(ms),
            rotated=rotated,
            emitted=emitted,
            type=classified.type,
            message=classified.message,
            param=classified.param,
            context_overflow=classified.context_overflow,
            redirect_location=classified.redirect_location,
            unsupported_param=classified.unsupported_param,
            reasoning_echo_hint=classified.reasoning_echo_hint,
            adaptive_retries=adaptive_retries,
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "provider": self.provider,
            "key": mask_key(self.key),
            "status": self.status,
            "kind": self.kind,
            "code": self.code,
            "ms": int(self.ms),
            "rotated": bool(self.rotated),
            "emitted": bool(self.emitted),
        }
        if self.adaptive_retries:
            data["adaptive_retries"] = int(self.adaptive_retries)
        return data


@dataclass
class TerminalError:
    status: int
    payload: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)


def _kind_value(kind: str | FailKind) -> str:
    if isinstance(kind, FailKind):
        return kind.value
    return str(kind)


def _earliest_cooldown_remaining(
    cooldown_map: Mapping[str, Any] | None,
    attempted_aliases: list[str],
    now: float,
) -> float | None:
    if not cooldown_map:
        return None
    values: list[float] = []
    for alias in attempted_aliases:
        exp = cooldown_map.get(alias)
        if isinstance(exp, (int, float)) and not isinstance(exp, bool) and exp > now:
            values.append(float(exp) - now)
    if not values:
        return None
    return min(values)


def map_terminal_error(
    attempts: list[AttemptRecord],
    *,
    configured_alias_count: int,
    explicit_fallback_false: bool,
    settings: Any,
    ring_snapshot: dict[str, Any] | None = None,
    available: list[str] | None = None,
    cooldown_map: Mapping[str, Any] | None = None,
    now: float | None = None,
    skipped_reason: str | None = None,
    error_detail: bool | None = None,
) -> TerminalError:
    now_ts = time.time() if now is None else now
    detail = settings.error_detail if error_detail is None else bool(error_detail)

    if not attempts:
        payload = openai_error_payload(
            "All providers failed.",
            type_="upstream_unavailable",
            code="upstream_unavailable",
            middle=(
                {"attempts": [], "ring": ring_snapshot or {}, "available": available or []}
                if detail
                else None
            ),
            error_detail=detail,
        )
        return TerminalError(status=503, payload=payload, headers={})

    last = attempts[-1]
    kind = _kind_value(last.kind)
    attempt_secrets = tuple(a.key for a in attempts if a.key)
    last_msg = redact(last.message or last.code or "upstream error", attempt_secrets)
    multi = len(attempts) > 1

    headers: dict[str, str] = {}
    param: str | None = last.param
    deterministic_prefix = f"[{last.provider}] {last_msg}"
    rotate_message = (
        f"All providers failed. Last: {last.provider}: {last_msg}"
        if multi
        else f"{last.provider}: {last_msg}"
    )

    if kind == "auth":
        if explicit_fallback_false:
            status = 401
            error_type = "authentication_error"
            code = "invalid_api_key"
        elif configured_alias_count >= 2:
            status = 502
            error_type = "upstream_auth_failed"
            code = "upstream_auth_failed"
        else:
            status = 401
            error_type = "authentication_error"
            code = "invalid_api_key"
        message = rotate_message
    elif kind == "quota":
        status = 429
        error_type = "insufficient_quota"
        code = "insufficient_quota"
        remaining = _earliest_cooldown_remaining(
            cooldown_map, [a.provider for a in attempts], now_ts
        )
        if remaining is None:
            remaining = max(0.0, float(settings.cooldown_max_s))
        headers["Retry-After"] = str(int(max(0.0, remaining)))
        message = rotate_message
        param = None
    elif kind == "rate_limit":
        status = 429
        error_type = "rate_limit_exceeded"
        code = "rate_limit_exceeded"
        remaining = _earliest_cooldown_remaining(
            cooldown_map, [a.provider for a in attempts], now_ts
        )
        if remaining is None:
            remaining = max(0.0, float(settings.cooldown_base_s))
        headers["Retry-After"] = str(int(math.ceil(max(0.0, remaining))))
        message = rotate_message
        param = None
    elif kind in ("server", "network", "timeout"):
        status = 503
        error_type = "upstream_unavailable"
        code = "upstream_unavailable"
        message = rotate_message
        param = None
    else:
        # DETERMINISTIC (or unknown kinds treated as deterministic)
        if last.context_overflow:
            status = 400
            error_type = "invalid_request_error"
            code = "context_length_exceeded"
            message = deterministic_prefix
            param = None
        elif last.redirect_location is not None or last.code == "upstream_redirect_refused":
            status = 502
            error_type = "upstream_error"
            code = "upstream_redirect_refused"
            location = redact(last.redirect_location or "(unknown)", attempt_secrets)
            message = f"[{last.provider}] upstream redirect refused (Location: {location})"
            param = None
        else:
            if last.status is not None and 400 <= last.status < 500:
                status = last.status
            elif last.unsupported_param is not None and last.status is None:
                status = 400
            else:
                status = 502
            error_type = last.type or (
                "invalid_request_error" if status == 400 else "upstream_error"
            )
            code = last.code or (
                "invalid_request_error" if status == 400 else "upstream_error"
            )
            message = deterministic_prefix
        if multi:
            message = f"All providers failed. Last: {message}"

    middle: dict[str, Any] | None = None
    if detail:
        max_attempts = getattr(settings, "max_attempts", None)
        if not isinstance(max_attempts, int) or max_attempts < 1:
            max_attempts = max(1, configured_alias_count * 2)
        middle = {
            "attempts": [a.to_dict() for a in attempts[:max_attempts]],
            "ring": ring_snapshot or {},
            "available": available or [],
        }
        if skipped_reason:
            middle["skipped_reason"] = skipped_reason

    payload = openai_error_payload(
        message,
        type_=error_type,
        code=code,
        param=param,
        middle=middle,
        error_detail=detail,
    )
    return TerminalError(status=status, payload=payload, headers=headers)
