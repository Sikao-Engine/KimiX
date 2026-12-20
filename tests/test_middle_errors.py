from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import asyncio

import httpx
import orjson
import pytest

from kimix.middle.config import MiddleSettings
from kimix.middle.errors import (
    AttemptRecord,
    FailKind,
    UpstreamIdleTimeout,
    classify_exception,
    classify_status_error,
    map_terminal_error,
    mask_key,
    openai_error_payload,
    parse_retry_after,
    redact,
    sse_error_frame,
)


def _classified(
    kind: FailKind,
    *,
    status: int | None = 400,
    code: str | None = None,
    message: str = "boom",
    type_: str | None = "invalid_request_error",
    param: str | None = None,
    context_overflow: bool = False,
    redirect_location: str | None = None,
    unsupported_param: str | None = None,
):
    return classify_status_error(
        status,
        {},
        {
            "error": {
                "message": message,
                "type": type_,
                "code": code,
                "param": param,
            }
        },
    )


def test_mask_key_edge_cases() -> None:
    assert mask_key(None) == "<empty>"
    assert mask_key("") == "<empty>"
    assert mask_key("short") == "sh***"
    assert mask_key("123456789012") == "12***"
    assert mask_key("sk-abcdef-1234567890") == "sk-abc...7890"


def test_redact_secrets_and_truncation() -> None:
    secret = "sk-verysecret-0123456789"
    text = f"Authorization: Bearer {secret}; key={secret}; " + "x" * 5000
    out = redact(text, [secret])
    assert secret not in out
    assert "sk-ver...6789" in out
    assert "Bearer" not in out
    assert len(out) <= 2000


def test_retry_after_parsing() -> None:
    assert parse_retry_after({"Retry-After": "5"}) == 5.0
    assert parse_retry_after({"retry-after": "1.5"}) == 1.5
    assert parse_retry_after({"Retry-After": "-3"}) == 0.0
    assert parse_retry_after({"Retry-After": "not-a-number"}) is None
    assert parse_retry_after({}) is None
    future = datetime.now(timezone.utc) + timedelta(seconds=30)
    parsed = parse_retry_after({"Retry-After": format_datetime(future, usegmt=True)})
    assert parsed is not None and 10 < parsed <= 35


@pytest.mark.parametrize(
    "status,kind",
    [
        (401, FailKind.ROTATE_AUTH),
        (403, FailKind.ROTATE_AUTH),
        (402, FailKind.ROTATE_QUOTA),
        (429, FailKind.ROTATE_RATE),
        (408, FailKind.ROTATE_TIMEOUT),
        (500, FailKind.ROTATE_SERVER),
        (529, FailKind.ROTATE_SERVER),
    ],
)
def test_status_code_classification(status: int, kind: FailKind) -> None:
    classified = classify_status_error(status, {}, b'{"error":{"message":"x"}}')
    assert classified.kind == kind
    assert classified.status == status


def test_structured_code_classification() -> None:
    cases = [
        ({"code": "invalid_api_key"}, FailKind.ROTATE_AUTH),
        ({"code": "insufficient_quota"}, FailKind.ROTATE_QUOTA),
        ({"code": "insufficient_credits"}, FailKind.ROTATE_QUOTA),
        ({"code": "rate_limit_exceeded"}, FailKind.ROTATE_RATE),
        ({"code": "server_error"}, FailKind.ROTATE_SERVER),
        ({"type": "overloaded_error"}, FailKind.ROTATE_SERVER),
        ({"code": "api_connection_error"}, FailKind.ROTATE_NETWORK),
        ({"code": "request_timeout"}, FailKind.ROTATE_TIMEOUT),
        ({"type": "authentication_error"}, FailKind.ROTATE_AUTH),
    ]
    for error_fields, expected in cases:
        payload = {"error": {"message": "oops", **error_fields}}
        classified = classify_status_error(400, {}, payload)
        assert classified.kind == expected, error_fields


def test_structured_context_overflow() -> None:
    payload = {"error": {"message": "too long", "code": "context_length_exceeded"}}
    classified = classify_status_error(400, {}, payload)
    assert classified.kind == FailKind.DETERMINISTIC
    assert classified.context_overflow is True
    assert classified.code == "context_length_exceeded"


@pytest.mark.parametrize(
    "marker",
    [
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
    ],
)
def test_quota_text_markers_on_400(marker: str) -> None:
    classified = classify_status_error(
        400, {}, {"error": {"message": f"Upstream says: {marker} reached"}}
    )
    assert classified.kind == FailKind.ROTATE_QUOTA


@pytest.mark.parametrize("marker", ["rate limit", "too many requests", "rate_limit"])
def test_rate_text_markers_on_400(marker: str) -> None:
    classified = classify_status_error(
        400, {}, {"error": {"message": f"Error: {marker} exceeded"}}
    )
    assert classified.kind == FailKind.ROTATE_RATE


@pytest.mark.parametrize(
    "text",
    [
        "maximum context length is 128000 tokens",
        "context window exceeded",
        "too many tokens",
        "prompt is too long",
        "input is too long",
        "context length exceeded",
    ],
)
def test_context_overflow_text_markers(text: str) -> None:
    classified = classify_status_error(400, {}, {"error": {"message": text}})
    assert classified.kind == FailKind.DETERMINISTIC
    assert classified.context_overflow is True
    assert classified.code == "context_length_exceeded"


def test_reasoning_echo_hints() -> None:
    always = classify_status_error(
        400,
        {},
        {
            "error": {
                "message": "`reasoning_content` in the thinking mode must be passed back to the API."
            }
        },
    )
    assert always.reasoning_echo_hint == "always"

    never = classify_status_error(
        400,
        {},
        {"error": {"message": "unknown field reasoning_content is not permitted"}},
    )
    assert never.reasoning_echo_hint == "never"
    assert never.kind == FailKind.DETERMINISTIC


@pytest.mark.parametrize(
    "message,expected",
    [
        ("Unrecognized request argument supplied: stream_options", "stream_options"),
        ("Unknown parameter 'logit_bias'", "logit_bias"),
        ("unexpected keyword argument 'parallel_tool_calls'", "parallel_tool_calls"),
        ("unsupported parameter: reasoning_effort", "reasoning_effort"),
        ("Unknown field `response_format`", "response_format"),
        ("max_completion_tokens is not supported", "max_completion_tokens"),
    ],
)
def test_unsupported_param_extraction(message: str, expected: str) -> None:
    classified = classify_status_error(400, {}, {"error": {"message": message}})
    assert classified.kind == FailKind.DETERMINISTIC
    assert classified.unsupported_param == expected


def test_unsupported_param_without_name_is_none() -> None:
    classified = classify_status_error(
        400, {}, {"error": {"message": "Extra inputs are not permitted"}}
    )
    assert classified.kind == FailKind.DETERMINISTIC
    assert classified.unsupported_param is None


def test_redirect_refused_classification() -> None:
    classified = classify_status_error(
        302,
        {"Location": "https://evil.test/next", "Retry-After": "7"},
        b"redirect",
    )
    assert classified.kind == FailKind.DETERMINISTIC
    assert classified.code == "upstream_redirect_refused"
    assert classified.redirect_location == "https://evil.test/next"
    assert classified.retry_after_s == 7.0


def test_non_json_body_and_excerpt_redaction() -> None:
    body = b"<html> bad gateway " + b"x" * 3000
    classified = classify_status_error(502, {}, body, secrets=["sk-secret-0123456789"])
    assert classified.kind == FailKind.ROTATE_SERVER
    assert len(classified.excerpt) <= 2000
    text = classify_status_error(
        400,
        {},
        {"error": {"message": "bad key sk-secret-0123456789"}},
        secrets=["sk-secret-0123456789"],
    )
    assert "sk-secret-0123456789" not in text.message
    assert "sk-sec...6789" in text.message


def test_classify_exception() -> None:
    assert classify_exception(TimeoutError("slow")).kind == FailKind.ROTATE_TIMEOUT
    assert classify_exception(asyncio.TimeoutError()).kind == FailKind.ROTATE_TIMEOUT
    assert (
        classify_exception(httpx.TimeoutException("t")).kind == FailKind.ROTATE_TIMEOUT
    )
    assert classify_exception(UpstreamIdleTimeout("idle")).kind == FailKind.ROTATE_TIMEOUT
    assert classify_exception(httpx.ConnectError("refused")).kind == FailKind.ROTATE_NETWORK
    assert classify_exception(OSError("dns")).kind == FailKind.ROTATE_NETWORK
    assert classify_exception(ValueError("weird")).kind == FailKind.DETERMINISTIC


def test_openai_error_payload_and_sse_frame() -> None:
    payload = openai_error_payload(
        "msg", type_="t", code="c", middle={"attempts": []}
    )
    assert payload == {
        "error": {
            "message": "msg",
            "type": "t",
            "code": "c",
            "param": None,
            "middle": {"attempts": []},
        }
    }
    no_detail = openai_error_payload(
        "msg", type_="t", code="c", middle={"attempts": []}, error_detail=False
    )
    assert "middle" not in no_detail["error"]
    no_middle = openai_error_payload("msg", type_="t", code="c")
    assert "middle" not in no_middle["error"]

    frame = sse_error_frame(payload)
    assert frame.startswith(b"data: ")
    assert frame.endswith(b"data: [DONE]\n\n")
    json_part = frame.split(b"\n\n")[0][len(b"data: ") :]
    assert orjson.loads(json_part) == payload


def _attempt(
    provider: str,
    classified,
    *,
    rotated: bool = True,
    emitted: bool = False,
    ms: int = 100,
    key: str | None = None,
):
    return AttemptRecord.from_classified(
        provider=provider,
        key=key if key is not None else f"sk-{provider}-0123456789",
        classified=classified,
        ms=ms,
        rotated=rotated,
        emitted=emitted,
    )


def test_terminal_auth_mapping_rules() -> None:
    auth = classify_status_error(401, {}, {"error": {"message": "bad key"}})
    attempts = [_attempt("first_model", auth)]
    settings = MiddleSettings()
    terminal = map_terminal_error(
        attempts,
        configured_alias_count=2,
        explicit_fallback_false=False,
        settings=settings,
        available=["auto", "first_model", "second_model"],
    )
    assert terminal.status == 502
    assert terminal.payload["error"]["type"] == "upstream_auth_failed"
    assert terminal.payload["error"]["code"] == "upstream_auth_failed"

    terminal_single = map_terminal_error(
        attempts,
        configured_alias_count=1,
        explicit_fallback_false=False,
        settings=settings,
    )
    assert terminal_single.status == 401
    assert terminal_single.payload["error"]["type"] == "authentication_error"
    assert terminal_single.payload["error"]["code"] == "invalid_api_key"

    terminal_explicit = map_terminal_error(
        attempts,
        configured_alias_count=2,
        explicit_fallback_false=True,
        settings=settings,
    )
    assert terminal_explicit.status == 401
    assert terminal_explicit.payload["error"]["code"] == "invalid_api_key"


def test_terminal_quota_and_rate_retry_after() -> None:
    quota = classify_status_error(
        402, {"Retry-After": "12"}, {"error": {"message": "usage limit"}}
    )
    assert quota.kind == FailKind.ROTATE_QUOTA
    now = 1000.0
    settings = MiddleSettings()
    terminal = map_terminal_error(
        [_attempt("p1", quota)],
        configured_alias_count=2,
        explicit_fallback_false=False,
        settings=settings,
        cooldown_map={"p1": now + 40.0, "p2": now + 10.0},
        now=now,
    )
    assert terminal.status == 429
    assert terminal.payload["error"]["type"] == "insufficient_quota"
    assert terminal.payload["error"]["code"] == "insufficient_quota"
    assert terminal.headers["Retry-After"] == "40"

    rate = classify_status_error(429, {}, {"error": {"message": "rate limit"}})
    terminal_rate = map_terminal_error(
        [_attempt("p1", rate)],
        configured_alias_count=2,
        explicit_fallback_false=False,
        settings=settings,
        cooldown_map={"p1": now + 7.2},
        now=now,
    )
    assert terminal_rate.status == 429
    assert terminal_rate.payload["error"]["code"] == "rate_limit_exceeded"
    assert terminal_rate.headers["Retry-After"] == "8"

    terminal_rate_default = map_terminal_error(
        [_attempt("p1", rate)],
        configured_alias_count=2,
        explicit_fallback_false=False,
        settings=settings,
        cooldown_map={},
        now=now,
    )
    assert terminal_rate_default.headers["Retry-After"] == str(int(settings.cooldown_base_s))


@pytest.mark.parametrize(
    "status,expected_status",
    [(500, 502), (429, 429)],
)
def test_terminal_server_mapping_and_mixed_kinds(status: int, expected_status: int) -> None:
    server = classify_status_error(503, {}, {"error": {"message": "down"}})
    network = classify_exception(httpx.ConnectError("refused"))
    timeout = classify_exception(TimeoutError("slow"))

    for classified in (server, network, timeout):
        terminal = map_terminal_error(
            [_attempt("p1", classified)],
            configured_alias_count=1,
            explicit_fallback_false=False,
            settings=MiddleSettings(),
        )
        assert terminal.status == 503
        assert terminal.payload["error"]["type"] == "upstream_unavailable"
        assert terminal.payload["error"]["code"] == "upstream_unavailable"

    # Last attempt's kind drives the mapping.
    quota = classify_status_error(402, {}, {"error": {"message": "quota"}})
    terminal_mixed = map_terminal_error(
        [_attempt("p1", quota), _attempt("p2", server)],
        configured_alias_count=2,
        explicit_fallback_false=False,
        settings=MiddleSettings(),
    )
    assert terminal_mixed.status == 503
    assert terminal_mixed.payload["error"]["message"].startswith(
        "All providers failed. Last: p2:"
    )


def test_terminal_deterministic_rows() -> None:
    settings = MiddleSettings()
    overflow = classify_status_error(
        400, {}, {"error": {"message": "maximum context length exceeded"}}
    )
    terminal = map_terminal_error(
        [_attempt("p1", overflow, rotated=False)],
        configured_alias_count=1,
        explicit_fallback_false=False,
        settings=settings,
    )
    assert terminal.status == 400
    assert terminal.payload["error"]["type"] == "invalid_request_error"
    assert terminal.payload["error"]["code"] == "context_length_exceeded"
    assert terminal.payload["error"]["message"].startswith("[p1] ")

    redirect = classify_status_error(
        301, {"Location": "https://other.test/x"}, b"moved"
    )
    terminal_redirect = map_terminal_error(
        [_attempt("p1", redirect, rotated=False)],
        configured_alias_count=1,
        explicit_fallback_false=False,
        settings=settings,
    )
    assert terminal_redirect.status == 502
    assert terminal_redirect.payload["error"]["code"] == "upstream_redirect_refused"
    assert "https://other.test/x" in terminal_redirect.payload["error"]["message"]

    param = classify_status_error(
        400,
        {},
        {
            "error": {
                "message": "bad param",
                "code": "invalid_request_error",
                "type": "invalid_request_error",
                "param": "temperature",
            }
        },
    )
    terminal_param = map_terminal_error(
        [_attempt("p1", param, rotated=False)],
        configured_alias_count=1,
        explicit_fallback_false=False,
        settings=settings,
    )
    assert terminal_param.status == 400
    assert terminal_param.payload["error"]["code"] == "invalid_request_error"
    assert terminal_param.payload["error"]["param"] == "temperature"
    assert terminal_param.payload["error"]["message"] == "[p1] bad param"

    unknown_4xx = classify_status_error(
        404, {}, {"error": {"message": "not here", "code": "nope"}}
    )
    terminal_404 = map_terminal_error(
        [_attempt("p1", unknown_4xx, rotated=False)],
        configured_alias_count=1,
        explicit_fallback_false=False,
        settings=settings,
    )
    assert terminal_404.status == 404

    unknown_500 = classify_status_error(
        200, {}, {"error": {"message": "odd", "code": "nope"}}
    )
    # status=200 is not 4xx -> deterministic fallback maps to 502
    terminal_200 = map_terminal_error(
        [_attempt("p1", unknown_500, rotated=False)],
        configured_alias_count=1,
        explicit_fallback_false=False,
        settings=settings,
    )
    assert terminal_200.status == 502


def test_error_middle_shape_and_bounds() -> None:
    quota = classify_status_error(
        402, {}, {"error": {"message": "usage limit", "code": "usage_limit"}}
    )
    settings = MiddleSettings(max_attempts=2)
    attempts = [
        _attempt("first_model", quota, key="sk-first_model-supersecret"),
        _attempt("second_model", quota, key="sk-second_model-supersecret"),
        _attempt("third_model", quota, key="sk-third_model-supersecret"),
    ]
    terminal = map_terminal_error(
        attempts,
        configured_alias_count=3,
        explicit_fallback_false=False,
        settings=settings,
        ring_snapshot={"cursor": 1, "cooldown": {"first_model": 123.0}},
        available=["auto", "first_model", "second_model", "third_model"],
        skipped_reason="fallback=false",
    )
    error = terminal.payload["error"]
    middle = error["middle"]
    assert len(middle["attempts"]) == 2
    assert middle["ring"] == {"cursor": 1, "cooldown": {"first_model": 123.0}}
    assert middle["available"] == ["auto", "first_model", "second_model", "third_model"]
    assert middle["skipped_reason"] == "fallback=false"
    entry = middle["attempts"][0]
    assert entry["provider"] == "first_model"
    assert entry["key"] == "sk-fir...cret"
    assert entry["kind"] == "quota"
    assert entry["status"] == 402
    assert entry["code"] == "usage_limit"
    assert entry["rotated"] is True
    assert entry["emitted"] is False
    assert isinstance(entry["ms"], int)
    dumped = orjson.dumps(terminal.payload).decode()
    assert "supersecret" not in dumped

    settings_off = MiddleSettings(error_detail=False)
    terminal_off = map_terminal_error(
        attempts[:1],
        configured_alias_count=1,
        explicit_fallback_false=False,
        settings=settings_off,
    )
    assert "middle" not in terminal_off.payload["error"]


def test_extract_unsupported_param_for_extra_inputs_and_terminal_redaction() -> None:
    classified = classify_status_error(
        400, {}, {"error": {"message": "Extra inputs are not permitted: foo_bar"}}
    )
    assert classified.unsupported_param == "foo_bar"
    leaky = classify_status_error(
        400,
        {},
        {"error": {"message": "bad request for key sk-abc-0123456789"}},
    )
    attempt = AttemptRecord.from_classified(
        provider="p1",
        key="sk-abc-0123456789",
        classified=leaky,
        ms=3,
        rotated=False,
    )
    terminal = map_terminal_error(
        [attempt],
        configured_alias_count=1,
        explicit_fallback_false=False,
        settings=MiddleSettings(),
    )
    assert "sk-abc-0123456789" not in terminal.payload["error"]["message"]
    assert "sk-abc...6789" in terminal.payload["error"]["message"]
