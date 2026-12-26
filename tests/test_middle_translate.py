from __future__ import annotations

import orjson
import pytest
import xxhash

from kimix.middle.config import MiddleSettings, ProviderConfig
from kimix.middle.translate import (
    CapabilityMismatchError,
    StreamState,
    ThinkingSplitState,
    UpstreamProtocolError,
    is_emitted_chunk,
    messages_have_image_url,
    normalize_finish_reason,
    normalize_usage,
    required_media_capabilities,
    resolve_desired_thinking,
    translate_non_stream_response,
    translate_request,
    translate_stream_chunk,
    translate_thinking_split,
)


def make_provider(**overrides) -> ProviderConfig:
    data = {
        "alias": "p1",
        "model": "upstream-model",
        "url": "https://p1.test/v1",
        "api_key": "sk-p1-0123456789",
        "max_context_size": 128000,
        "max_tokens": 32000,
    }
    data.update(overrides)
    return ProviderConfig(**data)


def _body(messages=None, **extra):
    body = {"model": "p1", "messages": messages or [{"role": "user", "content": "hi"}]}
    body.update(extra)
    return body


def _translate(body, provider=None, *, stream=False, echo="never", settings=None, param_memo=None, warned=None):
    return translate_request(
        body,
        provider or make_provider(),
        reasoning_echo_resolved=echo,
        stream=stream,
        settings=settings,
        param_memo=param_memo,
        warned=warned,
    )


def test_developer_becomes_system_and_content_string_preserved() -> None:
    body = _body(
        [
            {"role": "developer", "content": "rules"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
            {"role": "user", "content": [{"type": "text", "text": "part"}]},
        ]
    )
    out, warnings = _translate(body)
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert out["messages"][0]["content"] == "rules"
    assert isinstance(out["messages"][1]["content"], str)
    assert out["messages"][3]["content"] == [{"type": "text", "text": "part"}]


def test_mid_system_kept_or_merged_with_system_only_start() -> None:
    messages = [
        {"role": "system", "content": "first"},
        {"role": "user", "content": "u"},
        {"role": "system", "content": "second"},
    ]
    out, _ = _translate(_body(messages))
    assert [m["role"] for m in out["messages"]] == ["system", "user", "system"]
    out2, _ = _translate(_body(messages), provider=make_provider(system_only_start=True))
    assert [m["role"] for m in out2["messages"]] == ["system", "user"]
    assert out2["messages"][0]["content"] == "first\n\nsecond"


def test_null_content_without_tool_calls_dropped_with_warning() -> None:
    body = _body(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None},
        ]
    )
    out, warnings = _translate(body)
    assert len(out["messages"]) == 1
    assert any("dropped message with null content" in w for w in warnings)


def test_assistant_tool_calls_empty_content_removed() -> None:
    body = _body(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        ]
    )
    out, _ = _translate(body)
    assistant = out["messages"][1]
    assert "content" not in assistant
    assert assistant["tool_calls"][0]["id"] == "call_1"


def test_invalid_tool_call_ids_rewritten_and_synced() -> None:
    long_id = "x" * 80
    body = _body(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [
                    {
                        "id": "bad:id",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"},
                    },
                    {
                        "id": long_id,
                        "type": "function",
                        "function": {"name": "g", "arguments": "{}"},
                    },
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "h", "arguments": "{}"},
                    },
                    {
                        "id": "valid_id-1",
                        "type": "function",
                        "function": {"name": "k", "arguments": "{}"},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "bad:id", "content": "r1"},
            {"role": "tool", "tool_call_id": long_id, "content": "r2"},
            {"role": "tool", "tool_call_id": "valid_id-1", "content": "r3"},
        ]
    )
    out, warnings = _translate(body)
    tcs = out["messages"][1]["tool_calls"]
    expected_bad = "call_" + xxhash.xxh3_64(b"bad:id").hexdigest()
    assert tcs[0]["id"] == expected_bad
    assert tcs[1]["id"].startswith("call_") and len(tcs[1]["id"]) <= 64
    assert tcs[2]["id"].startswith("call_") and len(tcs[2]["id"]) <= 64
    assert tcs[3]["id"] == "valid_id-1"
    tool_msgs = [m for m in out["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == [
        expected_bad,
        tcs[1]["id"],
        tcs[2]["id"],
        "valid_id-1",
    ]
    assert "Tool result missing" in tool_msgs[2]["content"]
    assert out["messages"][1]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_missing_tool_call_id_converted_to_user_text() -> None:
    body = _body(
        [
            {"role": "user", "content": "hi"},
            {"role": "tool", "content": [{"type": "text", "text": "result"}]},
        ]
    )
    out, warnings = _translate(body)
    converted = out["messages"][1]
    assert converted == {
        "role": "user",
        "content": "Error: Tool message is missing `tool_call_id`. Content: result",
    }
    assert any("missing tool_call_id" in w for w in warnings)


def test_orphan_and_missing_tool_pairing_repair() -> None:
    body = _body(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "first", "arguments": "{}"},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "second", "arguments": "{}"},
                    },
                ],
            },
            {"role": "user", "content": "interleaved"},
            {"role": "tool", "tool_call_id": "c1", "content": "r1"},
            {"role": "tool", "tool_call_id": "c1", "content": "duplicate"},
            {"role": "tool", "tool_call_id": "orphan", "content": "nope"},
        ]
    )
    out, warnings = _translate(body)
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["user", "assistant", "tool", "tool", "user"]
    assert out["messages"][2]["tool_call_id"] == "c1"
    assert out["messages"][2]["content"] == "r1"
    placeholder = out["messages"][3]
    assert placeholder["tool_call_id"] == "c2"
    assert placeholder["content"] == (
        "[Tool result missing: the call to 'second' was interrupted before "
        "its result was recorded. Treat the call as failed.]"
    )
    assert any("orphan/duplicate" in w for w in warnings)


def test_input_body_not_mutated() -> None:
    body = _body(
        [
            {"role": "developer", "content": "x"},
            {"role": "user", "content": "hi"},
        ],
        max_tokens=5,
        n=3,
        store=True,
    )
    before = orjson.dumps(body)
    _translate(body)
    assert orjson.dumps(body) == before


def test_capability_image_url() -> None:
    body = _body(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "http://x/img.png"}},
                ],
            }
        ]
    )
    with pytest.raises(CapabilityMismatchError):
        _translate(body, provider=make_provider(capabilities=["thinking"]))
    out, _ = _translate(body, provider=make_provider(capabilities=["image_in"]))
    assert out["messages"][0]["content"][1]["type"] == "image_url"


@pytest.mark.parametrize(
    ("part", "capability"),
    [
        (
            {"type": "image_url", "image_url": {"url": "https://x/img.png", "detail": "high"}},
            "image_in",
        ),
        (
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            "image_in",
        ),
        ({"type": "input_image", "image_url": "https://x/img.png"}, "image_in"),
        (
            {"type": "video_url", "video_url": {"url": "https://x/clip.mp4", "id": "v1"}},
            "video_in",
        ),
        (
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAIGZ0eXA="}},
            "video_in",
        ),
        ({"type": "input_video", "input_video": {"url": "https://x/clip.mp4"}}, "video_in"),
        ({"type": "video", "video": "https://x/clip.mp4"}, "video_in"),
        (
            {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
            "audio_in",
        ),
        (
            {"type": "audio_url", "audio_url": {"url": "data:audio/mpeg;base64,SUQz", "id": "a1"}},
            "audio_in",
        ),
        ({"type": "audio_url", "audio_url": {"url": "https://x/voice.mp3"}}, "audio_in"),
        ({"type": "audio", "audio": {"url": "https://x/voice.mp3"}}, "audio_in"),
    ],
)
def test_media_parts_capability_gate_and_verbatim_passthrough(
    part: dict, capability: str
) -> None:
    body = _body(
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": "inspect this"}, part],
            }
        ]
    )
    with pytest.raises(CapabilityMismatchError, match=capability):
        _translate(body, provider=make_provider(capabilities=["thinking"]))

    # Having a *different* media capability does not satisfy the requirement.
    other_cap = "audio_in" if capability != "audio_in" else "image_in"
    with pytest.raises(CapabilityMismatchError, match=capability):
        _translate(body, provider=make_provider(capabilities=[other_cap]))

    out, warnings = _translate(
        body, provider=make_provider(capabilities=["thinking", capability])
    )
    assert warnings == []
    assert out["messages"][0]["content"] == [
        {"type": "text", "text": "inspect this"},
        part,
    ]


def test_media_parts_detected_across_roles_and_legacy_message_image_url() -> None:
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "video_url", "video_url": {"url": "https://x/v.mp4"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "input_audio", "input_audio": {"data": "AAA=", "format": "mp3"}}],
        },
    ]
    assert required_media_capabilities(messages) == {"video_in", "audio_in"}
    with pytest.raises(CapabilityMismatchError, match="video_in"):
        _translate(_body(messages), provider=make_provider(capabilities=["audio_in"]))

    legacy = [{"role": "user", "content": "hi", "image_url": {"url": "https://x/i.png"}}]
    assert messages_have_image_url(legacy)
    with pytest.raises(CapabilityMismatchError, match="image_in"):
        _translate(_body(legacy), provider=make_provider(capabilities=[]))


def test_media_preserved_when_tool_message_missing_tool_call_id() -> None:
    image_part = {"type": "image_url", "image_url": {"url": "https://x/i.png"}}
    video_part = {"type": "video_url", "video_url": {"url": "https://x/v.mp4"}}
    body = _body(
        [
            {
                "role": "tool",
                "content": [
                    {"type": "text", "text": "captured"},
                    image_part,
                    video_part,
                ],
            }
        ]
    )
    out, warnings = _translate(
        body, provider=make_provider(capabilities=["image_in", "video_in"])
    )
    assert any("missing tool_call_id" in w for w in warnings)
    msg = out["messages"][0]
    assert msg["role"] == "user"
    assert msg["content"][0]["type"] == "text"
    assert "captured" in msg["content"][0]["text"]
    assert msg["content"][1:] == [image_part, video_part]


def test_system_only_start_preserves_media_parts() -> None:
    image_part = {"type": "image_url", "image_url": {"url": "https://x/sys.png"}}
    body = _body(
        [
            {"role": "system", "content": "first"},
            {"role": "user", "content": "u"},
            {
                "role": "system",
                "content": [{"type": "text", "text": "second"}, image_part],
            },
        ]
    )
    out, _ = _translate(
        body, provider=make_provider(capabilities=["image_in"], system_only_start=True)
    )
    assert [m["role"] for m in out["messages"]] == ["system", "user"]
    content = out["messages"][0]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "first"}
    assert content[-1] == image_part


def test_input_audio_forwarded_while_output_audio_fields_dropped() -> None:
    audio_part = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
    body = _body(
        [{"role": "user", "content": [audio_part]}],
        audio={"voice": "alloy", "format": "mp3"},
        modalities=["text", "audio"],
    )
    out, warnings = _translate(body, provider=make_provider(capabilities=["audio_in"]))
    assert out["messages"][0]["content"] == [audio_part]
    assert "audio" not in out
    assert "modalities" not in out
    assert any("dropped unsupported field 'audio'" in w for w in warnings)
    assert any("dropped unsupported field 'modalities'" in w for w in warnings)


def test_stream_field_and_stream_options() -> None:
    body = _body(stream_options={"include_usage": True})
    out_stream, _ = _translate(body, stream=True)
    assert out_stream["stream"] is True
    assert out_stream["stream_options"] == {"include_usage": True}
    out_nonstream, _ = _translate(body, stream=False)
    assert out_nonstream["stream"] is False
    assert "stream_options" not in out_nonstream


def test_token_field_handling() -> None:
    body = _body(max_tokens=100)
    out, _ = _translate(body, provider=make_provider(token_field="auto"))
    assert out["max_tokens"] == 100
    out, _ = _translate(body, provider=make_provider(token_field="max_completion_tokens"))
    assert "max_tokens" not in out and out["max_completion_tokens"] == 100
    body2 = _body(max_completion_tokens=200)
    out, _ = _translate(body2, provider=make_provider(token_field="max_tokens"))
    assert out["max_tokens"] == 200 and "max_completion_tokens" not in out
    out, _ = _translate(body2, provider=make_provider(token_field="auto"))
    assert out["max_completion_tokens"] == 200

    both = _body(max_tokens=100, max_completion_tokens=200)
    out, warnings = _translate(both, provider=make_provider(token_field="auto"))
    assert out["max_completion_tokens"] == 200
    assert "max_tokens" not in out
    assert any("both max_tokens and max_completion_tokens" in w for w in warnings)


def test_passthrough_n_and_unknown_fields() -> None:
    body = _body(
        temperature=0.5,
        top_p=0.9,
        stop=["x"],
        seed=7,
        presence_penalty=0.1,
        frequency_penalty=0.2,
        n=3,
        user="session-1",
        store=True,
        metadata={"a": 1},
        service_tier="auto",
        modalities=["text"],
        audio={"voice": "x"},
        prediction={"type": "content"},
        web_search_options={"x": 1},
        mystery_field="drop",
    )
    out, warnings = _translate(body)
    for key in (
        "temperature",
        "top_p",
        "stop",
        "seed",
        "presence_penalty",
        "frequency_penalty",
    ):
        assert out[key] == body[key]
    assert out["n"] == 1
    assert "user" not in out
    for key in (
        "store",
        "metadata",
        "service_tier",
        "modalities",
        "audio",
        "prediction",
        "web_search_options",
        "mystery_field",
    ):
        assert key not in out
    assert any("n>1" in w for w in warnings)
    assert any("unknown request field 'mystery_field'" in w for w in warnings)

    out_pass, _ = _translate(
        _body(mystery_field="keep"),
        settings=MiddleSettings(passthrough_unknown=True),
    )
    assert out_pass["mystery_field"] == "keep"


def test_tools_parallel_prompt_cache_and_param_lists() -> None:
    body = _body(
        tools=[{"type": "function", "function": {"name": "f"}}],
        tool_choice="auto",
        parallel_tool_calls=True,
        response_format={"type": "json_object"},
        logit_bias={"1": 1},
        logprobs=True,
        top_logprobs=2,
        prompt_cache_key="cache-key",
        temperature=0.2,
    )
    out, _ = _translate(body, provider=make_provider())
    assert out["tools"] == body["tools"]
    assert out["tool_choice"] == "auto"
    assert out["parallel_tool_calls"] is True
    assert out["response_format"] == {"type": "json_object"}
    assert out["logit_bias"] == {"1": 1}
    assert out["logprobs"] is True
    assert out["top_logprobs"] == 2
    assert "prompt_cache_key" not in out

    out2, _ = _translate(body, provider=make_provider(prompt_cache_key=True))
    assert out2["prompt_cache_key"] == "cache-key"

    out3, _ = _translate(
        body,
        provider=make_provider(deny_params=["logit_bias", "parallel_tool_calls"]),
    )
    assert "logit_bias" not in out3
    assert "parallel_tool_calls" not in out3

    out4, _ = _translate(
        body,
        provider=make_provider(support_params=["tools", "temperature"]),
    )
    assert "tools" in out4 and "temperature" in out4
    for stripped in ("tool_choice", "parallel_tool_calls", "response_format", "logit_bias"):
        assert stripped not in out4

    out5, _ = _translate(body, provider=make_provider(), param_memo={"logit_bias"})
    assert "logit_bias" not in out5
    assert "temperature" in out5


@pytest.mark.parametrize(
    "extra,expected",
    [
        ({"reasoning_effort": "high", "reasoning": {"effort": "low"}}, "high"),
        ({"reasoning": {"effort": "low"}, "chat_template_kwargs": {"reasoning_effort": "medium"}}, "low"),
        ({"chat_template_kwargs": {"reasoning_effort": "medium"}, "thinking": {"type": "enabled"}}, "medium"),
        ({"reasoning_effort": "no_think"}, "off"),
        ({"reasoning_effort": "minimal"}, "low"),
        ({"thinking": {"type": "disabled"}}, "off"),
        ({"thinking": {"type": "enabled"}}, "medium"),
        ({}, "off"),
    ],
)
def test_resolve_desired_thinking_precedence(extra: dict, expected: str) -> None:
    provider = make_provider(capabilities=["thinking"])
    body = _body(**extra)
    assert resolve_desired_thinking(body, provider) == expected


def test_resolve_desired_thinking_provider_effort_default() -> None:
    provider = make_provider(capabilities=["thinking"], thinking_effort="max")
    assert resolve_desired_thinking(_body(), provider) == "max"
    assert resolve_desired_thinking(_body(thinking={"type": "enabled"}), provider) == "max"


def test_default_trio_thinking_fields() -> None:
    provider = make_provider(capabilities=["thinking"])
    out, _ = _translate(
        _body(reasoning_effort="high", thinking={"type": "enabled"}), provider=provider
    )
    assert out["thinking"] == {"type": "enabled"}
    assert out["reasoning"] == {"effort": "high"}
    assert out["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert out["reasoning_effort"] == "high"

    out_off, _ = _translate(_body(reasoning_effort="off"), provider=provider)
    assert out_off["thinking"] == {"type": "disabled"}
    assert out_off["reasoning"] == {"effort": "no_think"}
    assert out_off["chat_template_kwargs"] == {"reasoning_effort": "no_think"}
    assert "reasoning_effort" not in out_off
    for raw in ("verbosity",):
        assert raw not in out_off


def test_effort_and_toggle_thinking_styles() -> None:
    effort_provider = make_provider(capabilities=["thinking"], thinking_style="effort")
    out, _ = _translate(_body(reasoning_effort="high"), provider=effort_provider)
    assert out["reasoning_effort"] == "high"
    assert "thinking" not in out and "reasoning" not in out
    out_off, _ = _translate(_body(reasoning_effort="off"), provider=effort_provider)
    assert out_off["reasoning_effort"] == "none"

    toggle_provider = make_provider(
        capabilities=["thinking"], thinking_style="toggle", thinking_field="enable_thinking"
    )
    out_t, _ = _translate(_body(reasoning_effort="high"), provider=toggle_provider)
    assert out_t["enable_thinking"] is True
    out_t_off, _ = _translate(_body(reasoning_effort="off"), provider=toggle_provider)
    assert out_t_off["enable_thinking"] is False


def test_no_thinking_capability_strips_and_warns_once() -> None:
    warned: set[str] = set()
    provider = make_provider(capabilities=[])
    out, warnings = _translate(
        _body(reasoning_effort="high", thinking={"type": "enabled"}),
        provider=provider,
        warned=warned,
    )
    for key in ("thinking", "reasoning", "chat_template_kwargs", "reasoning_effort"):
        assert key not in out
    assert any("no thinking capability" in w for w in warnings)
    _, warnings2 = _translate(_body(reasoning_effort="high"), provider=provider, warned=warned)
    assert not any("no thinking capability" in w for w in warnings2)


def test_reasoning_echo_always_and_never() -> None:
    provider = make_provider(reasoning_key="reasoning_content")
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "answer",
            "reasoning_content": "thought",
            "reasoning": "alias",
            "thinking": "alias2",
        },
        {"role": "user", "content": "next", "reasoning_content": "ignored"},
        {
            "role": "assistant",
            "content": "second",
        },
    ]
    out_always, _ = _translate(_body(messages), provider=provider, echo="always")
    a1 = out_always["messages"][1]
    assert a1["reasoning_content"] == "thought"
    assert "reasoning" not in a1 and "thinking" not in a1
    assert out_always["messages"][2].get("reasoning_content") == "ignored"  # untouched user key
    assert out_always["messages"][3]["reasoning_content"] == ""

    out_never, _ = _translate(_body(messages), provider=provider, echo="never")
    a1n = out_never["messages"][1]
    for key in ("reasoning_content", "reasoning", "thinking"):
        assert key not in a1n
    assert out_never["messages"][2].get("reasoning_content") == "ignored"

    out_custom, _ = _translate(
        _body(messages), provider=make_provider(reasoning_key="my_reasoning"), echo="always"
    )
    assert out_custom["messages"][1]["my_reasoning"] == "thought"
    assert "reasoning_content" not in out_custom["messages"][1]

    out_disabled, _ = _translate(
        _body(messages), provider=make_provider(reasoning_key=""), echo="always"
    )
    for key in ("reasoning_content", "reasoning", "thinking"):
        assert key not in out_disabled["messages"][1]


def test_reasoning_echo_preserves_explicit_empty_string() -> None:
    provider = make_provider(reasoning_key="reasoning_content")
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "x", "reasoning_content": ""},
    ]
    out, _ = _translate(_body(messages), provider=provider, echo="always")
    assert out["messages"][1]["reasoning_content"] == ""


def test_normalize_finish_reason() -> None:
    for valid in ("stop", "length", "tool_calls", "content_filter", "function_call"):
        assert normalize_finish_reason(valid) == valid
    assert normalize_finish_reason("weird_reason") is None
    assert normalize_finish_reason(None) is None
    assert normalize_finish_reason(123) is None


def test_normalize_usage_variants() -> None:
    usage = normalize_usage(
        {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "prompt_cache_hit_tokens": 4,
            "reasoning_tokens": 3,
            "extra": "keep",
        }
    )
    assert usage["total_tokens"] == 15
    assert usage["prompt_tokens_details"]["cached_tokens"] == 4
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 3
    assert usage["extra"] == "keep"

    usage2 = normalize_usage(
        {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 20,
            "cached_tokens": 6,
            "prompt_tokens_details": {"cached_tokens": 2, "other": 1},
            "completion_tokens_details": {"reasoning_tokens": 7},
        }
    )
    assert usage2["total_tokens"] == 20
    assert usage2["prompt_tokens_details"] == {"cached_tokens": 2, "other": 1}
    assert usage2["completion_tokens_details"]["reasoning_tokens"] == 7
    assert normalize_usage({})["completion_tokens_details"] == {}
    assert normalize_usage({"reasoning_tokens": "7"})["completion_tokens_details"] == {
        "reasoning_tokens": 7
    }
    invalid = normalize_usage(
        {"completion_tokens_details": {"reasoning_tokens": "unknown"}, "reasoning_tokens": 3}
    )
    assert "reasoning_tokens" not in invalid["completion_tokens_details"]
    assert "reasoning_tokens" not in invalid
    assert normalize_usage({"reasoning_tokens": 0})["completion_tokens_details"] == {
        "reasoning_tokens": 0
    }
    assert (
        normalize_usage(
            {
                "reasoning_tokens": 4,
                "completion_tokens_details": {"reasoning_tokens": 0},
            }
        )["completion_tokens_details"]["reasoning_tokens"]
        == 0
    )
    assert normalize_usage(None) is None


def test_non_stream_response_translation() -> None:
    provider = make_provider()
    upstream = {
        "id": "chatcmpl-up",
        "object": "chat.completion",
        "created": 111,
        "model": "upstream-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "weird",
                "message": {
                    "role": "assistant",
                    "content": "hello",
                    "reasoning": "why",
                    "extra_msg": 1,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        "extra_top": "keep",
    }
    out = translate_non_stream_response(
        upstream,
        provider=provider,
        requested_model="auto",
        request_id_seed="seed",
        config_hash="hash123",
    )
    assert out["id"] == "chatcmpl-up"
    assert out["object"] == "chat.completion"
    assert out["created"] == 111
    assert out["model"] == "auto"
    assert out["extra_top"] == "keep"
    choice = out["choices"][0]
    assert choice["finish_reason"] is None
    msg = choice["message"]
    assert msg["content"] == "hello"
    assert msg["reasoning_content"] == "why"
    assert "reasoning" not in msg
    assert msg["extra_msg"] == 1
    assert msg["tool_calls"] == upstream["choices"][0]["message"]["tool_calls"]
    assert out["usage"]["total_tokens"] == 3
    assert out["x_kimix_middle"] == {
        "provider": "p1",
        "upstream_model": "upstream-model",
        "config_hash": "hash123",
    }

    missing_id = {
        "choices": [{"finish_reason": "stop", "message": {"content": "x"}}],
    }
    out2 = translate_non_stream_response(
        missing_id,
        provider=provider,
        requested_model="p1",
        request_id_seed="seed",
        received_usage={"prompt_tokens": 2, "completion_tokens": 1},
    )
    assert out2["id"].startswith("chatcmpl-mid-")
    assert out2["object"] == "chat.completion"
    assert out2["model"] == "p1"
    assert isinstance(out2["created"], int)
    assert out2["usage"]["total_tokens"] == 3
    assert out2["choices"][0]["message"]["role"] == "assistant"
    assert out2["choices"][0]["finish_reason"] == "stop"

    with pytest.raises(UpstreamProtocolError):
        translate_non_stream_response(
            {"choices": []},
            provider=provider,
            requested_model="p1",
            request_id_seed="seed",
        )


def test_stream_chunk_translation_reasoning_tools_usage() -> None:
    provider = make_provider()
    state = StreamState(request_id_seed="seed", requested_model="auto")
    chunk1 = translate_stream_chunk(
        {
            "id": "up-1",
            "object": "whatever",
            "created": 5,
            "model": "upstream-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "reasoning": "think",
                        "content": "",
                    },
                    "finish_reason": None,
                }
            ],
            "extra": "keep",
        },
        provider=provider,
        requested_model="auto",
        state=state,
    )
    assert chunk1["id"] == "up-1"
    assert chunk1["object"] == "chat.completion.chunk"
    assert chunk1["created"] == 5
    assert chunk1["model"] == "auto"
    assert chunk1["extra"] == "keep"
    delta = chunk1["choices"][0]["delta"]
    assert delta["reasoning_content"] == "think"
    assert "reasoning" not in delta
    assert delta["role"] == "assistant"
    assert delta["content"] == ""
    assert not is_emitted_chunk(chunk1) or delta["reasoning_content"]  # reasoning counts

    # Tool fragments preserved and id consistency enforced per index.
    chunk2 = translate_stream_chunk(
        {
            "id": "other-id",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "type": "function",
                                "function": {"name": "f", "arguments": '{"a":'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        provider=provider,
        requested_model="auto",
        state=state,
    )
    assert chunk2["id"] == "up-1"
    tc = chunk2["choices"][0]["delta"]["tool_calls"][0]
    assert tc["id"] == "call_a"
    assert tc["function"]["arguments"] == '{"a":'
    assert is_emitted_chunk(chunk2) is True

    chunk3 = translate_stream_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_different",
                                "type": "function",
                                "function": {"arguments": "1}"},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
        provider=provider,
        requested_model="auto",
        state=state,
    )
    tc3 = chunk3["choices"][0]["delta"]["tool_calls"][0]
    assert tc3["id"] == "call_a"
    assert tc3["function"]["arguments"] == "1}"
    assert chunk3["choices"][0]["finish_reason"] == "tool_calls"
    assert state.finish_seen is True
    assert chunk3["id"] == "up-1"
    assert chunk3["created"] == 5


def test_stream_chunk_usage_only_and_protocol_errors() -> None:
    provider = make_provider()
    state = StreamState(request_id_seed="seed", requested_model="p1")
    usage_chunk = translate_stream_chunk(
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 1},
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
        },
        provider=provider,
        requested_model="p1",
        state=state,
    )
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"]["total_tokens"] == 7
    assert usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"] == 1
    assert usage_chunk["usage"]["completion_tokens_details"]["reasoning_tokens"] == 2
    assert state.usage_seen is True

    with pytest.raises(UpstreamProtocolError):
        translate_stream_chunk(
            {"choices": []},
            provider=provider,
            requested_model="p1",
            state=StreamState(),
        )
    with pytest.raises(UpstreamProtocolError):
        translate_stream_chunk(
            {"id": "x"},
            provider=provider,
            requested_model="p1",
            state=StreamState(),
        )

    # Nested usage inside choice is hoisted to the top level.
    nested = translate_stream_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                    "usage": {"prompt_tokens": 2, "completion_tokens": 2},
                }
            ]
        },
        provider=provider,
        requested_model="p1",
        state=StreamState(),
    )
    assert nested["usage"]["total_tokens"] == 4
    assert "usage" not in nested["choices"][0]

    # Generated id when upstream omits it; unknown finish_reason -> None.
    generated = translate_stream_chunk(
        {
            "choices": [
                {"index": 0, "delta": {"content": "hi"}, "finish_reason": "bogus"}
            ]
        },
        provider=provider,
        requested_model="p1",
        state=StreamState(request_id_seed="abc"),
    )
    assert generated["id"] == "chatcmpl-mid-" + xxhash.xxh3_64(b"abc").hexdigest()
    assert generated["choices"][0]["finish_reason"] is None


def test_stream_chunk_explicit_empty_reasoning_preserved() -> None:
    provider = make_provider(reasoning_key="reasoning_content")
    chunk = translate_stream_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"reasoning_content": ""},
                    "finish_reason": None,
                }
            ]
        },
        provider=provider,
        requested_model="p1",
        state=StreamState(),
    )
    assert chunk["choices"][0]["delta"]["reasoning_content"] == ""
    assert is_emitted_chunk(chunk) is False


def test_is_emitted_chunk_rules() -> None:
    def _chunk(delta):
        return {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}

    assert is_emitted_chunk(_chunk({"role": "assistant"})) is False
    assert is_emitted_chunk(_chunk({"content": ""})) is False
    assert is_emitted_chunk(_chunk({"content": "x"})) is True
    assert is_emitted_chunk(_chunk({"reasoning_content": "r"})) is True
    assert is_emitted_chunk(_chunk({"tool_calls": [{"index": 0}]})) is True
    assert is_emitted_chunk({"choices": []}) is False
    assert is_emitted_chunk(_chunk({})) is False


def test_thinking_split_basic() -> None:
    state = ThinkingSplitState()
    reasoning, content = translate_thinking_split(state, "<thi")
    assert (reasoning, content) == ("", "")
    reasoning, content = translate_thinking_split(state, "nk>secret</think>hello")
    assert reasoning == "secret"
    assert content == "hello"
    assert state.done is True
    assert translate_thinking_split(state, "more") == ("", "more")

    state2 = ThinkingSplitState()
    assert translate_thinking_split(state2, "plain text") == ("", "plain text")
    assert state2.done is True


def test_normalize_usage_fills_total_when_null_and_invalid_finish_marks_finish() -> None:
    assert normalize_usage(
        {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": None}
    )["total_tokens"] == 5
    provider = make_provider()
    state = StreamState()
    chunk = translate_stream_chunk(
        {
            "id": "u1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "x"},
                    "finish_reason": "mystery_reason",
                }
            ],
        },
        provider=provider,
        requested_model="p1",
        state=state,
    )
    assert chunk["choices"][0]["finish_reason"] is None
    assert state.finish_seen is True
