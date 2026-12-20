"""End-to-end HTTP tests for image, video, and audio forwarding in middle mode."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import httpx
import openai
import orjson
import pytest
from middle_helpers import (
    FakeUpstream,
    StreamingASGITransport,
    build_app,
    default_settings,
    make_middle_config,
    make_provider,
    middle_client,
    single_response,
)

_ALL_MEDIA_CAPS = ["thinking", "image_in", "video_in", "audio_in"]

_IMAGE_HTTPS = {
    "type": "image_url",
    "image_url": {"url": "https://cdn.example.com/photo.png", "detail": "high"},
}
_IMAGE_DATA = {
    "type": "image_url",
    "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="},
}
# ~1.5 MiB of binary data -> ~2 MiB of base64, exercising large media payloads.
_LARGE_VIDEO_B64 = base64.b64encode(b"\x00\x01\x02\x03video-payload" * 100_000).decode("ascii")
_VIDEO_DATA = {
    "type": "video_url",
    "video_url": {"url": f"data:video/mp4;base64,{_LARGE_VIDEO_B64}", "id": "vid-1"},
}
_AUDIO_INPUT = {
    "type": "input_audio",
    "input_audio": {"data": base64.b64encode(b"RIFF....WAVEfmt ").decode("ascii"), "format": "wav"},
}
_AUDIO_URL = {
    "type": "audio_url",
    "audio_url": {"url": "data:audio/mpeg;base64,SUQzBAAAAAAAI1RTU0UAAAAPAAAD", "id": "aud-1"},
}

_MEDIA_PARTS = [_IMAGE_HTTPS, _IMAGE_DATA, _VIDEO_DATA, _AUDIO_INPUT, _AUDIO_URL]


def _completion(text: str = "ok") -> dict[str, Any]:
    return {
        "id": "chatcmpl-media",
        "object": "chat.completion",
        "created": 123,
        "model": "upstream-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }


def _chunk(content: str = "", *, finish: str | None = None) -> bytes:
    payload = {
        "id": "chatcmpl-media-stream",
        "object": "chat.completion.chunk",
        "created": 123,
        "model": "upstream-model",
        "choices": [{"index": 0, "delta": {"content": content} if content else {}, "finish_reason": finish}],
    }
    return b"data: " + orjson.dumps(payload) + b"\n\n"


def _stream_chunks(*texts: str) -> list[bytes]:
    return [
        *[_chunk(t) for t in texts],
        _chunk("", finish="stop"),
        b"data: [DONE]\n\n",
    ]


def _mixed_media_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "You are a multimodal assistant."},
        {
            "role": "user",
            "content": [{"type": "text", "text": "Describe these inputs."}, *_MEDIA_PARTS],
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_media",
                    "type": "function",
                    "function": {"name": "inspect_media", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_media",
            "content": [
                {"type": "text", "text": "captured frames"},
                _IMAGE_HTTPS,
                _VIDEO_DATA,
            ],
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_media_forwarded_verbatim_to_backend(tmp_path: Path, stream: bool) -> None:
    fake = FakeUpstream()
    if stream:
        fake.add("vision_model", single_response(200, sse_chunks=_stream_chunks("all ", "received")))
    else:
        fake.add("vision_model", single_response(200, _completion("all received")))
    _, config = make_middle_config(
        tmp_path,
        {"vision_model": make_provider("vision_model", capabilities=_ALL_MEDIA_CAPS)},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    messages = _mixed_media_messages()

    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={"model": "auto", "stream": stream, "messages": messages},
        )
        assert r.status_code == 200
        assert r.headers["middle-provider"] == "vision_model"
        if stream:
            assert "text/event-stream" in r.headers["content-type"]
            assert "all " in r.text and "received" in r.text
        else:
            assert r.json()["choices"][0]["message"]["content"] == "all received"

    assert fake.count("vision_model") == 1
    sent = fake.requests[0].body_json
    assert sent["model"] == "m-vision_model"
    # Media parts (including multi-MiB base64 data URIs and tool-result media)
    # must reach the upstream backend unmodified.
    assert sent["messages"][1]["content"] == [
        {"type": "text", "text": "Describe these inputs."},
        *_MEDIA_PARTS,
    ]
    assert sent["messages"][3]["content"] == [
        {"type": "text", "text": "captured frames"},
        _IMAGE_HTTPS,
        _VIDEO_DATA,
    ]


@pytest.mark.asyncio
async def test_openai_sdk_sends_image_and_input_audio_through_middle(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("vision_model", single_response(200, _completion("sdk media ok"), times=None))
    _, config = make_middle_config(
        tmp_path,
        {"vision_model": make_provider("vision_model", capabilities=_ALL_MEDIA_CAPS)},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    http_client = httpx.AsyncClient(transport=StreamingASGITransport(app=app))
    client = openai.AsyncOpenAI(
        api_key="x", base_url="http://127.0.0.1:4098/v1", http_client=http_client
    )
    try:
        response = await client.chat.completions.create(
            model="auto",
            stream=False,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is in this image and audio?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://cdn.example.com/a.png", "detail": "low"},
                        },
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "UklGRg==", "format": "wav"},
                        },
                    ],
                }
            ],
        )
        assert response.choices[0].message.content == "sdk media ok"
    finally:
        await client.close()

    assert fake.count("vision_model") == 1
    assert fake.requests[0].body_json["messages"][0]["content"] == [
        {"type": "text", "text": "what is in this image and audio?"},
        {"type": "image_url", "image_url": {"url": "https://cdn.example.com/a.png", "detail": "low"}},
        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("part", "capability"),
    [
        (_IMAGE_HTTPS, "image_in"),
        (_VIDEO_DATA, "video_in"),
        (_AUDIO_INPUT, "audio_in"),
        (_AUDIO_URL, "audio_in"),
    ],
)
async def test_no_capable_provider_returns_400_without_upstream_calls(
    tmp_path: Path, part: dict[str, Any], capability: str
) -> None:
    fake = FakeUpstream()
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model", capabilities=["thinking"]),
            "second_model": make_provider("second_model", capabilities=["thinking"]),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "messages": [{"role": "user", "content": [part]}],
            },
        )
        assert r.status_code == 400
        err = r.json()["error"]
        assert err["code"] == "capability_mismatch"
        assert capability in err["message"]
        assert [a["provider"] for a in err["middle"]["attempts"]] == [
            "first_model",
            "second_model",
        ]
        state = (await client.get("/middle/state")).json()
        assert state["cooldown"] == {}
        assert state["consecutive_fail"] == {}
    assert fake.requests == []


@pytest.mark.asyncio
async def test_auto_mode_routes_media_to_capable_provider_without_cooling_incapable(
    tmp_path: Path,
) -> None:
    fake = FakeUpstream()
    fake.add("text_model", single_response(200, _completion("text-only"), times=None))
    fake.add("vision_model", single_response(200, _completion("vision-ok"), times=None))
    _, config = make_middle_config(
        tmp_path,
        {
            "text_model": make_provider("text_model", capabilities=["thinking"]),
            "vision_model": make_provider("vision_model", capabilities=_ALL_MEDIA_CAPS),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "user": "media-session",
                "stream": False,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "look"},
                            _IMAGE_HTTPS,
                            _VIDEO_DATA,
                            _AUDIO_INPUT,
                        ],
                    }
                ],
            },
        )
        assert r.status_code == 200
        assert r.headers["middle-provider"] == "vision_model"
        assert fake.count("text_model") == 0
        assert fake.count("vision_model") == 1

        state = (await client.get("/middle/state")).json()
        assert state["cooldown"] == {}
        assert "text_model" not in state["consecutive_fail"]
        assert list(state["pin_table"].values())[0]["alias"] == "vision_model"

        # The skipped text-only provider is still healthy and selectable.
        rot = await client.post("/middle/rotate", json={"to": "text_model"})
        assert rot.status_code == 200
        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "user": "text-session",
                "stream": False,
                "messages": [{"role": "user", "content": "plain text"}],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["middle-provider"] == "text_model"


@pytest.mark.asyncio
async def test_auto_mode_session_pinned_to_text_provider_reroutes_media(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("text_model", single_response(200, _completion("text-ok"), times=None))
    fake.add("vision_model", single_response(200, _completion("vision-ok"), times=None))
    _, config = make_middle_config(
        tmp_path,
        {
            "text_model": make_provider("text_model", capabilities=["thinking"]),
            "vision_model": make_provider("vision_model", capabilities=_ALL_MEDIA_CAPS),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r1 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "user": "pinned-session",
                "stream": False,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert r1.status_code == 200
        assert r1.headers["middle-provider"] == "text_model"

        # Same session is pinned to text_model, but the image requires image_in.
        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "user": "pinned-session",
                "stream": False,
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "text-ok"},
                    {"role": "user", "content": [{"type": "text", "text": "now look"}, _IMAGE_HTTPS]},
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["middle-provider"] == "vision_model"
        state = (await client.get("/middle/state")).json()
        assert list(state["pin_table"].values())[0]["alias"] == "vision_model"
        assert state["cooldown"] == {}


@pytest.mark.asyncio
async def test_explicit_alias_capability_fallback_policies(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("vision_model", single_response(200, _completion("fallback-ok"), times=None))
    _, config = make_middle_config(
        tmp_path,
        {
            "strict_text": make_provider("strict_text", capabilities=["thinking"], fallback=False),
            "flex_text": make_provider("flex_text", capabilities=["thinking"], fallback=True),
            "vision_model": make_provider("vision_model", capabilities=["image_in"]),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "strict_text",
                "stream": False,
                "messages": [{"role": "user", "content": [_IMAGE_HTTPS]}],
            },
        )
        assert r.status_code == 400
        err = r.json()["error"]
        assert err["code"] == "capability_mismatch"
        assert err["middle"]["skipped_reason"] == "fallback=false"
        assert len(err["middle"]["attempts"]) == 1
        assert fake.count("strict_text") == 0
        assert fake.count("vision_model") == 0

        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "flex_text",
                "stream": False,
                "messages": [{"role": "user", "content": [_IMAGE_HTTPS]}],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["middle-provider"] == "vision_model"
        assert fake.count("flex_text") == 0
        assert fake.count("vision_model") == 1


@pytest.mark.asyncio
async def test_media_failover_between_capable_providers(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(500, {"error": {"message": "boom"}}))
    fake.add("second_model", single_response(200, _completion("second-ok")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model", capabilities=_ALL_MEDIA_CAPS),
            "second_model": make_provider("second_model", capabilities=_ALL_MEDIA_CAPS),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "messages": [{"role": "user", "content": _MEDIA_PARTS}],
            },
        )
        assert r.status_code == 200
        assert r.headers["middle-provider"] == "second_model"
    assert fake.count("first_model") == 1
    assert fake.count("second_model") == 1
    assert fake.requests[0].body_json["messages"][0]["content"] == _MEDIA_PARTS
    assert fake.requests[1].body_json["messages"][0]["content"] == _MEDIA_PARTS


@pytest.mark.asyncio
async def test_streaming_hot_switch_skips_incapable_and_uses_capable(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(200, sse_chunks=[b'data: {"error":{"message":"overloaded"}}\n\n']),
    )
    fake.add("second_model", single_response(200, sse_chunks=_stream_chunks("recovered")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model", capabilities=["image_in"]),
            "text_model": make_provider("text_model", capabilities=["thinking"]),
            "second_model": make_provider("second_model", capabilities=["image_in"]),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": True,
                "messages": [{"role": "user", "content": [_IMAGE_HTTPS]}],
            },
        )
        assert r.status_code == 200
        assert "recovered" in r.text
    assert fake.count("first_model") == 1
    assert fake.count("text_model") == 0
    assert fake.count("second_model") == 1
    assert fake.requests[-1].body_json["messages"][0]["content"] == [_IMAGE_HTTPS]


@pytest.mark.asyncio
async def test_oversized_media_payload_rejected_with_413(tmp_path: Path) -> None:
    fake = FakeUpstream()
    _, config = make_middle_config(
        tmp_path,
        {"vision_model": make_provider("vision_model", capabilities=_ALL_MEDIA_CAPS)},
        **default_settings(tmp_path, max_request_bytes=4096),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "messages": [{"role": "user", "content": [_VIDEO_DATA]}],
            },
        )
        assert r.status_code == 413
        assert r.json()["error"]["code"] == "request_too_large"
    assert fake.requests == []


@pytest.mark.asyncio
async def test_models_endpoint_advertises_media_capabilities(tmp_path: Path) -> None:
    fake = FakeUpstream()
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model", capabilities=["thinking", "image_in"]),
            "second_model": make_provider("second_model", capabilities=["video_in", "audio_in"]),
            "disabled_model": make_provider(
                "disabled_model",
                capabilities=["image_in", "video_in", "audio_in"],
                disabled=True,
            ),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.get("/v1/models")
        assert r.status_code == 200
        by_id = {entry["id"]: entry for entry in r.json()["data"]}
        assert by_id["auto"]["capabilities"] == [
            "audio_in",
            "image_in",
            "thinking",
            "video_in",
        ]
        assert by_id["first_model"]["capabilities"] == ["image_in", "thinking"]
        assert by_id["second_model"]["capabilities"] == ["audio_in", "video_in"]
        assert by_id["disabled_model"]["capabilities"] == ["audio_in", "image_in", "video_in"]
