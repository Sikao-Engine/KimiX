from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
import orjson
import pytest

from kimix.middle.server import create_app
from middle_helpers import (
    FakeUpstream,
    Script,
    StreamingASGITransport,
    build_app,
    default_settings,
    make_middle_config,
    make_provider,
    middle_client,
    single_response,
)


def _chunk(content: str = "", *, reasoning: str | None = None, finish: str | None = None, ids: str = "c1"):
    delta: dict = {}
    if content:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning"] = reasoning
    payload = {
        "id": ids,
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "upstream-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return b"data: " + orjson.dumps(payload) + b"\n\n"


def _error_chunk(message: str = "boom"):
    return b'data: {"error":{"message":"' + message.encode() + b'"}}\n\n'


def _text_chunks(*texts: str, finish: str | None = "stop"):
    chunks = [_chunk(t) for t in texts]
    if finish is not None:
        chunks.append(_chunk("", finish=finish))
    chunks.append(b"data: [DONE]\n\n")
    return chunks


@pytest.mark.asyncio
async def test_open_ahead_upstream_401_is_json_not_sse(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            401,
            {"error": {"message": "bad key", "code": "invalid_api_key"}},
            times=None,
        ),
    )
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 401
        assert r.headers["content-type"].startswith("application/json")
        body = r.json()
        assert body["error"]["code"] == "invalid_api_key"
        assert body["error"]["middle"]["attempts"][0]["status"] == 401

        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r2.status_code == 401
        assert r2.headers["content-type"].startswith("application/json")


@pytest.mark.asyncio
async def test_open_ahead_prefers_second_provider_on_429(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(429, {"error": {"message": "rate limit"}}),
    )
    fake.add("second_model", single_response(200, sse_chunks=_text_chunks("from-second")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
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
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.headers["middle-provider"] == "second_model"
        assert "text/event-stream" in r.headers["content-type"]
        assert "from-second" in r.text


@pytest.mark.asyncio
async def test_stream_chunks_arrive_incrementally(tmp_path: Path) -> None:
    fake = FakeUpstream()
    chunks: list[tuple[bytes, float]] = [
        (_chunk("first"), 0.0),
        (_chunk("second"), 0.25),
        (_chunk("", finish="stop"), 0.0),
        (b"data: [DONE]\n\n", 0.0),
    ]
    fake.add("first_model", single_response(200, sse_chunks=chunks))
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        events: list[tuple[float, bytes]] = []
        start = time.monotonic()
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        ) as response:
            assert response.status_code == 200
            async for piece in response.aiter_bytes():
                if piece:
                    events.append((time.monotonic() - start, piece))
        total = time.monotonic() - start
    joined = b"".join(piece for _, piece in events)
    assert b'"content":"first"' in joined
    assert b'"content":"second"' in joined
    first_times = [t for t, piece in events if b'"content":"first"' in piece]
    second_times = [t for t, piece in events if b'"content":"second"' in piece]
    assert first_times and second_times
    assert first_times[0] < second_times[0] - 0.1
    assert total >= 0.2


@pytest.mark.asyncio
async def test_heartbeat_emitted_while_waiting_first_chunk(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            sse_chunks=[
                (_chunk("late"), 0.12),
                (_chunk("", finish="stop"), 0.0),
                (b"data: [DONE]\n\n", 0.0),
            ],
        ),
    )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path, heartbeat_s=0.02),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        text = r.text
    assert ": keep-alive\n\n" in text
    assert text.index(": keep-alive") < text.index('"content":"late"')
    assert text.endswith("data: [DONE]\n\n")


@pytest.mark.asyncio
async def test_sse_tolerance_and_usage_normalization(tmp_path: Path) -> None:
    fake = FakeUpstream()
    chunks = [
        b": keep-alive comment\n\n",
        b"data:\n\n",
        b"data:   \n\n",
        b"data: {not valid json\n\n",
        b"data: 123\n\n",
        _chunk("hello", ids="up-1"),
        b'data: {"id":"up-1","choices":[{"index":0,"delta":{"reasoning":"r"},"finish_reason":"weird"}]}\n\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":1}}}\n\n',
        b"data: [DONE]\n\n",
    ]
    fake.add("first_model", single_response(200, sse_chunks=chunks))
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        text = r.text
    data_frames = [
        line[len("data: ") :]
        for line in text.splitlines()
        if line.startswith("data: ")
    ]
    assert data_frames[-1] == "[DONE]"
    assert text.count("data: [DONE]") == 1
    payloads = [orjson.loads(frame) for frame in data_frames[:-1]]
    assert [p["id"] for p in payloads] == ["up-1", "up-1", "up-1"]
    assert all(p["object"] == "chat.completion.chunk" for p in payloads)
    assert all(p["model"] == "first_model" for p in payloads)
    content_payload = payloads[0]
    assert content_payload["choices"][0]["delta"]["content"] == "hello"
    reasoning_payload = payloads[1]
    assert reasoning_payload["choices"][0]["delta"]["reasoning_content"] == "r"
    assert "reasoning" not in reasoning_payload["choices"][0]["delta"]
    assert reasoning_payload["choices"][0]["finish_reason"] is None
    usage_payload = payloads[2]
    assert usage_payload["choices"] == []
    assert usage_payload["usage"]["total_tokens"] == 7
    assert usage_payload["usage"]["prompt_tokens_details"]["cached_tokens"] == 1
    assert "reasoning_tokens" not in usage_payload["usage"]["completion_tokens_details"]


@pytest.mark.asyncio
async def test_pre_emit_midstream_error_hot_switches_once(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            sse_chunks=[
                _chunk("", ids="c0"),  # role-less empty delta, does not count as emitted
                _error_chunk("overloaded"),
            ],
        ),
    )
    fake.add("second_model", single_response(200, sse_chunks=_text_chunks("recovered")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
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
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.headers["middle-provider"] == "first_model"
        assert "recovered" in r.text
        assert r.text.endswith("data: [DONE]\n\n")
        state = (await client.get("/middle/state")).json()
    assert fake.count("first_model") == 1
    assert fake.count("second_model") == 1
    assert "first_model" in state["cooldown"]


@pytest.mark.asyncio
async def test_second_pre_emit_failure_after_one_switch_errors(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(200, sse_chunks=[_error_chunk("first")]))
    fake.add("second_model", single_response(200, sse_chunks=[_error_chunk("second")]))
    fake.add("third_model", single_response(200, sse_chunks=_text_chunks("third")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
            "third_model": make_provider("third_model"),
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
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        text = r.text
        assert text.endswith("data: [DONE]\n\n")
        error_frames = [
            orjson.loads(line[len("data: ") :])
            for line in text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert error_frames and "error" in error_frames[-1]
        assert len(error_frames[-1]["error"]["middle"]["attempts"]) == 2
    assert fake.count("third_model") == 0


@pytest.mark.asyncio
async def test_post_emit_error_no_retry_and_error_frame(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            sse_chunks=[_chunk("partial"), _error_chunk("mid-stream boom")],
        ),
    )
    fake.add("second_model", single_response(200, sse_chunks=_text_chunks("second")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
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
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        text = r.text
        assert '"content":"partial"' in text
        assert text.endswith("data: [DONE]\n\n")
        frames = [
            orjson.loads(line[len("data: ") :])
            for line in text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        error_frame = frames[-1]
        assert "error" in error_frame
        attempts = error_frame["error"]["middle"]["attempts"]
        assert attempts[-1]["provider"] == "first_model"
        assert attempts[-1]["emitted"] is True
    assert fake.count("second_model") == 0


@pytest.mark.asyncio
async def test_client_disconnect_closes_upstream_without_rotate(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            sse_chunks=[
                (_chunk("first-chunk"), 0.0),
                (_chunk("never-sent"), 1.0),
            ],
        ),
    )
    fake.add("second_model", single_response(200, sse_chunks=_text_chunks("second")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        response = await client.send(
            client.build_request(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            ),
            stream=True,
        )
        assert response.status_code == 200
        iterator = response.aiter_bytes()
        first_piece = await iterator.__anext__()
        while b'"content":"first-chunk"' not in first_piece:
            first_piece += await iterator.__anext__()
        await response.aclose()
        await asyncio.sleep(0.05)
        state = (await client.get("/middle/state")).json()
    assert fake.count("second_model") == 0
    assert fake.cancelled.get("first_model", 0) >= 1
    assert state["recent_failures"] == []


@pytest.mark.asyncio
async def test_tool_call_fragments_preserved_and_reasoning_normalized(tmp_path: Path) -> None:
    fake = FakeUpstream()
    chunks = [
        b'data: {"id":"up","choices":[{"index":0,"delta":{"reasoning":"why"},"finish_reason":null}]}\n\n',
        b'data: {"id":"up","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"f","arguments":"{\\"x\\":"}}]},"finish_reason":null}]}\n\n',
        b'data: {"id":"up","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_b","function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    fake.add("first_model", single_response(200, sse_chunks=chunks))
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        frames = [
            orjson.loads(line[len("data: ") :])
            for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
    assert frames[0]["choices"][0]["delta"]["reasoning_content"] == "why"
    assert "reasoning" not in frames[0]["choices"][0]["delta"]
    tc0 = frames[1]["choices"][0]["delta"]["tool_calls"][0]
    assert tc0["id"] == "call_a"
    assert tc0["function"] == {"name": "f", "arguments": '{"x":'}
    tc1 = frames[2]["choices"][0]["delta"]["tool_calls"][0]
    assert tc1["id"] == "call_a"  # id consistency enforced for index 0
    assert tc1["function"]["arguments"] == "1}"


@pytest.mark.asyncio
async def test_first_byte_timeout_rotates_pre_emit(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(200, json_body={"choices": []}, hang=0.4),
    )
    fake.add("second_model", single_response(200, sse_chunks=_text_chunks("ok")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
        },
        **default_settings(tmp_path, first_byte_timeout_s=0.05),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.headers["middle-provider"] == "second_model"
        assert "ok" in r.text
    assert fake.count("first_model") == 1
    assert fake.count("second_model") == 1


@pytest.mark.asyncio
async def test_idle_timeout_after_emit_yields_error_frame(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            sse_chunks=[
                (_chunk("partial"), 0.0),
                (_chunk("late"), 0.4),
                (b"data: [DONE]\n\n", 0.0),
            ],
        ),
    )
    fake.add("second_model", single_response(200, sse_chunks=_text_chunks("second")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
        },
        **default_settings(tmp_path, idle_timeout_s=0.05),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        text = r.text
        assert '"content":"partial"' in text
        assert text.endswith("data: [DONE]\n\n")
        error_lines = [
            line for line in text.splitlines()
            if line.startswith("data: ")
            and line != "data: [DONE]"
            and '"choices"' not in line
        ]
        assert error_lines
        frame = orjson.loads(error_lines[-1][len("data: ") :])
        assert frame["error"]["middle"]["attempts"][-1]["kind"] == "timeout"
        assert frame["error"]["middle"]["attempts"][-1]["emitted"] is True
    assert fake.count("second_model") == 0


@pytest.mark.asyncio
async def test_stream_upstream_400_returns_json_status(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            400,
            {"error": {"message": "bad request", "code": "invalid_request_error"}},
        ),
    )
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 400
        assert r.headers["content-type"].startswith("application/json")
        assert r.json()["error"]["message"].startswith("[first_model]")


@pytest.mark.asyncio
async def test_empty_choices_without_usage_is_protocol_failure(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            sse_chunks=[
                b'data: {"id":"c","choices":[]}\n\n',
            ],
        ),
    )
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.text.endswith("data: [DONE]\n\n")
        error_lines = [
            line for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert error_lines
        frame = orjson.loads(error_lines[-1][len("data: ") :])
        assert "error" in frame
        assert frame["error"]["middle"]["attempts"][0]["provider"] == "first_model"


@pytest.mark.asyncio
async def test_thinking_split_streaming_flag_splits_think_tags(tmp_path: Path) -> None:
    fake = FakeUpstream()
    chunks = [
        _chunk("<thi"),
        _chunk("nk>inner reasoning</thi"),
        _chunk("nk>final answer"),
        _chunk("", finish="stop"),
        b"data: [DONE]\n\n",
    ]
    fake.add("first_model", single_response(200, sse_chunks=chunks))
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model", capabilities=["thinking"], thinking_split=True)},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        frames = [
            orjson.loads(line[len("data: ") :])
            for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
    reasoning_text = ""
    content_text = ""
    for frame in frames:
        for choice in frame.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning_text += delta["reasoning_content"]
            if delta.get("content"):
                content_text += delta["content"]
    assert reasoning_text == "inner reasoning"
    assert content_text == "final answer"


@pytest.mark.asyncio
async def test_sse_error_payload_redacts_provider_key(tmp_path: Path) -> None:
    secret = "sk-stream-secret-0123456789"
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            sse_chunks=[
                _error_chunk(f"auth failed for key {secret}"),
            ],
        ),
    )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model", api_key=secret)},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert secret not in r.text
        assert "sk-str...6789" in r.text


@pytest.mark.asyncio
async def test_pre_emit_deterministic_error_does_not_hot_switch(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            sse_chunks=[
                b'data: {"error":{"message":"context window exceeded",'
                b'"code":"context_length_exceeded"}}\n\n',
            ],
        ),
    )
    fake.add("second_model", single_response(200, sse_chunks=_text_chunks("recovered")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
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
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.text.endswith("data: [DONE]\n\n")
        frames = [
            orjson.loads(line[len("data: ") :])
            for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert frames and frames[-1]["error"]["code"] == "context_length_exceeded"
        assert len(frames[-1]["error"]["middle"]["attempts"]) == 1
        assert frames[-1]["error"]["middle"]["attempts"][0]["rotated"] is False
    assert fake.count("first_model") == 1
    assert fake.count("second_model") == 0


@pytest.mark.asyncio
async def test_pre_emit_disable_for_auto_rotate_on_blocks_hot_switch(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(200, sse_chunks=[_error_chunk("overloaded")]))
    fake.add("second_model", single_response(200, sse_chunks=_text_chunks("recovered")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
        },
        **default_settings(tmp_path, auto_rotate_on=["auth"]),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert "error" in r.text
        state = (await client.get("/middle/state")).json()
        assert "first_model" not in state["cooldown"]
    assert fake.count("first_model") == 1
    assert fake.count("second_model") == 0


@pytest.mark.asyncio
async def test_explicit_fallback_false_stream_pre_emit_no_switch_no_cooldown(
    tmp_path: Path,
) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(200, sse_chunks=[_error_chunk("overloaded")]))
    fake.add("second_model", single_response(200, sse_chunks=_text_chunks("recovered")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model", fallback=False),
            "second_model": make_provider("second_model"),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        frames = [
            orjson.loads(line[len("data: ") :])
            for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert frames and "error" in frames[-1]
        attempts = frames[-1]["error"]["middle"]["attempts"]
        assert len(attempts) == 1
        assert attempts[0]["provider"] == "first_model"
        assert attempts[0]["rotated"] is False
        assert frames[-1]["error"]["middle"]["skipped_reason"] == "fallback=false"
        state = (await client.get("/middle/state")).json()
        assert "first_model" not in state["cooldown"]
    assert fake.count("first_model") == 1
    assert fake.count("second_model") == 0
