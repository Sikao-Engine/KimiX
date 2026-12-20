from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import orjson
import pytest

from kimix.middle import state as state_module
from kimix.middle.server import create_app
from middle_helpers import (
    FakeUpstream,
    StreamingASGITransport,
    build_app,
    default_settings,
    make_middle_config,
    make_provider,
    middle_client,
    single_response,
    write_middle_config,
)


def _completion(content: str = "hello", **extra):
    base = {
        "id": "chatcmpl-up",
        "object": "chat.completion",
        "created": 42,
        "model": "upstream-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }
    base.update(extra)
    return base


def _sse_completion(text: str = "hi", with_usage: bool = False):
    chunks = [
        (
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
            b'"choices":[{"index":0,"delta":{"role":"assistant","content":"' + text.encode() + b'"},"finish_reason":null}]}\n\n',
            0.0,
        ),
        (
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
            b'"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
            0.0,
        ),
        (b"data: [DONE]\n\n", 0.0),
    ]
    if with_usage:
        chunks.insert(
            2,
            (
                b'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":1}}\n\n',
                0.0,
            ),
        )
    return chunks


@pytest.mark.asyncio
async def test_basic_routes_models_health_version_and_header(tmp_path: Path) -> None:
    fake = FakeUpstream()
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider(
                "first_model", max_context_size=200000, max_tokens=50000
            ),
            "second_model": make_provider(
                "second_model", max_context_size=100000, max_tokens=20000
            ),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake)
    async with middle_client(app) as client:
        for path in ("/v1/models", "/models"):
            r = await client.get(path)
            assert r.status_code == 200
            body = r.json()
            by_id = {e["id"]: e for e in body["data"]}
            assert by_id["auto"]["context_length"] == 100000
            assert by_id["auto"]["max_output_tokens"] == 20000
            assert body["x_kimix_middle"]["default_stream"] is True
            assert r.headers["x-kimix-middle"] == config.config_hash[:8]

        r = await client.get("/middle/version")
        assert r.status_code == 200
        assert r.json()["port"] == 4098
        assert r.json()["aliases"] == ["first_model", "second_model"]
        assert r.json()["default_stream"] is True

        for path in ("/health", "/middle/health"):
            r = await client.get(path)
            assert r.status_code == 200
            body = r.json()
            assert body["ok"] is True
            assert set(body["providers"]) == {"first_model", "second_model"}
            assert body["providers"]["first_model"]["ok"] is True

        r = await client.post("/v1/completions", json={"model": "x", "prompt": "hi"})
        assert r.status_code == 501
        assert r.json()["error"]["code"] == "not_implemented"

        for path in ("/v1/responses", "/v1/messages", "/v1/embeddings", "/v1/unknown/x"):
            r = await client.post(path, json={})
            assert r.status_code == 404, path
            assert r.json()["error"]["code"] == "not_supported"
            assert r.json()["error"]["type"] == "not_found_error"


@pytest.mark.asyncio
async def test_non_stream_chat_both_prefixes(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            _completion(
                "real reply",
                choices=[
                    {
                        "index": 0,
                        "finish_reason": "weird_reason",
                        "message": {
                            "role": "assistant",
                            "content": "real reply",
                            "reasoning": "thinking",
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
                extra_top="keep-me",
            ),
            times=2,
        ),
    )
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    app = build_app(config, fake)
    async with middle_client(app) as client:
        for path in ("/v1/chat/completions", "/chat/completions"):
            r = await client.post(
                path,
                json={
                    "model": "first_model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                    "user": "do-not-forward",
                },
            )
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["model"] == "first_model"
            assert body["id"] == "chatcmpl-up"
            assert body["choices"][0]["finish_reason"] is None
            msg = body["choices"][0]["message"]
            assert msg["content"] == "real reply"
            assert msg["reasoning_content"] == "thinking"
            assert "reasoning" not in msg
            assert msg["tool_calls"][0]["id"] == "call_1"
            assert body["extra_top"] == "keep-me"
            assert body["usage"]["total_tokens"] == 5
            assert body["x_kimix_middle"]["provider"] == "first_model"
            assert body["x_kimix_middle"]["upstream_model"] == "m-first_model"
            assert r.headers["middle-provider"] == "first_model"
            assert r.headers["middle-upstream-model"] == "m-first_model"
            assert r.headers["x-kimix-middle"] == config.config_hash[:8]
    assert fake.count("first_model") == 2
    upstream_body = fake.requests[0].body_json
    assert upstream_body["model"] == "m-first_model"
    assert upstream_body["stream"] is False
    assert "user" not in upstream_body


@pytest.mark.asyncio
async def test_default_stream_true_and_streaming_headers(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(200, sse_chunks=_sse_completion("hello")))
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    app = build_app(config, fake)
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert "text/event-stream" in r.headers["content-type"]
        assert r.headers["cache-control"] == "no-cache"
        assert r.headers["x-accel-buffering"] == "no"
        assert r.headers["middle-provider"] == "first_model"
        assert r.headers["middle-upstream-model"] == "m-first_model"
        assert r.headers["x-kimix-middle"] == config.config_hash[:8]
        assert r.text.endswith("data: [DONE]\n\n")
        assert '"model":"first_model"' in r.text
    assert fake.requests[0].body_json["stream"] is True


@pytest.mark.asyncio
async def test_token_auth_401_shape(tmp_path: Path) -> None:
    fake = FakeUpstream()
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    app = create_app(config, transport=fake.asgi_transport(), token="tok-secret")
    async with middle_client(app) as client:
        for path in ("/v1/models", "/middle/version", "/health"):
            r = await client.get(path)
            assert r.status_code == 401
            body = r.json()
            assert body["error"]["message"] == "Invalid or missing bearer token"
            assert body["error"]["type"] == "authentication_error"
            assert body["error"]["code"] == "invalid_api_key"
            assert body["error"]["param"] is None
            assert "x-kimix-middle" in r.headers

        r = await client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401

        r = await client.get("/v1/models", headers={"Authorization": "Bearer tok-secret"})
        assert r.status_code == 200
    assert fake.requests == []


@pytest.mark.asyncio
async def test_host_and_origin_validation(tmp_path: Path) -> None:
    fake = FakeUpstream()
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    app = build_app(config, fake)
    transport = StreamingASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport, base_url="http://evil.test:4098"
    ) as evil_client:
        r = await evil_client.get("/middle/version")
        assert r.status_code == 403
        assert "Rejected: non-localhost Host or Origin header." in r.text

    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:4098"
    ) as client:
        r = await client.get("/middle/version", headers={"Origin": "http://evil.test"})
        assert r.status_code == 403
        r = await client.get("/middle/version", headers={"Origin": "http://localhost:3000"})
        assert r.status_code == 200

    async with httpx.AsyncClient(
        transport=transport, base_url="http://[::1]:4098"
    ) as ipv6_client:
        r = await ipv6_client.get("/middle/version")
        assert r.status_code == 200

    async with httpx.AsyncClient(
        transport=transport, base_url="http://localhost:4098"
    ) as localhost_client:
        r = await localhost_client.get("/middle/version")
        assert r.status_code == 200

    app_remote = create_app(
        config,
        transport=fake.asgi_transport(),
        token="tok",
        allow_remote=True,
        host="0.0.0.0",
    )
    async with httpx.AsyncClient(
        transport=StreamingASGITransport(app=app_remote), base_url="http://evil.test:4098"
    ) as client2:
        r = await client2.get(
            "/middle/version", headers={"Authorization": "Bearer tok"}
        )
        assert r.status_code == 200


@pytest.mark.asyncio
async def test_body_size_json_and_validation_errors(tmp_path: Path) -> None:
    fake = FakeUpstream()
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path, max_request_bytes=200),
    )
    app = build_app(config, fake)
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            content=b'{"model":"first_model","messages":' + b"[" + b" " * 300 + b"]}",
            headers={"content-type": "application/json"},
        )
        assert r.status_code == 413
        assert r.json()["error"]["code"] == "request_too_large"

        r = await client.post(
            "/v1/chat/completions",
            content=b"not json",
            headers={"content-type": "application/json"},
        )
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "invalid_request_error"

        r = await client.post(
            "/v1/chat/completions",
            content=b"[]",
            headers={"content-type": "application/json"},
        )
        assert r.status_code == 400

        r = await client.post("/v1/chat/completions", json={"messages": []})
        assert r.status_code == 400
        assert r.json()["error"]["param"] == "model"

        r = await client.post(
            "/v1/chat/completions",
            json={"model": "first_model", "messages": "nope"},
        )
        assert r.status_code == 400
        assert r.json()["error"]["param"] == "messages"

        r = await client.post(
            "/v1/chat/completions",
            json={"model": "missing-model", "messages": []},
        )
        assert r.status_code == 404
        err = r.json()["error"]
        assert err["code"] == "model_not_found"
        assert err["middle"]["available"] == ["auto", "first_model"]
    assert fake.requests == []


@pytest.mark.asyncio
async def test_capability_mismatch_no_upstream_call(tmp_path: Path) -> None:
    fake = FakeUpstream()
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model", capabilities=["thinking"])},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake)
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "x"}}
                        ],
                    }
                ],
            },
        )
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "capability_mismatch"
    assert fake.requests == []


@pytest.mark.asyncio
async def test_error_detail_false_omits_middle(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(401, {"error": {"message": "bad"}}))
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path, error_detail=False),
    )
    app = build_app(config, fake)
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 401
        assert "middle" not in r.json()["error"]

        r = await client.post(
            "/v1/chat/completions",
            json={"model": "nope", "messages": []},
        )
        assert r.status_code == 404
        assert "middle" not in r.json()["error"]


@pytest.mark.asyncio
async def test_p2_auto_rotates_dead_key_and_updates_state(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(401, {"error": {"message": "invalid key", "code": "invalid_api_key"}}),
    )
    fake.add("second_model", single_response(200, _completion("from second")))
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
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.headers["middle-provider"] == "second_model"
        assert r.json()["model"] == "auto"
        state = (await client.get("/middle/state")).json()
        assert state["cursor"]["alias"] == "second_model"
        assert "first_model" in state["cooldown"]
        assert state["recent_failures"][-1]["provider"] == "first_model"
    assert fake.count("first_model") == 1
    assert fake.count("second_model") == 1


@pytest.mark.asyncio
async def test_p2_sticky_pin_five_rounds(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(200, _completion("a"), times=None))
    fake.add("second_model", single_response(200, _completion("b"), times=None))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    providers = []
    async with middle_client(app) as client:
        for i in range(5):
            r = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "stream": False,
                    "user": "sticky-user",
                    "messages": [{"role": "user", "content": f"round {i}"}],
                },
            )
            assert r.status_code == 200
            providers.append(r.headers["middle-provider"])
        state = await client.get("/middle/state")
    assert len(set(providers)) == 1
    assert state.json()["pin_count"] == 1
    assert "sticky-user" not in state.text
    key = fake.requests[0].body_json
    assert "user" not in key


@pytest.mark.asyncio
async def test_p2_explicit_fallback_false_and_true(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(401, {"error": {"message": "dead key", "code": "invalid_api_key"}}),
        times=None,
    )
    fake.add("second_model", single_response(200, _completion("second")), times=None)
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model", fallback=False),
            "second_model": make_provider("second_model", fallback=True),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 401
        err = r.json()["error"]
        assert err["code"] == "invalid_api_key"
        assert len(err["middle"]["attempts"]) == 1
        assert err["middle"]["skipped_reason"] == "fallback=false"
        assert "sk-first_model-0123456789" not in r.text
        assert fake.count("second_model") == 0
        assert fake.count("first_model") == 1

        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "second_model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["middle-provider"] == "second_model"


@pytest.mark.asyncio
async def test_p2_explicit_fallback_true_migrates_and_records_two_attempts(
    tmp_path: Path,
) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(500, {"error": {"message": "boom"}}),
        times=None,
    )
    fake.add("second_model", single_response(200, _completion("second")), times=None)
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model", fallback=True),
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
                "stream": False,
                "user": "fallback-user",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.headers["middle-provider"] == "second_model"
        assert fake.count("first_model") == 1
        assert fake.count("second_model") == 1
        state = (await client.get("/middle/state")).json()
        assert list(state["pin_table"].values())[0]["alias"] == "second_model"

        # Both dead with fallback=true -> attempts length 2 in error.middle
        fake.scripts.clear()
        fake.add("first_model", single_response(500, {"error": {"message": "boom"}}))
        fake.add("second_model", single_response(500, {"error": {"message": "boom"}}))
        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi2"}],
            },
        )
        assert r2.status_code == 503
        assert len(r2.json()["error"]["middle"]["attempts"]) == 2


@pytest.mark.asyncio
async def test_p2_both_dead_quota_and_server(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(402, {"error": {"message": "usage limit", "code": "usage_limit"}}),
    )
    fake.add(
        "second_model",
        single_response(402, {"error": {"message": "usage limit", "code": "usage_limit"}}),
    )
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
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 429
        err = r.json()["error"]
        assert err["code"] == "insufficient_quota"
        assert err["type"] == "insufficient_quota"
        assert r.headers["retry-after"].isdigit()
        middle = err["middle"]
        assert len(middle["attempts"]) == 2
        assert middle["attempts"][0]["kind"] == "quota"
        assert middle["available"] == ["auto", "first_model", "second_model"]
        dumped = orjson.dumps(err).decode()
        assert "sk-first_model-0123456789" not in dumped
        assert "sk-second_model-0123456789" not in dumped

        # Both 500 -> 503 upstream_unavailable
        fake.scripts.clear()
        fake.add("first_model", single_response(500, {"error": {"message": "boom"}}))
        fake.add("second_model", single_response(500, {"error": {"message": "boom"}}))
        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "user": "other-user",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r2.status_code == 503
        assert r2.json()["error"]["code"] == "upstream_unavailable"
        assert len(r2.json()["error"]["middle"]["attempts"]) == 2


async def _flush(runtime) -> None:
    await runtime.state_store.flush_now(runtime.snapshot_for_disk)


@pytest.mark.asyncio
async def test_p2_restart_restores_cursor_pin_cooldown(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    fake1 = FakeUpstream()
    fake1.add("first_model", single_response(500, {"error": {"message": "down"}}))
    fake1.add("second_model", single_response(200, _completion("ok")))
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
        },
        **default_settings(
            tmp_path,
            persist_state=True,
            state_path=str(state_path),
            cooldown_base_s=300,
        ),
    )
    app1 = build_app(config, fake1, state_path=state_path)
    async with middle_client(app1) as client1:
        r = await client1.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "user": "persist-user",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.headers["middle-provider"] == "second_model"
        await _flush(app1.state.middle_runtime)

    # Restart: fake2 has both healthy. First auto request must skip first_model
    # (cursor + cooldown restored).
    fake2 = FakeUpstream()
    fake2.add("first_model", single_response(200, _completion("first")), times=None)
    fake2.add("second_model", single_response(200, _completion("second")), times=None)
    app2 = build_app(config, fake2, state_path=state_path)
    runtime2 = app2.state.middle_runtime
    assert runtime2.ring.cursor == 1
    assert "first_model" in runtime2.ring.cooldown
    async with middle_client(app2) as client2:
        r2 = await client2.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "user": "persist-user",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["middle-provider"] == "second_model"
    assert fake2.count("first_model") == 0
    assert fake2.count("second_model") == 1

    # Pin restoration: force cursor onto first_model and verify the persisted
    # session pin still routes persist-user to second_model.
    fake3 = FakeUpstream()
    fake3.add("first_model", single_response(200, _completion("first")), times=None)
    fake3.add("second_model", single_response(200, _completion("second")), times=None)
    app3 = build_app(config, fake3, state_path=state_path)
    runtime3 = app3.state.middle_runtime
    runtime3.ring.cursor = 0
    runtime3.ring.cooldown.clear()
    async with middle_client(app3) as client3:
        r3 = await client3.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "user": "persist-user",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r3.status_code == 200
        assert r3.headers["middle-provider"] == "second_model"
    assert fake3.count("first_model") == 0


@pytest.mark.asyncio
async def test_p2_config_hash_change_partial_retention_and_corrupt_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    state_path = tmp_path / "state.json"
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(500, {"error": {"message": "down"}}),
        times=None,
    )
    fake.add("second_model", single_response(200, _completion("ok")), times=None)
    _, config1 = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
        },
        **default_settings(
            tmp_path,
            persist_state=True,
            state_path=str(state_path),
            cooldown_base_s=300,
        ),
    )
    app1 = build_app(config1, fake, state_path=state_path)
    async with middle_client(app1) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "user": "config-user",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        await _flush(app1.state.middle_runtime)

    # Change config: drop second_model, add third_model.
    _, config2 = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "third_model": make_provider("third_model"),
        },
        **default_settings(
            tmp_path,
            persist_state=True,
            state_path=str(state_path),
            cooldown_base_s=300,
        ),
    )
    assert config2.config_hash != config1.config_hash
    app2 = build_app(config2, fake, state_path=state_path)
    ring2 = app2.state.middle_runtime.ring
    assert ring2.cursor == 0
    assert "first_model" in ring2.cooldown
    assert "second_model" not in ring2.cooldown
    aliases_in_pins = {entry.alias for entry in ring2.pin_table.values()}
    assert "second_model" not in aliases_in_pins
    assert aliases_in_pins <= {"first_model", "third_model"}

    # Corrupt state file -> renamed .bak-<ts>, warning, empty start.
    state_path.write_text("{broken", encoding="utf-8")
    with caplog.at_level("WARNING", logger="kimix.middle.state"):
        app3 = build_app(config2, fake, state_path=state_path)
    assert not state_path.exists()
    assert list(tmp_path.glob("state.json.bak-*"))
    assert app3.state.middle_runtime.ring.cursor == 0
    assert "corrupt" in caplog.text


@pytest.mark.asyncio
async def test_p2_write_failure_memory_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(200, _completion("ok")), times=None)
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(
            tmp_path,
            persist_state=True,
            state_path=str(tmp_path / "state.json"),
        ),
    )

    def fail_write(*args, **kwargs):
        raise OSError("read-only")

    monkeypatch.setattr(state_module, "atomic_write_bytes", fail_write)
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        for _ in range(2):
            r = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "first_model",
                    "stream": False,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r.status_code == 200
        await _flush(app.state.middle_runtime)
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
    assert app.state.middle_runtime.state_store._degraded is True


@pytest.mark.asyncio
async def test_middle_state_providers_rotate_delete(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(200, _completion("a")), times=None)
    fake.add("second_model", single_response(200, _completion("b")), times=None)
    state_path = tmp_path / "state.json"
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
        },
        **default_settings(tmp_path, persist_state=True, state_path=str(state_path)),
    )
    app = build_app(config, fake, state_path=state_path)
    runtime = app.state.middle_runtime
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        await _flush(runtime)

        state = (await client.get("/middle/state")).json()
        for key in (
            "schema",
            "version",
            "config_hash",
            "persist_state",
            "state_path",
            "cursor",
            "cooldown",
            "consecutive_fail",
            "pin_count",
            "pin_table",
            "param_memo",
            "reasoning_echo",
            "recent_failures",
            "last_saved_at",
            "disk_saved_at",
        ):
            assert key in state, key
        assert state["last_saved_at"] is not None
        assert state["disk_saved_at"] is not None

        r = await client.get("/middle/providers")
        providers = r.json()
        assert set(providers) == {"first_model", "second_model"}
        assert providers["first_model"]["masked_key"] == "sk-fir...6789"
        assert providers["first_model"]["upstream_model"] == "m-first_model"
        assert providers["first_model"]["host"] == "first_model.test"
        assert "sk-first_model-0123456789" not in r.text

        r = await client.post("/middle/rotate", json={"to": "second_model"})
        assert r.status_code == 200
        assert r.json()["cursor"]["alias"] == "second_model"
        r = await client.post("/middle/rotate", json={"advance": 1})
        assert r.status_code == 200
        assert r.json()["cursor"]["alias"] == "first_model"
        for bad in (
            {"to": "missing"},
            {},
            {"advance": "x"},
            {"to": "first_model", "advance": 1},
        ):
            r = await client.post("/middle/rotate", json=bad)
            assert r.status_code == 400, bad
            assert r.json()["error"]["type"] == "invalid_request_error"

        r = await client.delete("/middle/state")
        assert r.status_code == 200
        assert r.json() == {"ok": True, "cleared": True}
        assert not state_path.exists()
        state_after = (await client.get("/middle/state")).json()
        assert state_after["cursor"] == {"index": 0, "alias": "first_model"}
        assert state_after["pin_count"] == 0
        assert state_after["cooldown"] == {}
        assert state_after["param_memo"] == {}
        assert state_after["reasoning_echo"] == {}


@pytest.mark.asyncio
async def test_adaptive_param_retry_and_memo(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            400,
            {"error": {"message": "Unrecognized request argument supplied: logit_bias"}},
        ),
    )
    fake.add("first_model", single_response(200, _completion("ok"), times=None))
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "logit_bias": {"1": 1},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert fake.count("first_model") == 2
        assert "logit_bias" in fake.requests[0].body_json
        assert "logit_bias" not in fake.requests[1].body_json
        state = (await client.get("/middle/state")).json()
        assert state["param_memo"] == {"first_model": ["logit_bias"]}
        assert state["reasoning_echo"] == {}

        # Next request pre-strips the memoed parameter (only one upstream call).
        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "logit_bias": {"1": 2},
                "messages": [{"role": "user", "content": "hi again"}],
            },
        )
        assert r2.status_code == 200
        assert fake.count("first_model") == 3
        assert "logit_bias" not in fake.requests[2].body_json


@pytest.mark.asyncio
async def test_adaptive_param_retry_limit_three(tmp_path: Path) -> None:
    fake = FakeUpstream()
    for param in ("temperature", "top_p", "seed", "logit_bias"):
        fake.add(
            "first_model",
            single_response(
                400,
                {"error": {"message": f"Unknown parameter '{param}'"}},
            ),
        )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "temperature": 0.1,
                "top_p": 0.2,
                "seed": 3,
                "logit_bias": {"1": 1},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 400
        err = r.json()["error"]
        assert err["message"].startswith("[first_model]")
        assert len(err["middle"]["attempts"]) == 1
        assert fake.count("first_model") == 4
        state = (await client.get("/middle/state")).json()
        assert state["param_memo"]["first_model"] == ["seed", "temperature", "top_p"]


@pytest.mark.asyncio
async def test_adaptive_param_missing_from_body_is_deterministic(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(400, {"error": {"message": "Unknown parameter 'logit_bias'"}}),
    )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 400
        assert fake.count("first_model") == 1
        err = r.json()["error"]
        assert err["message"].startswith("[first_model]")
        assert len(err["middle"]["attempts"]) == 1


@pytest.mark.asyncio
async def test_reasoning_echo_learning_and_persistence(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            400,
            {
                "error": {
                    "message": "reasoning_content in the thinking mode must be passed back to the API"
                }
            },
        ),
    )
    fake.add(
        "first_model",
        single_response(
            200,
            {
                "id": "up",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "answer",
                            "reasoning_content": "because",
                        },
                    }
                ],
            },
        ),
    )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path, persist_state=True, state_path=str(state_path)),
    )
    app = build_app(config, fake, state_path=state_path)
    history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={"model": "first_model", "stream": False, "messages": history},
        )
        assert r.status_code == 200, r.text
        assert fake.count("first_model") == 2
        # First attempt had no reasoning_content; retry learned "always" and added it.
        first_assistant = [
            m for m in fake.requests[0].body_json["messages"] if m["role"] == "assistant"
        ][0]
        assert "reasoning_content" not in first_assistant
        retry_assistant = [
            m for m in fake.requests[1].body_json["messages"] if m["role"] == "assistant"
        ][0]
        assert retry_assistant["reasoning_content"] == ""
        state = (await client.get("/middle/state")).json()
        assert state["reasoning_echo"] == {"first_model": "always"}
        await _flush(app.state.middle_runtime)

    # Restart: learned policy restored so the next request sends reasoning_content
    # immediately without another 400 round-trip.
    fake2 = FakeUpstream()
    fake2.add("first_model", single_response(200, _completion("ok")), times=None)
    app2 = build_app(config, fake2, state_path=state_path)
    assert app2.state.middle_runtime.ring.reasoning_echo == {"first_model": "always"}
    async with middle_client(app2) as client2:
        r2 = await client2.post(
            "/v1/chat/completions",
            json={"model": "first_model", "stream": False, "messages": history},
        )
        assert r2.status_code == 200
    assert fake2.count("first_model") == 1
    assistant = [
        m for m in fake2.requests[0].body_json["messages"] if m["role"] == "assistant"
    ][0]
    assert assistant["reasoning_content"] == ""


@pytest.mark.asyncio
async def test_n_clamp_and_unknown_fields_forwarded_body(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(200, _completion("ok")))
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "n": 4,
                "store": True,
                "mystery": "x",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
    upstream = fake.requests[0].body_json
    assert upstream["n"] == 1
    assert "store" not in upstream
    assert "mystery" not in upstream
    assert "user" not in upstream


@pytest.mark.asyncio
async def test_non_stream_empty_choices_and_invalid_json_rotate(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(200, {"choices": []}))
    fake.add("second_model", single_response(200, _completion("ok"), times=None))
    fake.add("first_model", single_response(200, raw_body=b"{not json"))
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
                "stream": False,
                "user": "empty-choices",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.headers["middle-provider"] == "second_model"
        assert r.json()["choices"][0]["message"]["content"] == "ok"
        assert fake.count("first_model") == 1
        assert fake.count("second_model") == 1

        # Rotate manually back to first_model (and clear the cooldown recorded on
        # the previous failure) and have it return invalid JSON.
        app.state.middle_runtime.ring.cooldown.clear()
        await client.post("/middle/rotate", json={"to": "first_model"})
        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "user": "invalid-json",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["middle-provider"] == "second_model"
        assert fake.count("first_model") == 2


@pytest.mark.asyncio
async def test_restart_cooling_provider_skipped_even_with_cursor_zero(
    tmp_path: Path,
) -> None:
    state_path = tmp_path / "state.json"
    fake1 = FakeUpstream()
    fake1.add("first_model", single_response(500, {"error": {"message": "down"}}), times=None)
    fake1.add("second_model", single_response(200, _completion("ok")), times=None)
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
        },
        **default_settings(
            tmp_path,
            persist_state=True,
            state_path=str(state_path),
            cooldown_base_s=300,
        ),
    )
    app1 = build_app(config, fake1, state_path=state_path)
    async with middle_client(app1) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "user": "cool-user",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        await _flush(app1.state.middle_runtime)

    fake2 = FakeUpstream()
    fake2.add("first_model", single_response(200, _completion("first")), times=None)
    fake2.add("second_model", single_response(200, _completion("second")), times=None)
    app2 = build_app(config, fake2, state_path=state_path)
    runtime2 = app2.state.middle_runtime
    runtime2.ring.cursor = 0
    runtime2.ring.pin_table.clear()
    async with middle_client(app2) as client:
        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "stream": False,
                "user": "another-user",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["middle-provider"] == "second_model"
    assert fake2.count("first_model") == 0
    assert fake2.count("second_model") == 1


@pytest.mark.asyncio
async def test_upstream_error_message_redacts_raw_key(tmp_path: Path) -> None:
    secret = "sk-error-secret-0123456789"
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(400, {"error": {"message": f"bad key {secret}"}}),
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
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 400
        assert secret not in r.text
        assert "sk-err...6789" in r.text


@pytest.mark.asyncio
async def test_delete_state_cancels_pending_flush(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    fake = FakeUpstream()
    fake.add("first_model", single_response(200, _completion("ok")), times=None)
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(
            tmp_path,
            persist_state=True,
            state_path=str(state_path),
            state_flush_ms=50,
        ),
    )
    app = build_app(config, fake, state_path=state_path)
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        r = await client.delete("/middle/state")
        assert r.status_code == 200
        await asyncio.sleep(0.15)
        assert not state_path.exists()


@pytest.mark.asyncio
async def test_logs_never_contain_raw_api_key(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging as _logging

    secret = "sk-log-secret-0123456789"
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            400,
            {
                "error": {
                    "message": (
                        f"Unknown parameter 'logit_bias' for key {secret} "
                        "(body excerpt)"
                    )
                }
            },
        ),
    )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model", api_key=secret)},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    with caplog.at_level(_logging.DEBUG, logger="kimix.middle"):
        async with middle_client(app) as client:
            r = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "first_model",
                    "stream": False,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r.status_code == 400
            r_providers = await client.get("/middle/providers")
            r_state = await client.get("/middle/state")
    combined = r.text + r_providers.text + r_state.text + caplog.text
    assert secret not in combined
    assert "sk-log...6789" in combined


@pytest.mark.asyncio
async def test_explicit_fallback_true_continues_past_later_fallback_false_provider(
    tmp_path: Path,
) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(500, {"error": {"message": "a down"}}, times=None))
    fake.add("second_model", single_response(500, {"error": {"message": "b down"}}, times=None))
    fake.add("third_model", single_response(200, _completion("third")), times=None)
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model", fallback=True),
            "second_model": make_provider("second_model", fallback=False),
            "third_model": make_provider("third_model", fallback=False),
        },
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.headers["middle-provider"] == "third_model"
    assert fake.count("first_model") == 1
    assert fake.count("second_model") == 1
    assert fake.count("third_model") == 1


@pytest.mark.asyncio
async def test_non_400_deterministic_unsupported_param_does_not_retry(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(404, {"error": {"message": "Unknown parameter 'logit_bias'"}}),
        times=None,
    )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "logit_bias": {"1": 1},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 404
        state = (await client.get("/middle/state")).json()
        assert state["param_memo"] == {}
    assert fake.count("first_model") == 1
