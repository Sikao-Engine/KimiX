from __future__ import annotations

from pathlib import Path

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
    single_response,
)


def _completion():
    return {
        "id": "chatcmpl-sdk",
        "object": "chat.completion",
        "created": 99,
        "model": "m-first_model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "sdk hello"},
            }
        ],
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 4,
            "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 2},
            "completion_tokens_details": {"reasoning_tokens": 1},
        },
    }


def _apps(tmp_path: Path):
    fake = FakeUpstream()
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model", capabilities=["thinking"])},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    return fake, app


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base_url",
    ["http://127.0.0.1:4098/v1", "http://127.0.0.1:4098"],
)
async def test_openai_sdk_non_stream(tmp_path: Path, base_url: str) -> None:
    fake, app = _apps(tmp_path)
    fake.add(
        "first_model",
        single_response(
            200,
            _completion(),
            times=None,
        ),
    )
    http_client = httpx.AsyncClient(transport=StreamingASGITransport(app=app))
    client = openai.AsyncOpenAI(api_key="x", base_url=base_url, http_client=http_client)
    try:
        response = await client.chat.completions.create(
            model="first_model",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
        )
        assert response.choices[0].message.content == "sdk hello"
        assert response.model == "first_model"
        assert response.usage is not None
        assert response.usage.prompt_tokens == 11
        assert response.usage.completion_tokens == 4
        assert response.usage.total_tokens == 15
        assert response.usage.prompt_tokens_details.cached_tokens == 2
        assert response.usage.completion_tokens_details.reasoning_tokens == 1
    finally:
        await client.close()
    assert fake.count("first_model") == 1
    # Both frontend base_url shapes reached the same middle route; the upstream
    # request always targets the provider's configured /v1 base.
    assert fake.requests[0].path == "/v1/chat/completions"


@pytest.mark.asyncio
async def test_openai_sdk_streaming_text_reasoning_and_usage(tmp_path: Path) -> None:
    fake, app = _apps(tmp_path)
    chunks = [
        b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m-first_model","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n',
        b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m-first_model","choices":[{"index":0,"delta":{"reasoning_content":"why","content":"Hello "},"finish_reason":null}]}\n\n',
        b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m-first_model","choices":[{"index":0,"delta":{"content":"world"},"finish_reason":null}]}\n\n',
        b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m-first_model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
        b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m-first_model","choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10,"completion_tokens_details":{"reasoning_tokens":2}}}\n\n',
        b"data: [DONE]\n\n",
    ]
    fake.add("first_model", single_response(200, sse_chunks=chunks, times=None))
    http_client = httpx.AsyncClient(transport=StreamingASGITransport(app=app))
    client = openai.AsyncOpenAI(
        api_key="x", base_url="http://127.0.0.1:4098/v1", http_client=http_client
    )
    try:
        stream = await client.chat.completions.create(
            model="first_model",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            stream_options={"include_usage": True},
        )
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage = None
        async for chunk in stream:
            if chunk.usage is not None:
                usage = chunk.usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                text_parts.append(delta.content)
            dumped = delta.model_dump()
            if dumped.get("reasoning_content"):
                reasoning_parts.append(dumped["reasoning_content"])
        assert "".join(text_parts) == "Hello world"
        assert "".join(reasoning_parts) == "why"
        assert usage is not None
        assert usage.total_tokens == 10
        assert usage.completion_tokens_details.reasoning_tokens == 2
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_openai_sdk_streaming_tool_call_fragments(tmp_path: Path) -> None:
    fake, app = _apps(tmp_path)
    chunks = [
        b'data: {"id":"c2","object":"chat.completion.chunk","created":1,"model":"m-first_model","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"get_weather","arguments":"{\\"city\\":"}}]},"finish_reason":null}]}\n\n',
        b'data: {"id":"c2","object":"chat.completion.chunk","created":1,"model":"m-first_model","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"Beijing\\"}"}}]},"finish_reason":null}]}\n\n',
        b'data: {"id":"c2","object":"chat.completion.chunk","created":1,"model":"m-first_model","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    fake.add("first_model", single_response(200, sse_chunks=chunks, times=None))
    http_client = httpx.AsyncClient(transport=StreamingASGITransport(app=app))
    client = openai.AsyncOpenAI(
        api_key="x", base_url="http://127.0.0.1:4098", http_client=http_client
    )
    try:
        stream = await client.chat.completions.create(
            model="first_model",
            messages=[{"role": "user", "content": "weather?"}],
            stream=True,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        )
        ids: set[str] = set()
        names: list[str] = []
        args: list[str] = []
        finish = None
        async for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                finish = choice.finish_reason
            for tc in choice.delta.tool_calls or []:
                if tc.id:
                    ids.add(tc.id)
                if tc.function:
                    if tc.function.name:
                        names.append(tc.function.name)
                    if tc.function.arguments:
                        args.append(tc.function.arguments)
        assert ids == {"call_a"}
        assert names == ["get_weather"]
        assert orjson.loads("".join(args)) == {"city": "Beijing"}
        assert finish == "tool_calls"
    finally:
        await client.close()
