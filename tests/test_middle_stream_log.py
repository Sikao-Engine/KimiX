"""Tests for full per-session stream .jsonl recording in middle analyze mode."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from middle_helpers import (
    FakeUpstream,
    build_app,
    default_settings,
    make_middle_config,
    make_provider,
    middle_client,
    single_response,
)


def _sse(payload: dict) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def _chunk(delta: dict, *, finish_reason=None, usage=None) -> bytes:
    p = {
        "id": "chunk-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m-first_model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        p["usage"] = usage
    return _sse(p)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.asyncio
async def test_stream_log_records_full_stream_and_request_body(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            sse_chunks=[
                _chunk({"reasoning_content": "think "}),
                _chunk({"content": "Hello"}),
                _chunk({"content": " world"}, finish_reason="stop"),
                _sse({"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}}),
                b"data: [DONE]\n\n",
            ],
        ),
    )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    report_path = tmp_path / "out" / "report.json"
    app = build_app(
        config,
        fake,
        state_path=tmp_path / "state.json",
        analyze=True,
        analyze_output=str(report_path),
    )
    body = {
        "model": "first_model",
        "stream": True,
        "messages": [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": "unique user prompt alpha"},
        ],
        "tools": [{"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}}],
        "user": "run-session-1",
    }
    async with middle_client(app) as client:
        r = await client.post("/v1/chat/completions", json=body, headers={"x-kimix-session": "bench-run-1"})
        assert r.status_code == 200
        rep = (await client.get("/middle/analyze")).json()

    session_ids = list(rep["sessions"].keys())
    assert len(session_ids) == 1
    sid = session_ids[0]
    sl_dir = tmp_path / "out" / "streams"
    files = list(sl_dir.glob("*.jsonl"))
    assert [p.name for p in files] == [f"{sid}.jsonl"]
    records = _read_jsonl(files[0])
    types = [r["type"] for r in records]
    assert types[0] == "request" and types[-1] == "response" and "chunk" in types
    req_rec = records[0]
    assert req_rec["body"] == body  # full untruncated request body including tools & messages
    assert req_rec["session_id"] == sid
    chunks = [r["chunk"] for r in records if r["type"] == "chunk"]
    assert len(chunks) >= 3
    joined_content = "".join(
        (c.get("choices") or [{}])[0].get("delta", {}).get("content") or "" for c in chunks if c.get("choices")
    )
    assert joined_content == "Hello world"
    resp_rec = records[-1]
    assert resp_rec["status"] == "ok"
    assert resp_rec["message"]["content"] == "Hello world"
    assert resp_rec["finish_reason"] == "stop"
    assert resp_rec["usage"]["prompt_tokens"] == 12


@pytest.mark.asyncio
async def test_stream_log_multiple_sessions_and_non_stream_and_errors(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            json_body={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "m-first_model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "nonstream answer"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        ),
    )
    fake.add("first_model", single_response(500, json_body={"error": {"message": "boom"}}))
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path, auto_rotate_on=[]),
    )
    sl_dir = tmp_path / "custom_streams"
    app = build_app(
        config,
        fake,
        state_path=tmp_path / "state.json",
        analyze=True,
        analyze_output=str(tmp_path / "r.json"),
        stream_log_dir=sl_dir,
    )
    async with middle_client(app) as client:
        r1 = await client.post(
            "/v1/chat/completions",
            json={"model": "first_model", "stream": False, "messages": [{"role": "user", "content": "prompt A"}]},
            headers={"x-session-id": "s-A"},
        )
        assert r1.status_code == 200
        r2 = await client.post(
            "/v1/chat/completions",
            json={"model": "first_model", "stream": False, "messages": [{"role": "user", "content": "prompt B"}]},
            headers={"x-session-id": "s-B"},
        )
        assert r2.status_code == 500 or r2.status_code >= 400
        rep = (await client.get("/middle/analyze")).json()

    assert len(rep["sessions"]) == 2
    files = sorted(sl_dir.glob("*.jsonl"))
    assert len(files) == 2
    all_records = [_read_jsonl(f) for f in files]
    statuses = sorted(recs[-1]["status"] for recs in all_records)
    assert statuses == ["error", "ok"]


@pytest.mark.asyncio
async def test_stream_log_can_be_disabled(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            json_body={
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        ),
    )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    app = build_app(
        config,
        fake,
        state_path=tmp_path / "state.json",
        analyze=True,
        analyze_output=str(tmp_path / "sub" / "r.json"),
        stream_log=False,
    )
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={"model": "first_model", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200
    assert not (tmp_path / "sub" / "streams").exists()
    assert (tmp_path / "sub" / "r.json").is_file()
