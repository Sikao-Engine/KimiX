"""End-to-end tests for middle-end analyze mode using a mock upstream backend."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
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

import kimix.middle.analyze as analyze_mod
import kimix.middle.serve as serve_mod
import kimix.middle.server as server_mod
from kimix.middle.analyze import (
    MiddleAnalyzer,
    StreamAccumulator,
    estimate_tokens,
    resolve_analyze_options,
)
from kimix.middle.config import MiddleConfigError

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]

SYSTEM_PROMPT = "You are a helpful coding agent."
USER_PROMPT = "Inspect a.py then run tests."


def _args(config_path: Path | str | None, **overrides: Any) -> argparse.Namespace:
    data = {
        "config": str(config_path) if config_path is not None else None,
        "host": None,
        "port": None,
        "token": None,
        "allow_remote": False,
        "doctor": False,
        "reset_state": False,
        "analyze": False,
        "analyze_output": None,
        "analyze_format": None,
    }
    data.update(overrides)
    return argparse.Namespace(**data)


def _sse(payload: dict[str, Any]) -> bytes:
    return b"data: " + orjson.dumps(payload) + b"\n\n"


def _stream_chunk(
    delta: dict[str, Any], *, finish_reason: str | None = None, usage: Any = None
) -> bytes:
    payload: dict[str, Any] = {
        "id": "chunk-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m-first_model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["usage"] = usage
    return _sse(payload)


def _usage_only_chunk(usage: dict[str, Any]) -> bytes:
    return _sse(
        {
            "id": "chunk-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m-first_model",
            "choices": [],
            "usage": usage,
        }
    )


def _assemble_stream_message(joined: bytes) -> dict[str, Any]:
    content: list[str] = []
    reasoning: list[str] = []
    tool_calls: dict[int, dict[str, str]] = {}
    for line in joined.splitlines():
        if not line.startswith(b"data: "):
            continue
        data = line[6:]
        if data == b"[DONE]":
            continue
        payload = orjson.loads(data)
        for choice in payload.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            for position, call in enumerate(delta.get("tool_calls") or []):
                index = call.get("index", position)
                entry = tool_calls.setdefault(index, {"id": "", "name": "", "args": ""})
                if call.get("id"):
                    entry["id"] = call["id"]
                function = call.get("function") or {}
                if function.get("name"):
                    entry["name"] = function["name"]
                if function.get("arguments"):
                    entry["args"] += function["arguments"]
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content) or None,
    }
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": entry["id"],
                "type": "function",
                "function": {"name": entry["name"], "arguments": entry["args"]},
            }
            for _, entry in sorted(tool_calls.items())
        ]
    return message


def _completion_payload(
    *,
    content: str | None,
    reasoning: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if tool_calls:
        message["tool_calls"] = tool_calls
    payload: dict[str, Any] = {
        "id": "resp",
        "object": "chat.completion",
        "created": 1,
        "model": "m-first_model",
        "choices": [
            {"index": 0, "message": message, "finish_reason": finish_reason}
        ],
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def test_analyzer_distinguishes_missing_reasoning_from_reported_zero() -> None:
    with_zero = analyze_mod.normalize_usage(
        {
            "completion_tokens": 10,
            "reasoning_tokens": 7,
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
    )
    assert with_zero is not None and with_zero["reasoning_tokens"] == 0
    for missing_or_invalid in (None, -1, 11, "unknown"):
        usage = analyze_mod.normalize_usage(
            {
                "completion_tokens": 10,
                "reasoning_tokens": missing_or_invalid,
            }
        )
        assert usage is not None and "reasoning_tokens" not in usage


@pytest.mark.asyncio
async def test_analyze_non_stream_agent_loop_e2e(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            _completion_payload(
                content="Let me look.",
                reasoning="I should read the file first.",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    },
                ],
                finish_reason="tool_calls",
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 40,
                    "total_tokens": 140,
                    "completion_tokens_details": {"reasoning_tokens": 12},
                },
            ),
        ),
    )
    fake.add(
        "first_model",
        single_response(
            200,
            _completion_payload(
                content=None,
                reasoning="Now run bash.",
                tool_calls=[
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "ls"}'},
                    }
                ],
                finish_reason="tool_calls",
                usage={
                    "prompt_tokens": 200,
                    "completion_tokens": 30,
                    "total_tokens": 230,
                    "completion_tokens_details": {"reasoning_tokens": 5},
                },
            ),
        ),
    )
    fake.add(
        "first_model",
        single_response(
            200,
            _completion_payload(
                content="Done.",
                finish_reason="stop",
                usage={
                    "prompt_tokens": 300,
                    "completion_tokens": 10,
                    "total_tokens": 310,
                },
            ),
        ),
    )

    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    report_path = tmp_path / "analysis" / "report.json"
    app = build_app(
        config,
        fake,
        state_path=tmp_path / "state.json",
        analyze=True,
        analyze_output=str(report_path),
        analyze_format="json",
    )

    base_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT},
    ]
    async with middle_client(app) as client:
        r1 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "tools": TOOLS,
                "messages": base_messages,
            },
        )
        assert r1.status_code == 200, r1.text
        assistant1 = r1.json()["choices"][0]["message"]

        messages2 = [
            *base_messages,
            assistant1,
            {"role": "tool", "tool_call_id": "call_1", "content": "print('hi')"},
            {"role": "tool", "tool_call_id": "call_2", "content": "ok"},
        ]
        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "tools": TOOLS,
                "messages": messages2,
            },
        )
        assert r2.status_code == 200, r2.text
        assistant2 = r2.json()["choices"][0]["message"]

        messages3 = [
            *messages2,
            assistant2,
            {
                "role": "tool",
                "tool_call_id": "call_3",
                "content": "<system>ERROR: command failed</system>",
            },
        ]
        r3 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "tools": TOOLS,
                "messages": messages3,
            },
        )
        assert r3.status_code == 200, r3.text

        live = await client.get("/middle/analyze")
        assert live.status_code == 200
        live_report = live.json()
        md = await client.get("/middle/analyze?format=markdown")
        assert md.status_code == 200
        assert md.text.startswith("# Kimix Middle-End Analysis Report")
        assert "read_file" in md.text
        assert "llm_schema_error" in md.text

    assert report_path.exists(), "analyze report file was not written"
    report = orjson.loads(report_path.read_bytes())
    assert report["schema"] == 1
    assert report["kind"] == "kimix-middle-analyze"
    assert report["enabled"] is True
    assert report["output"]["format"] == "json"

    summary = live_report["summary"]
    assert summary["requests"] == {
        "total": 3,
        "ok": 3,
        "failed": 0,
        "in_flight": 0,
        "stream": 0,
        "non_stream": 3,
    }
    assert summary["agent"]["agent_loops"] == 3
    assert summary["agent"]["tool_call_rounds"] == 2
    assert summary["agent"]["tool_calls"] == 3
    assert summary["agent"]["tool_calls_pending"] == 0
    assert summary["agent"]["avg_tool_calls_per_loop"] == 1.0

    # upstream-reported usage totals
    usage = summary["tokens"]["upstream_usage"]
    assert usage["prompt_tokens"] == 600
    assert usage["completion_tokens"] == 80
    assert usage["total_tokens"] == 680
    assert usage["reasoning_tokens"] == 17
    assert summary["tokens"]["responses_with_reasoning_usage"] == 2
    assert summary["tokens"]["responses_with_usage"] == 3
    assert usage["cached_tokens"] == 0

    # per-tool situation
    tools = summary["tools"]
    assert tools["total_calls"] == 3
    assert tools["completed"] == 3
    assert tools["success"] == 1
    assert tools["failure"] == 2
    assert tools["failure_causes"] == {"tool_error": 1, "llm_schema_error": 1}
    assert tools["success_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert tools["failure_rate"] == pytest.approx(2 / 3, abs=1e-3)

    read_file = live_report["tools"]["read_file"]
    assert read_file["calls"] == 2
    assert read_file["success"] == 1
    assert read_file["failure"] == 1
    assert read_file["failure_causes"] == {"tool_error": 0, "llm_schema_error": 1}
    assert read_file["schema_errors"] == {"missing_required_argument": 1}
    assert read_file["argument_tokens_estimated"] == (
        estimate_tokens('{"path": "a.py"}') + estimate_tokens("{}")
    )
    assert read_file["result_tokens_estimated"] == (
        estimate_tokens("print('hi')") + estimate_tokens("ok")
    )

    bash = live_report["tools"]["bash"]
    assert bash["calls"] == 1
    assert bash["failure"] == 1
    assert bash["failure_causes"] == {"tool_error": 1, "llm_schema_error": 0}
    assert bash["result_error_kinds"] == {"tool_error_marker": 1}
    assert bash["argument_tokens_estimated"] == estimate_tokens('{"command": "ls"}')
    assert bash["result_tokens_estimated"] == estimate_tokens(
        "<system>ERROR: command failed</system>"
    )

    # reasoning block counting
    assert summary["reasoning"]["blocks"] == 2
    assert summary["reasoning"]["usage_reasoning_tokens"] == 17

    # estimated tokens are deduplicated across echoed history
    estimated = summary["tokens"]["estimated"]
    unique = estimated["unique_conversation"]
    assert unique["system"] == estimate_tokens(SYSTEM_PROMPT)
    assert unique["user"] == estimate_tokens(USER_PROMPT)
    assert unique["assistant_text"] == (
        estimate_tokens("Let me look.") + estimate_tokens("Done.")
    )
    assert unique["reasoning"] == (
        estimate_tokens("I should read the file first.")
        + estimate_tokens("Now run bash.")
    )
    assert unique["tool_arguments"] == (
        estimate_tokens('{"path": "a.py"}')
        + estimate_tokens("{}")
        + estimate_tokens('{"command": "ls"}')
    )
    assert unique["tool_result"] == (
        estimate_tokens("print('hi')")
        + estimate_tokens("ok")
        + estimate_tokens("<system>ERROR: command failed</system>")
    )
    assert unique["tool_definitions"] == MiddleAnalyzer._tools_tokens(TOOLS)
    assert estimated["unique_conversation_total"] == sum(unique.values())

    # context total includes repeated history each request
    context = estimated["context_total"]
    assert context["system"] == estimate_tokens(SYSTEM_PROMPT) * 3
    assert context["user"] == estimate_tokens(USER_PROMPT) * 3
    assert context["tool_definitions"] == MiddleAnalyzer._tools_tokens(TOOLS) * 3
    assert estimated["context_total_tokens"] > estimated["unique_conversation_total"]

    output = estimated["output_total"]
    assert output["assistant_text"] == unique["assistant_text"]
    assert output["reasoning"] == unique["reasoning"]
    assert output["tool_arguments"] == unique["tool_arguments"]
    assert estimated["output_total_tokens"] == sum(output.values())

    # per-request records
    records = live_report["requests"]
    assert len(records) == 3
    assert [r["status"] for r in records] == ["ok", "ok", "ok"]
    assert [r["provider"] for r in records] == ["first_model"] * 3
    assert [r["reasoning_blocks"] for r in records] == [1, 1, 0]
    assert [r["usage"]["prompt_tokens"] for r in records] == [100, 200, 300]
    assert [len(r["tool_calls"]) for r in records] == [2, 1, 0]
    assert [c["schema_ok"] for c in records[0]["tool_calls"]] == [True, False]
    assert records[0]["tool_calls"][1]["schema_error"] == "missing_required_argument"
    assert [m["role"] for m in records[0]["new_messages"]] == ["system", "user"]
    assert [x["outcome"] for x in records[1]["tool_results"]] == ["success", "failure"]
    assert records[1]["tool_results"][1]["cause"] == "llm_schema_error"
    assert records[2]["tool_results"][0]["cause"] == "tool_error"

    # session aggregation
    assert summary["other"]["sessions"] == 1
    session = next(iter(live_report["sessions"].values()))
    assert session["requests"] == 3
    assert session["agent_loops"] == 3
    assert session["tool_calls"] == 3
    assert session["tool_success"] == 1
    assert session["tool_failure"] == 2
    assert session["reasoning_blocks"] == 2
    assert session["pending_tool_calls"] == 0
    assert session["request_stats"]["success_rate"] == 1.0
    assert session["request_stats"]["non_stream"] == 3
    assert session["request_stats"]["fallback_successes"] == 0
    assert session["models"] == session["providers_used"] == {"first_model": 3}
    assert session["finish_reasons"] == {"tool_calls": 2, "stop": 1}
    assert session["tokens"] == summary["tokens"]
    assert session["tokens"]["responses_with_usage"] == 3
    assert session["tools"] == live_report["tools"]
    assert session["tool_call_rounds"] == 2
    session_id = records[0]["session"]
    detail = md.text.split(f"### {session_id}")[1].split("## Requests")[0]
    assert "read_file · 1 succeeded, 1 failed (missing_required_argument × 1)" in detail
    assert "bash · 0 succeeded, 1 failed (tool_error_marker × 1)" in detail
    assert "600 prompt" in detail
    assert f"| 3 | {session_id} | first_model | first_model | no | ok | stop |" in md.text
    assert "read_file (success), read_file (llm_schema_error)" in md.text
    assert "bash (tool_error)" in md.text
    assert session["context"] == {
        "user_messages": 1,
        "history_rewrites": 0,
        "first_tokens": records[0]["estimated_input_tokens"],
        "last_tokens": records[2]["estimated_input_tokens"],
        "peak_tokens": records[2]["estimated_input_tokens"],
    }
    assert session["first_output_ms"]["count"] == 0
    assert session["first_output_ms"]["avg"] is None

    # the persisted file matches the live report summary
    assert report["summary"] == live_report["summary"]
    assert report["sessions"] == live_report["sessions"]

    # DELETE /middle/analyze clears counters and rewrites the report file
    async with middle_client(app) as client:
        cleared = await client.delete("/middle/analyze")
        assert cleared.status_code == 200
        assert cleared.json()["cleared"] is True
        after_clear = (await client.get("/middle/analyze")).json()
        assert after_clear["summary"]["requests"]["total"] == 0
    cleared_report = orjson.loads(report_path.read_bytes())
    assert cleared_report["summary"]["requests"]["total"] == 0
    assert cleared_report["sessions"] == {}
    assert cleared_report["summary"]["tokens"]["responses_with_usage"] == 0
    assert cleared_report["summary"]["tokens"]["estimated"]["unique_conversation_total"] == 0


@pytest.mark.asyncio
async def test_analyze_stream_reasoning_tool_calls_and_usage(tmp_path: Path) -> None:
    fake = FakeUpstream()
    chunks = [
        _stream_chunk({"reasoning_content": "Need to read file."}),
        _stream_chunk({"content": "Let me read."}),
        _stream_chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_s1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":'},
                    }
                ]
            }
        ),
        _stream_chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "function": {"arguments": ' "x.py"}'},
                    }
                ]
            }
        ),
        _stream_chunk({}, finish_reason="tool_calls"),
        _usage_only_chunk(
            {
                "prompt_tokens": 50,
                "completion_tokens": 20,
                "total_tokens": 70,
                "completion_tokens_details": {"reasoning_tokens": 8},
            }
        ),
        b"data: [DONE]\n\n",
    ]
    fake.add("first_model", single_response(200, sse_chunks=chunks))

    final_chunks = [
        _stream_chunk({"content": "Done."}),
        _stream_chunk({}, finish_reason="stop"),
        _usage_only_chunk(
            {
                "prompt_tokens": 80,
                "completion_tokens": 5,
                "total_tokens": 85,
            }
        ),
        b"data: [DONE]\n\n",
    ]
    fake.add("first_model", single_response(200, sse_chunks=final_chunks))

    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    report_path = tmp_path / "stream_report.json"
    app = build_app(
        config,
        fake,
        state_path=tmp_path / "state.json",
        analyze=True,
        analyze_output=str(report_path),
    )
    base_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Read x.py"},
    ]
    async with middle_client(app) as client:
        collected = b""
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "tools": TOOLS,
                "messages": base_messages,
            },
        ) as response:
            assert response.status_code == 200
            async for piece in response.aiter_bytes():
                collected += piece
        assert b"[DONE]" in collected
        assistant = _assemble_stream_message(collected)

        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": True,
                "tools": TOOLS,
                "messages": [
                    *base_messages,
                    assistant,
                    {"role": "tool", "tool_call_id": "call_s1", "content": "file body"},
                ],
            },
        )
        assert r2.status_code == 200
        assert b"Done." in r2.content

        report = (await client.get("/middle/analyze")).json()

    summary = report["summary"]
    assert summary["requests"]["total"] == 2
    assert summary["requests"]["stream"] == 2
    assert summary["requests"]["ok"] == 2
    assert summary["agent"]["agent_loops"] == 2
    assert summary["agent"]["tool_call_rounds"] == 1
    assert summary["agent"]["tool_calls"] == 1
    assert summary["tools"]["success"] == 1
    assert summary["tools"]["failure"] == 0
    assert summary["reasoning"]["blocks"] == 1
    assert summary["reasoning"]["usage_reasoning_tokens"] == 8

    usage = summary["tokens"]["upstream_usage"]
    assert usage["prompt_tokens"] == 130
    assert usage["completion_tokens"] == 25
    assert usage["total_tokens"] == 155
    assert usage["reasoning_tokens"] == 8
    assert summary["tokens"]["responses_with_reasoning_usage"] == 1

    estimated = summary["tokens"]["estimated"]
    unique = estimated["unique_conversation"]
    assert unique["assistant_text"] == (
        estimate_tokens("Let me read.") + estimate_tokens("Done.")
    )
    assert unique["reasoning"] == estimate_tokens("Need to read file.")
    assert unique["tool_arguments"] == estimate_tokens('{"path": "x.py"}')
    assert unique["tool_result"] == estimate_tokens("file body")
    assert unique["tool_definitions"] == MiddleAnalyzer._tools_tokens(TOOLS)

    records = report["requests"]
    assert [r["stream"] for r in records] == [True, True]
    assert [r["reasoning_blocks"] for r in records] == [1, 0]
    assert records[0]["tool_calls"][0]["name"] == "read_file"
    assert records[0]["tool_calls"][0]["schema_ok"] is True
    assert records[1]["tool_results"][0]["outcome"] == "success"
    session = report["sessions"][records[0]["session"]]
    assert session["first_output_ms"]["count"] == 2
    assert all(0 <= row["first_output_ms"] <= row["latency_ms"] for row in records)
    assert session["tokens"]["upstream_usage"] == usage
    assert session["tokens"]["responses_with_reasoning_usage"] == 1

    assert report_path.exists()
    persisted = orjson.loads(report_path.read_bytes())
    assert persisted["summary"] == summary


@pytest.mark.asyncio
async def test_analyze_records_failed_request(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(500, {"error": {"message": "upstream exploded"}}),
    )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    report_path = tmp_path / "error_report.json"
    app = build_app(
        config,
        fake,
        state_path=tmp_path / "state.json",
        analyze=True,
        analyze_output=str(report_path),
        analyze_format="json",
    )
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code >= 500
        report = (await client.get("/middle/analyze")).json()

    summary = report["summary"]
    assert summary["requests"]["total"] == 1
    assert summary["requests"]["ok"] == 0
    assert summary["requests"]["failed"] == 1
    assert summary["agent"]["agent_loops"] == 0
    record = report["requests"][0]
    assert record["status"] == "error"
    assert record["error_kind"]
    assert record["error_status"] == r.status_code
    session = report["sessions"][record["session"]]
    assert session["request_stats"]["failed"] == 1
    assert session["request_stats"]["success_rate"] == 0.0
    assert session["error_kinds"] == {record["error_kind"]: 1}
    assert session["error_statuses"] == {str(r.status_code): 1}
    assert session["latency_ms"]["count"] == 1
    assert session["providers_used"] == {}
    assert session["error_providers"] == {"first_model": 1}
    assert report_path.exists()


@pytest.mark.asyncio
async def test_session_counts_successful_fallback_once(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add("first_model", single_response(500, {"error": {"message": "private error"}}))
    fake.add("backup", single_response(200, _completion_payload(content="private answer")))
    _, config = make_middle_config(
        tmp_path,
        {alias: make_provider(alias) for alias in ("first_model", "backup")},
        **default_settings(tmp_path),
    )
    app = build_app(config, fake, analyze_output=tmp_path / "report.json")
    async with middle_client(app) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "user": "private key",
                "stream": False,
                "messages": [{"role": "user", "content": "private prompt"}],
            },
        )
        assert response.status_code == 200
        report = (await client.get("/middle/analyze")).json()
        markdown = (await client.get("/middle/analyze?format=markdown")).text
    session = next(iter(report["sessions"].values()))
    assert session["models"] == {"auto": 1}
    assert session["providers_used"] == {"backup": 1}
    assert session["request_stats"]["fallback_successes"] == 1
    assert session["request_stats"]["failed"] == 0
    assert session["error_providers"] == {}
    assert session["tokens"]["responses_with_usage"] == 0
    assert "1 succeeded after fallback" in markdown
    assert "private" not in markdown
    assert b"private" not in orjson.dumps(report)


def test_analyzer_handles_missing_message_data() -> None:
    assert analyze_mod.reasoning_text(None) == ""
    assert analyze_mod.extract_tool_calls(None) == []
    assert analyze_mod.message_fingerprint(None) == analyze_mod._profile_cache_key(None) == ""
    assert not any(analyze_mod.message_token_profile(None).values())


def test_session_metrics_survive_eviction_and_overlapping_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    clock = SimpleNamespace(time=lambda: now, monotonic=lambda: now)
    monkeypatch.setattr(analyze_mod, "time", clock)
    analyzer = MiddleAnalyzer(max_requests=1, max_new_messages=1)
    history = [{"role": "system", "content": "rule"}, {"role": "user", "content": "question"}]

    def begin(request_id: str, session_key: str, *, stream: bool = False) -> str:
        analyzer.on_request(
            request_id=request_id,
            session_key=session_key,
            stream=stream,
            model="auto",
            body={"messages": history},
        )
        return analyzer.report()["requests"][0]["session"]

    first = begin("r1", "private-A", stream=True)
    now += 0.125
    analyzer.on_chunk(request_id="r1", chunk={"choices": [{"delta": {"role": "assistant"}}]})
    analyzer.on_chunk(request_id="r1", chunk={"choices": [], "usage": {"total_tokens": 10}})
    second = begin("r2", "private-B")
    pending = analyzer.report()["sessions"][first]
    assert pending["request_stats"]["in_flight"] == 1
    assert pending["request_stats"]["success_rate"] is None
    assert pending["first_output_ms"]["count"] == pending["latency_ms"]["count"] == 0
    assert "No completed requests" in analyzer.render_markdown()

    now += 0.125
    analyzer.on_chunk(request_id="r1", chunk={"choices": [{"delta": {"reasoning": "private"}}]})
    analyzer.on_error(request_id="r2", error_kind="timeout", status=504, provider="other")
    now += 0.25
    analyzer.on_chunk(request_id="r1", chunk={"choices": [{"delta": {"content": "more"}}]})
    analyzer.on_response(
        request_id="r1",
        message={"role": "assistant", "content": "answer"},
        provider="backup",
        finish_reason="length",
        attempts=1,
        usage={"prompt_tokens": 80, "completion_tokens": 20, "cached_tokens": 60},
    )
    now += 1
    history.pop(0)
    assert begin("r3", "private-A") == first
    now += 1
    analyzer.on_response(
        request_id="r3",
        message={"role": "assistant", "content": "done"},
        provider="main",
        finish_reason="stop",
    )
    now += 0.25
    begin("r4", "private-A", stream=True)
    now += 0.75
    analyzer.on_error(request_id="r4", error_kind="cancelled")
    report = analyzer.report()
    assert [row["index"] for row in report["requests"]] == [4]
    a, b = report["sessions"][first], report["sessions"][second]
    assert a["request_stats"] == {
        "ok": 2,
        "failed": 1,
        "stream": 2,
        "non_stream": 1,
        "in_flight": 0,
        "success_rate": 0.6667,
        "fallback_successes": 1,
    }
    assert a["duration_ms"] == 3500
    assert a["latency_ms"] == {
        "min": 500,
        "avg": 750,
        "max": 1000,
        "total": 2250,
        "count": 3,
        "slowest_request_index": 3,
    }
    assert a["first_output_ms"]["count"] == 1
    assert a["first_output_ms"]["avg"] == 250
    assert a["providers_used"] == {"backup": 1, "main": 1}
    assert a["finish_reasons"] == {"length": 1, "stop": 1}
    assert a["error_kinds"] == {"cancelled": 1}
    assert a["error_statuses"] == {}
    assert a["context"]["history_rewrites"] == a["context"]["user_messages"] == 1
    assert a["context"]["first_tokens"] == a["context"]["peak_tokens"] == 3
    assert a["context"]["last_tokens"] == 2
    assert a["tokens"]["estimated"]["context_total_tokens"] == 7
    assert a["tokens"]["responses_with_usage"] == 1
    assert a["tokens"]["cached_prompt_fraction"] == 0.75
    assert a["tokens"]["completion_tokens_per_second"] == 40
    assert b["requests"] == 1
    assert b["latency_ms"]["avg"] == 125
    assert b["error_kinds"] == {"timeout": 1}
    assert b["tokens"]["responses_with_usage"] == 0
    assert b["tokens"]["cached_prompt_fraction"] is None
    assert b["tokens"]["completion_tokens_per_second"] is None
    assert report["summary"]["tokens"]["estimated"]["context_total_tokens"] == 10
    assert b"private" not in orjson.dumps(report)
    markdown = analyzer.render_markdown(report)
    assert f"| {first} | 3500 | 750.0 | 1000 | 250.0 | 1 / 2 | 100 | 40.0 |" in markdown
    assert f"| {second} | 125 | 125.0 | 125 | - | 0 / 0 | - | - |" in markdown
    assert "80 prompt (60 cached, 75.0%)" in markdown
    assert "**Streams with output** · 1 of 2" in markdown
    assert "timeout × 1 (HTTP 504 × 1)" in markdown
    assert "**Errors by provider** · other × 1" in markdown
    assert "private" not in markdown


def test_session_tools_are_isolated_when_call_ids_overlap() -> None:
    analyzer = MiddleAnalyzer(max_requests=1)
    call = {"id": "shared", "function": {"name": "read_file", "arguments": "{}"}}
    assistant = {"role": "assistant", "tool_calls": [call]}
    result = {"role": "tool", "tool_call_id": "shared", "content": "ERROR: private"}
    for key, messages in (("a", []), ("b", [assistant, result]), ("c", [result])):
        analyzer.on_request(
            request_id=key,
            session_key=key,
            stream=False,
            model="auto",
            body={"messages": messages},
        )
        analyzer.on_response(request_id=key, message=assistant if key == "a" else None)
    sessions = analyzer.report()["sessions"]
    a, b, c = (sessions[analyzer._session_id(key, {})] for key in "abc")
    assert a["tools"]["read_file"]["pending"] == a["pending_tool_calls"] == 1
    assert a["tool_failure"] == 0
    assert b["tools"]["read_file"]["result_error_kinds"] == {"tool_error_marker": 1}
    assert b["pending_tool_calls"] == b["orphan_tool_results"] == 0
    assert c["tools"] == {}
    assert c["orphan_tool_results"] == 1


def test_session_markdown_escapes_labels_and_handles_zero_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(analyze_mod, "time", SimpleNamespace(time=lambda: 0, monotonic=lambda: 0))
    analyzer = MiddleAnalyzer()
    analyzer.on_request(
        request_id="req",
        session_key="secret",
        stream=True,
        model="a|b",
        body={},
    )
    analyzer.on_chunk(request_id="req", chunk={"choices": [{"delta": {"tool_calls": [{}]}}]})
    analyzer.on_response(
        request_id="req",
        provider="provider",
        usage={"total_tokens": 0},
        message={
            "role": "assistant",
            "tool_calls": [
                {"id": "one", "function": {"name": "bad|tool\n# header", "arguments": "secret"}},
            ],
        },
    )
    report = analyzer.report()
    session = next(iter(report["sessions"].values()))
    assert session["tokens"]["completion_tokens_per_second"] is None
    assert session["tokens"]["cached_prompt_fraction"] is None
    assert session["first_output_ms"]["avg"] == 0
    text = analyzer.render_markdown(report)
    assert "a&#124;b" in text
    assert "bad&#124;tool # header" in text
    assert "secret" not in text
    assert "| 0 | 0.0 | 0 | 0.0 | 1 / 1 | 0 | - |" in text


@pytest.mark.asyncio
async def test_analyze_markdown_output_and_auto_format(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            _completion_payload(
                content="Hello world",
                reasoning="Thinking step.",
                finish_reason="stop",
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            ),
        ),
    )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    report_path = tmp_path / "report.md"
    app = build_app(
        config,
        fake,
        state_path=tmp_path / "state.json",
        analyze=True,
        analyze_output=str(report_path),
        analyze_format=None,  # auto -> markdown from .md suffix
    )
    async with middle_client(app) as client:
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": "first_model",
                "stream": False,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert r.status_code == 200
        endpoint_md = await client.get("/middle/analyze?format=markdown")
        assert endpoint_md.status_code == 200
        assert endpoint_md.headers["content-type"].startswith("text/markdown")

    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    assert text.startswith("# Kimix Middle-End Analysis Report")
    assert "- Output format: `markdown`" in text
    assert "## Overview" in text
    assert "## Token Usage" in text
    assert "## Tool Calls" in text
    assert "## Reasoning" in text
    assert "## Sessions" in text
    assert "| reasoning |" in text
    assert "Hello world" not in text  # report must not leak raw model text

    def _strip_generated(value: str) -> list[str]:
        return [line for line in value.splitlines() if not line.startswith("- Generated:")]

    assert _strip_generated(text) == _strip_generated(endpoint_md.text)


@pytest.mark.asyncio
async def test_analyze_disabled_by_default(tmp_path: Path) -> None:
    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(200, _completion_payload(content="ok")),
    )
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    assert config.settings.analyze is False
    app = build_app(config, fake, state_path=tmp_path / "state.json")
    assert app.state.middle_runtime.analyzer is None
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
        probe = await client.get("/middle/analyze")
        assert probe.status_code == 200
        assert probe.json() == {"enabled": False}
        cleared = await client.delete("/middle/analyze")
        assert cleared.json()["cleared"] is False


def test_analyze_config_settings_validation_and_defaults(tmp_path: Path) -> None:
    _, default_config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    assert default_config.settings.analyze is False
    assert default_config.settings.analyze_output == ""
    assert default_config.settings.analyze_format == "auto"
    assert default_config.settings.analyze_max_requests == 200

    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
        analyze=True,
        analyze_output="out/report.md",
        analyze_format="markdown",
        analyze_max_requests=25,
    )
    assert config.settings.analyze is True
    assert config.settings.analyze_output == "out/report.md"
    assert config.settings.analyze_format == "markdown"
    assert config.settings.analyze_max_requests == 25

    with pytest.raises(MiddleConfigError) as excinfo:
        make_middle_config(
            tmp_path,
            {"first_model": make_provider("first_model")},
            **default_settings(tmp_path),
            analyze_format="xml",
        )
    assert any("analyze_format" in message for message in excinfo.value.messages)

    with pytest.raises(MiddleConfigError) as excinfo2:
        make_middle_config(
            tmp_path,
            {"first_model": make_provider("first_model")},
            **default_settings(tmp_path),
            analyze_max_requests=0,
        )
    assert any("analyze_max_requests" in message for message in excinfo2.value.messages)


def test_resolve_analyze_options_matrix(tmp_path: Path) -> None:
    class _Settings:
        analyze = False
        analyze_output = ""
        analyze_format = "auto"

    settings = _Settings()
    assert resolve_analyze_options(settings, None, None, None, base_dir=tmp_path) == (
        False,
        None,
        "json",
    )
    enabled, path, fmt = resolve_analyze_options(
        settings, None, "report.md", None, base_dir=tmp_path
    )
    assert enabled is True
    assert fmt == "markdown"
    assert path == tmp_path / "report.md"

    enabled, path, fmt = resolve_analyze_options(
        settings, True, None, "json", base_dir=tmp_path
    )
    assert enabled is True
    assert fmt == "json"
    assert path == tmp_path / ".kimix_cache" / "middle_analyze.json"

    settings.analyze = True
    settings.analyze_output = "cfg.json"
    enabled, path, fmt = resolve_analyze_options(
        settings, None, None, None, base_dir=tmp_path
    )
    assert enabled is True
    assert fmt == "json"
    assert path == tmp_path / "cfg.json"

    # explicit False disables even when config says analyze=True
    enabled, path, fmt = resolve_analyze_options(
        settings, False, None, None, base_dir=tmp_path
    )
    assert enabled is False
    assert path is None


def test_middle_cli_wires_analyze_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path),
    )
    captured: dict[str, Any] = {}

    def fake_create_app(config, **kwargs):
        captured["create_kwargs"] = kwargs
        return object()

    monkeypatch.setattr(server_mod, "create_app", fake_create_app)
    monkeypatch.setattr(serve_mod, "_check_port_available", lambda host, port: None)
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: None)

    report_path = tmp_path / "report.md"
    serve_mod.middle_cli(
        _args(
            config.source_path,
            analyze=True,
            analyze_output=str(report_path),
            analyze_format="markdown",
        )
    )
    kwargs = captured["create_kwargs"]
    assert kwargs["analyze"] is True
    assert kwargs["analyze_output"] == str(report_path)
    assert kwargs["analyze_format"] == "markdown"
    out = capsys.readouterr().out
    assert f"analyze: enabled -> {report_path} (markdown)" in out

    # --analyze-output implies analyze and infers format from the extension
    captured.clear()
    md_out = tmp_path / "inferred.md"
    serve_mod.middle_cli(_args(config.source_path, analyze_output=str(md_out)))
    kwargs = captured["create_kwargs"]
    assert kwargs["analyze"] is True
    assert kwargs["analyze_output"] == str(md_out)
    assert kwargs["analyze_format"] == "markdown"

    # --analyze alone uses the default output path and json format
    captured.clear()
    monkeypatch.chdir(tmp_path)
    serve_mod.middle_cli(_args(config.source_path, analyze=True, analyze_format="json"))
    kwargs = captured["create_kwargs"]
    assert kwargs["analyze"] is True
    assert kwargs["analyze_output"] == str(tmp_path / ".kimix_cache" / "middle_analyze.json")
    assert kwargs["analyze_format"] == "json"

    # analyze disabled by default
    captured.clear()
    capsys.readouterr()  # drain previous banners
    serve_mod.middle_cli(_args(config.source_path))
    kwargs = captured["create_kwargs"]
    assert kwargs["analyze"] is False
    assert kwargs["analyze_output"] is None
    assert kwargs["analyze_format"] == "json"
    assert "analyze: enabled" not in capsys.readouterr().out


def test_middle_cli_analyze_flags_parse(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env["KIMIX_NATIVE"] = "0"
    config_path = tmp_path / "middle.json"
    config_path.write_text('{"first": {"model": "m", "url": "https://x.test/v1"}}')
    code = (
        "import sys\n"
        f"sys.argv = ['kimix', '--middle', '--config={config_path.as_posix()}', "
        "'--analyze', '--analyze-output=report.md', '--analyze-format', 'markdown']\n"
        "from kimix.cli_impl.args import set_arg\n"
        "subcmd, args = set_arg()\n"
        "print(subcmd, args.analyze, args.analyze_output, args.analyze_format)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "middle True report.md markdown"


def test_stream_accumulator_reconstructs_message() -> None:
    accumulator = StreamAccumulator()
    accumulator.feed(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "reasoning_content": "think ",
                        "content": "Hel",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "function": {"name": "read_file", "arguments": '{"path":'},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ]
        }
    )
    accumulator.feed(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "reasoning": "more",
                        "content": "lo",
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": ' "a.py"}'}}
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
    )
    message = accumulator.build_message()
    assert message["role"] == "assistant"
    assert message["content"] == "Hello"
    assert message["reasoning_content"] == "think more"
    assert message["tool_calls"][0]["id"] == "call_1"
    assert message["tool_calls"][0]["function"]["name"] == "read_file"
    assert message["tool_calls"][0]["function"]["arguments"] == '{"path": "a.py"}'
    assert accumulator.finish_reason == "tool_calls"
    assert accumulator.usage == {
        "prompt_tokens": 1,
        "completion_tokens": 2,
        "total_tokens": 3,
    }



# ── detect_tool_result_error: trailing Exit code contract (PR-A §14.4B) ──────


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Exit code: 1\ndone", None),  # mid-body mention must NOT shadow final line
        ("line1\nExit code: 1\nline2", None),
        ("some output\nExit code: 1", "tool_error_exit_code"),
        ("some output\nExit code: 1\n\n", "tool_error_exit_code"),
        ("Exit code: 7", "tool_error_exit_code"),
        ("Exit code: -1", "tool_error_exit_code"),
        ("Exit code: 0", None),
        ("failed once earlier, exit code 1\ndone\nExit code: 0", None),
        ("prefix Exit code: 1", None),  # fullmatch on the last line only
        ("exit code: 1", None),  # case-sensitive `Exit code:` contract
    ],
)
def test_detect_tool_result_error_trailing_exit_code(
    text: str, expected: str | None
) -> None:
    from kimix.middle.analyze import detect_tool_result_error

    assert detect_tool_result_error(text) == expected
