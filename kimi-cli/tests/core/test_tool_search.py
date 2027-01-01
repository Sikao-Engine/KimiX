"""Tests for Feature 1: Tool Search, Extension Schema Deferral, and mcp_invoke."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest
from kosong.tooling import CallableTool2, ToolOk, ToolReturnValue
from pydantic import BaseModel

from kimi_cli.hooks.engine import HookEngine, HookResult
from kimi_cli.soul.toolset import KimiToolset, MCPTool
from kimi_cli.utils.tokens import count_tokens, count_tool_tokens
from kimi_cli.wire.types import ToolCall, ToolResult


class _EchoParams(BaseModel):
    text: str = ""


class _BuiltinEcho(CallableTool2[_EchoParams]):
    name: str = "read"
    description: str = "Core builtin read tool."
    params: type[_EchoParams] = _EchoParams

    async def __call__(self, params: _EchoParams) -> ToolReturnValue:
        return ToolOk(output=f"echo:{params.text}")


class _AutoApproval:
    def __init__(self, allow: bool = True) -> None:
        self.allow = allow
        self.requests: list[tuple[str, str, str]] = []

    async def request(self, sender: str, action: str, description: str) -> Any:
        self.requests.append((sender, action, description))
        allow = self.allow
        return SimpleNamespace(
            __bool__=lambda self: allow,
            rejection_error=lambda: SimpleNamespace(
                is_error=True, output="", message="Rejected by user", display=[], extras=None
            ),
        )


class _FakeMCPClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.inner = self

    async def call_tool(
        self, name: str, arguments: dict[str, Any], timeout_ms: int = 30_000
    ) -> Any:
        self.calls.append((name, dict(arguments)))
        return SimpleNamespace(
            is_error=False,
            content=[SimpleNamespace(type="text", text=f"ok:{name}:{arguments}")],
        )


def _make_runtime(allow: bool = True) -> Any:
    return SimpleNamespace(
        approval=_AutoApproval(allow=allow),
        config=SimpleNamespace(mcp=SimpleNamespace(client=SimpleNamespace(tool_call_timeout_ms=5000))),
        session=SimpleNamespace(work_dir=Path.cwd()),
        read_only=False,
    )


def _add_mcp_tools(
    ts: KimiToolset,
    runtime: Any,
    client: _FakeMCPClient,
    specs: list[tuple[str, str, str, dict[str, Any]]],
) -> None:
    for server, name, desc, schema in specs:
        mcp_spec = SimpleNamespace(name=name, description=desc, inputSchema=schema)
        ts.add(MCPTool(server, mcp_spec, client, runtime=runtime))


def _call(name: str, arguments: dict[str, Any], call_id: str = "tc-1") -> ToolCall:
    return ToolCall(
        id=call_id,
        function=ToolCall.FunctionBody(
            name=name, arguments=orjson.dumps(arguments).decode("utf-8")
        ),
    )


async def _run(ts: KimiToolset, tc: ToolCall) -> ToolResult:
    res = ts.handle(tc)
    if isinstance(res, asyncio.Task):
        return await res
    return res


def test_deferral_policy_count_and_token_thresholds() -> None:
    runtime = _make_runtime()
    client = _FakeMCPClient()
    ts = KimiToolset()
    ts.add(_BuiltinEcho(), source="builtin")

    # Below thresholds: 5 small MCP tools stay inline
    _add_mcp_tools(
        ts,
        runtime,
        client,
        [
            ("github", f"op_{i}", f"Small operation {i}", {"type": "object", "properties": {}})
            for i in range(5)
        ],
    )
    assert ts.should_defer_extensions(max_context_size=128_000) is False
    assert ts.apply_extension_deferral(max_context_size=128_000) is False
    assert len(ts.tools) == 6  # 1 builtin + 5 inline MCP

    # Exceed count threshold (>64): defer extension tools, keep builtin inline
    _add_mcp_tools(
        ts,
        runtime,
        client,
        [
            (
                f"srv_{i % 5}",
                f"tool_{i}",
                f"Verbose operation number {i} for managing cloud resources.",
                {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "Resource identifier"},
                        "limit": {"type": "integer", "description": "Page size"},
                    },
                },
            )
            for i in range(65)
        ],
    )
    tokens_before = count_tool_tokens([t.base for t in ts.all_registered_tools()])
    assert ts.should_defer_extensions(max_context_size=128_000) is True
    assert ts.apply_extension_deferral(max_context_size=128_000) is True

    inline_names = {t.name for t in ts.tools}
    assert inline_names == {"read", "tool_search", "mcp_invoke"}
    tokens_after = count_tool_tokens(ts.tools)
    assert tokens_after < tokens_before * 0.25


def test_deferral_policy_triggers_on_small_window_token_budget() -> None:
    runtime = _make_runtime()
    client = _FakeMCPClient()
    ts = KimiToolset()
    big_desc = "Detailed schema documentation for analytics queries. " * 40
    _add_mcp_tools(
        ts,
        runtime,
        client,
        [
            ("analytics", f"query_{i}", big_desc, {"type": "object", "properties": {"sql": {"type": "string"}}})
            for i in range(10)
        ],
    )
    # 15% of 10_000 = 1_500 tokens -> triggers deferral even with only 10 tools
    assert ts.should_defer_extensions(max_context_size=10_000) is True


async def test_tool_search_bm25_exact_server_and_pagination() -> None:
    runtime = _make_runtime()
    client = _FakeMCPClient()
    ts = KimiToolset()
    ts.add(_BuiltinEcho(), source="builtin")
    _add_mcp_tools(
        ts,
        runtime,
        client,
        [
            (
                "github",
                "create_pull_request",
                "Open a GitHub pull request with title and branch",
                {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "PR title"},
                        "head": {"type": "string", "description": "Source branch"},
                    },
                },
            ),
            (
                "github",
                "list_issues",
                "List repository issues filtered by state",
                {
                    "type": "object",
                    "properties": {"state": {"type": "string", "enum": ["open", "closed"]}},
                },
            ),
            (
                "slack",
                "post_message",
                "Send a chat message to a Slack channel 发送频道消息",
                {
                    "type": "object",
                    "properties": {"channel": {"type": "string"}, "text": {"type": "string"}},
                },
            ),
        ],
    )
    assert ts.apply_extension_deferral(force=True) is True

    # Keyword query
    res = await _run(ts, _call("tool_search", {"query": "pull request branch"}))
    assert not res.return_value.is_error
    data = orjson.loads(res.return_value.output)
    first = data["tools"][0]
    assert first["name"] == "mcp__github__create_pull_request"
    assert "brief_description" in first and first["brief_description"]
    assert "namespace" in first
    assert "params" not in first and "parameters" not in first
    assert "activated" not in data and "schema_hint" not in data
    assert data["next"] == (
        'Run tool_search(exact_name="<name>") for the tool(s) you want to unlock '
        "and get their full schema."
    )

    # Cross-lingual CJK query
    res_cjk = await _run(ts, _call("tool_search", {"query": "发送频道消息"}, call_id="tc-2"))
    data_cjk = orjson.loads(res_cjk.return_value.output)
    assert data_cjk["tools"][0]["name"] == "mcp__slack__post_message"

    # Server listing with pagination
    res_srv = await _run(
        ts, _call("tool_search", {"server": "mcp__github", "page": 1, "page_size": 1}, call_id="tc-3")
    )
    data_srv = orjson.loads(res_srv.return_value.output)
    assert data_srv["total_matches"] == 2
    assert len(data_srv["tools"]) == 1

    # Exact schema lookup
    res_exact = await _run(
        ts, _call("tool_search", {"exact_name": "mcp__github__list_issues"}, call_id="tc-4")
    )
    data_exact = orjson.loads(res_exact.return_value.output)
    assert data_exact["mode"] == "exact"
    exact_tool = data_exact["tools"][0]
    assert exact_tool["name"] == "mcp__github__list_issues"
    assert "state" in exact_tool["parameters"]["properties"]
    assert exact_tool["parameters"]["properties"]["state"]["enum"] == ["open", "closed"]


async def test_mcp_invoke_preserves_coercion_hooks_approval_and_hidden_guard() -> None:
    runtime = _make_runtime()
    client = _FakeMCPClient()
    ts = KimiToolset()
    _add_mcp_tools(
        ts,
        runtime,
        client,
        [
            (
                "github",
                "list_issues",
                "List issues",
                {"type": "object", "properties": {"limit": {"type": "integer"}}},
            )
        ],
    )
    assert ts.apply_extension_deferral(force=True) is True

    # 1. Happy path with lossless coercion ("15" -> 15) + approval check
    res = await _run(
        ts,
        _call(
            "mcp_invoke",
            {"tool_name": "mcp__github__list_issues", "arguments": {"limit": "15"}},
            call_id="tc-1",
        ),
    )
    assert not res.return_value.is_error
    assert client.calls == [("list_issues", {"limit": 15})]
    assert runtime.approval.requests[-1][1] == "mcp:github:list_issues"

    # 2. PreToolUse hook block is enforced on the target tool
    class _BlockingHookEngine(HookEngine):
        async def trigger(self, event: str, **kwargs: Any) -> list[HookResult]:
            if event == "PreToolUse" and kwargs.get("matcher_value") == "mcp__github__list_issues":
                return [HookResult(action="block", reason="blocked by policy")]
            return []

    ts.set_hook_engine(_BlockingHookEngine())
    res_blocked = await _run(
        ts,
        _call(
            "mcp_invoke",
            {"tool_name": "mcp__github__list_issues", "arguments": {"limit": 5}},
            call_id="tc-2",
        ),
    )
    assert res_blocked.return_value.is_error
    assert "blocked by policy" in res_blocked.return_value.message
    assert len(client.calls) == 1

    # 3. Hidden / mid-window removed tool is rejected cleanly
    ts.set_hook_engine(HookEngine())
    ts.begin_step([])
    ts.hide("mcp__github__list_issues")
    res_hidden = await _run(
        ts,
        _call(
            "mcp_invoke",
            {"tool_name": "mcp__github__list_issues", "arguments": {"limit": 5}},
            call_id="tc-3",
        ),
    )
    assert res_hidden.return_value.is_error
    assert "unavailable" in res_hidden.return_value.message.lower()


def test_deferred_catalog_bounded_within_2000_tokens_and_deterministic() -> None:
    runtime = _make_runtime()
    client = _FakeMCPClient()
    ts = KimiToolset()
    specs = [
        (f"server_{s:02d}", f"operation_{t:02d}", f"desc {s}:{t}", {"type": "object", "properties": {}})
        for s in range(40)
        for t in range(10)
    ]
    _add_mcp_tools(ts, runtime, client, specs)
    assert ts.apply_extension_deferral(force=True) is True

    cat1 = ts.render_deferred_catalog(max_tokens=2_000)
    cat2 = ts.render_deferred_catalog(max_tokens=2_000)
    assert cat1 == cat2
    assert "<deferred-tools-catalog>" in cat1
    assert "<system-reminder>" not in cat1
    assert count_tokens(cat1) <= 2_000

    # Also verify tight budget (e.g. 200 tokens) truncates groups cleanly
    tight = ts.render_deferred_catalog(max_tokens=200)
    assert count_tokens(tight) <= 200
    assert "more servers" in tight or "server_00" in tight
