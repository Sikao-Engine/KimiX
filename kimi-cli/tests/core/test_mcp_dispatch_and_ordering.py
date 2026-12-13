"""Tests for Phase 0 toolset fixes:
- Legacy CallableTool dispatch without AttributeError on `.params`
- Lossless JSON-Schema argument coercion (`repair_json_schema_arguments`)
- Deterministic MCP ordering, `mcp__<server>__<tool>` namespacing, and source tagging
- Manifest consistency (`SkillTool` in default agent.yaml, `agent_browser_use.json`)
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest
from kosong.tooling import CallableTool, ToolOk, ToolReturnValue

from kimi_cli.soul.toolset import (
    KimiToolset,
    MCPServerInfo,
    MCPTool,
    WireExternalTool,
    format_mcp_tool_name,
)
from kimi_cli.tools.utils import repair_json_schema_arguments
from kimi_cli.wire.types import ToolCall, ToolResult


class LegacyEchoCallableTool(CallableTool):
    """Minimal CallableTool (JSON-Schema contract, no `.params` Pydantic model)."""

    def __init__(self, name: str, parameters: dict[str, Any]) -> None:
        super().__init__(name=name, description="legacy echo", parameters=parameters)
        self._received_kwargs: list[dict[str, Any]] = []

    @property
    def received_kwargs(self) -> list[dict[str, Any]]:
        return self._received_kwargs

    async def __call__(self, *args: Any, **kwargs: Any) -> ToolReturnValue:
        self._received_kwargs.append(dict(kwargs))
        return ToolOk(output=orjson.dumps(kwargs).decode("utf-8"))


class _AutoApproval:
    def __init__(self) -> None:
        self.requests: list[tuple[str, str, str]] = []

    async def request(self, sender: str, action: str, description: str) -> Any:
        self.requests.append((sender, action, description))
        return SimpleNamespace(__bool__=lambda self: True)


class _FakeMCPResult:
    def __init__(self, text: str) -> None:
        self.is_error = False
        self.content = [SimpleNamespace(type="text", text=text)]


class _FakeMCPClient:
    def __init__(self, tools: list[Any], delay: float = 0.0) -> None:
        self._tools = tools
        self._delay = delay
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.inner = self

    async def __aenter__(self) -> _FakeMCPClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def list_tools(self) -> list[Any]:
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        return list(self._tools)

    async def call_tool(
        self, name: str, arguments: dict[str, Any], timeout_ms: int = 30_000
    ) -> _FakeMCPResult:
        self.calls.append((name, dict(arguments)))
        return _FakeMCPResult(f"called:{name}:{arguments}")

    async def close(self) -> None:
        return None


def _make_fake_runtime() -> Any:
    return SimpleNamespace(
        approval=_AutoApproval(),
        config=SimpleNamespace(mcp=SimpleNamespace(client=SimpleNamespace(tool_call_timeout_ms=5000))),
        session=SimpleNamespace(work_dir=Path.cwd()),
        read_only=False,
    )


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


def test_repair_json_schema_arguments_lossless_coercion() -> None:
    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "ratio": {"type": "number"},
            "enabled": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "integer"}},
            "meta": {
                "type": "object",
                "properties": {"page": {"type": "integer"}, "label": {"type": "string"}},
            },
            "raw_str": {"type": "string"},
            "nullable_int": {"type": ["integer", "null"]},
        },
    }
    repaired = repair_json_schema_arguments(
        schema,
        {
            "count": "42",
            "ratio": "3.14",
            "enabled": "true",
            "tags": '["1", "2"]',
            "meta": '{"page": "5", "label": "42"}',
            "raw_str": "[1, 2, 3]",
            "nullable_int": "null",
        },
    )
    assert repaired["count"] == 42
    assert repaired["ratio"] == pytest.approx(3.14)
    assert repaired["enabled"] is True
    assert repaired["tags"] == [1, 2]
    assert repaired["meta"] == {"page": 5, "label": "42"}
    assert repaired["raw_str"] == "[1, 2, 3]"
    assert repaired["nullable_int"] is None


def test_repair_json_schema_arguments_rejects_lossy_coercions() -> None:
    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "flag": {"type": "boolean"},
            "ratio": {"type": "number"},
        },
    }
    repaired = repair_json_schema_arguments(
        schema,
        {
            "count": "12.5",
            "flag": "yes",
            "ratio": "nan",
        },
    )
    assert repaired["count"] == "12.5"
    assert repaired["flag"] == "yes"
    assert repaired["ratio"] == "nan"

    leading_zero = repair_json_schema_arguments(schema, {"count": "01"})
    assert leading_zero["count"] == "01"


async def test_legacy_callable_tool_handle_succeeds_with_coercion() -> None:
    tool = LegacyEchoCallableTool(
        name="legacy_plugin",
        parameters={
            "type": "object",
            "properties": {
                "limit": {"type": "integer"},
                "active": {"type": "boolean"},
            },
            "required": ["limit"],
        },
    )
    ts = KimiToolset()
    ts.add(tool, source="plugin", server_name="plugin:demo")

    tr = await _run(ts, _call("legacy_plugin", {"limit": "10", "active": "false"}))
    assert not tr.return_value.is_error
    assert tool.received_kwargs == [{"limit": 10, "active": False}]
    assert ts.get_tool_source("legacy_plugin") == "plugin"
    assert ts.get_tool_server("legacy_plugin") == "plugin:demo"


async def test_mcp_tool_namespacing_multi_server_no_collision_and_dispatch() -> None:
    runtime = _make_fake_runtime()
    spec = SimpleNamespace(
        name="list_items",
        description="List items",
        inputSchema={
            "type": "object",
            "properties": {"limit": {"type": "integer"}},
        },
    )
    client_a = _FakeMCPClient([spec])
    client_b = _FakeMCPClient([spec])

    tool_a = MCPTool("github.com", spec, client_a, runtime=runtime)
    tool_b = MCPTool("gitlab", spec, client_b, runtime=runtime)

    assert tool_a.name == format_mcp_tool_name("github.com", "list_items")
    assert tool_a.name == "mcp__github_com__list_items"
    assert tool_b.name == "mcp__gitlab__list_items"

    ts = KimiToolset()
    ts.add(tool_a)
    ts.add(tool_b)

    assert ts.get_tool_source(tool_a.name) == "mcp"
    assert ts.get_tool_server(tool_a.name) == "github.com"

    # Both servers coexist without collision
    tr_a = await _run(ts, _call(tool_a.name, {"limit": "7"}, call_id="tc-a"))
    assert not tr_a.return_value.is_error
    assert client_a.calls == [("list_items", {"limit": 7})]
    assert runtime.approval.requests[-1][1] == "mcp:github.com:list_items"

    # Ambiguous bare name does NOT silently guess when 2 servers have `list_items`
    assert ts.resolve_mcp_alias("list_items") is None

    # Unambiguous bare name works when only one server defines it
    ts_single = KimiToolset()
    ts_single.add(tool_b)
    assert ts_single.resolve_mcp_alias("list_items") == "mcp__gitlab__list_items"
    tr_b = await _run(ts_single, _call("list_items", {"limit": "3"}, call_id="tc-b"))
    assert not tr_b.return_value.is_error
    assert client_b.calls == [("list_items", {"limit": 3})]


async def test_mcp_deterministic_ordering_regardless_of_connection_latency() -> None:
    """Servers returning out of order must still register in sorted (server, tool) order."""
    runtime = _make_fake_runtime()
    tool_z = SimpleNamespace(
        name="zeta", description="z", inputSchema={"type": "object", "properties": {}}
    )
    tool_a = SimpleNamespace(
        name="alpha", description="a", inputSchema={"type": "object", "properties": {}}
    )
    # Server "alpha_srv" is slow, "zeta_srv" is fast
    slow_client = _FakeMCPClient([tool_z, tool_a], delay=0.05)
    fast_client = _FakeMCPClient([tool_z, tool_a], delay=0.0)

    ts = KimiToolset()
    ts._mcp_servers["zeta_srv"] = MCPServerInfo(status="pending", client=fast_client, tools=[])
    ts._mcp_servers["alpha_srv"] = MCPServerInfo(status="pending", client=slow_client, tools=[])

    # Run load_mcp_tools with empty mcp_configs list so it connects the pre-populated pending servers
    await ts.load_mcp_tools([], runtime, in_background=False)

    registered = [t.name for t in ts.tools]
    assert registered == [
        "mcp__alpha_srv__alpha",
        "mcp__alpha_srv__zeta",
        "mcp__zeta_srv__alpha",
        "mcp__zeta_srv__zeta",
    ]
    discoveries = ts.drain_pending_mcp_discoveries()
    assert [d.server_name for d in discoveries] == ["alpha_srv", "zeta_srv"]


def test_wire_external_tool_source_tagging() -> None:
    ts = KimiToolset()
    ok, err = ts.register_external_tool(
        "wire_ext", "desc", {"type": "object", "properties": {"x": {"type": "integer"}}}
    )
    assert ok and err is None
    assert ts.get_tool_source("wire_ext") == "wire_external"
    assert isinstance(ts.find("wire_ext"), WireExternalTool)


def test_manifest_consistency_skill_tool_and_browser_use() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    default_yaml = (repo_root / "kimi-cli" / "src" / "kimi_cli" / "agents" / "default" / "agent.yaml").read_text(
        encoding="utf-8"
    )
    assert "kimi_cli.tools.skill:SkillTool" in default_yaml

    browser_manifest = repo_root / "src" / "kimix" / "agent_browser_use.json"
    assert browser_manifest.exists()
    data = orjson.loads(browser_manifest.read_bytes())
    assert data["agent"]["tools"] == ["kimi_cli.tools.browser_use:browser_use"]
