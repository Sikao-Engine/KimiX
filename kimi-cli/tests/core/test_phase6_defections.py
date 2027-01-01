"""Phase 6 defection tests: tool_search cap, context-pruning superseded/soft."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest
from kosong.message import Message, TextPart, ToolCall

from kimi_cli.soul.context_pruning import (
    ContextPruner,
    _is_superseded_read,
)
from kimi_cli.soul.toolset import KimiToolset, MCPTool
from kimi_cli.wire.types import ToolResult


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


class _FakeMCPClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.inner = self

    async def call_tool(self, name: str, arguments: dict[str, Any], timeout_ms: int = 30_000) -> Any:
        self.calls.append((name, dict(arguments)))
        return SimpleNamespace(is_error=False, content=[])


def _make_runtime() -> Any:
    return SimpleNamespace(
        approval=SimpleNamespace(),
        config=SimpleNamespace(
            mcp=SimpleNamespace(client=SimpleNamespace(tool_call_timeout_ms=5000))
        ),
        session=SimpleNamespace(work_dir=Path.cwd()),
        read_only=False,
    )


def _add_mcp_tools(ts, runtime, client, specs) -> None:
    for server, name, desc, schema in specs:
        mcp_spec = SimpleNamespace(name=name, description=desc, inputSchema=schema)
        ts.add(MCPTool(server, mcp_spec, client, runtime=runtime))


def _big_schema(n_props: int = 20, desc_len: int = 400) -> dict[str, Any]:
    props = {
        f"param_{i}": {
            "type": "string",
            "description": ("Detail " * desc_len)[:desc_len],
        }
        for i in range(n_props)
    }
    return {"type": "object", "properties": props, "required": ["param_0"]}


@pytest.mark.asyncio
async def test_tool_search_response_capped_at_4000_chars() -> None:
    runtime = _make_runtime()
    client = _FakeMCPClient()
    ts = KimiToolset()
    specs = [
        (
            f"srv{i % 3}",
            f"bulk_tool_{i}",
            f"Large bulk operation number {i} managing cloud resources. " + "Extra detail. " * 40,
            _big_schema(),
        )
        for i in range(15)
    ]
    _add_mcp_tools(ts, runtime, client, specs)
    assert ts.apply_extension_deferral(force=True) is True
    res = await _run(
        ts,
        _call(
            "tool_search",
            {"query": "bulk operation cloud resources", "page_size": 15},
            call_id="ts1",
        ),
    )
    assert not res.return_value.is_error
    output = res.return_value.output
    assert len(output) <= 4000, f"tool_search output too large: {len(output)}"
    data = orjson.loads(output)
    assert data["tools"], "expected at least one compact entry"
    first = data["tools"][0]
    assert "name" in first and "brief_description" in first and "namespace" in first
    assert "params" not in first and "parameters" not in first
    if data.get("truncated"):
        assert "hint" in data
        assert "next" in data
        for more in data.get("more_tools", []):
            assert set(more) == {"name", "brief_description"}


@pytest.mark.asyncio
async def test_tool_search_overflow_uses_more_tools_and_stays_valid_json() -> None:
    runtime = _make_runtime()
    client = _FakeMCPClient()
    ts = KimiToolset()
    # Direct deterministic check of the packing helper: 25 compact entries of
    # 160-char briefs exceed 4000 chars together, so overflow goes to more_tools.
    from kimi_cli.tools.tool_search import _serialize_capped

    compact = [
        {
            "name": f"mcp__srv__tool_{i:02d}",
            "brief_description": (f"Summary {i} " + "x" * 160)[:160],
            "namespace": "srv",
        }
        for i in range(25)
    ]
    packed = orjson.loads(
        _serialize_capped(
            {
                "mode": "search",
                "total_matches": 25,
                "tools": compact,
                "next": 'Run tool_search(exact_name="<name>") to unlock.',
            }
        )
    )
    assert packed["tools"]
    assert len(packed["tools"]) < 25
    assert packed["truncated"] is True
    assert "hint" in packed and "next" in packed
    assert len(packed["more_tools"]) == 25 - len(packed["tools"])
    for item in packed["more_tools"]:
        assert set(item) == {"name", "brief_description"}
    assert len(orjson.dumps(packed)) <= 4000

    # End-to-end through tool_search: always valid JSON within the 4000 cap.
    specs = [
        (
            "srv",
            f"overflow_tool_{i}",
            (f"Manage cloud resource {i} " + "detail " * 40),
            _big_schema(4, 40),
        )
        for i in range(25)
    ]
    _add_mcp_tools(ts, runtime, client, specs)
    assert ts.apply_extension_deferral(force=True) is True
    res = await _run(
        ts,
        _call("tool_search", {"query": "cloud resource", "page_size": 25}, call_id="ts-more"),
    )
    output = res.return_value.output
    assert len(output) <= 4000
    data = orjson.loads(output)  # must always be valid JSON
    assert data["tools"]
    if data.get("truncated"):
        assert "hint" in data


@pytest.mark.asyncio
async def test_tool_search_exact_name_still_returns_usable_schema_within_cap() -> None:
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
                "huge_tool",
                "A huge tool schema.",
                _big_schema(40, 500),
            )
        ],
    )
    assert ts.apply_extension_deferral(force=True) is True
    res = await _run(
        ts,
        _call("tool_search", {"exact_name": "mcp__github__huge_tool"}, call_id="ts2"),
    )
    assert not res.return_value.is_error
    output = res.return_value.output
    assert len(output) <= 4000, f"exact schema too large: {len(output)}"
    data = orjson.loads(output)
    entry = data["tools"][0]
    assert entry["name"] == "mcp__github__huge_tool"
    # The schema is still present and structurally usable.
    schema = entry.get("parameters")
    assert isinstance(schema, dict)
    assert "properties" in schema
    # All property keys survive budget compaction; only descriptions shrink.
    assert set(schema["properties"]) == {f"param_{i}" for i in range(40)}
    assert "param_0" in (schema.get("required") or [])
    assert entry.get("schema_truncated") is True


def _user(text: str) -> Message:
    return Message(role="user", content=[TextPart(text=text)])


def _assistant_tool(name: str, args: dict[str, Any], call_id: str) -> Message:
    return Message(role="assistant", content=[], tool_calls=[_call(name, args, call_id)])


def _tool_message(text: str, call_id: str) -> Message:
    return Message(role="tool", content=[TextPart(text=text)], tool_call_id=call_id)


def test_equal_length_reread_is_superseded() -> None:
    body = "x" * 2000
    history = [
        _user("read it"),
        _assistant_tool("read", {"file_path": "a.py", "offset": 1, "limit": 100}, "c1"),
        _tool_message(body, "c1"),
        _assistant_tool("read", {"file_path": "a.py", "offset": 1, "limit": 100}, "c2"),
        _tool_message(body, "c2"),
    ]
    is_sup, kind, savings = _is_superseded_read(history, 2)
    assert is_sup is True
    assert kind == "superseded_read"
    assert savings > 0


def test_overlapping_reread_is_superseded() -> None:
    body = "y" * 3000
    history = [
        _user("read it"),
        _assistant_tool("read", {"file_path": "b.py", "offset": 1, "limit": 200}, "c1"),
        _tool_message(body, "c1"),
        _assistant_tool("read", {"file_path": "b.py", "offset": 100, "limit": 100}, "c2"),
        _tool_message(body[:1000], "c2"),
    ]
    is_sup, kind, _ = _is_superseded_read(history, 2)
    assert is_sup is True
    assert kind == "superseded_read"


def test_soft_absolute_token_threshold_prunes_superseded_reads() -> None:
    big = "row " * 30000  # ~30k chars -> ~7.5k tokens savings
    history = [
        _user("task"),
        _assistant_tool("read", {"file_path": "big.py", "offset": 1, "limit": 100}, "c1"),
        _tool_message(big, "c1"),
        _assistant_tool("read", {"file_path": "big.py", "offset": 1, "limit": 100}, "c2"),
        _tool_message(big, "c2"),
    ]
    pruner = ContextPruner(
        trigger_ratio=0.9,
        target_ratio=0.5,
        stable_prefix_messages=1,
        recent_messages_protected=1,
        min_free_tokens=100,
        cooldown_steps=0,
        min_usage_growth=0.05,
        soft_prune_token_threshold=1000,
        min_cache_prefix_depth=0,
    )
    result = pruner.prune(
        history,
        current_step=0,
        context_usage=0.1,  # far below trigger_ratio; absolute threshold drives it
        max_context_size=128_000,
    )
    assert result.elided, "expected superseded read to be elided by soft threshold"
    assert any(rec.kind == "superseded_read" for rec in result.elided)

    # Cooldown is respected: a second immediate pass is suppressed.
    again = pruner.prune(
        history,
        current_step=1,
        context_usage=0.1,
        max_context_size=128_000,
    )
    assert not again.elided

    # Cache-prefix floor protects the whole history when it is deeper than len.
    pruner2 = ContextPruner(
        trigger_ratio=0.9,
        target_ratio=0.5,
        stable_prefix_messages=1,
        recent_messages_protected=1,
        min_free_tokens=100,
        cooldown_steps=0,
        min_usage_growth=0.0,
        soft_prune_token_threshold=1000,
        min_cache_prefix_depth=100,
    )
    blocked = pruner2.prune(
        history,
        current_step=0,
        context_usage=0.1,
        max_context_size=128_000,
    )
    assert not blocked.elided
