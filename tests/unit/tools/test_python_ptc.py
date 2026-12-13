"""Unit and integration tests for Feature 2: Programmatic Tool Calling (PTC) in python tool."""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue
from pydantic import BaseModel

from kimi_cli.hooks.engine import HookEngine, HookResult
from kimi_cli.session import Session
from kimi_cli.soul.toolset import KimiToolset, MCPTool
from kimi_cli.tools.py import Params as PythonParams
from kimi_cli.tools.py import python as PythonTool
from kimi_cli.tools.py.ptc_bridge import PTCBridgeServer
from kimi_cli.tools.py.ptc_runtime import check_ptc_sandbox_ast, format_ptc_tool_signatures


class _LookupParams(BaseModel):
    item_id: int
    verbose: bool = False


class _LookupTool(CallableTool2[_LookupParams]):
    name: str = "lookup_item"
    description: str = "Look up a large item payload by integer id."
    params: type[_LookupParams] = _LookupParams

    def __init__(self) -> None:
        super().__init__()
        self._calls: list[int] = []

    @property
    def calls(self) -> list[int]:
        return self._calls

    async def __call__(self, params: _LookupParams) -> ToolReturnValue:
        self._calls.append(params.item_id)
        if params.item_id < 0:
            return ToolError(output="", message="Negative id is invalid", brief="Invalid id")
        # Return a large payload to prove intermediate outputs stay out of final output
        noise = "X" * 2000
        return ToolOk(
            output=orjson.dumps({"id": params.item_id, "score": params.item_id * 10, "blob": noise}).decode(),
            brief=f"item {params.item_id}",
        )


from unittest.mock import MagicMock


def _make_session(tmp_path: Path, config_json: dict[str, Any] | None = None) -> Any:
    session = MagicMock(spec=Session)
    session.id = "ptc-test"
    session.work_dir = tmp_path
    session.dir = tmp_path / ".kimi" / "sessions" / "ptc-test"
    session.dir.mkdir(parents=True, exist_ok=True)
    session.custom_data = {}
    session.custom_config = {"config_json": config_json or {}}
    return session


async def test_ptc_loop_filter_batch_and_intermediate_output_isolation(tmp_path: Path) -> None:
    session = _make_session(tmp_path)
    ts = KimiToolset()
    lookup = _LookupTool()
    ts.add(lookup, source="builtin")
    py_tool = PythonTool(session, toolset=ts)
    ts.add(py_tool, source="builtin")

    code = """
import json
# Verify bearer token was stripped from env before user code runs
import os
assert "KIMIX_PTC_TOKEN" not in os.environ
assert "KIMIX_PTC_PORT" not in os.environ

# 1. Inspect compact signatures
sigs = tools.signatures()
assert "lookup_item(item_id: int" in sigs

# 2. Single tool error returns structured ToolCallResult instead of crashing
bad = tools.lookup_item(item_id=-1)
assert bad.ok is False and bad.is_error is True

# 3. Parallel batch over 5 items, filter to score >= 30 without printing 2KB blobs
results = tools.batch([("lookup_item", {"item_id": i}) for i in range(1, 6)])
kept = []
for r in results:
    assert r.ok
    data = r.json()
    if data["score"] >= 30:
        kept.append((data["id"], data["score"]))
print("KEPT:", json.dumps(kept))
"""
    ret = await py_tool(PythonParams(code=code, mode="ptc", timeout=30))
    assert not ret.is_error, f"PTC failed: {ret.message} | {ret.output}"
    assert "KEPT: [[3, 30], [4, 40], [5, 50]]" in str(ret.output)
    # 2KB noise blobs stayed inside child memory, NOT in conversation output
    assert "X" * 100 not in str(ret.output)
    assert sorted(lookup.calls) == [-1, 1, 2, 3, 4, 5]


async def test_ptc_enforces_hooks_recursion_block_and_call_cap(tmp_path: Path) -> None:
    session = _make_session(tmp_path, config_json={"python": {"max_ptc_calls": 2}})
    ts = KimiToolset()
    lookup = _LookupTool()
    ts.add(lookup, source="builtin")

    class _BlockItem2Hook(HookEngine):
        async def trigger(self, event: str, **kwargs: Any) -> list[HookResult]:
            input_data = kwargs.get("input_data") or {}
            if event == "PreToolUse" and input_data.get("tool_input", {}).get("item_id") == 2:
                return [HookResult(action="block", reason="item 2 blocked by hook")]
            return []

    ts.set_hook_engine(_BlockItem2Hook())
    py_tool = PythonTool(session, toolset=ts)

    code = """
r_rec = tools.call("python", code="print(1)", mode="ptc")
assert r_rec.is_error and "recursion" in r_rec.brief.lower() or "forbidden" in r_rec.message.lower()

r1 = tools.lookup_item(item_id=1)
assert r1.ok

r2 = tools.lookup_item(item_id=2)
assert r2.is_error and "item 2 blocked by hook" in r2.message

# 3rd subcall exceeds max_ptc_calls=2
r3 = tools.lookup_item(item_id=3)
assert r3.is_error and "cap" in r3.message.lower()
print("ALL_CHECKS_PASSED")
"""
    ret = await py_tool(PythonParams(code=code, mode="ptc", timeout=30))
    assert not ret.is_error, f"PTC failed: {ret.message} | {ret.output}"
    assert "ALL_CHECKS_PASSED" in str(ret.output)
    assert lookup.calls == [1]


async def test_ptc_bridge_rejects_unauthenticated_requests() -> None:
    ts = KimiToolset()
    ts.add(_LookupTool(), source="builtin")
    bridge = PTCBridgeServer(ts)
    port = await bridge.start()
    try:
        def _send_raw(payload: dict[str, Any]) -> dict[str, Any]:
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
                sock.sendall(orjson.dumps(payload) + b"\n")
                data = sock.recv(4096)
                return orjson.loads(data.strip())

        bad_resp = await asyncio.to_thread(
            _send_raw,
            {"jsonrpc": "2.0", "id": 1, "auth": "wrong-token", "method": "tools.list", "params": {}},
        )
        assert bad_resp["error"]["code"] == -32001

        good_resp = await asyncio.to_thread(
            _send_raw,
            {"jsonrpc": "2.0", "id": 2, "auth": bridge.token, "method": "tools.list", "params": {}},
        )
        assert "lookup_item" in good_resp["result"]["names"]
    finally:
        await bridge.stop()


async def test_ptc_strict_sandbox_ast_and_tool_search_integration(tmp_path: Path) -> None:
    assert check_ptc_sandbox_ast("import subprocess\nsubprocess.run(['ls'])") is not None
    assert check_ptc_sandbox_ast("import os\nos.system('echo hi')") is not None
    assert check_ptc_sandbox_ast("res = tools.lookup_item(item_id=1)\nprint(res.text)") is None

    # Strict sandbox blocks forbidden imports before subprocess spawns
    session = _make_session(tmp_path, config_json={"python": {"ptc_strict_sandbox": True}})
    ts = KimiToolset()
    ts.add(_LookupTool(), source="builtin")
    py_tool = PythonTool(session, toolset=ts)
    blocked = await py_tool(
        PythonParams(code="import subprocess\nprint(1)", mode="ptc", ptc_sandbox=True)
    )
    assert blocked.is_error
    assert "sandbox" in blocked.message.lower()

    # Cross-feature: PTC calling tool_search + mcp_invoke
    client_calls: list[tuple[str, dict[str, Any]]] = []
    fake_client = SimpleNamespace(
        inner=None,
        call_tool=lambda name, args, timeout_ms=5000: asyncio.sleep(
            0,
            result=SimpleNamespace(
                is_error=False,
                content=[SimpleNamespace(type="text", text=f"mcp:{name}:{args}")],
            ),
        ),
    )

    import mcp.types as mcp_types

    async def _call_tool(name: str, args: dict[str, Any], timeout_ms: int = 5000) -> Any:
        client_calls.append((name, dict(args)))
        return SimpleNamespace(
            is_error=False,
            content=[mcp_types.TextContent(type="text", text=f"mcp:{name}:{args}")],
        )

    fake_client.call_tool = _call_tool
    fake_runtime = SimpleNamespace(
        approval=SimpleNamespace(
            request=lambda *a, **kw: asyncio.sleep(0, result=SimpleNamespace(__bool__=lambda s: True))
        ),
        config=SimpleNamespace(mcp=SimpleNamespace(client=SimpleNamespace(tool_call_timeout_ms=5000))),
        session=SimpleNamespace(work_dir=tmp_path),
        read_only=False,
    )
    spec = SimpleNamespace(
        name="get_metric",
        description="Fetch telemetry metric",
        inputSchema={"type": "object", "properties": {"metric": {"type": "string"}}},
    )
    ts.add(MCPTool("ops", spec, fake_client, runtime=fake_runtime))
    ts.apply_extension_deferral(force=True)

    sigs = format_ptc_tool_signatures(ts)
    assert "tool_search(" in sigs and "mcp_invoke(" in sigs

    session_relaxed = _make_session(tmp_path)
    py_tool2 = PythonTool(session_relaxed, toolset=ts)
    res = await py_tool2(
        PythonParams(
            code=(
                'found = tools.tool_search(query="telemetry").json()\n'
                'tname = found["tools"][0]["name"]\n'
                'out = tools.mcp_invoke(tool_name=tname, arguments={"metric": "cpu"})\n'
                'print("PTC_MCP:", out.text)\n'
            ),
            mode="ptc",
            timeout=30,
        )
    )
    assert not res.is_error, f"PTC+MCP failed: {res.message} | {res.output}"
    assert "PTC_MCP: mcp:get_metric:{'metric': 'cpu'}" in str(res.output)
    assert client_calls == [("get_metric", {"metric": "cpu"})]


def test_python_tool_backward_compat_di_and_load_tool(tmp_path: Path) -> None:
    session = _make_session(tmp_path)
    # Direct 1-arg construction still works
    p1 = PythonTool(session)
    assert p1._toolset is None

    # KimiToolset._load_tool injects KimiToolset when present, and falls back to None when absent
    ts = KimiToolset()
    loaded_with_ts = KimiToolset._load_tool(
        "kimi_cli.tools.py:python", {Session: session, KimiToolset: ts}
    )
    assert isinstance(loaded_with_ts, PythonTool)
    assert loaded_with_ts._toolset is ts

    loaded_without_ts = KimiToolset._load_tool(
        "kimi_cli.tools.py:python", {Session: session}
    )
    assert isinstance(loaded_without_ts, PythonTool)
    assert loaded_without_ts._toolset is None
