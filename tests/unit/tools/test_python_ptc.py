"""Unit and integration tests for Feature 2: Programmatic Tool Calling (PTC) in python tool."""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Literal

import orjson
import pytest
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue
from pydantic import BaseModel, Field

from kimi_cli.hooks.engine import HookEngine, HookResult
from kimi_cli.session import Session
from kimi_cli.soul.toolset import KimiToolset, MCPTool
from kimi_cli.tools.py import Params as PythonParams
from kimi_cli.tools.py import python as PythonTool
from kimi_cli.tools.py.ptc_bridge import PTCBridgeServer, _serialize_tool_return
from kimi_cli.tools.py.ptc_runtime import check_ptc_sandbox_ast, format_ptc_tool_signatures
from kimi_cli.wire.types import ImageURLPart, TextPart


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


class _BigJsonParams(BaseModel):
    seed: int = 0


class _BigJsonTool(CallableTool2[_BigJsonParams]):
    name: str = "big_json"
    description: str = "Return a large JSON payload."
    params: type[_BigJsonParams] = _BigJsonParams

    async def __call__(self, params: _BigJsonParams) -> ToolReturnValue:
        # ~200 KB > the 128 KiB fallback output budget; the repeating 16-char
        # pattern has no character run long enough to trip tokenizer sanitizing.
        blob = "0123456789abcdef" * 12_500
        return ToolOk(
            output=orjson.dumps({"seed": params.seed, "blob": blob}).decode(),
            brief="big json",
        )


class _FakeReadParams(BaseModel):
    file_path: str
    force_reread: bool = False


class _FakeReadTool(CallableTool2[_FakeReadParams]):
    name: str = "read"
    description: str = "Fake read tool that records force_reread."
    params: type[_FakeReadParams] = _FakeReadParams

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, bool]] = []

    async def __call__(self, params: _FakeReadParams) -> ToolReturnValue:
        self.calls.append((params.file_path, params.force_reread))
        return ToolOk(output="file contents", brief="read")


class _SecondClassParams(BaseModel):
    mode: Literal["alpha", "beta"] = Field(default="alpha", description="Operation mode.")


class _SecondClassTool(CallableTool2[_SecondClassParams]):
    name: str = "sc_tool"
    description: str = "Second-class tool full description."
    params: type[_SecondClassParams] = _SecondClassParams
    first_class: ClassVar[bool] = False
    brief_description: ClassVar[str] = "Second-class helper."

    async def __call__(self, params: _SecondClassParams) -> ToolReturnValue:
        return ToolOk(output=f"mode={params.mode}", brief="sc ok")


async def test_ptc_recursion_blocked_via_redirect_and_fuzzy_aliases(tmp_path: Path) -> None:
    session = _make_session(tmp_path)
    ts = KimiToolset()
    ts.add(_LookupTool(), source="builtin")
    ts.add(PythonTool(session, toolset=ts), source="builtin")
    server = PTCBridgeServer(ts, max_calls=10)

    for index, alias in enumerate(("Py", "RunPython", "Python", "pythn")):
        resp = await server._dispatch(
            {
                "jsonrpc": "2.0",
                "id": index,
                "auth": server.token,
                "method": "tools.call",
                "params": {
                    "name": alias,
                    "arguments": {"code": "print(1)", "mode": "ptc"},
                },
            }
        )
        result = resp["result"]
        assert result["ok"] is False, f"{alias} should be blocked: {result}"
        assert result["is_error"] is True
        assert result["brief"] == "Recursion blocked"


async def test_ptc_for_ptc_skips_truncation_warnings_repeat_tracking_and_forces_reread() -> None:
    ts = KimiToolset()
    ts.add(_BigJsonTool(), source="builtin")
    fake_read = _FakeReadTool()
    ts.add(fake_read, source="builtin")

    expected_blob = "0123456789abcdef" * 12_500
    for _ in range(2):
        ret = await ts.handle_direct(
            "big_json", {"seed": 7, "bogus": 1}, call_id="c1", for_ptc=True
        )
        assert not ret.is_error
        assert isinstance(ret.output, str)
        assert len(ret.output) > 200_000
        assert "<system-warning>" not in ret.output
        assert orjson.loads(ret.output) == {"seed": 7, "blob": expected_blob}

    assert ts._turn_total_calls == 0
    assert ts._tool_call_counts == {}

    r_default = await ts.handle_direct("read", {"file_path": "a.py"}, call_id="c2", for_ptc=True)
    assert not r_default.is_error
    assert fake_read.calls[-1] == ("a.py", True)

    r_explicit = await ts.handle_direct(
        "read", {"file_path": "b.py", "force_reread": False}, call_id="c3", for_ptc=True
    )
    assert not r_explicit.is_error
    assert fake_read.calls[-1] == ("b.py", False)
    assert fake_read.calls == [("a.py", True), ("b.py", False)]


async def test_ptc_activated_second_class_visible_in_names_and_signatures() -> None:
    ts = KimiToolset()
    ts.add(_SecondClassTool(), source="builtin")
    server = PTCBridgeServer(ts)

    assert "sc_tool" not in server._allowed_tool_names()
    assert "sc_tool" not in format_ptc_tool_signatures(ts)

    # Exact activation API on KimiToolset is ``activate()`` (not activate_second_class).
    assert ts.activate(["sc_tool"]) == ["sc_tool"]

    assert "sc_tool" in server._allowed_tool_names()
    assert "sc_tool" in format_ptc_tool_signatures(ts)

    resp = await server._dispatch(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "auth": server.token,
            "method": "tools.describe",
            "params": {"name": "sc_tool"},
        }
    )
    info = resp["result"]
    assert info["name"] == "sc_tool"
    assert info["description"] == "Second-class tool full description."
    mode_schema = info["parameters"]["properties"]["mode"]
    assert mode_schema["enum"] == ["alpha", "beta"]
    assert mode_schema["description"] == "Operation mode."


async def test_ptc_media_part_omitted_and_batch_dict_and_unwrap(tmp_path: Path) -> None:
    media_ret = ToolOk(
        output=[
            TextPart(text="caption"),
            ImageURLPart(
                image_url=ImageURLPart.ImageURL(url="data:image/png;base64," + "A" * 500)
            ),
        ],
        brief="media",
    )
    serialized = _serialize_tool_return(media_ret)
    dumped = orjson.dumps(serialized).decode()
    assert "data:image/png" not in dumped
    assert serialized["output"][0]["text"] == "caption"
    assert serialized["output"][1]["omitted"] is True

    session = _make_session(tmp_path)
    ts = KimiToolset()
    lookup = _LookupTool()
    ts.add(lookup, source="builtin")
    py_tool = PythonTool(session, toolset=ts)

    code = """
import json

info = tools.describe("lookup_item")
assert info["name"] == "lookup_item"
assert "item_id" in info["parameters"]["properties"]

results = tools.batch([
    {"name": "lookup_item", "arguments": {"item_id": 2}},
    ("lookup_item", {"item_id": 3}),
])
assert len(results) == 2
assert results[0].ok and results[1].ok
assert json.loads(results[0].unwrap())["id"] == 2
assert json.loads(results[1].unwrap())["id"] == 3

bad = tools.lookup_item(item_id=-1)
assert bad.ok is False
try:
    bad.raise_for_error()
    raise AssertionError("raise_for_error should have raised")
except RuntimeError as exc:
    assert "Negative id is invalid" in str(exc)

try:
    tools.batch([("only_name",)])
    raise AssertionError("batch should reject malformed item")
except ValueError:
    pass
print("PTC_BATCH_OK")
"""
    ret = await py_tool(PythonParams(code=code, mode="ptc", timeout=30))
    assert not ret.is_error, f"PTC failed: {ret.message} | {ret.output}"
    assert "PTC_BATCH_OK" in str(ret.output)
    assert sorted(lookup.calls) == [-1, 2, 3]


async def test_ptc_config_loop_control_and_unsupported_params(tmp_path: Path) -> None:
    ts = KimiToolset()
    ts.add(_LookupTool(), source="builtin")

    # ptc_enabled=False from loop_control disables PTC before spawning anything.
    disabled_runtime = SimpleNamespace(
        config=SimpleNamespace(
            loop_control=SimpleNamespace(
                ptc_enabled=False, ptc_max_calls=1, ptc_strict_sandbox=False
            )
        )
    )
    disabled_tool = PythonTool(_make_session(tmp_path), toolset=ts, runtime=disabled_runtime)
    disabled = await disabled_tool(PythonParams(code="print(1)", mode="ptc"))
    assert isinstance(disabled, ToolError)
    assert disabled.is_error
    assert disabled.brief == "PTC disabled"

    # ptc_max_calls=1 from loop_control caps subcalls even with empty config_json.
    capped_runtime = SimpleNamespace(
        config=SimpleNamespace(loop_control=SimpleNamespace(ptc_max_calls=1))
    )
    capped_tool = PythonTool(
        _make_session(tmp_path, config_json={}), toolset=ts, runtime=capped_runtime
    )
    capped = await capped_tool(
        PythonParams(
            code=(
                "r1 = tools.lookup_item(item_id=1)\n"
                "assert r1.ok\n"
                "r2 = tools.lookup_item(item_id=2)\n"
                'assert r2.is_error and r2.brief == "Call limit exceeded"\n'
                'print("CAPPED_OK")\n'
            ),
            mode="ptc",
            timeout=30,
        )
    )
    assert not capped.is_error, f"PTC failed: {capped.message} | {capped.output}"
    assert "CAPPED_OK" in str(capped.output)

    # output_path / wait_for_pattern are rejected in PTC mode.
    py_tool = PythonTool(_make_session(tmp_path), toolset=ts)
    out_path_ret = await py_tool(
        PythonParams(code="print(1)", mode="ptc", output_path="out.txt")
    )
    assert isinstance(out_path_ret, ToolError)
    assert out_path_ret.is_error
    assert out_path_ret.brief == "Unsupported param"

    wait_ret = await py_tool(
        PythonParams(code="print(1)", mode="ptc", wait_for_pattern="ready")
    )
    assert isinstance(wait_ret, ToolError)
    assert wait_ret.is_error
    assert wait_ret.brief == "Unsupported param"
