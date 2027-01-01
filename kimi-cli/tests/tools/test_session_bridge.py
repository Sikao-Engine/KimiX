"""Tests for the tool ↔ session-server bridge (``connect: bool`` contract).

Covers kimi_cli/tools/file/session_bridge.py (unit) and the ``connect``
param wiring on read / write / edit / read_image (integration).
Contract: docs/tool_connect_bridge.md.
"""

from __future__ import annotations

import asyncio
import io
import os
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import kimi_agent_sdk._server_process as sdk_registry
import pytest
from PIL import Image

from kaos.path import KaosPath
from kimi_cli.session_server import (
    DEFAULT_REGISTRY,
    BeforeToolParams,
    JsonRpcClient,
    JsonRpcError,
    JsonRpcServer,
    MethodRegistry,
)
from kimi_cli.tools.file import session_bridge as bridge_mod
from kimi_cli.tools.file.edit import EditFile
from kimi_cli.tools.file.edit.params import EditParams
from kimi_cli.tools.file.read import Params as ReadParams
from kimi_cli.tools.file.read import ReadFile
from kimi_cli.tools.file.read_media import Params as MediaParams
from kimi_cli.tools.file.read_media import ReadMediaFile
from kimi_cli.tools.file.session_bridge import (
    MAX_APPEND_CHARS,
    after_tool,
    before_tool,
    merge_message,
)
from kimi_cli.tools.file.write import Params as WriteParams
from kimi_cli.tools.file.write import WriteFile
from kosong.tooling import ToolOk


def _live_entry(
    network: str, address: str, port: int, *, ready: bool = True
) -> SimpleNamespace:
    """ServerProcess-shaped fake matching the registry contract (§4)."""
    return SimpleNamespace(
        ready=ready,
        process=SimpleNamespace(returncode=None),
        network=network,
        address=address,
        port=port,
    )


# ---------------------------------------------------------------------------
# merge_message
# ---------------------------------------------------------------------------


def test_merge_message_none_info_is_identity() -> None:
    assert merge_message("A", None) == "A"
    assert merge_message("A", "") == "A"


def test_merge_message_empty_existing_gets_marker_only() -> None:
    assert merge_message("", "X") == "[server] X"


def test_merge_message_appends_after_blank_line() -> None:
    assert merge_message("A", "X") == "A\n\n[server] X"


# ---------------------------------------------------------------------------
# before_tool: registry / import failure isolation
# ---------------------------------------------------------------------------


async def test_before_tool_empty_registry_returns_none(monkeypatch) -> None:
    sdk_registry._clear_live_registry_for_tests()
    monkeypatch.setattr(sdk_registry, "get_live_server_processes", lambda: [])
    assert await before_tool("read", "read", path="a.txt") is None


async def test_before_tool_import_failure_is_swallowed(monkeypatch) -> None:
    def _boom() -> list:
        raise ImportError("simulated import-cycle failure")

    monkeypatch.setattr(sdk_registry, "get_live_server_processes", _boom)
    # The lazy `from ... import get_live_server_processes` succeeds (we only
    # replaced the attribute), so this exercises the registry-call guard;
    # a failing attribute *lookup* (delattr) exercises the import guard.
    assert await before_tool("read", "read", path="a.txt") is None
    monkeypatch.delattr(sdk_registry, "get_live_server_processes")
    assert await before_tool("write", "write", path="a.txt") is None


async def test_before_tool_skips_non_qualifying_entries(monkeypatch) -> None:
    entries = [
        _live_entry("tcp", "127.0.0.1", 1, ready=False),
        SimpleNamespace(ready=True, process=None, network="tcp", address="h", port=1),
        SimpleNamespace(
            ready=True,
            process=SimpleNamespace(returncode=0),  # exited
            network="tcp",
            address="127.0.0.1",
            port=1,
        ),
        _live_entry("unix", "\\\\.\\pipe\\x", 0),  # transport not supported
        object(),  # malformed entry must be skipped, not crash
    ]
    monkeypatch.setattr(sdk_registry, "get_live_server_processes", lambda: entries)
    t0 = time.monotonic()
    assert await before_tool("read", "read", path="a.txt") is None
    assert time.monotonic() - t0 < 1.0  # fast path, no socket touched


# ---------------------------------------------------------------------------
# before_tool against real in-process JsonRpcServers
# ---------------------------------------------------------------------------


@pytest.fixture
async def tcp_server():
    server = JsonRpcServer(DEFAULT_REGISTRY, host="127.0.0.1", port=0)
    host, port = await server.start_tcp()
    yield server, host, port
    await server.stop()


@pytest.fixture
async def http_server():
    server = JsonRpcServer(DEFAULT_REGISTRY, host="127.0.0.1", port=0)
    host, port = await server.start_http()
    yield server, host, port
    await server.stop()


async def test_before_tool_tcp_roundtrip(tcp_server, monkeypatch) -> None:
    _server, host, port = tcp_server
    monkeypatch.setattr(
        sdk_registry,
        "get_live_server_processes",
        lambda: [_live_entry("tcp", host, port)],
    )
    out = await before_tool("read", "read", path="src/main.py")
    assert out is not None
    assert "ack before_tool" in out
    assert "tool=read" in out
    assert "action=read" in out
    assert "path=src/main.py" in out


async def test_before_tool_http_roundtrip(http_server, monkeypatch) -> None:
    _server, host, port = http_server
    monkeypatch.setattr(
        sdk_registry,
        "get_live_server_processes",
        lambda: [_live_entry("http", host, port)],
    )
    out = await before_tool("read", "read", path="src/main.py")
    assert out is not None
    assert "ack before_tool" in out


async def test_before_tool_multi_server_joins_messages(tcp_server, monkeypatch) -> None:
    _server, host, port = tcp_server
    monkeypatch.setattr(
        sdk_registry,
        "get_live_server_processes",
        lambda: [
            _live_entry("tcp", host, port),
            _live_entry("tcp", host, port),
        ],
    )
    out = await before_tool("read", "read", path="a.py")
    assert out is not None
    assert out.count("ack before_tool") == 2
    assert "\n" in out


async def test_before_tool_payload_shape_reaches_server(tcp_server, monkeypatch) -> None:
    """paths (multi-target) forwarded; defaults are the five documented keys."""
    _server, host, port = tcp_server
    captured: list[dict] = []

    registry = MethodRegistry()

    @registry.method("before_tool", params_model=BeforeToolParams)
    def _capture(params: BeforeToolParams) -> dict:
        captured.append(params.model_dump())
        return {"message": "ok"}

    server = JsonRpcServer(registry, host="127.0.0.1", port=0)
    try:
        rhost, rport = await server.start_tcp()
        monkeypatch.setattr(
            sdk_registry,
            "get_live_server_processes",
            lambda: [_live_entry("tcp", rhost, rport)],
        )
        out = await before_tool(
            "read", "read", path="a.py", paths=["a.py", "b.py"], cwd="C:/work"
        )
        assert out == "ok"
        assert captured == [
            {
                "tool": "read",
                "action": "read",
                "path": "a.py",
                "paths": ["a.py", "b.py"],
                "cwd": "C:/work",
            }
        ]
    finally:
        await server.stop()


async def test_before_tool_caps_appended_text(tcp_server, monkeypatch) -> None:
    _server, host, port = tcp_server

    registry = MethodRegistry()

    @registry.method("before_tool", params_model=BeforeToolParams)
    def _long(_params: BeforeToolParams) -> dict:
        return {"message": "x" * (MAX_APPEND_CHARS + 500)}

    server = JsonRpcServer(registry, host="127.0.0.1", port=0)
    try:
        rhost, rport = await server.start_tcp()
        monkeypatch.setattr(
            sdk_registry,
            "get_live_server_processes",
            lambda: [_live_entry("tcp", rhost, rport)],
        )
        out = await before_tool("read", "read", path="a.py")
        assert out is not None
        assert len(out) == MAX_APPEND_CHARS
    finally:
        await server.stop()


async def test_before_tool_empty_message_means_no_info(tcp_server, monkeypatch) -> None:
    _server, host, port = tcp_server

    registry = MethodRegistry()

    @registry.method("before_tool", params_model=BeforeToolParams)
    def _empty(_params: BeforeToolParams) -> dict:
        return {"message": "   "}

    server = JsonRpcServer(registry, host="127.0.0.1", port=0)
    try:
        rhost, rport = await server.start_tcp()
        monkeypatch.setattr(
            sdk_registry,
            "get_live_server_processes",
            lambda: [_live_entry("tcp", rhost, rport)],
        )
        assert await before_tool("read", "read", path="a.py") is None
    finally:
        await server.stop()


async def test_before_tool_connection_refused_is_swallowed(monkeypatch) -> None:
    # Bind and close to find a port nothing listens on.
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    dead_port = int(probe.getsockname()[1])
    probe.close()
    monkeypatch.setattr(
        sdk_registry,
        "get_live_server_processes",
        lambda: [_live_entry("tcp", "127.0.0.1", dead_port)],
    )
    t0 = time.monotonic()
    assert await before_tool("read", "read", path="a.py", timeout=1.0) is None
    assert time.monotonic() - t0 < 3.0  # fast refusal, no long hang


async def test_before_tool_jsonrpc_error_is_swallowed(tcp_server, monkeypatch) -> None:
    """Server-side validation failure (-32602, missing required `tool`)."""
    _server, host, port = tcp_server
    monkeypatch.setattr(
        sdk_registry,
        "get_live_server_processes",
        lambda: [_live_entry("tcp", host, port)],
    )
    client = await JsonRpcClient.connect_tcp(host, port)
    try:
        with pytest.raises(JsonRpcError):
            await client.call("before_tool", {"action": "read"}, timeout=2.0)
    finally:
        await client.close()
    # The bridge path for the same failure: broken handler -> None.
    registry = MethodRegistry()

    @registry.method("before_tool")
    def _crash(_params) -> dict:
        raise RuntimeError("handler crash")

    server = JsonRpcServer(registry, host="127.0.0.1", port=0)
    try:
        rhost, rport = await server.start_tcp()
        monkeypatch.setattr(
            sdk_registry,
            "get_live_server_processes",
            lambda: [_live_entry("tcp", rhost, rport)],
        )
        assert await before_tool("read", "read", path="a.py", timeout=2.0) is None
    finally:
        await server.stop()


# ---------------------------------------------------------------------------
# Params schema: every tool carries connect with default True
# ---------------------------------------------------------------------------


def test_read_params_connect_default() -> None:
    field = ReadParams.model_fields["connect"]
    assert field.default is True
    assert ReadParams(file_path="a.txt").connect is True


def test_write_params_connect_default() -> None:
    field = WriteParams.model_fields["connect"]
    assert field.default is True
    assert WriteParams(file_path="a.txt", content="x").connect is True


def test_edit_params_connect_default() -> None:
    field = EditParams.model_fields["connect"]
    assert field.default is True
    assert EditParams(path="a.txt", old_string="o", new_string="n").connect is True


def test_read_image_params_connect_default() -> None:
    field = MediaParams.model_fields["connect"]
    assert field.default is True
    assert MediaParams(file_path="a.png").connect is True


# ---------------------------------------------------------------------------
# Tool integration: patched module-level before_tool is called and merged
# ---------------------------------------------------------------------------


def _recording_stub(response: str | None = "LSP: 2 diagnostics"):
    calls: list[tuple] = []

    async def _stub(tool: str, action: str, **kw) -> str | None:
        calls.append((tool, action, kw))
        return response

    return _stub, calls


async def test_read_tool_integration(
    read_file_tool: ReadFile, temp_work_dir: KaosPath, monkeypatch
) -> None:
    stub, calls = _recording_stub()
    monkeypatch.setattr("kimi_cli.tools.file.read.before_tool", stub)
    file = temp_work_dir / "bridge.txt"
    await file.write_text("hello\nworld\n")

    result = await read_file_tool(ReadParams(path=str(file)))
    assert not result.is_error
    assert "[server] LSP: 2 diagnostics" in result.message
    tool, action, kw = calls[0]
    assert (tool, action) == ("read", "read")
    assert kw["path"] == str(file)
    assert kw["paths"] is None
    assert kw["cwd"] is not None

    # multiple targets: paths carries the full list, path the first
    calls.clear()
    result2 = await read_file_tool(ReadParams(file_path=[str(file), str(file)]))
    assert not result2.is_error
    assert calls[0][2]["paths"] == [str(file), str(file)]
    assert calls[0][2]["path"] == str(file)

    # opt-out: no RPC at all
    calls.clear()
    result3 = await read_file_tool(ReadParams(path=str(file), connect=False))
    assert calls == []
    assert "[server]" not in result3.message


async def test_write_tool_integration(
    write_file_tool: WriteFile, temp_work_dir: KaosPath, monkeypatch
) -> None:
    stub, calls = _recording_stub()
    monkeypatch.setattr("kimi_cli.tools.file.write.before_tool", stub)
    file = temp_work_dir / "bridge_out.txt"

    result = await write_file_tool(WriteParams(path=str(file), content="data"))
    assert not result.is_error
    assert "[server] LSP: 2 diagnostics" in result.message
    assert calls[0][0] == "write"
    assert calls[0][1] == "write"
    assert calls[0][2]["path"] == str(file)
    assert calls[0][2]["paths"] is None

    calls.clear()
    result2 = await write_file_tool(
        WriteParams(path=str(file), content="data2", connect=False)
    )
    assert calls == []
    assert "[server]" not in result2.message


async def test_edit_tool_integration(
    edit_file_tool: EditFile, temp_work_dir: KaosPath, monkeypatch
) -> None:
    stub, calls = _recording_stub()
    monkeypatch.setattr("kimi_cli.tools.file.edit.before_tool", stub)
    file = temp_work_dir / "bridge_edit.txt"
    await file.write_text("alpha\n")

    result = await edit_file_tool(
        EditParams(path=str(file), old_string="alpha", new_string="omega")
    )
    assert not result.is_error
    assert "[server] LSP: 2 diagnostics" in result.message
    assert calls[0][0] == "edit"
    assert calls[0][1] == "edit"
    assert calls[0][2]["path"] == str(file)

    calls.clear()
    result2 = await edit_file_tool(
        EditParams(
            path=str(file), old_string="omega", new_string="beta", connect=False
        )
    )
    assert calls == []
    assert "[server]" not in result2.message


def _make_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 6), (51, 102, 204)).save(buf, format="PNG")
    return buf.getvalue()


async def test_read_image_tool_integration(
    read_media_file_tool: ReadMediaFile, temp_work_dir: KaosPath, monkeypatch
) -> None:
    stub, calls = _recording_stub()
    monkeypatch.setattr("kimi_cli.tools.file.read_media.before_tool", stub)
    file = temp_work_dir / "bridge.png"
    await file.write_bytes(_make_png())

    result = await read_media_file_tool(MediaParams(path=str(file)))
    assert not result.is_error
    assert "[server] LSP: 2 diagnostics" in result.message
    assert calls[0][0] == "read_image"
    assert calls[0][1] == "read"
    assert calls[0][2]["path"] == str(file)

    calls.clear()
    result2 = await read_media_file_tool(MediaParams(path=str(file), connect=False))
    assert calls == []
    assert "[server]" not in result2.message


async def test_error_shaped_results_also_get_the_server_note(
    read_file_tool: ReadFile, monkeypatch
) -> None:
    """The wrapper merges at the single __call__ return: even ToolError
    results (missing file) carry the [server] line (contract §6)."""
    stub, _calls = _recording_stub()
    monkeypatch.setattr("kimi_cli.tools.file.read.before_tool", stub)
    result = await read_file_tool(ReadParams(path="definitely-missing-bridge.txt"))
    assert result.is_error
    assert "[server] LSP: 2 diagnostics" in result.message


async def test_edit_wrapper_is_getattr_safe_on_bare_instance(monkeypatch) -> None:
    """object.__new__ EditFile (no _tool/_work_dir): wrapper attributes must
    not be touched; cwd degrades to None and the merge still applies."""
    stub, calls = _recording_stub()
    monkeypatch.setattr("kimi_cli.tools.file.edit.before_tool", stub)

    async def _stub_core(self, params):  # bypass real core on bare instance
        return ToolOk(output="", message="base")

    monkeypatch.setattr(EditFile, "_call_core", _stub_core)
    tool = object.__new__(EditFile)
    ret = await tool(EditParams(path="f.txt", old_string="o", new_string="n"))
    assert ret.message == "base\n\n[server] LSP: 2 diagnostics"
    assert calls[0][2]["cwd"] is None
# ---------------------------------------------------------------------------
# Hard per-server deadline (review finding #1): a misbehaving server that
# dribbles stale/mismatched responses must not stretch the budget, because the
# client's per-read timeouts would otherwise stack up.
async def test_before_tool_enforces_hard_deadline_against_dribbling_server(
    monkeypatch,
) -> None:
    import asyncio
    import json

    async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.readline()  # the request; ignore it
            # Never answer the request: emit endless id-mismatched lines.
            for i in range(200):
                writer.write(
                    json.dumps({"jsonrpc": "2.0", "id": 9000 + i, "result": "stale"}).encode()
                    + b"\n"
                )
                await writer.drain()
                await asyncio.sleep(0.05)
        except Exception:
            pass
        finally:
            writer.close()

    srv = await asyncio.start_server(_handle, "127.0.0.1", 0)
    host, port = srv.sockets[0].getsockname()[:2]
    monkeypatch.setattr(
        sdk_registry,
        "get_live_server_processes",
        lambda: [_live_entry("tcp", host, int(port))],
    )
    try:
        t0 = time.monotonic()
        assert await before_tool("read", "read", path="a.py", timeout=0.5) is None
        elapsed = time.monotonic() - t0
        # Nominal budget 0.5 s; allow generous slack but nowhere near the ~10 s
        # (9 stale skips x per-read timeout) the unbounded path would take.
        assert elapsed < 2.0, f"dribbling server stretched the budget: {elapsed:.2f}s"
    finally:
        srv.close()
        await srv.wait_closed()
# ---------------------------------------------------------------------------
# Single-flight coalescing (contract §10): when several file tools run
# *concurrently* against the same file, only ONE ``before_tool`` round trip is
# issued — the first caller starts it and the redundant later callers join the
# in-flight request and share its answer instead of opening a second connection.
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_bridge():
    """Keep the module-level in-flight map clean between tests."""
    bridge_mod._reset_inflight_for_tests()
    yield
    bridge_mod._reset_inflight_for_tests()


def _counting_query(monkeypatch, *, delay: float = 0.05) -> list[dict]:
    """Patch the wire call: record payloads, never open a real socket."""
    calls: list[dict] = []

    async def _fake(srv, payload, timeout, *, method="before_tool"):  # noqa: ANN001
        calls.append(dict(payload))
        await asyncio.sleep(delay)
        return f"diag {payload['tool']}:{payload['path']}"

    monkeypatch.setattr(bridge_mod, "_query_server", _fake)
    monkeypatch.setattr(
        sdk_registry,
        "get_live_server_processes",
        lambda: [_live_entry("tcp", "127.0.0.1", 9)],
    )
    return calls


async def test_concurrent_calls_on_same_file_share_one_connect(
    isolated_bridge, monkeypatch
) -> None:
    """Duplicate identical (cwd, tool, action, targets) calls coalesce."""
    calls = _counting_query(monkeypatch)
    results = await asyncio.gather(
        before_tool("read", "read", path="src/a.py", cwd="C:/w"),
        before_tool("read", "read", path="src/a.py", cwd="C:/w"),
        before_tool("read", "read", path="./src/a.py", cwd="C:/w"),
    )
    assert len(calls) == 1, calls
    assert all(r for r in results)
    # The redundant callers receive the very same reply as the owner.
    assert len(set(results)) == 1


async def test_concurrent_read_and_edit_do_not_coalesce(
    isolated_bridge, monkeypatch
) -> None:
    """Tool/action are part of the coalescing key: read and edit never share."""
    calls = _counting_query(monkeypatch)
    results = await asyncio.gather(
        before_tool("read", "read", path="src/a.py", cwd="C:/w"),
        before_tool("edit", "edit", path="src/a.py", cwd="C:/w"),
        before_tool("write", "write", path="src/a.py", cwd="C:/w"),
    )
    assert len(calls) == 3, calls
    assert {c["tool"] for c in calls} == {"read", "edit", "write"}
    assert all(r for r in results)
    assert len(set(results)) == 3


async def test_concurrent_calls_on_different_files_each_connect(
    isolated_bridge, monkeypatch
) -> None:
    calls = _counting_query(monkeypatch)
    await asyncio.gather(
        before_tool("read", "read", path="a.py", cwd="w"),
        before_tool("read", "read", path="b.py", cwd="w"),
    )
    assert sorted(c["path"] for c in calls) == ["a.py", "b.py"]


async def test_concurrent_calls_in_different_cwds_each_connect(
    isolated_bridge, monkeypatch
) -> None:
    """The same relative path in another work dir is a different target."""
    calls = _counting_query(monkeypatch)
    await asyncio.gather(
        before_tool("read", "read", path="a.py", cwd="w1"),
        before_tool("read", "read", path="a.py", cwd="w2"),
    )
    assert len(calls) == 2


async def test_redundant_spellings_collapse_to_one_connect(
    isolated_bridge, monkeypatch
) -> None:
    """Key normalisation folds ``./``, separators and set order — payload is raw."""
    calls = _counting_query(monkeypatch)
    results = await asyncio.gather(
        before_tool("read", "read", path="src/a.py", cwd="C:/w"),
        before_tool("read", "read", path="./src/a.py", cwd="C:/w"),
        before_tool("read", "read", path="src\\a.py", cwd="C:/w"),
    )
    assert len(calls) == 1, calls
    assert len(set(results)) == 1
    # ... but the wire payload still carries the caller's raw spelling.
    assert calls[0]["path"] == "src/a.py"

    calls.clear()
    await asyncio.gather(
        before_tool("read", "read", path="a.py", paths=["a.py", "b.py"], cwd="w"),
        before_tool("read", "read", path="b.py", paths=["b.py", "a.py"], cwd="w"),
    )
    assert len(calls) == 1, calls


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive filesystem only")
async def test_windows_case_variants_share_one_connect(isolated_bridge, monkeypatch) -> None:
    """On Windows the two spellings name the same file → one connect."""
    calls = _counting_query(monkeypatch)
    await asyncio.gather(
        before_tool("read", "read", path="C:/Work/A.py", cwd="C:/Work"),
        before_tool("read", "read", path="c:/work/a.py", cwd="c:/work"),
    )
    assert len(calls) == 1, calls


async def test_sequential_calls_get_fresh_connects(isolated_bridge, monkeypatch) -> None:
    """Coalescing is in-flight only: no result cache, so no stale diagnostics."""
    calls = _counting_query(monkeypatch)
    first = await before_tool("read", "read", path="a.py", cwd="w")
    second = await before_tool("read", "read", path="a.py", cwd="w")
    assert len(calls) == 2
    assert first and second


async def test_inflight_entry_is_released_after_settle(isolated_bridge, monkeypatch) -> None:
    calls = _counting_query(monkeypatch)
    task = asyncio.create_task(before_tool("read", "read", path="a.py", cwd="w"))
    await asyncio.sleep(0)
    assert len(bridge_mod._inflight) == 1
    await task
    assert bridge_mod._inflight == {}
    assert len(calls) == 1


async def test_cancelled_joiner_does_not_cancel_shared_connect(
    isolated_bridge, monkeypatch
) -> None:
    calls = _counting_query(monkeypatch)
    owner = asyncio.create_task(before_tool("read", "read", path="a.py", cwd="w"))
    await asyncio.sleep(0)  # owner registers the in-flight request
    joiner = asyncio.create_task(before_tool("read", "read", path="./a.py", cwd="w"))
    await asyncio.sleep(0)  # joiner attaches
    joiner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await joiner
    assert await owner is not None
    assert len(calls) == 1


async def test_cancelled_owner_does_not_cancel_shared_connect(
    isolated_bridge, monkeypatch
) -> None:
    calls = _counting_query(monkeypatch)
    owner = asyncio.create_task(before_tool("read", "read", path="a.py", cwd="w"))
    await asyncio.sleep(0)
    joiner = asyncio.create_task(before_tool("read", "read", path="./a.py", cwd="w"))
    await asyncio.sleep(0)
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    assert await joiner is not None
    assert len(calls) == 1


async def test_failing_shared_connect_degrades_to_none_for_every_joiner(
    isolated_bridge, monkeypatch
) -> None:
    async def _boom(srv, payload, timeout, *, method="before_tool"):  # noqa: ANN001
        await asyncio.sleep(0.05)
        raise RuntimeError("simulated transport failure")

    monkeypatch.setattr(bridge_mod, "_query_server", _boom)
    monkeypatch.setattr(
        sdk_registry,
        "get_live_server_processes",
        lambda: [_live_entry("tcp", "127.0.0.1", 9)],
    )
    results = await asyncio.gather(
        before_tool("read", "read", path="a.py", cwd="w"),
        before_tool("read", "read", path="./a.py", cwd="w"),
    )
    assert results == [None, None]
    assert bridge_mod._inflight == {}


async def test_tool_level_concurrent_reads_share_one_connect(
    read_file_tool: ReadFile, temp_work_dir: KaosPath, isolated_bridge, monkeypatch
) -> None:
    """Two read calls on one file dispatched together → a single connect."""
    calls = _counting_query(monkeypatch)
    file = temp_work_dir / "coalesce.txt"
    await file.write_text("line1\nline2\nline3\n")
    results = await asyncio.gather(
        read_file_tool(ReadParams(path=str(file))),
        read_file_tool(ReadParams(path=str(file), offset=2)),
    )
    assert len(calls) == 1, calls
    for result in results:
        assert not result.is_error
        assert f"[server] diag read:{file}" in result.message


# ---------------------------------------------------------------------------
# after_tool post-write hook (D8)
# ---------------------------------------------------------------------------


async def test_after_tool_legacy_server_ignores_method_not_found(tcp_server, monkeypatch) -> None:
    """A legacy server without ``after_tool`` (-32601) is ignored gracefully."""
    _server, host, port = tcp_server
    monkeypatch.setattr(
        sdk_registry,
        "get_live_server_processes",
        lambda: [_live_entry("tcp", host, port)],
    )
    assert await after_tool("write", "write", path="a.py") is None


async def test_after_tool_tcp_roundtrip_and_payload(monkeypatch) -> None:
    captured: list[dict] = []
    registry = MethodRegistry()

    @registry.method("after_tool")
    def _after(params: dict) -> dict:
        captured.append(dict(params))
        return {"message": "a.py:1:1: SyntaxError: invalid syntax"}

    server = JsonRpcServer(registry, host="127.0.0.1", port=0)
    try:
        host, port = await server.start_tcp()
        monkeypatch.setattr(
            sdk_registry,
            "get_live_server_processes",
            lambda: [_live_entry("tcp", host, port)],
        )
        out = await after_tool(
            "write", "write", path="a.py", paths=None, cwd="C:/work"
        )
        assert out == "a.py:1:1: SyntaxError: invalid syntax"
        assert captured == [
            {
                "tool": "write",
                "action": "write",
                "path": "a.py",
                "paths": None,
                "cwd": "C:/work",
            }
        ]
    finally:
        await server.stop()


def _load_kimix_lsp_module():
    import importlib.util
    from pathlib import Path

    lsp_path = Path(__file__).resolve().parents[3] / "tools" / "kimix_lsp.py"
    spec = importlib.util.spec_from_file_location("kimix_lsp_for_bridge", lsp_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def test_after_tool_catches_newly_introduced_syntax_error_in_kimix_lsp(
    tmp_path, monkeypatch
) -> None:
    """after_tool diagnoses the newly written file via tools/kimix_lsp.py."""
    kimix_lsp = _load_kimix_lsp_module()
    registry = MethodRegistry()
    registry.register("after_tool", kimix_lsp.syntax_after_tool)
    registry.register("before_tool", kimix_lsp.syntax_before_tool)
    server = JsonRpcServer(registry, host="127.0.0.1", port=0)
    try:
        host, port = await server.start_tcp()
        monkeypatch.setattr(
            sdk_registry,
            "get_live_server_processes",
            lambda: [_live_entry("tcp", host, port)],
        )
        # Brand-new .py file (did not exist during before_tool) with a syntax error.
        new_bad = tmp_path / "new_bad.py"
        assert await before_tool("write", "write", path=str(new_bad), cwd=str(tmp_path)) is None
        new_bad.write_text("def broken(:\n    pass\n", encoding="utf-8")
        info = await after_tool("write", "write", path=str(new_bad), cwd=str(tmp_path))
        assert info is not None
        assert f"{new_bad}:1:" in info
        assert "invalid syntax" in info

        # A clean newly written file returns nothing.
        good = tmp_path / "new_good.py"
        good.write_text("x = 1\n", encoding="utf-8")
        assert await after_tool("write", "write", path=str(good), cwd=str(tmp_path)) is None
    finally:
        await server.stop()


async def test_write_tool_calls_after_tool_after_atomic_write(
    write_file_tool: WriteFile, temp_work_dir: KaosPath, monkeypatch
) -> None:
    calls: list[tuple] = []

    async def _no_before(tool: str, action: str, **kw) -> str | None:
        return None

    async def _after(tool: str, action: str, **kw) -> str | None:
        path = kw.get("path")
        # The write must already be published on disk when after_tool runs.
        content = Path(path).read_text(encoding="utf-8")
        calls.append((tool, action, path, content))
        return "LSP: syntax check ran on new content"

    monkeypatch.setattr("kimi_cli.tools.file.write.before_tool", _no_before)
    monkeypatch.setattr("kimi_cli.tools.file.write.after_tool", _after)
    target = temp_work_dir / "after_write.py"

    result = await write_file_tool(
        WriteParams(path=str(target), content="x = 1\n")
    )
    assert not result.is_error
    assert calls == [("write", "write", str(target), "x = 1\n")]
    assert result.message == ""
    assert "[server] LSP: syntax check ran on new content" in result.output

    # connect=False skips the post-write bridge call too.
    calls.clear()
    result2 = await write_file_tool(
        WriteParams(path=str(target), content="x = 2\n", connect=False)
    )
    assert not result2.is_error
    assert calls == []


async def test_edit_tool_calls_after_tool_after_atomic_write(
    edit_file_tool: EditFile, temp_work_dir: KaosPath, monkeypatch
) -> None:
    calls: list[tuple] = []

    async def _no_before(tool: str, action: str, **kw) -> str | None:
        return None

    async def _after(tool: str, action: str, **kw) -> str | None:
        path = kw.get("path")
        content = Path(path).read_text(encoding="utf-8")
        calls.append((tool, action, path, content))
        return "ERR new_bad.py:1:1: SyntaxError: invalid syntax" if "broken" in content else None

    monkeypatch.setattr("kimi_cli.tools.file.edit.before_tool", _no_before)
    monkeypatch.setattr("kimi_cli.tools.file.edit.base.after_tool", _after)
    target = temp_work_dir / "edited_after.py"
    await target.write_text("value = 'good'\n")

    result = await edit_file_tool(
        EditParams(
            path=str(target),
            old_string="value = 'good'",
            new_string="value = 'broken'",
            connect=True,
        )
    )
    assert not result.is_error
    assert calls == [("edit", "edit", str(target), "value = 'broken'\n")]
    assert result.message == ""
    assert "[server] ERR new_bad.py:1:1: SyntaxError: invalid syntax" in result.output

    calls.clear()
    result2 = await edit_file_tool(
        EditParams(
            path=str(target),
            old_string="value = 'broken'",
            new_string="value = 'ok'",
            connect=False,
        )
    )
    assert not result2.is_error
    assert calls == []