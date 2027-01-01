"""Phase 7 (PR-G) acceptance tests.

Covers §13.6 / PR-G G1–G4 acceptance groups:
1. Result pairing/order + ``started_at`` telemetry under real overlap.
2. ``file:`` vs ``file-op:`` lock namespaces, concurrent file updates, checkpoint locks.
3. Lightweight concurrency admission (and non-blocking synchronous dispatch).
4. Cancellation propagation, real child-process cleanup, and orphan-task safety.
5. Event-driven ``ProcessTask`` stop and G1 CPU/event-loop relief.
6. Shielded atomic-write cancellation safety.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import os
import queue
import random
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import orjson
import pytest

import kosong
from kosong.chat_provider.mock import MockChatProvider
from kosong.message import TextPart, ToolCall
from kosong.tooling import (
    CallableTool,
    ToolError,
    ToolOk,
    ToolReturnValue,
    ToolResult,
)
from kimi_cli.soul import toolset as toolset_mod
from kimi_cli.soul.fs_checkpoint import FsCheckpointStore
from kimi_cli.soul.message import tool_result_to_message
from kimi_cli.soul.tool_concurrency import classify_tool_admission
from kimi_cli.soul.toolset import (
    KimiToolset,
    _current_session_id,
    current_tool_call,
)
from kimi_cli.tools.common import ProcessTask
from kimi_cli.tools.concurrency import (
    canonical_file_key,
    file_lock_keys,
    locked_atomic_write_text,
    operation_file_key,
)
from kimi_cli.tools.file.bash import bash_tool as bash_tool_mod
from kimi_cli.tools.file.bash.bash_tool import Bash, BashParams, find_bash
from kimi_cli.tools.file.bash.pwsh_tool import (
    Powershell,
    PowershellParams,
    find_pwsh,
)
from kimi_cli.tools.file.edit import EditFile
from kimi_cli.tools.file.write import WriteFile
from kimi_cli.tools.py import Params as PyParams
from kimi_cli.tools.py import python as PyTool
from kimi_cli.utils import environment as env_mod
from kimi_cli.utils import io as io_mod
from kimi_cli.utils.io import atomic_write_text_async
from kimi_cli.utils.keyed_lock import keyed_lock, keyed_locks
from kimix.utils.prompt_str import (
    _TOOL_RESULT_PREFILTER_TOOLS,
    prefilter_tool_result,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _pid_exists(pid: int) -> bool:
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return (
                kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0) != 0
            )
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def _wait_for_pid_file(pid_file: Path, task: asyncio.Task[Any]) -> int:
    for _ in range(200):
        if task.done():
            # Surface any unexpected failure immediately.
            task.result()
        if pid_file.exists():
            raw = pid_file.read_text(encoding="utf-8").strip()
            if raw.isdigit():
                return int(raw)
        await asyncio.sleep(0.025)
    raise AssertionError(f"Child pid file was never written: {pid_file}")


async def _drain_session_tasks(session: Any) -> None:
    from kimi_cli.tools.background.utils import get_all_tasks, remove_task_id

    for tid, stream in list(get_all_tasks(session).items()):
        with contextlib.suppress(Exception):
            await stream.stop()
        remove_task_id(session, tid)


def _make_fn_tool(
    name: str,
    properties: dict[str, Any],
    fn: Any,
    *,
    required: list[str] | None = None,
    disable_layer1_mc: bool = False,
) -> CallableTool:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required

    class _FnTool(CallableTool):
        disable_layer1_micro_compress: ClassVar[bool] = disable_layer1_mc

        def __init__(self) -> None:
            super().__init__(
                name=name,
                description=f"Test double for {name}.",
                parameters=schema,
            )

        async def __call__(self, **kwargs: Any) -> ToolReturnValue:
            return await fn(**kwargs)

    return _FnTool()


def _tc(call_id: str, name: str, args: dict[str, Any]) -> ToolCall:
    return ToolCall(
        id=call_id,
        function=ToolCall.FunctionBody(
            name=name, arguments=orjson.dumps(args).decode("utf-8")
        ),
    )


# ---------------------------------------------------------------------------
# Group 1: Result pairing & order + started_at telemetry
# ---------------------------------------------------------------------------


async def test_pr_g_out_of_order_tools_results_ordered_with_started_at_overlap() -> None:
    ts = KimiToolset()
    delays = {"c0": 0.2, "c1": 0.01, "c2": 0.05}
    expected_tag = {"c0": "alpha", "c1": "beta", "c2": "gamma"}
    bounds: dict[str, tuple[float, float]] = {}
    finish_order: list[str] = []
    entered: set[str] = set()
    all_entered = asyncio.Event()

    def _make(delay_key: str) -> Any:
        async def _run(tag: str, delay: float) -> ToolReturnValue:
            _ = delay  # authoritative delay keyed by call so stream order never confuses it
            entered.add(delay_key)
            if len(entered) == 3:
                all_entered.set()
            start_wall = time.time()
            # Ensure all three tools are genuinely inside __call__ concurrently.
            await asyncio.wait_for(all_entered.wait(), timeout=2.0)
            await asyncio.sleep(delays[delay_key])
            end_wall = time.time()
            bounds[delay_key] = (start_wall, end_wall)
            finish_order.append(delay_key)
            return ToolOk(output=f"{tag}-done")

        return _run

    ts.add(
        _make_fn_tool(
            "read",
            {"tag": {"type": "string"}, "delay": {"type": "number"}},
            _make("c0"),
            required=["tag", "delay"],
        )
    )
    ts.add(
        _make_fn_tool(
            "grep",
            {"tag": {"type": "string"}, "delay": {"type": "number"}},
            _make("c1"),
            required=["tag", "delay"],
        )
    )
    ts.add(
        _make_fn_tool(
            "bash",
            {"tag": {"type": "string"}, "delay": {"type": "number"}},
            _make("c2"),
            required=["tag", "delay"],
        )
    )

    calls = [
        _tc("c0", "read", {"tag": expected_tag["c0"], "delay": delays["c0"]}),
        _tc("c1", "grep", {"tag": expected_tag["c1"], "delay": delays["c1"]}),
        _tc("c2", "bash", {"tag": expected_tag["c2"], "delay": delays["c2"]}),
    ]
    seen_by_callback: list[str] = []

    def _on_tool_call(tc: ToolCall) -> None:
        seen_by_callback.append(tc.id)

    provider = MockChatProvider(message_parts=list(calls))
    sr = await kosong.step(
        provider,
        system_prompt="",
        toolset=ts,
        history=[],
        on_tool_call=_on_tool_call,
    )
    results = await asyncio.wait_for(sr.tool_results(), timeout=5)

    # Callback observed stream order; results are strictly in tool_calls order.
    assert seen_by_callback == ["c0", "c1", "c2"]
    assert [c.id for c in sr.tool_calls] == ["c0", "c1", "c2"]
    assert [r.tool_call_id for r in results] == ["c0", "c1", "c2"]
    assert [r.return_value.output for r in results] == [
        f"{expected_tag[k]}-done" for k in ("c0", "c1", "c2")
    ]
    # Zero orphan IDs and message-conversion pairing preserved.
    result_ids = {r.tool_call_id for r in results}
    assert result_ids == {c.id for c in sr.tool_calls}
    tool_messages = [tool_result_to_message(r) for r in results]
    assert [m.tool_call_id for m in tool_messages] == [
        c.id for c in sr.tool_calls
    ]

    # Out-of-order completion actually happened (0.01s, then 0.05s, then 0.2s).
    assert finish_order == ["c1", "c2", "c0"]

    # started_at reflects real tool execution start and proves real overlap.
    for r in results:
        assert r.started_at is not None
        assert r.started_at > 0
        enter_wall, end_wall = bounds[r.tool_call_id]
        assert -0.05 <= (enter_wall - r.started_at) < 0.5
        assert r.started_at < end_wall
    assert max(r.started_at for r in results if r.started_at is not None) < min(
        bounds[k][1] for k in ("c0", "c1", "c2")
    )


def test_pr_g_tool_result_started_at_optional_serialization() -> None:
    r0 = ToolResult(tool_call_id="x", return_value=ToolOk(output="y"))
    assert r0.started_at is None
    assert r0.model_dump() == {
        "tool_call_id": "x",
        "return_value": r0.return_value.model_dump(),
    }
    assert "started_at" not in r0.model_dump_json()
    assert r0 == ToolResult(tool_call_id="x", return_value=ToolOk(output="y"))

    r1 = ToolResult(
        tool_call_id="x", return_value=ToolOk(output="y"), started_at=123.5
    )
    assert r1.model_dump()["started_at"] == 123.5
    restored = ToolResult.model_validate(r1.model_dump())
    assert restored.model_dump() == r1.model_dump()
    assert restored.tool_call_id == "x"
    assert restored.return_value.output == "y"
    assert restored.started_at == 123.5


# ---------------------------------------------------------------------------
# Group 2: Lock namespaces, concurrent updates, checkpoint rollback locks
# ---------------------------------------------------------------------------


async def test_pr_g_locked_atomic_write_inside_outer_file_lock(tmp_path: Path) -> None:
    p = tmp_path / "nested.txt"
    p.write_text("initial", encoding="utf-8")

    assert canonical_file_key(p).startswith("file:")
    assert operation_file_key(p).startswith("file-op:")
    assert canonical_file_key(p) != operation_file_key(p)
    assert canonical_file_key(p)[len("file:") :] == operation_file_key(p)[
        len("file-op:") :
    ]

    # Must never raise RuntimeError("keyed_lock(...) is not reentrant").
    async with keyed_locks(file_lock_keys(p)):
        await asyncio.wait_for(locked_atomic_write_text(p, "inner-write"), timeout=3)
    assert p.read_text(encoding="utf-8") == "inner-write"

    # Direct locked_atomic_write_text calls still exclude one another via file-op:.
    payloads = [f"payload-{i}-" + chr(ord("a") + i) * 2048 for i in range(4)]
    await asyncio.gather(
        *(locked_atomic_write_text(p, payload) for payload in payloads)
    )
    assert p.read_text(encoding="utf-8") in payloads


async def test_pr_g_four_concurrent_edits_and_writes_no_lost_updates(
    edit_file_tool: EditFile,
    write_file_tool: WriteFile,
    temp_work_dir: Any,
) -> None:
    ts = KimiToolset()
    ts.add(edit_file_tool)
    ts.add(write_file_tool)
    work = Path(str(temp_work_dir))

    p = work / "shared_canonical.txt"
    p.write_text("alpha beta gamma delta\n", encoding="utf-8")

    # Four spellings that resolve to the same canonical realpath.
    path_variants = [
        str(p),
        os.path.join(str(p.parent), ".", p.name),
        str(p.resolve()),
        str(p.parent) + os.sep + "." + os.sep + p.name,
    ]
    replacements = [
        ("alpha", "A1"),
        ("beta", "B2"),
        ("gamma", "G3"),
        ("delta", "D4"),
    ]

    async def _edit_one(idx: int) -> Any:
        old, new = replacements[idx]
        return await ts.handle_direct(
            "edit",
            {
                "file_path": path_variants[idx],
                "old_string": old,
                "new_string": new,
            },
            call_id=f"edit-{idx}",
        )

    edit_results = await asyncio.wait_for(
        asyncio.gather(*(_edit_one(i) for i in range(4))), timeout=15
    )
    for r in edit_results:
        assert not r.is_error, f"concurrent edit failed: {r.message}\n{r.output}"
    assert p.read_text(encoding="utf-8") == "A1 B2 G3 D4\n"

    # Four full-file writes to the same canonical path never tear or partially mix.
    payloads = [f"writer-{i}:" + str(i) * 4096 for i in range(4)]
    write_results = await asyncio.wait_for(
        asyncio.gather(
            *(
                ts.handle_direct(
                    "write",
                    {"file_path": path_variants[i], "content": payloads[i]},
                    call_id=f"write-{i}",
                )
                for i in range(4)
            )
        ),
        timeout=15,
    )
    for r in write_results:
        assert not r.is_error, f"concurrent write failed: {r.message}"
    assert p.read_text(encoding="utf-8") in payloads


async def test_pr_g_fs_checkpoint_rollback_uses_file_lock_namespace(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    p = work / "tracked.txt"
    p.write_text("original-checkpoint-content\n", encoding="utf-8")

    store = FsCheckpointStore(tmp_path / "session_store", work_dir=work)
    cid = store.create_checkpoint("cp_lock")
    recorded = store.record_pre_edit(p)
    assert cid in recorded

    p.write_text("modified-after-checkpoint\n", encoding="utf-8")

    # While an edit/write transaction holds the canonical file: lock, rollback
    # MUST block on the exact same key namespace.
    async with keyed_locks(file_lock_keys(str(p))):
        restore_task = asyncio.create_task(store.restore_checkpoint(cid))
        await asyncio.sleep(0.15)
        assert not restore_task.done(), (
            "restore_checkpoint did not wait for the file: transaction lock"
        )
        assert p.read_text(encoding="utf-8") == "modified-after-checkpoint\n"

    report = await asyncio.wait_for(restore_task, timeout=10)
    assert report.ok, report.errors
    assert p.read_text(encoding="utf-8") == "original-checkpoint-content\n"


# ---------------------------------------------------------------------------
# Group 3: Concurrency admission
# ---------------------------------------------------------------------------


def test_pr_g_classify_tool_admission_table() -> None:
    sid = "sess-42"
    assert classify_tool_admission("read", {"file_path": "a"}, sid) == (
        "read_only_parallel",
        None,
    )
    assert classify_tool_admission("grep", {"pattern": "x"}, sid) == (
        "read_only_parallel",
        None,
    )
    for action in ("get", "list"):
        assert classify_tool_admission(
            "job_output", {"action": action, "job_id": "j1"}, sid
        ) == ("read_only_parallel", None)
    assert classify_tool_admission("job_output", {}, sid) == (
        "read_only_parallel",
        None,
    )
    assert classify_tool_admission(
        "job_output", {"action": "stop", "job_id": "j1"}, sid
    ) == ("stateful_serial", "job-ctl:j1")
    assert classify_tool_admission("job_output", {"action": "stop"}, sid) == (
        "stateful_serial",
        f"tool-state:{sid}",
    )
    for name in ("edit", "write", "apply_patch"):
        cat, key = classify_tool_admission(name, {"file_path": "x"}, sid)
        assert cat == "path_scoped" and key is None

    for name in ("bash", "pwsh", "python"):
        assert classify_tool_admission(name, {"command": "x"}, sid) == (
            "shell_parallel",
            None,
        )
        assert classify_tool_admission(
            name, {"command": "x", "task_id": "task-7"}, sid
        ) == ("shell_task_serial", "shell-task:task-7")

    for name in (
        "todo_list",
        "tool_search",
        "compact",
        "browser_use",
        "computer_use",
        "some_unknown_tool",
        "mcp_invoke",
    ):
        assert classify_tool_admission(name, {}, sid) == (
            "stateful_serial",
            f"tool-state:{sid}",
        )
    assert classify_tool_admission("mcp__github__create_issue", {}, sid) == (
        "stateful_serial",
        "mcp-state:github",
    )
    assert classify_tool_admission("mcp_linear_list_issues", {}, sid) == (
        "stateful_serial",
        "mcp-state:linear",
    )
    # Non-dict arguments never crash pure classification.
    assert classify_tool_admission("bash", None, sid) == ("shell_parallel", None)
    assert classify_tool_admission("job_output", None, sid) == (
        "read_only_parallel",
        None,
    )


async def test_pr_g_job_output_get_list_parallel_stop_serial() -> None:
    ts = KimiToolset()
    active = 0
    max_active = 0

    async def _job(action: str = "get", job_id: str | None = None) -> ToolReturnValue:
        nonlocal active, max_active
        _ = action, job_id
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(0.06)
        finally:
            active -= 1
        return ToolOk(output="ok")

    ts.add(
        _make_fn_tool(
            "job_output",
            {"action": {"type": "string"}, "job_id": {"type": "string"}},
            _job,
        )
    )

    max_active = 0
    r = await asyncio.gather(
        ts.handle_direct("job_output", {"action": "get", "job_id": "j1"}, call_id="a"),
        ts.handle_direct("job_output", {"action": "list", "job_id": "j1"}, call_id="b"),
    )
    assert all(not x.is_error for x in r)
    assert max_active == 2, f"job_output get/list did not run in parallel: {max_active}"

    max_active = 0
    r = await asyncio.gather(
        ts.handle_direct(
            "job_output", {"action": "stop", "job_id": "same"}, call_id="c"
        ),
        ts.handle_direct(
            "job_output", {"action": "stop", "job_id": "same"}, call_id="d"
        ),
    )
    assert all(not x.is_error for x in r)
    assert max_active == 1, f"job_output stop on same job was not serialized: {max_active}"


async def test_pr_g_todo_list_concurrent_merge_no_lost_items() -> None:
    ts = KimiToolset()
    state: dict[str, list[str]] = {"items": []}

    todo_props: dict[str, Any] = {
        "todos": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
        }
    }

    async def _todo(todos: list[dict[str, Any]]) -> ToolReturnValue:
        snapshot = list(state["items"])
        # Yield between read and write: without admission serialization this loses items.
        await asyncio.sleep(0.04)
        merged = list(snapshot)
        for entry in todos:
            if entry["title"] not in merged:
                merged.append(entry["title"])
        state["items"] = merged
        return ToolOk(output=",".join(merged))

    ts.add(_make_fn_tool("todo_list", todo_props, _todo, required=["todos"]))
    token = _current_session_id.set("todo-test-session")
    try:
        results = await asyncio.gather(
            ts.handle_direct(
                "todo_list", {"todos": [{"title": "A"}]}, call_id="t1"
            ),
            ts.handle_direct(
                "todo_list", {"todos": [{"title": "B"}]}, call_id="t2"
            ),
        )
    finally:
        _current_session_id.reset(token)
    assert all(not r.is_error for r in results)
    assert sorted(state["items"]) == ["A", "B"]


async def test_pr_g_shell_task_id_serializes_continuation() -> None:
    ts = KimiToolset()
    buf: list[str] = []
    active = 0
    max_active = 0

    async def _shell(command: str = "", task_id: str | None = None) -> ToolReturnValue:
        nonlocal active, max_active
        _ = task_id
        active += 1
        max_active = max(max_active, active)
        try:
            buf.append(f"<{command}")
            await asyncio.sleep(0.03)
            buf.append(f">{command}")
        finally:
            active -= 1
        return ToolOk(output=command)

    ts.add(
        _make_fn_tool(
            "bash",
            {
                "command": {"type": "string"},
                "task_id": {"type": "string"},
            },
            _shell,
        )
    )

    await asyncio.gather(
        ts.handle_direct("bash", {"command": "A", "task_id": "s1"}, call_id="b1"),
        ts.handle_direct("bash", {"command": "B", "task_id": "s1"}, call_id="b2"),
    )
    assert "".join(buf) in ("<A>A<B>B", "<B>B<A>A"), f"stdin chunks interleaved: {buf}"

    buf.clear()
    active = max_active = 0
    await asyncio.gather(
        ts.handle_direct("bash", {"command": "A", "task_id": "s1"}, call_id="b3"),
        ts.handle_direct("bash", {"command": "B", "task_id": "s2"}, call_id="b4"),
    )
    assert max_active == 2, "different task_ids should run concurrently"


async def test_pr_g_edit_write_different_files_parallel_no_outer_lock(
    tmp_path: Path,
) -> None:
    ts = KimiToolset()
    entered: set[str] = set()
    both_entered = asyncio.Event()
    locks_taken: list[str] = []

    async def _file_tool(path: str, content: str) -> ToolReturnValue:
        tag = Path(path).name
        entered.add(tag)
        if len(entered) == 2:
            both_entered.set()
        # Prove no outer file: lock is held by admission: acquiring the file's
        # own keyed_locks(file_lock_keys(...)) inside the tool must not raise
        # non-reentrant RuntimeError.
        locks_taken.append(tag)
        async with keyed_locks(file_lock_keys(path)):
            try:
                await asyncio.wait_for(both_entered.wait(), timeout=1.5)
            except TimeoutError:
                return ToolError(output="", message="serialized by outer lock")
            await locked_atomic_write_text(path, content)
        return ToolOk(output=f"wrote {tag}")

    for name in ("edit", "write"):
        ts.add(
            _make_fn_tool(
                name,
                {"path": {"type": "string"}, "content": {"type": "string"}},
                _file_tool,
                required=["path", "content"],
            )
        )

    p1, p2 = tmp_path / "a.txt", tmp_path / "b.txt"
    r1, r2 = await asyncio.gather(
        ts.handle_direct(
            "edit", {"path": str(p1), "content": "one"}, call_id="e1"
        ),
        ts.handle_direct(
            "write", {"path": str(p2), "content": "two"}, call_id="w1"
        ),
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    assert sorted(locks_taken) == ["a.txt", "b.txt"]
    assert p1.read_text(encoding="utf-8") == "one"
    assert p2.read_text(encoding="utf-8") == "two"


async def test_pr_g_handle_sync_prefix_nonblocking_and_contextvar_clean() -> None:
    ts = KimiToolset()
    release_gate = threading.Event()

    async def _search(query: str) -> ToolReturnValue:
        # Observe current_tool_call inside the spawned task (ContextVar copied).
        assert current_tool_call.get() is not None
        while not release_gate.is_set():
            await asyncio.sleep(0.01)
        return ToolOk(output=query)

    ts.add(
        _make_fn_tool("tool_search", {"query": {"type": "string"}}, _search, required=["query"])
    )
    token = _current_session_id.set("nonblocking-session")
    try:
        # Hold the session's admission lock BEFORE calling synchronous handle().
        async with keyed_lock("tool-state:nonblocking-session"):
            before = current_tool_call.get()
            res1 = ts.handle(_tc("s1", "tool_search", {"query": "first"}))
            # handle() returned immediately (no await) with a scheduled task.
            assert isinstance(res1, asyncio.Task)
            assert not res1.done()
            assert current_tool_call.get() is before  # contextvar reset on exit
            # Create_task + _current_step_tasks write already happened synchronously.
            assert len(ts._current_step_tasks) == 1
        # Lock released by __aexit__; task now proceeds without deadlock.
        release_gate.set()
        res = await asyncio.wait_for(res1, timeout=3)
        assert isinstance(res, ToolResult) and res.return_value.output == "first"
    finally:
        release_gate.set()
        _current_session_id.reset(token)


# ---------------------------------------------------------------------------
# Group 4: Cancellation & orphan cleanup
# ---------------------------------------------------------------------------


async def test_pr_g_bash_cancel_kills_child_and_reraises(
    session: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bash_path = find_bash()
    if not bash_path:
        pytest.skip("bash executable not available on this host")
    monkeypatch.setattr(bash_tool_mod, "_should_enable_bash", lambda *a, **k: True)
    monkeypatch.setattr(bash_tool_mod, "find_bash", lambda: bash_path)

    pid_file = tmp_path / "bash_child.pid"
    py_posix = Path(sys.executable).as_posix()
    inner = (
        f'import os,time; open(r"{pid_file.as_posix()}", "w")'
        '.write(str(os.getpid())); time.sleep(30)'
    )
    cmd = f'"{py_posix}" -c \'{inner}\''

    tool = Bash(session)
    task = asyncio.create_task(tool(BashParams(cmd=cmd, timeout=60)))
    pid = -1
    try:
        pid = await _wait_for_pid_file(pid_file, task)
        assert _pid_exists(pid)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=10)
        for _ in range(60):
            if not _pid_exists(pid):
                break
            await asyncio.sleep(0.05)
        assert not _pid_exists(pid), f"bash child {pid} still alive after cancel"
        from kimi_cli.tools.background.utils import get_all_tasks

        assert get_all_tasks(session) == {}
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        await _drain_session_tasks(session)


async def test_pr_g_pwsh_cancel_kills_child_and_reraises(
    session: Any, tmp_path: Path
) -> None:
    if find_pwsh() is None:
        pytest.skip("PowerShell 7+ (pwsh) not available on this host")
    pid_file = tmp_path / "pwsh_child.pid"
    inner = (
        f'import os,time; open(r"{pid_file.as_posix()}", "w")'
        '.write(str(os.getpid())); time.sleep(30)'
    )
    cmd = f'& "{sys.executable}" -c \'{inner}\''
    tool = Powershell(session)
    task = asyncio.create_task(tool(PowershellParams(command=cmd, timeout=60)))
    try:
        pid = await _wait_for_pid_file(pid_file, task)
        assert _pid_exists(pid)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=10)
        for _ in range(60):
            if not _pid_exists(pid):
                break
            await asyncio.sleep(0.05)
        assert not _pid_exists(pid), f"pwsh child {pid} still alive after cancel"
        from kimi_cli.tools.background.utils import get_all_tasks

        assert get_all_tasks(session) == {}
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        await _drain_session_tasks(session)


async def test_pr_g_python_cancel_kills_child_and_reraises(
    session: Any, tmp_path: Path
) -> None:
    pid_file = tmp_path / "py_child.pid"
    code = (
        "import os, time\n"
        f'open(r"{pid_file.as_posix()}", "w").write(str(os.getpid()))\n'
        "time.sleep(30)\n"
    )
    tool = PyTool(session)
    task = asyncio.create_task(tool(PyParams(code=code, timeout=60)))
    try:
        pid = await _wait_for_pid_file(pid_file, task)
        assert _pid_exists(pid)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=10)
        for _ in range(60):
            if not _pid_exists(pid):
                break
            await asyncio.sleep(0.05)
        assert not _pid_exists(pid), f"python child {pid} still alive after cancel"
        from kimi_cli.tools.background.utils import get_all_tasks

        assert get_all_tasks(session) == {}
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        await _drain_session_tasks(session)


async def test_pr_g_internal_timeout_does_not_leak_cancellederror(
    session: Any,
) -> None:
    # Python tool internal timeout returns a ToolReturnValue (timeout background receipt).
    py = PyTool(session)
    t = asyncio.create_task(py(PyParams(code="import time\ntime.sleep(10)\n", timeout=1)))
    try:
        result = await asyncio.wait_for(t, timeout=8)
        assert isinstance(result, ToolReturnValue)
        assert not t.cancelled()
        assert asyncio.current_task().cancelling() == 0
    finally:
        await _drain_session_tasks(session)

    # Bash internal pattern timeout returns ToolError via stop_after_timeout.
    if find_bash():
        bash_path = find_bash()
        with patch.object(bash_tool_mod, "_should_enable_bash", lambda *a, **k: True), patch.object(
            bash_tool_mod, "find_bash", lambda: bash_path
        ):
            b = Bash(session)
            tb = asyncio.create_task(
                b(
                    BashParams(
                        cmd="sleep 20",
                        timeout=1,
                        wait_for_pattern="PR_G_NEVER_MATCH_PATTERN",
                    )
                )
            )
            try:
                r = await asyncio.wait_for(tb, timeout=10)
                assert isinstance(r, ToolError)
                assert not tb.cancelled()
                assert asyncio.current_task().cancelling() == 0
            finally:
                await _drain_session_tasks(session)


async def test_pr_g_kosong_step_runtimeerror_midstream_cancels_tool_futures() -> None:
    ts = KimiToolset()
    started: list[str] = []
    cleaned: list[str] = []
    orphan_files: list[Path] = []
    tmp_marker_root = Path(
        os.path.join(os.getcwd(), f".pr_g_orphan_probe_{os.getpid()}_{time.time_ns()}")
    )
    tmp_marker_root.mkdir(parents=True, exist_ok=True)

    async def _slow_work(tag: str) -> ToolReturnValue:
        started.append(tag)
        marker = tmp_marker_root / f"{tag}.orphan"
        orphan_files.append(marker)
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cleaned.append(tag)
            raise
        # Would run only if the task was orphaned and never cancelled.
        marker.write_text("orphan ran", encoding="utf-8")
        return ToolOk(output="finished")

    ts.add(
        _make_fn_tool(
            "bash",
            {"tag": {"type": "string"}},
            lambda tag: _slow_work(tag),
            required=["tag"],
        )
    )

    tc1 = _tc("orphan-1", "bash", {"tag": "one"})
    tc2 = _tc("orphan-2", "bash", {"tag": "two"})
    tc3 = _tc("orphan-3", "bash", {"tag": "three"})

    class _BoomStream:
        def __init__(self) -> None:
            self._events: list[Any] = [tc1, tc2, tc3, TextPart(text="flush"), RuntimeError("mid-stream boom")]
            self._idx = 0

        def __aiter__(self) -> Any:
            return self

        async def __anext__(self) -> Any:
            # Yield one event per tick so tool tasks genuinely start running
            # before the mid-stream RuntimeError aborts the receive loop.
            await asyncio.sleep(0)
            if self._idx >= len(self._events):
                raise StopAsyncIteration
            ev = self._events[self._idx]
            self._idx += 1
            if isinstance(ev, BaseException):
                raise ev
            return ev

        @property
        def id(self) -> str:
            return "boom-stream"

        @property
        def usage(self) -> None:
            return None

    class _BoomProvider:
        name = "boom"
        model_name = "boom"
        thinking_effort = None

        async def generate(self, *args: Any, **kwargs: Any) -> _BoomStream:
            return _BoomStream()

        def with_thinking(self, effort: Any) -> Any:
            return self

    try:
        with pytest.raises(RuntimeError, match="mid-stream boom"):
            await kosong.step(
                _BoomProvider(),  # type: ignore[arg-type]
                system_prompt="",
                toolset=ts,
                history=[],
            )
        # Every tool task that had started was cancelled and awaited before raise.
        assert len(started) >= 2, f"tools never started streaming: {started}"
        assert set(cleaned) == set(started), (
            f"orphan tasks left running: started={started}, cleaned={cleaned}"
        )
        for task in list(ts._current_step_tasks.values()):
            assert task.done(), "a tool task was still running after step raised"
        await asyncio.sleep(0.1)
        assert not any(p.exists() for p in orphan_files)
    finally:
        for p in orphan_files:
            p.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            tmp_marker_root.rmdir()


async def test_pr_g_kosong_step_on_tool_call_hook_error_cleans_prior_futures() -> None:
    ts = KimiToolset()
    cleaned: list[str] = []

    started: list[str] = []

    async def _work(tag: str) -> ToolReturnValue:
        started.append(tag)
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cleaned.append(tag)
            raise
        return ToolOk(output=tag)

    ts.add(
        _make_fn_tool(
            "read",
            {"tag": {"type": "string"}},
            _work,
            required=["tag"],
        )
    )
    t1 = _tc("hook-1", "read", {"tag": "first"})
    t2 = _tc("hook-2", "read", {"tag": "second"})

    class _HookStream:
        def __init__(self) -> None:
            self._parts = [t1, TextPart(text="tick"), t2]
            self._i = 0
            self._done_ticks = 0

        def __aiter__(self) -> Any:
            return self

        async def __anext__(self) -> Any:
            if self._i < len(self._parts):
                part = self._parts[self._i]
                self._i += 1
                if part is t2:
                    # Let t1's spawned task enter its body before t2 flushes.
                    await asyncio.sleep(0.05)
                return part
            self._done_ticks += 1
            if self._done_ticks < 2:
                await asyncio.sleep(0.05)
            raise StopAsyncIteration

        @property
        def id(self) -> str:
            return "hook-stream"

        @property
        def usage(self) -> None:
            return None

    class _HookProvider:
        name = "hook"
        model_name = "hook"
        thinking_effort = None

        async def generate(self, *args: Any, **kwargs: Any) -> _HookStream:
            return _HookStream()

        def with_thinking(self, effort: Any) -> Any:
            return self

    def _callback(tc: ToolCall) -> None:
        if tc.id == "hook-2":
            raise ValueError("callback failed on second call")

    with pytest.raises(ValueError, match="callback failed on second call"):
        await kosong.step(
            _HookProvider(),  # type: ignore[arg-type]
            system_prompt="",
            toolset=ts,
            history=[],
            on_tool_call=_callback,
        )
    assert cleaned == ["first"]


async def test_pr_g_step_tool_results_external_cancel_reraises() -> None:
    ts = KimiToolset()
    cleaned = asyncio.Event()

    async def _slow() -> ToolReturnValue:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cleaned.set()
            raise
        return ToolOk(output="done")

    ts.add(_make_fn_tool("read", {}, _slow))
    sr = await kosong.step(
        MockChatProvider(message_parts=[_tc("slow-1", "read", {})]),
        system_prompt="",
        toolset=ts,
        history=[],
    )
    waiter = asyncio.create_task(sr.tool_results())
    await asyncio.sleep(0.05)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await asyncio.wait_for(cleaned.wait(), timeout=3)


# ---------------------------------------------------------------------------
# Group 5: Event-driven ProcessTask stop & G1 CPU relief
# ---------------------------------------------------------------------------


async def test_pr_g_process_task_fast_exit_and_trailing_output_intact() -> None:
    # Fast command exits promptly without a 100ms polling tail.
    times: list[float] = []
    for _ in range(5):
        q: queue.Queue[str] = queue.Queue()
        pt = ProcessTask(sys.executable, ["-c", "pass"], close_stdin=True)
        t0 = time.monotonic()
        ok, rc = await pt._run_process_bg(q)
        times.append(time.monotonic() - t0)
        assert ok and rc == 0
    times.sort()
    assert times[2] < 0.2, f"fast command took too long (polling?): {times}"

    # Large trailing stdout is drained in full (zero trailing output lost).
    expected = "0123456789abcdef" * 8192  # 128 KiB
    code = "import sys; sys.stdout.write('0123456789abcdef' * 8192); sys.stdout.flush()"
    for _ in range(5):
        q2: queue.Queue[str] = queue.Queue()
        pt2 = ProcessTask(sys.executable, ["-c", code], close_stdin=True)
        ok, rc = await pt2._run_process_bg(q2)
        got = "".join(list(q2.queue))
        assert ok and rc == 0
        assert got == expected


async def test_pr_g_process_task_stop_wakes_immediately(session: Any) -> None:
    # 1) Direct _run_process_bg + request_stop() from another task.
    q: queue.Queue[str] = queue.Queue()
    pt = ProcessTask(sys.executable, ["-c", "import time; time.sleep(30)"], close_stdin=True)
    run_task = asyncio.create_task(pt._run_process_bg(q))
    try:
        # Wait until child process handle exists.
        for _ in range(100):
            if pt._process_ref is not None:
                break
            await asyncio.sleep(0.02)
        assert pt._process_ref is not None
        assert pt._async_stop_event is not None
        t0 = time.monotonic()
        pt.request_stop()
        success, _rc = await asyncio.wait_for(run_task, timeout=5)
        elapsed = time.monotonic() - t0
        assert not success
        assert elapsed < 2.0, f"request_stop took too long to wake worker: {elapsed}"
        assert pt._stop_event.is_set()
    finally:
        if not run_task.done():
            run_task.cancel()
            with contextlib.suppress(BaseException):
                await run_task

    # 2) Full ProcessTask.start() -> stop() wakes immediately and process exits.
    pt2 = ProcessTask(sys.executable, ["-c", "import time; time.sleep(30)"], close_stdin=True)
    try:
        await pt2.start(session, "pr_g_test", "sleeper")
        for _ in range(100):
            if pt2._process_ref is not None:
                break
            await asyncio.sleep(0.02)
        t0 = time.monotonic()
        await asyncio.wait_for(pt2.stop(), timeout=2)
        stop_call_s = time.monotonic() - t0
        assert stop_call_s < 0.8, f"stop() itself blocked for {stop_call_s}s"
        await asyncio.wait_for(pt2.wait(timeout=5), timeout=6)
        total_s = time.monotonic() - t0
        assert total_s < 2.5, f"process did not stop promptly after stop(): {total_s}s"
    finally:
        with contextlib.suppress(Exception):
            await pt2.stop()

    # 3) Pre-set stop before start returns immediately without spawning.
    pt3 = ProcessTask(sys.executable, ["-c", "import time; time.sleep(30)"])
    pt3._stop_event.set()
    q3: queue.Queue[str] = queue.Queue()
    t0 = time.monotonic()
    res3 = await pt3._run_process_bg(q3)
    assert res3 == (False, None)
    assert time.monotonic() - t0 < 0.5


async def test_pr_g_stop_functions_offload_kill_to_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_tid = threading.get_ident()
    call_threads: list[int] = []
    force_flags: list[bool] = []

    def _fake_kill(pid: int, *, force: bool = False) -> None:
        time.sleep(0.05)  # simulate slow blocking taskkill / subprocess.run
        call_threads.append(threading.get_ident())
        force_flags.append(force)

    monkeypatch.setattr("kimi_cli.tools.common.kill_child_tree", _fake_kill)
    pt = ProcessTask(sys.executable)
    fake_proc = type("_P", (), {"pid": 12345, "returncode": None})()
    pt._process_ref = fake_proc  # type: ignore[assignment]

    ticks = 0

    async def _ticker() -> None:
        nonlocal ticks
        while ticks < 20:
            ticks += 1
            await asyncio.sleep(0.01)

    ticker = asyncio.create_task(_ticker())
    await pt._stop_function()
    await pt._force_stop_function()
    ticker.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await ticker

    assert force_flags == [False, True]
    assert len(call_threads) == 2
    assert all(t != main_tid for t in call_threads), (
        "kill_child_tree ran on the calling event-loop thread instead of to_thread"
    )
    assert ticks >= 4, "main event loop was blocked during kill_child_tree"


def test_pr_g_prefilter_tool_result_regex_equivalence() -> None:
    def _legacy(text: str, tool_name: str) -> str:
        if tool_name.casefold() not in _TOOL_RESULT_PREFILTER_TOOLS:
            return text
        no_invalid = "".join(
            ch
            for ch in text
            if not (
                0xD800 <= ord(ch) <= 0xDFFF
                or 0xFDD0 <= ord(ch) <= 0xFDEF
                or (ord(ch) & 0xFFFF) in (0xFFFE, 0xFFFF)
            )
        )
        return "".join(
            ch
            for ch in no_invalid
            if ch in "\t\n\r" or unicodedata.category(ch) != "Cc"
        )

    # Exhaustive C0 + C1 ranges plus tab/LF/CR and Unicode sample points.
    sample = "".join(chr(cp) for cp in range(0x00, 0xA0)) + (
        "\t\n\r中文測試🙂🚀\u200d\u200c\ufeff\ue000\ufffd"
        "\ud800\udfff\ufdd0\ufdef\ufffe\uffff\U0001fffe"
        "hello\x00world\x85next\x1b[31mred\x1b[0m"
    )
    for tool_name in ("bash", "pwsh", "python", "job_output", "BASH"):
        assert prefilter_tool_result(sample, tool_name=tool_name) == _legacy(
            sample, tool_name
        )
        assert prefilter_tool_result("", tool_name=tool_name) == ""

    rng = random.Random(202607)
    for _ in range(50):
        random_text = "".join(
            chr(rng.randrange(0x110000)) for _ in range(400)
        )
        assert prefilter_tool_result(random_text, tool_name="bash") == _legacy(
            random_text, "bash"
        )

    # Non-process tools are completely unchanged (even control chars/surrogates).
    assert prefilter_tool_result(sample, tool_name="read") == sample


def test_pr_g_refresh_env_from_registry_throttled_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def _fake_refresh() -> None:
        nonlocal calls
        calls += 1

    monkeypatch.setattr(env_mod, "refresh_windows_env", _fake_refresh)
    env_mod.reset_env_refresh_throttle()

    assert env_mod.refresh_env_from_registry_throttled(ttl_s=30.0) is True
    assert calls == 1
    # Duplicate calls within TTL are skipped and return False.
    assert env_mod.refresh_env_from_registry_throttled(ttl_s=30.0) is False
    assert env_mod.refresh_env_from_registry_throttled(ttl_s=30.0) is False
    assert calls == 1

    # ttl_s=0 bypasses TTL (forced throttled refresh).
    assert env_mod.refresh_env_from_registry_throttled(ttl_s=0.0) is True
    assert calls == 2

    # Expired timestamp allows refresh again (also works when monotonic starts at 0).
    env_mod._last_refresh_monotonic = time.monotonic() - 3600
    assert env_mod.refresh_env_from_registry_throttled(ttl_s=30.0) is True
    assert calls == 3
    with monkeypatch.context() as m:
        fake_now = 0.0
        m.setattr(env_mod.time, "monotonic", lambda: fake_now)
        env_mod.reset_env_refresh_throttle()
        assert env_mod.refresh_env_from_registry_throttled(ttl_s=30.0) is True
        assert env_mod.refresh_env_from_registry_throttled(ttl_s=30.0) is False
        fake_now = 31.0
        assert env_mod.refresh_env_from_registry_throttled(ttl_s=30.0) is True

    # Reset helper restores fresh state; forced refresh functions still exist.
    env_mod.reset_env_refresh_throttle()
    assert env_mod._last_refresh_monotonic is None
    assert env_mod.refresh_env_from_registry_throttled(ttl_s=30.0) is True
    assert callable(env_mod.refresh_windows_env)
    assert callable(env_mod.refresh_env_from_registry)
    env_mod.reset_env_refresh_throttle()


def test_pr_g_shell_tools_call_throttled_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    for mod, cls_name in ((bash_tool_mod, "Bash"),):
        src = inspect.getsource(getattr(mod, cls_name))
        assert "refresh_env_from_registry_throttled()" in src
        assert "refresh_env_from_registry()" not in src

    import kimi_cli.tools.file.bash.pwsh_tool as pwsh_mod

    src = inspect.getsource(pwsh_mod.Powershell)
    assert src.count("refresh_env_from_registry_throttled()") == 2
    assert "refresh_env_from_registry()" not in src


async def test_pr_g_nonclean_large_output_offloads_mc_and_sanitize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_tid = threading.get_ident()
    mc_threads: list[int] = []
    sanitize_threads: list[int] = []
    prefilter_inputs: list[str] = []

    real_mc = toolset_mod._mc_compress_str
    real_sanitize = toolset_mod._sanitize_tool_output_text
    real_prefilter = toolset_mod._prefilter_tool_result_text

    def _mc_spy(text: str, *, kind: str, config: Any) -> str:
        mc_threads.append(threading.get_ident())
        return real_mc(text, kind=kind, config=config)

    def _san_spy(text: str) -> str:
        sanitize_threads.append(threading.get_ident())
        return real_sanitize(text)

    def _pre_spy(text: str, tool_name: str) -> str:
        prefilter_inputs.append(text)
        return real_prefilter(text, tool_name)

    monkeypatch.setattr(toolset_mod, "_mc_compress_str", _mc_spy)
    monkeypatch.setattr(toolset_mod, "_sanitize_tool_output_text", _san_spy)
    monkeypatch.setattr(toolset_mod, "_prefilter_tool_result_text", _pre_spy)

    big_text = "".join(f"log line number {i} with some text payload\n" for i in range(300))
    assert len(big_text) >= 8192
    small_text = "".join(f"small log line {i}\n" for i in range(220))  # ~3000 chars
    assert 2000 <= len(small_text) < 8192

    holder: dict[str, str] = {}

    async def _run_big() -> ToolReturnValue:
        return ToolOk(output=holder["text"], message="")

    ts = KimiToolset()
    ts.add(
        _make_fn_tool("mc_unclean_tool", {}, _run_big)
    )

    # 1) >=8192 non-clean output: both sanitize and micro_compress offloaded.
    holder["text"] = big_text
    mc_threads.clear()
    sanitize_threads.clear()
    prefilter_inputs.clear()
    r_big = await ts.handle_direct("mc_unclean_tool", {}, call_id="mc1")
    assert not r_big.is_error
    assert isinstance(r_big.output, str)
    assert mc_threads and all(t != main_tid for t in mc_threads), (
        f"micro_compress did not run off-loop: {mc_threads}"
    )
    assert sanitize_threads and all(t != main_tid for t in sanitize_threads), (
        f"_sanitize_tool_output_text did not run off-loop: {sanitize_threads}"
    )
    # Empty ret.message skipped prefilter (only output prefiltered once).
    assert prefilter_inputs == [big_text]

    # 2) <8192 non-clean output (but >=2000): micro_compress runs inline on loop thread.
    holder["text"] = small_text
    mc_threads.clear()
    sanitize_threads.clear()
    r_small = await ts.handle_direct("mc_unclean_tool", {}, call_id="mc2")
    assert not r_small.is_error
    assert mc_threads == [main_tid]
    assert sanitize_threads == [main_tid]

    # 3) disable_layer1_micro_compress ClassVar skips micro_compress entirely.
    ts_skip = KimiToolset()
    ts_skip.add(
        _make_fn_tool(
            "mc_skip_tool",
            {},
            _run_big,
            disable_layer1_mc=True,
        )
    )
    holder["text"] = big_text
    mc_threads.clear()
    r_skip = await ts_skip.handle_direct("mc_skip_tool", {}, call_id="mc3")
    assert not r_skip.is_error
    assert mc_threads == [], "disable_layer1_micro_compress=True did not skip micro_compress"

    # 4) Clean-text tool (read) skips both sanitize and micro_compress.
    ts_clean = KimiToolset()

    async def _read_big() -> ToolReturnValue:
        return ToolOk(output=big_text, message="")

    ts_clean.add(_make_fn_tool("read", {}, _read_big))
    mc_threads.clear()
    sanitize_threads.clear()
    r_clean = await ts_clean.handle_direct("read", {}, call_id="mc4")
    assert r_clean.output == big_text
    assert mc_threads == [] and sanitize_threads == []


# ---------------------------------------------------------------------------
# Group 6: Shielded atomic write cancellation safety
# ---------------------------------------------------------------------------


async def test_pr_g_atomic_write_cancel_leaves_complete_file_and_holds_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "shielded.txt"
    old_payload = "OLD-" * 16_384
    new_payload = "NEW-" * 16_384
    third_payload = "THIRD-" * 12_000
    p.write_text(old_payload, encoding="utf-8")

    real_atomic_write_text = io_mod.atomic_write_text
    worker_started = threading.Event()

    def _slow_atomic_write(path: Path, text: str, **kwargs: Any) -> None:
        worker_started.set()
        time.sleep(0.15)
        real_atomic_write_text(path, text, **kwargs)

    monkeypatch.setattr(io_mod, "atomic_write_text", _slow_atomic_write)
    # Force pure-Python atomic_write path so our wrapper seam is exercised.
    monkeypatch.setattr(io_mod, "_fs_native_active", lambda: False)

    for _ in range(3):
        p.write_text(old_payload, encoding="utf-8")
        worker_started.clear()

        async def _writer() -> None:
            async with keyed_locks(file_lock_keys(p)):
                await atomic_write_text_async(p, new_payload, encoding="utf-8")

        task = asyncio.create_task(_writer())
        # Wait until the worker thread is inside the slow blocking write.
        for _ in range(100):
            if worker_started.is_set():
                break
            await asyncio.sleep(0.01)
        assert worker_started.is_set()
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        content_after_cancel = p.read_text(encoding="utf-8")
        assert content_after_cancel in (old_payload, new_payload), (
            "cancelled atomic write left partial/corrupt bytes on disk"
        )

        # Lock was not released early: next writer acquires it cleanly and commits
        # only after any in-flight replacement has completed.
        async with asyncio.timeout(5):
            async with keyed_locks(file_lock_keys(p)):
                await atomic_write_text_async(p, third_payload, encoding="utf-8")
        assert p.read_text(encoding="utf-8") == third_payload


async def test_pr_g_concurrent_readers_never_see_partial_during_cancelled_writes(
    tmp_path: Path,
) -> None:
    p = tmp_path / "observed.txt"
    payloads = [f"version-{i}\n" + (chr(65 + i) * 32768) for i in range(4)]
    valid_contents = {p.read_text(encoding="utf-8")} if p.exists() else set()
    p.write_text("initial-full-content", encoding="utf-8")
    valid_contents = {"initial-full-content", *payloads}

    stop_reader = asyncio.Event()
    corrupt_observations: list[int] = []

    async def _reader() -> None:
        while not stop_reader.is_set():
            try:
                text = await asyncio.to_thread(p.read_text, encoding="utf-8")
                if text not in valid_contents:
                    corrupt_observations.append(len(text))
            except FileNotFoundError:
                corrupt_observations.append(-1)
            except PermissionError:
                # Windows transient sharing violation between open() and rename.
                pass
            await asyncio.sleep(0)

    async def _writer(text: str) -> None:
        async with keyed_locks(file_lock_keys(p)):
            await atomic_write_text_async(p, text, encoding="utf-8")

    reader = asyncio.create_task(_reader())
    try:
        for i in range(12):
            writer = asyncio.create_task(_writer(payloads[i % len(payloads)]))
            await asyncio.sleep(0.002)
            writer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await writer
            # Every writer task (even cancelled) must finish its replacement before releasing lock.
            assert p.read_text(encoding="utf-8") in valid_contents
    finally:
        stop_reader.set()
        await reader
    assert corrupt_observations == [], (
        f"reader observed partial/torn content lengths: {corrupt_observations[:10]}"
    )
