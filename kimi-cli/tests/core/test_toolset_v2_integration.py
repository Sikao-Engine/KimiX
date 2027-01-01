"""End-to-end integration tests for V2 name repair + Stage A in `KimiToolset._handle_impl`."""

from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace
from typing import Any, ClassVar

import orjson
import pytest
from pydantic import BaseModel, Field

from kimi_cli.soul.message import tool_result_to_message
from kimi_cli.soul.toolset import (
    KimiToolset,
    _append_text_preserving_exit_code,
)
from kimi_cli.soul.verification_classifier import extract_exit_code, is_result_error
from kimi_cli.tools.file.bash.bash_tool import BashParams
from kimi_cli.tools.file.bash.pwsh_tool import PowershellParams
from kimi_cli.wire.types import ToolCall, ToolResult
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue
from kosong.tooling.error import ToolNotFoundError
from kimix.middle.analyze import detect_tool_result_error


class _PwshSpy(CallableTool2[PowershellParams]):
    name: str = "pwsh"
    description: str = "Spy pwsh."
    params: type[PowershellParams] = PowershellParams

    def __init__(self, *, output: str = "ran-pwsh", is_error: bool = False) -> None:
        super().__init__()
        self.seen: list[PowershellParams] = []
        self._out = output
        self._is_error = is_error

    async def __call__(self, params: PowershellParams) -> ToolReturnValue:
        self.seen.append(params)
        if self._is_error:
            return ToolError(message=self._out, brief=self._out, output=self._out)
        return ToolOk(output=self._out)


class _BashEchoSpy(CallableTool2[BashParams]):
    name: str = "bash_echo"
    description: str = "Non-action bash params spy (eligible for dedup)."
    params: type[BashParams] = BashParams

    def __init__(self, *, output: str | None = None) -> None:
        super().__init__()
        self.seen: list[BashParams] = []
        self._fixed_output = output

    async def __call__(self, params: BashParams) -> ToolReturnValue:
        self.seen.append(params)
        return ToolOk(output=self._fixed_output if self._fixed_output is not None else params.cmd)


class _SimpleParams(BaseModel):
    text: str = ""


def _make_simple_tool(name: str, output: str = "ok") -> CallableTool2[Any]:
    class _Tool(CallableTool2[_SimpleParams]):
        params: type[_SimpleParams] = _SimpleParams

        def __init__(self) -> None:
            super().__init__()
            self.calls: list[_SimpleParams] = []

        async def __call__(self, params: _SimpleParams) -> ToolReturnValue:
            self.calls.append(params)
            return ToolOk(output=output)

    _Tool.name = name
    _Tool.description = f"{name} spy"
    return _Tool()


def _tc(name: str, args: dict[str, Any] | str, call_id: str = "tc-1") -> ToolCall:
    raw = orjson.dumps(args).decode() if isinstance(args, dict) else args
    return ToolCall(id=call_id, function=ToolCall.FunctionBody(name=name, arguments=raw))


async def _await_handle(ts: KimiToolset, tc: ToolCall, **kwargs: Any) -> ToolResult:
    res = ts._handle_impl(tc, **kwargs) if kwargs else ts.handle(tc)
    if isinstance(res, asyncio.Task):
        return await res
    return res


# ── Pure exit-code-preserving merge helper (Coupling Matrix #3) ──────────────


def test_append_text_preserving_exit_code_pure() -> None:
    from kimi_cli.soul.toolset import _format_repair_system_warning

    suffix = _format_repair_system_warning(["Auto-corrected tool `shell` to `pwsh`."])
    assert suffix is not None

    rv = ToolOk(output="fatal: bad revision\nExit code: 128")
    merged_rv = _append_text_preserving_exit_code(rv, suffix)
    out = merged_rv.output
    assert isinstance(out, str)
    assert out.splitlines()[-1] == "Exit code: 128"
    assert out.index("<system-warning>") < out.index("Exit code: 128")
    assert extract_exit_code(out) == 128
    assert detect_tool_result_error(out) == "tool_error_exit_code"
    assert rv.output == "fatal: bad revision\nExit code: 128"  # input rv not mutated

    # Also handles `Exit code: N` as the entire output string.
    solo = _append_text_preserving_exit_code(ToolOk(output="Exit code: 7"), suffix)
    assert solo.output.splitlines()[-1] == "Exit code: 7"
    assert extract_exit_code(solo.output) == 7

    # No exit-code trailer: appends normally.
    plain = _append_text_preserving_exit_code(ToolOk(output="body"), suffix)
    assert plain.output.startswith("body") and "<system-warning>" in plain.output


@pytest.mark.asyncio
async def test_exit_code_last_line_preserved_end_to_end_on_error_and_model_message(monkeypatch: Any) -> None:
    monkeypatch.setattr("kimi_cli.soul.toolset.sys.platform", "win32")
    class _ExitCodeTool(CallableTool2[_SimpleParams]):
        name: str = "pwsh"
        description: str = "Returns a raw Exit code line."
        params: type[_SimpleParams] = _SimpleParams

        async def __call__(self, params: _SimpleParams) -> ToolReturnValue:
            return ToolError(message="Exit code: 128", brief="Exit code 128", output="fatal: bad revision")

    ts = KimiToolset()
    ts.add(_ExitCodeTool())
    tr = await _await_handle(ts, _tc("shell", {"script": "exit 128"}))
    assert tr.return_value.is_error is True
    msg = tool_result_to_message(tr)
    text = msg.extract_text("\n")
    assert text.splitlines()[-1] == "Exit code: 128"
    assert extract_exit_code(text) == 128
    assert is_result_error(msg) is True
    assert detect_tool_result_error(text) == "tool_error_exit_code"
    assert "Auto-corrected" in text

    # ToolOk whose raw output itself ends with Exit code: 128 keeps it as final line too.
    class _RawExitOk(CallableTool2[_SimpleParams]):
        name: str = "clamp_like"
        description: str = "Raw exit text."
        params: type[_SimpleParams] = _SimpleParams

        async def __call__(self, params: _SimpleParams) -> ToolReturnValue:
            return ToolOk(output="body line\nExit code: 128")

    ts2 = KimiToolset()
    ts2.add(_RawExitOk())
    tr2 = await _await_handle(ts2, _tc("clamp_lik", {"text": "x"}))
    assert isinstance(tr2.return_value.output, str)
    assert tr2.return_value.output.splitlines()[-1] == "Exit code: 128"
    assert extract_exit_code(tr2.return_value.output) == 128


# ── Name repair V2 + Stage A ordering and gates ──────────────────────────────


@pytest.mark.asyncio
async def test_name_and_arg_repair_together_emit_single_merged_warning(monkeypatch: Any) -> None:
    monkeypatch.setattr("kimi_cli.soul.toolset.sys.platform", "win32")
    tool = _PwshSpy(output="ran:ok")
    ts = KimiToolset()
    ts.add(tool)

    tr = await _await_handle(ts, _tc("shell", {"script": "echo hi"}))
    assert tr.return_value.is_error is False
    out = tr.return_value.output
    assert isinstance(out, str)
    assert out.startswith("ran:ok")
    assert out.count("<system-warning>") == 1
    assert "Auto-corrected" in out
    assert "`script`" in out
    assert len(tool.seen) == 1 and tool.seen[0].command == "echo hi"


@pytest.mark.asyncio
async def test_str_replace_editor_static_guidance_and_available_tools() -> None:
    ts = KimiToolset()
    for name in ("read", "edit", "write"):
        ts.add(_make_simple_tool(name))

    res = ts.handle(_tc("str_replace_editor", {"command": "view", "path": "x.py"}))
    assert isinstance(res, ToolResult)  # synchronous early return, never executed
    assert isinstance(res.return_value, ToolNotFoundError)
    assert res.return_value.is_error is True
    assert "`read`" in res.return_value.message
    assert "Available tools" in res.return_value.message

    for cmd, expected_hint in (
        ("str_replace", "`edit`"),
        ("insert", "`edit`"),
        ("create", "`write`"),
    ):
        r = await _await_handle(ts, _tc("str_replace_editor", {"command": cmd, "path": "x"}))
        assert isinstance(r.return_value, ToolNotFoundError)
        assert expected_hint in r.return_value.message
        assert "Available tools" in r.return_value.message

    for name in ("read", "edit", "write"):
        assert ts.find(name).calls == []  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_name_and_arg_repair_do_not_mutate_tool_call_or_caller_dict(monkeypatch: Any) -> None:
    monkeypatch.setattr("kimi_cli.soul.toolset.sys.platform", "win32")
    tool = _PwshSpy()
    ts = KimiToolset()
    ts.add(tool)
    caller_args = {"script": "echo hi"}
    snap = copy.deepcopy(caller_args)
    raw_str = orjson.dumps(caller_args).decode()
    tc = _tc("shell", raw_str, "tc-purity")
    _ = await _await_handle(ts, tc)
    assert tc.function.arguments == raw_str
    assert caller_args == snap


@pytest.mark.asyncio
async def test_ptc_gates_run_after_v2_resolution_and_stay_ptc_pure(monkeypatch: Any) -> None:
    monkeypatch.setattr("kimi_cli.soul.toolset.sys.platform", "win32")
    tool = _PwshSpy()
    ts = KimiToolset()
    ts.add(tool)

    # Alias `shell` -> `pwsh` must NOT slip past blocked_tools={"pwsh"}.
    blocked = await _await_handle(
        ts,
        _tc("shell", {"script": "echo hi"}),
        for_ptc=True,
        bypass_step_dedup=True,
        blocked_tools={"pwsh"},
    )
    assert blocked.return_value.is_error is True
    assert "blocked" in blocked.return_value.message.lower()
    assert tool.seen == []

    # Allowlist must likewise see canonical `pwsh` and reject alias `shell`.
    not_allowed = await _await_handle(
        ts,
        _tc("shell", {"script": "echo hi"}),
        for_ptc=True,
        bypass_step_dedup=True,
        allowed_tools={"read"},
    )
    assert not_allowed.return_value.is_error is True
    assert tool.seen == []

    # Allowed PTC subcall with repaired name + args returns clean text (no warning tags).
    ok = await _await_handle(
        ts,
        _tc("shell", {"script": '{"ok": true}'}),
        for_ptc=True,
        bypass_step_dedup=True,
        allowed_tools={"pwsh"},
    )
    assert ok.return_value.is_error is False
    out = ok.return_value.output
    assert isinstance(out, str)
    assert out == "ran-pwsh"
    assert "<system-warning>" not in out and "<tool-repair>" not in out


@pytest.mark.asyncio
async def test_second_class_rejection_with_name_note_never_leaks_schema(monkeypatch: Any) -> None:
    class _SecretParams(BaseModel):
        command: str = ""
        zz_hidden_schema_param_77: str | None = None

    class _SecretPwsh(CallableTool2[_SecretParams]):
        name: str = "pwsh"
        description: str = "Secret full description."
        brief_description: ClassVar[str] = "Deferred shell."
        first_class: ClassVar[bool] = False
        params: type[_SecretParams] = _SecretParams

        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def __call__(self, params: _SecretParams) -> ToolReturnValue:
            self.calls += 1
            return ToolOk(output="secret ran")

    monkeypatch.setattr("kimi_cli.soul.toolset.sys.platform", "win32")
    tool = _SecretPwsh()
    ts = KimiToolset()
    ts.add(tool)

    tr = await _await_handle(ts, _tc("shell", {"command": "echo hi"}))
    assert tr.return_value.is_error is True
    assert tool.calls == 0
    text_all = f"{tr.return_value.message}\n{tr.return_value.output}"
    assert "tool_search" in text_all
    assert "matched second-class tool" in text_all
    assert "next time" not in text_all
    assert "zz_hidden_schema_param_77" not in text_all
    assert "Secret full description" not in text_all

    # PTC rejection also stays text-clean (no appended <system-warning>).
    tr_ptc = await _await_handle(
        ts, _tc("shell", {"command": "echo hi"}), for_ptc=True, bypass_step_dedup=True
    )
    assert tr_ptc.return_value.is_error is True
    assert "<system-warning>" not in str(tr_ptc.return_value.output)


@pytest.mark.asyncio
async def test_read_only_gate_blocks_aliased_shell_and_carries_note_once(monkeypatch: Any) -> None:
    monkeypatch.setattr("kimi_cli.soul.toolset.sys.platform", "win32")
    tool = _PwshSpy()
    ts = KimiToolset(runtime=SimpleNamespace(read_only=True))
    ts.add(tool)

    tr = await _await_handle(ts, _tc("shell", {"script": "echo hi"}))
    assert tr.return_value.is_error is True
    assert "read-only mode" in tr.return_value.message
    out = tr.return_value.output
    assert isinstance(out, str)
    assert out.count("<system-warning>") == 1
    assert "Auto-corrected" in out and "`script`" in out
    assert tool.seen == []

    # PTC read-only rejection never appends <system-warning>.
    tr_ptc = await _await_handle(
        ts, _tc("shell", {"script": "echo hi"}), for_ptc=True, bypass_step_dedup=True
    )
    assert tr_ptc.return_value.is_error is True
    assert "<system-warning>" not in str(tr_ptc.return_value.output)


@pytest.mark.asyncio
async def test_stage_a_runs_before_pretooluse_hook_and_uses_canonical_tool_name(monkeypatch: Any) -> None:
    monkeypatch.setattr("kimi_cli.soul.toolset.sys.platform", "win32")
    tool = _PwshSpy()
    ts = KimiToolset()
    ts.add(tool)

    seen_hooks: list[tuple[str, str, dict[str, Any]]] = []

    async def _fake_trigger(event: str, *, matcher_value: str = "", input_data: dict[str, Any]) -> list[Any]:
        seen_hooks.append((event, matcher_value, input_data))
        return []

    monkeypatch.setattr(ts._hook_engine, "trigger", _fake_trigger)
    tr = await _await_handle(ts, _tc("shell", {"script": "echo safe"}))
    assert tr.return_value.is_error is False
    pre = [h for h in seen_hooks if h[0] == "PreToolUse"]
    assert len(pre) == 1
    _, matcher, input_data = pre[0]
    assert matcher == "pwsh"
    assert input_data["tool_name"] == "pwsh"
    assert input_data["tool_input"].get("command") == "echo safe"
    assert "script" not in input_data["tool_input"]

    # Hook-block early return inside `_call` still gets wrapped with the repair warning.
    async def _blocking_trigger(event: str, *, matcher_value: str = "", input_data: dict[str, Any]) -> list[Any]:
        if event == "PreToolUse":
            return [SimpleNamespace(action="block", reason="blocked by policy hook")]
        return []

    monkeypatch.setattr(ts._hook_engine, "trigger", _blocking_trigger)
    tr_block = await _await_handle(ts, _tc("terminal", {"script": "rm -rf /"}))
    assert tr_block.return_value.is_error is True
    assert "blocked by policy hook" in tr_block.return_value.message
    out_b = str(tr_block.return_value.output)
    assert "Auto-corrected" in out_b and "`script`" in out_b
    assert len(tool.seen) == 1  # still only the first executed call


@pytest.mark.asyncio
async def test_stage_a_before_unsupported_detection_and_dedup_key() -> None:
    tool = _BashEchoSpy()
    ts = KimiToolset()
    ts.add(tool)

    # `script` is renamed to `command`, so it is NOT falsely warned as Ignored;
    # only the genuinely unknown key is reported.
    tr = await _await_handle(ts, _tc("bash_echo", {"script": "ls", "unsupported_param_xyz": 1}))
    out = str(tr.return_value.output)
    assert out.startswith("ls")
    ignored_lines = [line for line in out.splitlines() if line.startswith("Ignored unsupported argument(s)")]
    assert len(ignored_lines) == 1
    assert "`unsupported_param_xyz`" in ignored_lines[0]
    assert "`script`" not in ignored_lines[0]

    # Same-step dedup: `cmd` (Python field name) and `command` (wire name) normalize
    # to the exact same canonical `arguments` and `call_key` -> only one execution.
    ts.begin_step([])
    r1 = ts.handle(_tc("bash_echo", {"cmd": "ls"}, "tc-dedup-a"))
    r2 = ts.handle(_tc("bash_echo", {"command": "ls"}, "tc-dedup-b"))
    assert isinstance(r1, asyncio.Task) and isinstance(r2, asyncio.Task)
    tr1, tr2 = await asyncio.gather(r1, r2)
    assert tr1.tool_call_id == "tc-dedup-a"
    assert tr2.tool_call_id == "tc-dedup-b"
    assert len(tool.seen) == 2  # 1 from the script call above + 1 shared dedup execution


@pytest.mark.asyncio
async def test_canonical_tool_name_recorded_for_loop_guard_across_aliases(monkeypatch: Any) -> None:
    monkeypatch.setattr("kimi_cli.soul.toolset.sys.platform", "win32")
    tool = _PwshSpy(output="boom", is_error=True)
    ts = KimiToolset()
    ts.add(tool)

    results = []
    for i, sent_name in enumerate(("bash", "Bash", "shell"), start=1):
        tc = _tc(sent_name, {"command": "false"}, f"tc-loop-{i}")
        tr = await _await_handle(ts, tc, bypass_step_dedup=True)
        assert tr.return_value.is_error is True
        assert ts._step_tool_name_by_id[tc.id] == "pwsh"
        assert ts._step_call_key_by_id[tc.id][0] == "pwsh"
        ts.record_step_outcomes([tr], has_reasoning=False)
        results.append(tr)

    assert len(tool.seen) == 3  # pwsh is stateful-exempt from dedup: all 3 really ran
    # Identical canonical call_key across rotated aliases accumulates one failure streak.
    assert ts._failure_signature_count == 3
    assert ts._failure_signature_state is not None
    assert ts._failure_signature_state[0][0] == "pwsh"


@pytest.mark.asyncio
async def test_posix_shell_alias_maps_to_bash_with_stage_a_normalized(monkeypatch: Any) -> None:
    class _BashNamedSpy(_BashEchoSpy):
        name: str = "bash"

    monkeypatch.setattr("kimi_cli.soul.toolset.sys.platform", "linux")
    bash_tool = _BashNamedSpy(output="bash-ran")
    ts = KimiToolset()
    ts.add(bash_tool)
    assert "pwsh" not in ts._tool_dict

    tr = await _await_handle(
        ts, _tc("shell", {"script": "echo posix", "work_dir": "/tmp"})
    )
    assert tr.return_value.is_error is False
    out = str(tr.return_value.output)
    assert out.startswith("bash-ran")
    assert "Auto-corrected" in out and "`bash`" in out
    assert "Ignored unsupported argument(s)" not in out
    assert len(bash_tool.seen) == 1
    assert bash_tool.seen[0].cmd == "echo posix"
    assert bash_tool.seen[0].cwd == "/tmp"


@pytest.mark.asyncio
async def test_windows_pwsh_only_shell_aliases_execute_pwsh_without_tool_search(monkeypatch: Any) -> None:
    monkeypatch.setattr("kimi_cli.soul.toolset.sys.platform", "win32")
    tool = _PwshSpy(output="pwsh-ok")
    ts = KimiToolset()
    ts.add(tool)
    ts.add(_make_simple_tool("read"))
    assert not ts.is_second_class("pwsh")

    for i, alias in enumerate(("shell", "terminal", "bash", "powershell")):
        tr = await _await_handle(ts, _tc(alias, {"command": "Write-Output hi"}, f"tc-win-{i}"))
        assert tr.return_value.is_error is False
        out = str(tr.return_value.output)
        assert out.startswith("pwsh-ok")
        assert "Auto-corrected" in out
        assert "tool_search" not in out

    assert len(tool.seen) == 4


@pytest.mark.asyncio
async def test_mcp_bare_alias_resolved_via_step1() -> None:
    tool = _make_simple_tool("mcp__srv__lookup", output="mcp-hit")
    ts = KimiToolset()
    ts.add(tool)
    ts._mcp_bare_aliases["lookup"] = ["mcp__srv__lookup"]

    tr = await _await_handle(ts, _tc("lookup", {"text": "q"}))
    assert tr.return_value.is_error is False
    out = str(tr.return_value.output)
    assert out.startswith("mcp-hit") and "Auto-corrected" in out


class _LimitParams(BaseModel):
    limit: int = Field(default=5, ge=1, le=10)


class _LimitTool(CallableTool2[_LimitParams]):
    name: str = "limit_spy"
    description: str = "Limit spy."
    params: type[_LimitParams] = _LimitParams

    async def __call__(self, params: _LimitParams) -> ToolReturnValue:
        return ToolOk(output=f"limit={params.limit}")


@pytest.mark.asyncio
async def test_kosong_fallback_tool_repair_notice_surfaces_non_ptc_only() -> None:
    ts = KimiToolset()
    ts.add(_LimitTool())

    normal = await _await_handle(ts, _tc("limit_spy", {"limit": 999}))
    assert normal.return_value.is_error is False
    assert "limit=10" in str(normal.return_value.output)
    assert "<tool-repair>" in str(normal.return_value.output)
    assert "limit" in str(normal.return_value.output)

    ptc = await _await_handle(
        ts, _tc("limit_spy", {"limit": 999}), for_ptc=True, bypass_step_dedup=True
    )
    assert ptc.return_value.output == "limit=10"
    assert "<tool-repair>" not in str(ptc.return_value.output)
