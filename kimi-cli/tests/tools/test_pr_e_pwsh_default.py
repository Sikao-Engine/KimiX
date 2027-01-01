"""PR-E contract tests: Windows pwsh-first-class default, S-A shell schemas/returns.

Covers:
1. WRAP_KX exit-code / stale $LASTEXITCODE / clean single-line stderr / trailing
   comment newline protection / ``> nul`` -> ``$null`` rewrite (no nul file) / CP936.
2. DEVNULL stdin for one-shot execute/send (immediate EOF instead of hanging).
3. Non-persistent ``workdir`` resolution (spaces, relative to session.work_dir,
   invalid workdir ToolError without fallback, non-persistence across calls).
4. ``resolve_effective_shell_preference`` precedence + ``_apply_windows_shell_policy``
   alignment + ``_filter_excluded_tools`` bare-name matching.
5. S-A 3-param schema, timeout default/timeoutMs ceil, 50 KiB hard byte cap with
   cut note and ``Exit code: N`` last line and ``self_bounded=True``.
6. Unified timeout-to-background non-error receipt + job_output retrieval.
7. ``failure_analysis.py`` ignoring ``pwsh`` and ``safety.py`` read-only pwsh ``rg``
   (rejecting ``--pre``) / backtick escapes (blocking ``$(...)``).

Cross-platform: Windows-only live pwsh tests are guarded with skipif; pure logic
and mock-based tests run on both Windows and POSIX.
"""

from __future__ import annotations

import asyncio
import ctypes
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from kimi_cli.config import LoopControl
from kimi_cli.session import Session
from kimi_cli.soul.agent import (
    _apply_windows_shell_policy,
    _filter_excluded_tools,
)
from kimi_cli.soul.failure_analysis import _extract_command_not_found_name
from kimi_cli.soul.message import tool_result_to_message
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.file.bash import bash_tool, shell_common
from kimi_cli.tools.file.bash.bash_tool import (
    _BASH_SA_POSIX_DESCRIPTION,
    _BASH_SA_WINDOWS_DESCRIPTION,
    Bash,
    BashParams,
    _should_enable_bash,
)
from kimi_cli.tools.file.bash.pwsh_tool import (
    _PWSH_SA_FALLBACK_DESCRIPTION,
    _PWSH_SA_STRICT_DESCRIPTION,
    Powershell,
    PowershellParams,
    find_pwsh,
)
from kimi_cli.tools.file.bash.safety import read_only_command_violation
from kimi_cli.utils.environment import (
    resolve_effective_shell_preference,
    resolve_platform_shell_name,
)
from kosong.tooling import CallableTool2, ToolError, ToolOk, _parameters_schema

WINDOWS_PWSH = sys.platform == "win32" and find_pwsh() is not None
requires_windows_pwsh = pytest.mark.skipif(
    not WINDOWS_PWSH, reason="requires Windows with PowerShell 7+ (pwsh.exe)"
)


def _cleanup_bg_tasks(session: Any) -> Any:
    from kimi_cli.tools.background.utils import get_all_tasks, remove_task_id

    return session, get_all_tasks, remove_task_id


async def _drain_bg_tasks(session: Any) -> None:
    from kimi_cli.tools.background.utils import get_all_tasks, remove_task_id

    for tid, stream in list(get_all_tasks(session).items()):
        try:
            await stream.stop()
        except Exception:
            pass
        remove_task_id(session, tid)


# ---------------------------------------------------------------------------
# 1. WRAP_KX & fix_pwsh_command live matrix
# ---------------------------------------------------------------------------


def test_wrap_kx_pure_structure_and_cp936_safety() -> None:
    wrapped = shell_common.wrap_pwsh_command("Get-Date")
    assert wrapped.startswith(shell_common.PWSH_WRAP_PRE)
    assert shell_common.PWSH_WRAP_PRE.startswith("$ProgressPreference='SilentlyContinue';")
    assert "$OutputEncoding=[System.Text.UTF8Encoding]::new($false);" in wrapped
    # Must NEVER override [Console]::OutputEncoding (breaks CP936 native tools).
    assert "[Console]::OutputEncoding" not in wrapped
    assert (
        "}catch{[Console]::Error.WriteLine($_.Exception.Message);exit 1};" in wrapped
    )
    assert wrapped.endswith("if(-not $?){if($LASTEXITCODE){exit $LASTEXITCODE};exit 1};exit 0")
    assert shell_common.wrap_kx_command("Get-Date") == wrapped


@requires_windows_pwsh
@pytest.mark.parametrize(
    ("command", "expected_rc"),
    [
        ("cmd /c exit 42", 42),
        ("exit 5", 5),
        ("cmd /c exit 0", 0),
        # Stale $LASTEXITCODE leak regression: native 7 followed by successful cmdlet -> 0.
        ("cmd /c exit 7; Get-Date | Out-Null", 0),
    ],
)
async def test_wrap_kx_live_exit_codes_through_tool(
    session: Session, command: str, expected_rc: int
) -> None:
    tool = Powershell(session)
    result = await tool(PowershellParams(command=command, timeout=30))
    assert result.extras["exit_code"] == expected_rc
    assert result.extras["self_bounded"] is True
    if expected_rc == 0:
        assert isinstance(result, ToolOk)
        assert result.is_error is False
        assert result.message == ""
        assert result.brief == "Command succeeded"
    else:
        assert isinstance(result, ToolError)
        assert result.is_error is True
        assert result.message == f"Exit code: {expected_rc}"


@requires_windows_pwsh
async def test_wrap_kx_live_clean_single_line_stderr(session: Session) -> None:
    tool = Powershell(session)
    # throw 'fatal' -> exactly 'fatal' on stderr, no wrapper prefix or Line | frame.
    fatal = await tool(PowershellParams(command="throw 'fatal'", timeout=30))
    assert isinstance(fatal, ToolError)
    assert fatal.message == "Exit code: 1"
    assert fatal.output.strip() == "fatal"
    assert "Exception:" not in fatal.output
    assert "Line |" not in fatal.output
    assert "CategoryInfo" not in fatal.output

    # Missing path cmdlet: clean single-line stderr without 'Line |' or ANSI codes.
    missing = await tool(
        PowershellParams(
            command=r"Get-Item -LiteralPath 'C:\pr_e_definitely_missing_path_98765'",
            timeout=30,
        )
    )
    assert isinstance(missing, ToolError)
    assert missing.extras["exit_code"] == 1
    text = missing.output.strip()
    assert "\n" not in text, f"expected single-line stderr, got: {text!r}"
    assert "Line |" not in text and "CategoryInfo" not in text
    assert "\x1b" not in text
    assert "Cannot find path" in text or "does not exist" in text


@requires_windows_pwsh
async def test_wrap_kx_trailing_comment_and_nul_rewrite(
    session: Session, tmp_path: Path
) -> None:
    tool = Powershell(session)

    # Trailing line comment: fix_pwsh_command appends newline so }catch is not swallowed.
    commented = await tool(
        PowershellParams(
            command="Write-Output 'tail-ok' # trailing comment",
            workdir=str(tmp_path),
            timeout=30,
        )
    )
    assert isinstance(commented, ToolOk), commented
    assert "tail-ok" in commented.output

    # '> nul' rewritten to '$null': [note] single line at top, no nul file created.
    nul_test = await tool(
        PowershellParams(
            command="Write-Output 'discard-me' > nul",
            workdir=str(tmp_path),
            timeout=30,
        )
    )
    assert isinstance(nul_test, ToolOk), nul_test
    lines = nul_test.output.splitlines()
    assert lines[0].startswith("[note] "), nul_test.output
    assert "<system>" not in nul_test.output
    assert "$null" in lines[0] or "nul" in lines[0].lower()
    assert not any(p.name.lower() == "nul" for p in tmp_path.iterdir()), (
        "a file named 'nul' was created in workdir!"
    )


@requires_windows_pwsh
@pytest.mark.skipif(
    sys.platform != "win32" or ctypes.windll.kernel32.GetACP() != 936,  # type: ignore[attr-defined]
    reason="requires Windows ANSI code page 936 (CP936/GBK)",
)
async def test_wrap_kx_cp936_bytes_survive_without_ufffd(session: Session) -> None:
    # Emit raw CP936 bytes from python and pipe through PowerShell stringification.
    # Because WRAP_KX does not set [Console]::OutputEncoding=UTF8, GetACP stays 936
    # and GBK bytes decode cleanly via SmartStreamDecoder's ACP fallback.
    py = sys.executable.replace("'", "''")
    cmd = (
        f"& '{py}' -c \"import sys; sys.stdout.buffer.write('中文测试'.encode('gbk')); "
        'sys.stdout.buffer.flush()" | ForEach-Object { "[" + $_ + "]" }'
    )
    tool = Powershell(session)
    result = await tool(PowershellParams(command=cmd, timeout=30))
    assert isinstance(result, ToolOk), result
    assert "\ufffd" not in result.output, f"GBK text mangled into U+FFFD: {result.output!r}"
    assert "中文" in result.output


# ---------------------------------------------------------------------------
# 2. DEVNULL stdin (immediate EOF on one-shot calls)
# ---------------------------------------------------------------------------


@requires_windows_pwsh
async def test_devnull_stdin_immediate_eof_live(session: Session) -> None:
    tool = Powershell(session)
    py = sys.executable.replace("'", "''")
    # Reads stdin until EOF; without DEVNULL stdin it would block for the full timeout.
    cmd = f"& '{py}' -c \"import sys; data=sys.stdin.read(); print('stdin_len=' + str(len(data)))\""
    start = time.monotonic()
    result = await tool(PowershellParams(command=cmd, timeout=20))
    elapsed = time.monotonic() - start
    assert isinstance(result, ToolOk), result
    assert "stdin_len=0" in result.output
    assert elapsed < 8.0, f"stdin read blocked too long ({elapsed:.2f}s) — stdin not DEVNULL?"


async def test_close_stdin_flag_routing_real_session(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bash_tool, "_should_enable_bash", lambda *a, **k: True)
    monkeypatch.setattr(bash_tool, "find_bash", lambda: "/bin/bash")
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", lambda: "/usr/bin/pwsh")

    captured: list[dict[str, Any]] = []

    class SpyProcessTask:
        def __init__(self, path, args, cwd, env, *a, **kw):
            self.kw = kw
            self.stream = MagicMock()
            self.stream.pop_output = AsyncMock(return_value="ok")
            self.stream.get_output = AsyncMock(return_value="ok")
            self.stream.success = AsyncMock(return_value=True)
            self.stream.exit_code = 0
            self.stream.process_elapsed = 0.1
            self.stream.format_output = None
            self.stream.input = AsyncMock(return_value=True)
            self.stream.wait_for_output = AsyncMock(return_value=("ok", True, 0.05))
            captured.append({"cwd": cwd, "kw": kw, "args": args})

        async def start(self, sess, kind):
            return f"spy_task_{len(captured)}"

        async def wait_with_monitor(self, timeout):
            return True, 0.05, False

        async def thread_is_alive(self):
            return False

    monkeypatch.setattr(bash_tool, "ProcessTask", SpyProcessTask)
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask", SpyProcessTask)

    p = Powershell(session)
    await p(PowershellParams(command="Write-Output hi"))
    await p(PowershellParams(command="Write-Output hi", mode="send"))
    await p(PowershellParams(command="", mode="interactive"))

    assert captured[0]["kw"].get("close_stdin") is True
    assert captured[0]["kw"].get("tag_stderr") is False
    assert captured[1]["kw"].get("close_stdin") is True
    assert captured[2]["kw"].get("close_stdin", False) is False

    # Bash routes close_stdin=True on execute, PIPE (default False) on interactive.
    captured.clear()
    b = Bash(session)
    await b(BashParams(command="echo hi"))
    await b(BashParams(command="", mode="interactive"))
    assert captured[0]["kw"].get("close_stdin") is True
    assert captured[1]["kw"].get("close_stdin", False) is False

    # Also verify ProcessTask constructor stores close_stdin and tag_stderr.
    pt = shell_common.ProcessTask if hasattr(shell_common, "ProcessTask") else None
    from kimi_cli.tools.common import ProcessTask as RealProcessTask

    task_obj = RealProcessTask("/bin/true", close_stdin=True, tag_stderr=False)
    assert task_obj.close_stdin is True and task_obj.tag_stderr is False


# ---------------------------------------------------------------------------
# 3. Non-persistent workdir resolution
# ---------------------------------------------------------------------------


def test_resolve_tool_workdir_pure(tmp_path: Path) -> None:
    sub = tmp_path / "sub dir with spaces"
    sub.mkdir()
    f = tmp_path / "plain.txt"
    f.write_text("x", encoding="utf-8")
    session = SimpleNamespace(work_dir=tmp_path)

    # Default -> session.work_dir
    wd, err = shell_common.resolve_tool_workdir(session, None)
    assert err is None and Path(wd) == tmp_path.resolve()
    wd2, err2 = shell_common.resolve_tool_workdir(session, "")
    assert err2 is None and Path(wd2) == tmp_path.resolve()

    # Relative resolves against session.work_dir, NOT os.getcwd()
    wd3, err3 = shell_common.resolve_tool_workdir(session, "sub dir with spaces")
    assert err3 is None and Path(wd3) == sub.resolve()

    # Missing dir -> ToolError, no fallback
    wd4, err4 = shell_common.resolve_tool_workdir(session, "missing_dir_xyz")
    assert wd4 is None and isinstance(err4, ToolError)
    assert err4.brief == "Invalid workdir"
    assert err4.message == "Working directory does not exist: missing_dir_xyz"

    # File path -> not a directory ToolError
    wd5, err5 = shell_common.resolve_tool_workdir(session, "plain.txt")
    assert wd5 is None and isinstance(err5, ToolError)
    assert err5.brief == "Invalid workdir"
    assert err5.message == "Working directory is not a directory: plain.txt"


@pytest.mark.skipif(sys.platform != "win32", reason="MSYS drive path conversion is Windows-only")
def test_resolve_tool_workdir_msys_drive_conversion(tmp_path: Path) -> None:
    drive_letter = str(tmp_path.resolve().drive).rstrip(":").lower()  # e.g. 'c'
    rest = str(tmp_path.resolve()).split(":", 1)[1].replace("\\", "/")
    msys_style = f"/{drive_letter}{rest}"
    wd, err = shell_common.resolve_tool_workdir(SimpleNamespace(work_dir=tmp_path), msys_style)
    assert err is None and Path(wd) == tmp_path.resolve()


@requires_windows_pwsh
async def test_pwsh_workdir_non_persistent_live(session: Session) -> None:
    base = Path(str(session.work_dir))
    space_dir = base / "pr_e dir with spaces"
    space_dir.mkdir(parents=True, exist_ok=True)
    rel_dir = base / "pr_e_rel_sub"
    rel_dir.mkdir(parents=True, exist_ok=True)
    orig_cwd = os.getcwd()

    tool = Powershell(session)

    # 1. Explicit workdir with spaces -> (Get-Location).Path is that directory.
    r1 = await tool(
        PowershellParams(command="(Get-Location).Path", workdir=str(space_dir), timeout=30)
    )
    assert isinstance(r1, ToolOk), r1
    assert Path(r1.output.strip()) == space_dir.resolve()

    # 2. Relative workdir resolves against session.work_dir.
    r2 = await tool(
        PowershellParams(command="(Get-Location).Path", workdir="pr_e_rel_sub", timeout=30)
    )
    assert isinstance(r2, ToolOk), r2
    assert Path(r2.output.strip()) == rel_dir.resolve()

    # 3. cwd / working_directory aliases also work.
    r_alias = await tool(
        PowershellParams.model_validate(
            {"command": "(Get-Location).Path", "cwd": str(space_dir), "timeout": 30}
        )
    )
    assert isinstance(r_alias, ToolOk)
    assert Path(r_alias.output.strip()) == space_dir.resolve()

    # 4. cd inside a command does NOT persist to the next call.
    r_cd = await tool(
        PowershellParams(
            command=f"Set-Location -LiteralPath '{str(rel_dir).replace(chr(39), chr(39)*2)}'; Write-Output 'cd-done'",
            timeout=30,
        )
    )
    assert isinstance(r_cd, ToolOk)
    r_next = await tool(PowershellParams(command="(Get-Location).Path", timeout=30))
    assert isinstance(r_next, ToolOk)
    assert Path(r_next.output.strip()) == base.resolve()
    assert os.getcwd() == orig_cwd

    # 5. Missing workdir returns ToolError without spawning (never falls back).
    with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
        r_bad = await tool(
            PowershellParams(command="Get-Location", workdir=str(base / "no_such_dir_qqq"))
        )
        assert isinstance(r_bad, ToolError)
        assert r_bad.brief == "Invalid workdir"
        assert r_bad.message.startswith("Working directory does not exist:")
        mock_pt.assert_not_called()


async def test_bash_workdir_non_persistent_and_invalid_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sub = tmp_path / "sub dir"
    sub.mkdir()
    session = MagicMock(spec=Session)
    session.work_dir = tmp_path
    session.custom_data = {}
    session.custom_config.get.return_value = {}

    monkeypatch.setattr(bash_tool, "_should_enable_bash", lambda *a, **k: True)
    monkeypatch.setattr(bash_tool, "find_bash", lambda: "/bin/bash")
    # Avoid preflight failing on 'pwd'/'echo' checks.
    monkeypatch.setattr(bash_tool, "preflight_error", lambda *a, **k: None)

    captured_cwds: list[str | None] = []

    class FakeTask:
        def __init__(self, path, args, cwd, env, **kw):
            captured_cwds.append(cwd)
            self.stream = MagicMock()
            self.stream.pop_output = AsyncMock(return_value=str(cwd))
            self.stream.success = AsyncMock(return_value=True)
            self.stream.exit_code = 0
            self.stream.format_output = None

        async def start(self, sess, kind):
            return "b_workdir"

        async def wait_with_monitor(self, timeout):
            return True, 0.05, False

        async def thread_is_alive(self):
            return False

    monkeypatch.setattr(bash_tool, "ProcessTask", FakeTask)
    tool = Bash(session)
    r1 = await tool(BashParams(command="pwd", workdir="sub dir"))
    r2 = await tool(BashParams(command="pwd"))
    assert r1.brief == "Command succeeded" and r2.brief == "Command succeeded"
    assert Path(captured_cwds[0]) == sub.resolve()
    assert Path(captured_cwds[1]) == tmp_path.resolve()

    with patch.object(bash_tool, "ProcessTask", side_effect=AssertionError("must not spawn")):
        bad = await tool(BashParams(command="pwd", workdir="nonexistent_workdir_zzz"))
        assert isinstance(bad, ToolError) and bad.brief == "Invalid workdir"


# ---------------------------------------------------------------------------
# 4. Shell preference precedence, policy alignment, excluded tool names
# ---------------------------------------------------------------------------


def _rt(default_shell: Any = None, agent_shell_preference: Any = None) -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(loop_control=SimpleNamespace(default_shell=default_shell)),
        agent_shell_preference=agent_shell_preference,
    )


def test_resolve_effective_shell_preference_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_tool, "_configured_shell", lambda: None)

    # loop_control.default_shell wins over agent_spec.shell and global config.
    monkeypatch.setattr(bash_tool, "_configured_shell", lambda: "powershell")
    rt = _rt(default_shell="bash", agent_shell_preference="powershell")
    assert resolve_effective_shell_preference(rt, SimpleNamespace(shell="powershell")) == "bash"

    # default_shell="pwsh" normalizes to "powershell" and beats agent_spec.shell="bash".
    rt2 = _rt(default_shell="pwsh")
    assert resolve_effective_shell_preference(rt2, SimpleNamespace(shell="bash")) == "powershell"

    # LoopControl pydantic model accepts the new fields with right defaults.
    lc = LoopControl()
    assert lc.default_shell is None
    assert lc.allow_windows_powershell_fallback is False
    assert LoopControl(default_shell="bash", allow_windows_powershell_fallback=True).default_shell == "bash"
    with pytest.raises(ValidationError):
        LoopControl(default_shell="cmd")

    # 2nd tier: agent_spec.shell over runtime field; then runtime.agent_shell_preference.
    monkeypatch.setattr(bash_tool, "_configured_shell", lambda: "bash")
    assert resolve_effective_shell_preference(_rt(), SimpleNamespace(shell="pwsh")) == "powershell"
    assert resolve_effective_shell_preference(_rt(), SimpleNamespace(shell="bash")) == "bash"
    assert resolve_effective_shell_preference(
        _rt(agent_shell_preference="powershell"), None
    ) == "powershell"

    # 3rd tier: global _configured_shell() fallback.
    assert resolve_effective_shell_preference(_rt(), None) == "bash"
    monkeypatch.setattr(bash_tool, "_configured_shell", lambda: None)
    assert resolve_effective_shell_preference(_rt(), None) is None

    # Platform defaults.
    assert resolve_platform_shell_name("Windows") == "pwsh"
    assert resolve_platform_shell_name("Linux") == "bash"


def test_should_enable_bash_platform_and_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_tool, "_configured_shell", lambda: None)
    monkeypatch.setattr(bash_tool, "find_bash", lambda: r"C:\Git\bin\bash.exe")

    # Windows default (USE_SYSTEM_PWSH_ON_WINDOWS=True, no preference) -> disabled.
    with patch.object(bash_tool.sys, "platform", "win32"), patch.object(
        bash_tool, "USE_SYSTEM_PWSH_ON_WINDOWS", True
    ):
        assert _should_enable_bash(None) is False
        assert _should_enable_bash(_rt(default_shell="bash")) is True
        assert _should_enable_bash(_rt(default_shell="powershell")) is False
        assert _should_enable_bash(_rt(default_shell="pwsh")) is False

    # Windows explicit bash opt-in still needs find_bash() non-None.
    with patch.object(bash_tool.sys, "platform", "win32"), patch.object(
        bash_tool, "find_bash", lambda: None
    ):
        assert _should_enable_bash(_rt(default_shell="bash")) is False

    # POSIX keeps bash regardless of USE_SYSTEM_PWSH_ON_WINDOWS and default pwsh pref.
    with patch.object(bash_tool.sys, "platform", "linux"), patch.object(
        bash_tool, "USE_SYSTEM_PWSH_ON_WINDOWS", True
    ):
        assert _should_enable_bash(_rt(default_shell="pwsh")) is True
        assert _should_enable_bash(None) is True
        with patch.object(bash_tool, "find_bash", lambda: None):
            assert _should_enable_bash(None) is False


class _NamedStubTool(CallableTool2[Any]):
    description = "stub"
    params = BashParams
    first_class = True

    def __init__(self, name: str):
        super().__init__(name=name, description=f"{name} tool", params=BashParams)
        self.name = name

    async def __call__(self, params: Any) -> Any:
        return ToolOk(output="ok")


def _toolset_with_shells(*names: str) -> KimiToolset:
    ts = KimiToolset()
    for n in names:
        ts.add(_NamedStubTool(n), source="builtin")
    return ts


def test_apply_windows_shell_policy_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bash_tool, "_configured_shell", lambda: None)

    # Default (preference None): pwsh first-class, bash second-class when both loaded.
    ts = _toolset_with_shells("bash", "pwsh")
    runtime = SimpleNamespace(session=SimpleNamespace(custom_config={}))
    _apply_windows_shell_policy(ts, SimpleNamespace(shell=None), runtime)
    assert not ts.is_second_class("pwsh")
    assert ts.is_second_class("bash")
    assert {t.name for t in ts.tools} - {"tool_search"} == {"pwsh"}

    # loop_control.default_shell="bash" -> bash first-class, pwsh demoted.
    ts2 = _toolset_with_shells("bash", "pwsh")
    rt_bash = SimpleNamespace(
        session=SimpleNamespace(custom_config={}),
        config=SimpleNamespace(loop_control=SimpleNamespace(default_shell="bash")),
    )
    _apply_windows_shell_policy(ts2, SimpleNamespace(shell=None), rt_bash)
    assert not ts2.is_second_class("bash")
    assert ts2.is_second_class("pwsh")
    assert {t.name for t in ts2.tools} - {"tool_search"} == {"bash"}

    # agent_spec.shell="powershell" (loop default None) -> bash demoted.
    ts3 = _toolset_with_shells("bash", "pwsh")
    _apply_windows_shell_policy(ts3, SimpleNamespace(shell="powershell"), runtime)
    assert not ts3.is_second_class("pwsh") and ts3.is_second_class("bash")

    # bash NOT loaded, pwsh loaded (even if marked second-class) -> pwsh promoted.
    ts4 = _toolset_with_shells("pwsh")
    ts4.mark_second_class(["pwsh"])
    assert ts4.is_second_class("pwsh")
    _apply_windows_shell_policy(ts4, SimpleNamespace(shell=None), runtime)
    assert not ts4.is_second_class("pwsh")
    assert {t.name for t in ts4.tools} == {"pwsh"}

    # enable_both_shells=True keeps both first-class.
    ts5 = _toolset_with_shells("bash", "pwsh")
    rt_both = SimpleNamespace(
        session=SimpleNamespace(custom_config={"config_json": {"shell": {"enable_both_shells": True}}})
    )
    _apply_windows_shell_policy(ts5, SimpleNamespace(shell=None), rt_both)
    assert not ts5.is_second_class("bash") and not ts5.is_second_class("pwsh")


def test_filter_excluded_tools_bare_names() -> None:
    tools = [
        "kimi_cli.tools.file.bash:bash",
        "kimi_cli.tools.file.bash:pwsh",
        "kimi_cli.tools.file:read",
    ]
    for bare in ("bash", "Bash"):
        kept = _filter_excluded_tools(tools, [bare])
        assert "kimi_cli.tools.file.bash:bash" not in kept
        assert "kimi_cli.tools.file.bash:pwsh" in kept
        assert "kimi_cli.tools.file:read" in kept

    for bare in ("pwsh", "Powershell", "Powershell"):
        kept = _filter_excluded_tools(tools, [bare])
        assert "kimi_cli.tools.file.bash:pwsh" not in kept
        assert "kimi_cli.tools.file.bash:bash" in kept

    # Full module:attr strings still work.
    assert "kimi_cli.tools.file.bash:bash" not in _filter_excluded_tools(
        tools, ["kimi_cli.tools.file.bash:Bash"]
    )


# ---------------------------------------------------------------------------
# 5. S-A schema, timeoutMs ceil, 50 KiB cap & clean return templates
# ---------------------------------------------------------------------------


def test_s_a_schema_and_capability_flags() -> None:
    for params_cls, tool_cls in ((PowershellParams, Powershell), (BashParams, Bash)):
        schema = _parameters_schema(params_cls)
        assert set(schema["properties"]) == {"command", "workdir", "timeout"}
        assert schema["required"] == ["command"]
        assert schema["properties"]["timeout"]["default"] == 120
        assert schema["properties"]["timeout"]["minimum"] == 1
        assert schema["properties"]["timeout"]["maximum"] == 1200
        assert tool_cls.timeout_promotes_to_background is True

        mj_schema = params_cls.model_json_schema()
        assert set(mj_schema["properties"]) == {"command", "workdir", "timeout"}
        assert mj_schema["required"] == ["command"]

        # timeout default 120; timeoutMs ceil 1500ms -> 2s.
        assert params_cls.model_validate({"command": "echo hi"}).timeout == 120
        assert params_cls.model_validate({"command": "echo hi", "timeoutMs": 1500}).timeout == 2
        assert params_cls.model_validate({"command": "echo hi", "timeoutMs": 500}).timeout == 1
        assert params_cls.model_validate({"command": "echo hi", "timeout": 7, "timeoutMs": 9000}).timeout == 7

        # command required on wire, empty allowed for interactive, rejected for execute.
        with pytest.raises(ValidationError):
            params_cls.model_validate({})
        with pytest.raises(ValidationError, match="command cannot be empty when mode='execute'"):
            params_cls.model_validate({"command": ""})
        assert params_cls.model_validate({"command": "", "mode": "interactive"}).mode == "interactive"

    # Exact S-A description lengths and _base sync.
    assert len(_PWSH_SA_STRICT_DESCRIPTION) == 493
    assert len(_PWSH_SA_FALLBACK_DESCRIPTION) == 540
    assert len(_BASH_SA_WINDOWS_DESCRIPTION) == 510
    assert "timeout_field" not in BashParams.model_fields["timeout"].description  # sanity


def test_timeout_field_global_default_unchanged() -> None:
    from kimi_cli.tools.prompt_common import timeout_field

    class _PyLike:
        pass

    from pydantic import BaseModel

    class _M(BaseModel):
        timeout: int = timeout_field()

    assert _M().timeout == 30
    assert _M.model_json_schema()["properties"]["timeout"]["default"] == 30


def _mock_completed_task(output: str, code: int, task_id: str = "mock_job") -> MagicMock:
    t = MagicMock()
    t.start = AsyncMock(return_value=task_id)
    t.wait_with_monitor = AsyncMock(return_value=(code == 0, 0.05, False))
    t.thread_is_alive = AsyncMock(return_value=False)
    t.stop = AsyncMock()
    t.stream = MagicMock()
    t.stream.pop_output = AsyncMock(return_value=output)
    t.stream.get_output = AsyncMock(return_value=output)
    t.stream.success = AsyncMock(return_value=code == 0)
    t.stream.exit_code = code
    t.stream.process_elapsed = 0.05
    t.stream.format_output = None
    return t


@pytest.mark.parametrize("shell_kind", ["pwsh", "bash"])
async def test_50kib_hard_cap_nonzero_exit_and_cut_note(
    session: Session, monkeypatch: pytest.MonkeyPatch, shell_kind: str
) -> None:
    monkeypatch.setattr(bash_tool, "_should_enable_bash", lambda *a, **k: True)
    monkeypatch.setattr(bash_tool, "find_bash", lambda: "/bin/bash")
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", lambda: "/usr/bin/pwsh")
    monkeypatch.setattr(bash_tool, "preflight_error", lambda *a, **k: None)

    lines = [f"line {i:05d} " + "中文数据" * 12 for i in range(7000)]
    raw_text = "\n".join(lines) + "\nTAIL-MARKER-END\n"
    assert len(raw_text.encode("utf-8")) > 51200 * 2

    task = _mock_completed_task(raw_text, code=7)
    module = "kimi_cli.tools.file.bash.pwsh_tool" if shell_kind == "pwsh" else "kimi_cli.tools.file.bash.bash_tool"
    with patch(f"{module}.ProcessTask", return_value=task):
        if shell_kind == "pwsh":
            tool = Powershell(session)
            res = await tool(PowershellParams(command="Write-Output big"))
        else:
            tool = Bash(session)
            res = await tool(BashParams(command="echo big"))

    assert isinstance(res, ToolError)
    assert res.is_error is True
    assert res.message == "Exit code: 7"
    assert res.brief == "Exit code 7"
    assert res.extras == {"exit_code": 7, "self_bounded": True}

    # Total bytes including trailing \nExit code: 7 must be <= 51,200.
    full_wire_body = res.output.rstrip() + "\nExit code: 7"
    assert len(res.output.encode("utf-8")) <= 51200
    assert len(full_wire_body.encode("utf-8")) <= 51200

    assert "TAIL-MARKER-END" in res.output
    assert "line 00000" in res.output
    assert "Hint:" not in res.output and "[stderr]" not in res.output
    assert "exit_code:" not in res.output and "\x1b[" not in res.output

    import regex as re

    m = re.search(
        r"\[lines (\d+)-(\d+) of (\d+) cut \([^)]+\); full output saved to ([^\]]+)\]",
        res.output,
    )
    assert m is not None, f"cut note missing in output: {res.output[-600:]!r}"
    cut_start, cut_end, total_lines = int(m.group(1)), int(m.group(2)), int(m.group(3))
    assert 1 <= cut_start <= cut_end <= total_lines == len(raw_text.split("\n"))
    # Cut note sits between head and tail.
    note_pos = res.output.index(m.group(0))
    assert res.output.index("line 00000") < note_pos < res.output.index("TAIL-MARKER-END")

    saved_rel = m.group(4)
    saved_path = Path(saved_rel)
    if not saved_path.is_absolute():
        saved_path = Path(str(session.work_dir)) / saved_path
    assert saved_path.is_file(), f"saved full output file not found: {saved_path}"
    saved_text = saved_path.read_text(encoding="utf-8")
    assert saved_text == shell_common.clean_shell_output(raw_text)
    assert "TAIL-MARKER-END" in saved_text and "line 00000" in saved_text

    # tool_result_to_message puts Exit code: 7 on the last line and stays <= 51,200.
    msg = tool_result_to_message(SimpleNamespace(return_value=res, tool_call_id="c1"))
    text = msg.extract_text("\n")
    assert text.splitlines()[-1] == "Exit code: 7"
    assert len(text.encode("utf-8")) <= 51200
    assert "<system>" not in text


async def test_50kib_cap_exit_zero_and_save_failure_note(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", lambda: "/usr/bin/pwsh")
    big = "\n".join(f"ok line {i} abcdefghijklmnop" for i in range(6000))

    # Exit 0 large output -> ToolOk with cap and cut note, message="".
    task0 = _mock_completed_task(big, code=0)
    with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask", return_value=task0):
        tool = Powershell(session)
        ok = await tool(PowershellParams(command="Write-Output big"))
    assert isinstance(ok, ToolOk)
    assert ok.message == "" and ok.brief == "Command succeeded"
    assert ok.extras == {"exit_code": 0, "self_bounded": True}
    assert len(ok.output.encode("utf-8")) <= 51200
    assert "full output saved to" in ok.output

    # Save failure -> honest note 'full output could not be saved' and still capped.
    task1 = _mock_completed_task(big, code=3)
    with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask", return_value=task1), patch(
        "kimi_cli.tools.file.bash.shell_common._save_full_shell_output",
        new=AsyncMock(return_value=None),
    ):
        err = await tool(PowershellParams(command="Write-Output big"))
    assert isinstance(err, ToolError)
    assert "full output could not be saved" in err.output
    assert len((err.output.rstrip() + "\nExit code: 3").encode("utf-8")) <= 51200


@pytest.mark.parametrize("shell_kind", ["pwsh", "bash"])
async def test_clean_return_templates_ansi_stderr_and_empty(
    session: Session, monkeypatch: pytest.MonkeyPatch, shell_kind: str
) -> None:
    monkeypatch.setattr(bash_tool, "_should_enable_bash", lambda *a, **k: True)
    monkeypatch.setattr(bash_tool, "find_bash", lambda: "/bin/bash")
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", lambda: "/usr/bin/pwsh")
    monkeypatch.setattr(bash_tool, "preflight_error", lambda *a, **k: None)
    module = "kimi_cli.tools.file.bash.pwsh_tool" if shell_kind == "pwsh" else "kimi_cli.tools.file.bash.bash_tool"

    # Clean exit 0 with output (ANSI codes stripped).
    with patch(f"{module}.ProcessTask", return_value=_mock_completed_task("\x1b[32mhello\x1b[0m\n", 0)):
        if shell_kind == "pwsh":
            r = await Powershell(session)(PowershellParams(command="x"))
        else:
            r = await Bash(session)(BashParams(command="x"))
    assert isinstance(r, ToolOk) and r.output == "hello\n" and r.message == ""
    assert r.brief == "Command succeeded"

    # Clean exit 0 empty output.
    with patch(f"{module}.ProcessTask", return_value=_mock_completed_task("", 0)):
        if shell_kind == "pwsh":
            r_empty = await Powershell(session)(PowershellParams(command="x"))
        else:
            r_empty = await Bash(session)(BashParams(command="x"))
    assert isinstance(r_empty, ToolOk) and r_empty.output == "(no output, exit code 0)"
    assert r_empty.message == "" and r_empty.brief == "Command succeeded"

    # Non-zero exit 1 with output -> ToolError with Exit code: 1 last line on wire.
    with patch(f"{module}.ProcessTask", return_value=_mock_completed_task("some stderr text", 1)):
        if shell_kind == "pwsh":
            r_err = await Powershell(session)(PowershellParams(command="x"))
        else:
            r_err = await Bash(session)(BashParams(command="x"))
    assert isinstance(r_err, ToolError)
    assert r_err.message == "Exit code: 1" and r_err.brief == "Exit code 1"
    assert r_err.extras == {"exit_code": 1, "self_bounded": True}
    rendered = tool_result_to_message(SimpleNamespace(return_value=r_err, tool_call_id="t")).extract_text("\n")
    assert rendered == "some stderr text\nExit code: 1"


# ---------------------------------------------------------------------------
# 6. Unified timeout-to-background (mock + live with job_output)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shell_kind", ["pwsh", "bash"])
async def test_timeout_to_background_mock_receipt(
    session: Session, monkeypatch: pytest.MonkeyPatch, shell_kind: str
) -> None:
    monkeypatch.setattr(bash_tool, "_should_enable_bash", lambda *a, **k: True)
    monkeypatch.setattr(bash_tool, "find_bash", lambda: "/bin/bash")
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", lambda: "/usr/bin/pwsh")
    monkeypatch.setattr(bash_tool, "preflight_error", lambda *a, **k: None)
    module = "kimi_cli.tools.file.bash.pwsh_tool" if shell_kind == "pwsh" else "kimi_cli.tools.file.bash.bash_tool"

    task = _mock_completed_task("partial progress\n", code=0)
    task.thread_is_alive = AsyncMock(return_value=True)
    with patch(f"{module}.ProcessTask", return_value=task):
        if shell_kind == "pwsh":
            r = await Powershell(session)(PowershellParams(command="Start-Sleep 10", timeout=1))
        else:
            r = await Bash(session)(BashParams(command="sleep 10", timeout=1))

    assert isinstance(r, ToolOk)
    assert r.is_error is False
    assert r.message == ""
    assert r.brief == "Moved to background (mock_job)"
    expected_out = (
        "Command moved to the background (job_id: mock_job).\n"
        "Output so far:\n"
        "partial progress\n"
        f'Use job_output with job_id="mock_job" to read more (or job_output with wait=true to wait for completion).'
    )
    assert r.output == expected_out
    assert r.extras == {
        "task_id": "mock_job",
        "job_id": "mock_job",
        "status": "running",
        "self_bounded": True,
    }
    task.stop.assert_not_awaited()


@requires_windows_pwsh
async def test_timeout_to_background_live_and_job_output_reads_result(
    session: Session,
) -> None:
    from kimi_cli.tools.background import TaskOutput, TaskOutputParams
    from kimi_cli.tools.background.utils import get_all_tasks, remove_task_id

    tool = Powershell(session)
    started = await tool(
        PowershellParams(
            command="Start-Sleep -Seconds 3; Write-Output 'bg-finished-ok'",
            timeout=1,
        )
    )
    assert isinstance(started, ToolOk) and started.is_error is False
    job_id = started.extras["job_id"]
    assert job_id in started.output
    assert get_all_tasks(session).get(job_id) is not None, "task dropped from background registry"

    reader = TaskOutput(session)
    done = await reader(TaskOutputParams(job_id=job_id, wait=True, timeout=30))
    assert isinstance(done, ToolOk), done
    assert "bg-finished-ok" in done.output
    remove_task_id(session, job_id)


# ---------------------------------------------------------------------------
# 7. Coupling fixes: failure_analysis + safety.py read-only pwsh
# ---------------------------------------------------------------------------


def test_failure_analysis_ignores_pwsh_interpreter_name() -> None:
    assert _extract_command_not_found_name("pwsh: command not found") == ""
    assert _extract_command_not_found_name("bash: pwsh: command not found") == ""
    assert _extract_command_not_found_name("powershell: command not found") == ""
    # Real missing commands are still extracted.
    assert _extract_command_not_found_name("bash: foobar_missing_cmd_42: command not found") == "foobar_missing_cmd_42"


def test_readonly_pwsh_rg_findstr_and_backtick_rules() -> None:
    # rg and findstr allowed in pwsh read-only mode.
    assert read_only_command_violation("rg pattern src", shell="pwsh") is None
    assert read_only_command_violation("rg --files -g '*.py'", shell="pwsh") is None
    assert read_only_command_violation("findstr /s /i /c:foo *.txt", shell="pwsh") is None

    # Dangerous --pre (execute arbitrary preprocessor command) blocked.
    assert read_only_command_violation("rg --pre evil_cmd pattern", shell="pwsh") is not None
    assert read_only_command_violation("rg --pre=evil_cmd pattern", shell="pwsh") is not None

    # PowerShell backtick escapes are NOT POSIX command substitution.
    assert read_only_command_violation('Write-Output "line1`nline2"', shell="pwsh") is None
    assert read_only_command_violation('Write-Output "a`tb"', shell="pwsh") is None
    assert read_only_command_violation("Get-ChildItem 'C:\\some` path'", shell="pwsh") is None
    # Backtick-escaped dollar is literal, not subexpression -> allowed.
    assert read_only_command_violation('Write-Output "`$(Get-Date)"', shell="pwsh") is None

    # $(...) subexpressions remain blocked in pwsh (outside AND inside double quotes).
    assert read_only_command_violation("Get-ChildItem $(Remove-Item x)", shell="pwsh") is not None
    assert read_only_command_violation('Write-Output "result: $(Get-Process)"', shell="pwsh") is not None

    # POSIX bash backtick command substitution still blocked.
    assert read_only_command_violation("echo `whoami`", shell="bash") is not None
