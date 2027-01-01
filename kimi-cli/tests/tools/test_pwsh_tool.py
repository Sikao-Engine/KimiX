"""Tests for the Powershell tool (pwsh_tool) and its enablement refactor.

Covers every function in ``kimi_cli.tools.file.bash.pwsh_tool`` plus the
refactored enablement rule: the tool is enabled whenever a PowerShell
executable exists on the platform (pwsh 7+ preferred, Windows PowerShell 5.1
as fallback) and raises ``SkipThisTool`` when neither is found.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest
from kimi_cli.session import Session
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.file.bash import shell_common
from kimi_cli.tools.file.bash.pwsh_tool import (
    _PWSH_CONSOLE_INIT,
    Powershell,
    PowershellParams,
    _common_fixed_pwsh_paths,
    _is_versioned_pwsh7_install,
    _is_windows_apps_stub,
    _print_warning,
    _pwsh_major_version,
    _where_candidates,
    find_pwsh,
)
from kosong.tooling import ToolError, ToolOk


@pytest.fixture(autouse=True)
def _clear_find_pwsh_cache():
    """Reset the ``find_pwsh`` lru_cache and first-start bootstrap memo per test."""
    from kimi_cli.tools.file.bash import pwsh_tool

    find_pwsh.cache_clear()
    pwsh_tool._reset_pwsh_bootstrap_state()
    yield
    find_pwsh.cache_clear()
    pwsh_tool._reset_pwsh_bootstrap_state()


# ── Module-level helpers ──────────────────────────────────────────────────────


def test_print_warning_writes_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    _print_warning("something happened")
    captured = capsys.readouterr()
    assert "WARNING: something happened" in captured.err
    assert captured.out == ""


def test_pwsh_major_version_parses_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "7\n")
    assert _pwsh_major_version("/usr/bin/pwsh") == 7


def test_pwsh_major_version_uses_generous_detection_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The version probe must not false-negative on slow systems (AV scan,
    cold start): the old 3 s budget made an installed pwsh "disappear"."""
    captured: dict[str, Any] = {}

    def fake_check_output(*a: Any, **k: Any) -> str:
        captured.update(k)
        return "7\n"

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    assert _pwsh_major_version("/usr/bin/pwsh") == 7
    assert captured["timeout"] >= 60


@pytest.mark.parametrize(
    "side_effect",
    [
        OSError("not found"),
        subprocess.TimeoutExpired("pwsh", 3),
        ValueError("bad int"),
    ],
)
def test_pwsh_major_version_failure_returns_none(
    monkeypatch: pytest.MonkeyPatch, side_effect: Exception
) -> None:
    def _boom(*a: Any, **k: Any) -> str:
        raise side_effect

    monkeypatch.setattr(subprocess, "check_output", _boom)
    assert _pwsh_major_version("/missing/pwsh") is None


def test_is_windows_apps_stub() -> None:
    assert _is_windows_apps_stub(r"C:\Users\me\AppData\Local\Microsoft\WindowsApps\pwsh.exe")
    assert not _is_windows_apps_stub(r"C:\Program Files\PowerShell\7\pwsh.exe")
    assert not _is_windows_apps_stub("/usr/local/bin/pwsh")


def test_where_candidates_filters_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    result = subprocess.CompletedProcess(
        args=["where.exe", "pwsh.exe"],
        returncode=0,
        stdout=(
            r"C:\Users\me\AppData\Local\Microsoft\WindowsApps\pwsh.exe" + "\n"
            r"C:\Program Files\PowerShell\7\pwsh.exe" + "\n"
        ),
        stderr="",
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: result)
    assert _where_candidates("pwsh.exe") == [r"C:\Program Files\PowerShell\7\pwsh.exe"]


def test_where_candidates_nonzero_return(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    result = subprocess.CompletedProcess(args=["where.exe"], returncode=1, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: result)
    assert _where_candidates("pwsh.exe") == []


def test_where_candidates_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")

    def _boom(*a: Any, **k: Any) -> Any:
        raise OSError("nope")

    monkeypatch.setattr(subprocess, "run", _boom)
    assert _where_candidates("pwsh.exe") == []


def test_common_fixed_pwsh_paths_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    paths = _common_fixed_pwsh_paths()
    assert any(p.endswith(r"PowerShell\7\pwsh.exe") for p in paths)


def test_common_fixed_pwsh_paths_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    paths = _common_fixed_pwsh_paths()
    assert "/usr/bin/pwsh" in paths


def test_is_versioned_pwsh7_install_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    assert _is_versioned_pwsh7_install(r"C:\Program Files\PowerShell\7\pwsh.exe")
    assert not _is_versioned_pwsh7_install(r"C:\other\pwsh.exe")


def test_is_versioned_pwsh7_install_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert _is_versioned_pwsh7_install("/opt/microsoft/powershell/7/pwsh")
    assert not _is_versioned_pwsh7_install("/usr/local/bin/pwsh")


def test_find_pwsh_where_exe_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """On win32 the ``where.exe`` candidates are tried before fixed paths."""
    where_hit = str(tmp_path / "elsewhere" / "7" / "pwsh.exe")
    fixed = str(tmp_path / "PowerShell" / "7" / "pwsh.exe")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool._where_candidates", lambda name: [where_hit]
    )
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool._common_fixed_pwsh_paths", lambda: [fixed]
    )
    monkeypatch.setattr("os.path.exists", lambda p: p in (where_hit, fixed))
    # Avoid host shutil.which _winapi calls when simulating win32 on POSIX.
    monkeypatch.setattr("shutil.which", lambda cmd, *a, **k: cmd)
    assert find_pwsh() == where_hit


def test_find_pwsh_where_candidate_needs_version_7(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """A where.exe hit outside a versioned ``7`` dir is version-probed; an old
    major falls through to the next logic (the fixed install paths)."""
    old = str(tmp_path / "old" / "pwsh.exe")
    fixed = str(tmp_path / "PowerShell" / "7" / "pwsh.exe")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool._where_candidates", lambda name: [old]
    )
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool._common_fixed_pwsh_paths", lambda: [fixed]
    )
    monkeypatch.setattr("os.path.exists", lambda p: p in (old, fixed))
    monkeypatch.setattr("shutil.which", lambda cmd, *a, **k: cmd)
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool._pwsh_major_version", lambda p: 5
    )
    assert find_pwsh() == fixed


def test_find_pwsh_fixed_path_when_where_finds_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    fake = str(tmp_path / "PowerShell" / "7" / "pwsh.exe")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool._where_candidates", lambda name: []
    )
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool._common_fixed_pwsh_paths", lambda: [fake]
    )
    monkeypatch.setattr("os.path.exists", lambda p: p == fake)
    monkeypatch.setattr("shutil.which", lambda cmd, *a, **k: cmd)
    assert find_pwsh() == fake


def test_find_pwsh_falls_back_to_which_when_where_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """where.exe and the fixed paths empty -> PATH (``shutil.which``) is used."""
    fake = str(tmp_path / "bin" / "pwsh.exe")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool._where_candidates", lambda name: []
    )
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool._common_fixed_pwsh_paths", lambda: [])
    monkeypatch.setattr("shutil.which", lambda name: fake if name == "pwsh.exe" else None)
    monkeypatch.setattr("os.path.exists", lambda p: p == fake)
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool._pwsh_major_version", lambda p: 7)
    assert find_pwsh() == fake


def test_find_pwsh_via_which_with_version_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    fake = str(tmp_path / "bin" / "pwsh")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool._common_fixed_pwsh_paths", lambda: [])
    monkeypatch.setattr("shutil.which", lambda name: fake if name == "pwsh" else None)
    monkeypatch.setattr("os.path.exists", lambda p: p == fake)
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool._pwsh_major_version", lambda p: 7)
    assert find_pwsh() == fake


def test_find_pwsh_rejects_old_major(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    fake = str(tmp_path / "bin" / "pwsh")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool._common_fixed_pwsh_paths", lambda: [])
    monkeypatch.setattr("shutil.which", lambda name: fake if name == "pwsh" else None)
    monkeypatch.setattr("os.path.exists", lambda p: p == fake)
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool._pwsh_major_version", lambda p: 5)
    assert find_pwsh() is None


def test_find_pwsh_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("kimi_cli.tools.file.bash.pwsh_tool._common_fixed_pwsh_paths", lambda: [])
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert find_pwsh() is None


# ── find_powershell_fallback (shell_common) ───────────────────────────────────


def test_find_powershell_fallback_where_exe_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """On win32 the ``where.exe powershell`` hit wins over ``shutil.which``."""
    where_hit = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(shell_common, "where_exe", lambda name: [where_hit])
    monkeypatch.setattr("shutil.which", lambda name: r"C:\other\powershell.exe")
    assert shell_common.find_powershell_fallback() == where_hit


def test_find_powershell_fallback_filters_windows_apps_stubs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = r"C:\Users\me\AppData\Local\Microsoft\WindowsApps\powershell.exe"
    real = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(shell_common, "where_exe", lambda name: [stub, real])
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert shell_common.find_powershell_fallback() == real


def test_find_powershell_fallback_which_when_where_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(shell_common, "where_exe", lambda name: [])
    monkeypatch.setattr(
        "shutil.which", lambda name: real if name == "powershell.exe" else None
    )
    assert shell_common.find_powershell_fallback() == real


def test_find_powershell_fallback_none_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(shell_common, "where_exe", lambda name: [])
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert shell_common.find_powershell_fallback() is None


def test_find_powershell_fallback_posix_skips_where(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off Windows ``where.exe`` is never consulted."""
    monkeypatch.setattr(sys, "platform", "linux")

    def _boom(name: str) -> list[str]:
        raise AssertionError("where.exe must not be consulted off Windows")

    monkeypatch.setattr(shell_common, "where_exe", _boom)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/pwsh" if name == "powershell" else None)
    assert shell_common.find_powershell_fallback() == "/usr/bin/pwsh"


# ── PowershellParams ──────────────────────────────────────────────────────────


def test_params_defaults() -> None:
    p = PowershellParams(command="Get-Location")
    assert p.command == "Get-Location"
    assert p.timeout == 120
    assert p.mode == "execute"
    assert p.task_id is None
    assert p.wait_for_pattern is None


def test_params_s_a_schema_contract() -> None:
    schema = PowershellParams.model_json_schema()
    assert set(schema["properties"]) == {"command", "workdir", "timeout"}
    assert schema["required"] == ["command"]
    assert schema["properties"]["timeout"]["default"] == 120
    assert "workdir" in PowershellParams.model_fields
    for wd_key in ("workdir", "cwd", "working_directory"):
        assert PowershellParams.model_validate({"command": "x", wd_key: "/tmp"}).workdir == "/tmp"
    assert Powershell.timeout_promotes_to_background is True


def test_params_cmd_alias() -> None:
    p = PowershellParams(cmd="Get-Date")
    assert p.command == "Get-Date"


def test_params_timeout_ms_alias_converted_to_seconds() -> None:
    p = PowershellParams(command="Get-Date", timeoutMs=90_000)
    assert p.timeout == 90
    assert PowershellParams(command="Get-Date", timeoutMs=1500).timeout == 2


def test_params_legacy_run_in_background_maps_to_send_mode() -> None:
    """Legacy boolean input shape only: ``mode`` is the declared switch."""
    p = PowershellParams(command="Get-Date", run_in_background=True)
    assert p.mode == "send"


def test_params_dead_fields_removed() -> None:
    """Dead / duplicate fields are no longer declared or advertised."""
    props = PowershellParams.model_json_schema()["properties"]
    for gone in ("description", "sandbox_permissions", "justification", "run_in_background"):
        assert gone not in props, f"{gone} must not be advertised by pwsh"
        assert gone not in PowershellParams.model_fields, f"{gone} must not be declared"


def test_params_empty_command_rejected() -> None:
    with pytest.raises(ValueError):
        PowershellParams(command="")


def test_params_empty_command_rejected_with_task_id() -> None:
    with pytest.raises(ValueError):
        PowershellParams(command="", task_id="abc")


def test_params_task_id_with_command_ok() -> None:
    p = PowershellParams(command="Get-Date", task_id="abc")
    assert p.task_id == "abc"


# ── Static helpers ────────────────────────────────────────────────────────────


def test_validate_command_ok() -> None:
    assert Powershell._validate_command_for_ps("Get-ChildItem") is None
    assert Powershell._validate_command_for_ps('Write-Output "hello"') is None


def test_validate_command_empty() -> None:
    assert Powershell._validate_command_for_ps("") is not None
    assert Powershell._validate_command_for_ps("   ") is not None


def test_validate_command_unbalanced_quotes() -> None:
    assert Powershell._validate_command_for_ps('Write-Output "oops') is not None


def test_maybe_encode_command_short() -> None:
    cmd, param, encoded = Powershell._maybe_encode_command("Get-Date")
    assert cmd == "Get-Date"
    assert param == "-C"
    assert encoded is False


def test_maybe_encode_command_long() -> None:
    long_cmd = "Write-Output " + "x" * 9000
    cmd, param, encoded = Powershell._maybe_encode_command(long_cmd)
    assert param == "-Enc"
    assert encoded is True
    # UTF-16 LE base64 round-trip
    import pybase64 as base64

    assert base64.b64decode(cmd).decode("utf-16-le") == long_cmd


# ── Tool construction / enablement (the refactor under test) ──────────────────


def _make_tool(session: Session) -> Powershell:
    try:
        return Powershell(session)
    except SkipThisTool:
        pytest.skip("PowerShell 7+ (pwsh) not available on this platform")


def test_tool_enabled_when_pwsh_exists(session: Session) -> None:
    tool = _make_tool(session)
    assert tool._pwsh_path is not None or tool._pwsh_fallback_path is not None


def test_tool_skip_on_posix_when_no_powershell_anywhere(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", lambda: None
    )
    monkeypatch.setattr(shell_common, "find_powershell_fallback", lambda: None)
    with pytest.raises(SkipThisTool):
        Powershell(session)


def test_tool_windows_missing_pwsh_defers_local_install_to_first_start(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows without pwsh loads the tool and defers install to first process start."""
    from kimi_cli.tools.file.bash import pwsh_tool

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    fallback = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
    monkeypatch.setattr(shell_common, "find_powershell_fallback", lambda: fallback)
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.bash_tool._configured_shell", lambda: None
    )
    monkeypatch.setattr(
        pwsh_tool,
        "_install_pwsh_local_via_install_py",
        lambda: pytest.fail("install must not run inside __init__"),
    )
    tool = Powershell(session)
    assert tool._pwsh_path is None
    assert tool._pwsh_fallback_path == fallback
    assert tool._pwsh_bootstrap_done is False
    assert len(tool.description) == 540


def test_tool_skip_on_windows_when_bash_explicitly_preferred(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", lambda: None
    )
    monkeypatch.setattr(shell_common, "find_powershell_fallback", lambda: None)
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            loop_control=SimpleNamespace(
                default_shell="bash",
                allow_windows_powershell_fallback=False,
            )
        )
    )
    with pytest.raises(SkipThisTool):
        Powershell(session, runtime)


def test_tool_fallback_to_powershell_5_1(
    session: Session, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    # Windows-only fallback path (POSIX raises SkipThisTool instead of using 5.1).
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", lambda: None
    )
    monkeypatch.setattr(
        shell_common,
        "find_powershell_fallback",
        lambda: r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
    )
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            loop_control=SimpleNamespace(allow_windows_powershell_fallback=True)
        )
    )
    tool = Powershell(session, runtime)
    assert tool._pwsh_path is None
    assert tool._pwsh_fallback_path is not None
    assert "falling back to Windows PowerShell 5.1" in capsys.readouterr().err
    assert len(tool.description) == 540
    assert "Windows PowerShell 5.1 if pwsh is unavailable" in tool.description


def test_tool_description_has_no_dynamic_pid_and_synced_base(session: Session) -> None:
    tool = _make_tool(session)
    assert str(__import__("os").getpid()) not in tool.description
    assert "(PID " not in tool.description
    assert tool.base.description == tool.description


def test_tool_description_names_pwsh(session: Session) -> None:
    """The S-A description calls the executable ``pwsh`` and never ``Powershell``."""
    tool = _make_tool(session)
    if tool._pwsh_path is not None:
        assert len(tool.description) == 493
        assert "PowerShell 7+ (pwsh)" in tool.description
        assert "workdir" in tool.description
    assert "Powershell" not in tool.description
    assert PowershellParams.model_fields["command"].description == "Shell command string to execute."


# ── Safety gates ──────────────────────────────────────────────────────────────


def test_hardline_blocked(session: Session) -> None:
    tool = _make_tool(session)
    result = tool._hardline_blocked("rm -rf /")
    assert isinstance(result, ToolError)
    assert "hardline" in result.message.lower()


def test_hardline_disabled_by_config(session: Session) -> None:
    # No platform monkeypatching: the hardline floor is platform-independent,
    # and forcing ``sys.platform`` breaks discovery (``shutil.which`` then takes
    # the Windows branch against a POSIX ``shutil._winapi``).
    tool = _make_tool(session)
    tool._hardline_enabled = False
    assert tool._hardline_blocked("rm -rf /") is None


def test_self_kill_blocked(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    tool = _make_tool(session)
    blocked = tool._self_kill_blocked(f"Stop-Process -Id {__import__('os').getpid()} -Force")
    assert isinstance(blocked, ToolError)
    assert "agent-process" in blocked.message.lower()


def test_self_kill_disabled_by_config(session: Session) -> None:
    tool = _make_tool(session)
    tool._self_kill_guard_enabled = False
    assert tool._self_kill_blocked("Stop-Process -Id 1") is None


@pytest.mark.asyncio
async def test_forbidden_command_blocked(session: Session) -> None:
    tool = _make_tool(session)
    tool._forbidden_keywords = ["invoke-webrequest"]
    params = PowershellParams(command="Invoke-WebRequest http://example.com")
    result = await tool(params)
    assert isinstance(result, ToolError)
    assert "not allowed" in result.message.lower()


# ── Pattern compilation ───────────────────────────────────────────────────────


def test_compile_pattern_valid(session: Session) -> None:
    tool = _make_tool(session)
    pattern = tool._compile_pattern("hello.*")
    assert pattern is not None and pattern.search("hello world")


def test_compile_pattern_invalid(session: Session) -> None:
    tool = _make_tool(session)
    result = tool._compile_pattern("([unclosed")
    assert isinstance(result, ToolError)


def test_compile_pattern_none(session: Session) -> None:
    tool = _make_tool(session)
    assert tool._compile_pattern(None) is None


# ── Live integration (pwsh available on the dev machine) ─────────────────────


@pytest.mark.asyncio
async def test_call_simple_command(session: Session) -> None:
    tool = _make_tool(session)
    result = await tool(PowershellParams(command='Write-Output "hello-pwsh"'))
    assert isinstance(result, ToolOk)
    assert "hello-pwsh" in result.output


@pytest.mark.asyncio
async def test_call_failing_command_reports_error(session: Session) -> None:
    from kimi_cli.soul.message import tool_result_to_message
    from types import SimpleNamespace

    tool = _make_tool(session)
    result = await tool(PowershellParams(command="exit 3"))
    assert isinstance(result, ToolError)
    assert result.is_error is True
    assert result.message == "Exit code: 3"
    assert result.brief == "Exit code 3"
    assert "exit_code:" not in result.output
    assert result.extras["exit_code"] == 3
    assert result.extras["self_bounded"] is True
    msg = tool_result_to_message(
        SimpleNamespace(return_value=result, tool_call_id="t1")
    )
    assert msg.extract_text("\n").endswith("Exit code: 3")


@pytest.mark.asyncio
async def test_call_empty_command_rejected_early(session: Session) -> None:
    tool = _make_tool(session)
    # Bypass param validation (which rejects empty commands earlier) to reach
    # the tool's own guard.
    params = PowershellParams.model_construct(command="")
    result = await tool(params)
    assert isinstance(result, ToolError)
    assert "No command specified" in result.message


@pytest.mark.asyncio
async def test_call_hardline_blocked_without_spawning(session: Session) -> None:
    tool = _make_tool(session)
    result = await tool(PowershellParams(command="rm -rf /"))
    assert isinstance(result, ToolError)
    assert "hardline" in result.message.lower()


@pytest.mark.asyncio
async def test_call_background_mode(session: Session) -> None:
    from kimi_cli.tools.background.utils import get_all_tasks, remove_task_id

    tool = _make_tool(session)
    result = await tool(
        PowershellParams(command='Write-Output "bg-hello"', mode="send")
    )
    assert isinstance(result, ToolOk)
    assert "task_id" in result.output
    # Clean up: find the task and stop it.
    tasks = get_all_tasks(session)
    for tid, stream in list(tasks.items()):
        await stream.stop()
        remove_task_id(session, tid)


@pytest.mark.asyncio
async def test_background_forbidden_command_blocked(session: Session) -> None:
    tool = _make_tool(session)
    tool._forbidden_keywords = ["write-output"]

    result = await tool(
        PowershellParams(command='Write-Output "must-not-run"', mode="send")
    )

    assert isinstance(result, ToolError)
    assert "not allowed" in result.message.lower()


@pytest.mark.asyncio
async def test_background_uses_ps5_transform(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    class FakeProcessTask:
        stream = None

        def __init__(
            self,
            executable: str,
            args: list[str],
            cwd: Any = None,
            env: Any = None,
            **kwargs: Any,
        ) -> None:
            captured["executable"] = executable
            captured["args"] = args
            captured["cwd"] = cwd
            captured.update(kwargs)

        async def start(self, session: Session, kind: str) -> str:
            return "pwsh_fake"

    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool.ProcessTask", FakeProcessTask
    )
    monkeypatch.setattr(
        "kimi_cli.tools.file.bash.pwsh_tool.pwsh_transform",
        lambda command: ("Transformed-Command", []),
    )
    tool = _make_tool(session)
    tool._pwsh_path = None
    tool._pwsh_fallback_path = "powershell-fake"
    tool._pwsh_bootstrap_done = True

    result = await tool(PowershellParams(command="Original-Command", mode="send"))

    assert isinstance(result, ToolOk)
    assert captured["executable"] == "powershell-fake"
    assert "Transformed-Command" in captured["args"][-1]


@pytest.mark.asyncio
async def test_background_set_location_is_honored(session: Session, tmp_path: Any) -> None:
    from kimi_cli.tools.background import TaskOutput, TaskOutputParams
    from kimi_cli.tools.background.utils import get_all_tasks, remove_task_id

    tool = _make_tool(session)
    escaped_path = str(tmp_path).replace("'", "''")
    started = await tool(
        PowershellParams(
            command=(
                f"Set-Location -LiteralPath '{escaped_path}'; "
                "Write-Output (Get-Location).Path"
            ),
            mode="send",
        )
    )
    assert isinstance(started, ToolOk)
    task_id = next(iter(get_all_tasks(session)))
    try:
        reader = TaskOutput(session)
        result = await reader(TaskOutputParams(job_id=task_id, wait=True, timeout=20))
        assert isinstance(result, ToolOk)
        assert str(tmp_path) in result.output
    finally:
        stream = get_all_tasks(session).get(task_id)
        if stream is not None:
            await stream.stop()
            await stream.wait(timeout=5)
            remove_task_id(session, task_id)


@pytest.mark.asyncio
async def test_background_pattern_wait_preserves_failure_and_output(session: Session) -> None:
    from kimi_cli.tools.background import TaskOutput, TaskOutputParams
    from kimi_cli.tools.background.utils import get_all_tasks

    tool = _make_tool(session)
    initial = await tool(
        PowershellParams(
            command='Write-Output "before-exit"; exit 3',
            mode="send",
            wait_for_pattern="never",
            timeout=20,
        )
    )

    assert isinstance(initial, ToolError)
    assert "exit_code: 3" in initial.output
    assert "before-exit" in initial.output

    task_id = next(iter(get_all_tasks(session)))
    reader = TaskOutput(session)
    final = await reader(TaskOutputParams(job_id=task_id, wait=True, timeout=20))
    assert isinstance(final, ToolError)
    assert "before-exit" in final.output

    history = await reader(TaskOutputParams(job_id=task_id))
    assert isinstance(history, ToolError)
    assert "before-exit" in history.output


@pytest.mark.asyncio
async def test_call_with_set_location(session: Session, tmp_path: Any) -> None:
    tool = _make_tool(session)
    escaped_path = str(tmp_path).replace("'", "''")
    result = await tool(
        PowershellParams(
            command=(
                f"Set-Location -LiteralPath '{escaped_path}'; "
                "Write-Output (Get-Location).Path"
            )
        )
    )
    assert isinstance(result, ToolOk)
    assert str(tmp_path) in result.output


@pytest.mark.asyncio
async def test_call_wait_for_pattern(session: Session) -> None:
    tool = _make_tool(session)
    result = await tool(
        PowershellParams(
            command='Write-Output "marker-line"',
            wait_for_pattern="marker",
            timeout=20,
        )
    )
    assert isinstance(result, ToolOk)
    assert "marker-line" in result.output


@pytest.mark.asyncio
async def test_call_invalid_wait_pattern(session: Session) -> None:
    tool = _make_tool(session)
    result = await tool(
        PowershellParams(command="Get-Date", wait_for_pattern="([bad")
    )
    assert isinstance(result, ToolError)
    assert "Invalid wait_for_pattern" in result.message


# ── Session continuation (_continue_session) ──────────────────────────────────


@pytest.mark.asyncio
async def test_continue_session_unknown_task_id(session: Session) -> None:
    tool = _make_tool(session)
    result = await tool(PowershellParams(command="Get-Date", task_id="no-such-task"))
    assert isinstance(result, ToolError)
    assert "not found" in result.message.lower()


@pytest.mark.asyncio
async def test_interactive_session_start_continue_exit(session: Session) -> None:
    import regex as re

    from kimi_cli.tools.background.utils import get_all_tasks, remove_task_id

    tool = _make_tool(session)
    started = await tool(PowershellParams(command="", mode="interactive"))
    assert isinstance(started, ToolOk)
    match = re.search(r"task_id: `([^`]+)`", started.message)
    assert match is not None
    task_id = match.group(1)

    try:
        continued = await tool(
            PowershellParams(
                command='Write-Output "from-interactive-session"',
                task_id=task_id,
                timeout=20,
            )
        )
        assert isinstance(continued, ToolOk)
        assert "from-interactive-session" in continued.output

        ended = await tool(PowershellParams(command="exit", task_id=task_id, timeout=20))
        assert isinstance(ended, ToolOk)
    finally:
        stream = get_all_tasks(session).get(task_id)
        if stream is not None:
            await stream.stop()
            remove_task_id(session, task_id)


@pytest.mark.asyncio
async def test_background_pattern_wait_ignores_output_inactivity(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    import kimi_cli.tools.background.utils as background_utils
    from kimi_cli.tools.background.utils import get_all_tasks, remove_task_id

    monkeypatch.setattr(background_utils, "DEFAULT_INACTIVITY_TIMEOUT", 0.1)
    tool = _make_tool(session)
    initial = await tool(
        PowershellParams(
            command='Start-Sleep -Milliseconds 800; Write-Output "quiet-done"',
            mode="send",
            wait_for_pattern="quiet-done",
            timeout=5,
        )
    )

    assert isinstance(initial, ToolOk)
    assert "quiet-done" in initial.output
    assert "wait_matched: true" in initial.output
    task_id = next(iter(get_all_tasks(session)))
    stream = get_all_tasks(session).get(task_id)
    if stream is not None:
        await stream.stop()
        await stream.wait(timeout=5)
        remove_task_id(session, task_id)
