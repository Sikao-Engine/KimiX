"""Tests for first-process-start PowerShell 7 local install and compatible layer.

Covers the ``pwsh`` tool contract on Windows when the user has not installed
PowerShell 7 yet:

1. Install logic lives in ``install.py`` and is invoked via
   ``install.py --install-powershell-local`` (no download logic in the tool).
2. On the first pwsh process start, consent is requested and PowerShell 7 is
   downloaded/installed into the local shared bin directory.
3. If the user refuses (or local install fails), a warning is emitted and
   commands go through the PowerShell 5.1 compatibility layer (``powershell.exe``
   with PS7 syntax downgraded via ``pwsh_transform``).

Every test replaces network/subprocess boundaries with fakes; no real download
or PowerShell 5.1 process is spawned.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from kimi_cli.soul.approval import ApprovalResult
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.file.bash import pwsh_tool, shell_common
from kimi_cli.tools.file.bash.pwsh_tool import (
    Powershell,
    PowershellParams,
    find_pwsh,
)
from kosong.tooling import ToolError, ToolOk

PS51_PATH = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
PS7_CMD = "$ok = $true ? 1 : 0; Write-Output $ok"


@pytest.fixture(autouse=True)
def _clean_pwsh_bootstrap(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("KIMI_SHARE_DIR", str(tmp_path / "share"))
    for name in ("KIMIX_PWSH_AUTO_INSTALL", "KIMIX_INSTALL_PY", "KIMIX_PWSH_INSTALL_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    pwsh_tool._clear_find_pwsh_cache()
    pwsh_tool._reset_pwsh_bootstrap_state()
    yield
    pwsh_tool._clear_find_pwsh_cache()
    pwsh_tool._reset_pwsh_bootstrap_state()


@pytest.fixture
def win32_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pwsh_tool.sys, "platform", "win32")
    monkeypatch.setattr("kimi_cli.tools.file.bash.bash_tool._configured_shell", lambda: None)


def _make_session(tmp_path: Path, custom_config: dict[str, Any] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        work_dir=tmp_path,
        custom_config=custom_config if custom_config is not None else {"config_json": {}},
        custom_data={},
    )


def _make_runtime(approval: Any = None, *, allow_fallback: bool = False, default_shell: Any = None) -> SimpleNamespace:
    return SimpleNamespace(
        approval=approval,
        config=SimpleNamespace(
            loop_control=SimpleNamespace(
                default_shell=default_shell,
                allow_windows_powershell_fallback=allow_fallback,
                non_interactive=False,
            )
        ),
    )


class _FakeStream:
    def __init__(self, output: str = "ok", exit_code: int = 0) -> None:
        self._output = output
        self.exit_code = exit_code
        self.format_output = None
        self.process_elapsed = 0.01
        self.inputs: list[str] = []

    async def pop_output(self) -> str:
        out, self._output = self._output, ""
        return out

    async def get_output(self) -> str:
        return self._output

    async def success(self) -> bool:
        return self.exit_code == 0

    async def input(self, text: str) -> bool:
        self.inputs.append(text)
        return True

    async def thread_is_alive(self) -> bool:
        return False

    async def wait_for_output(self, **_kwargs: Any) -> tuple[str, bool, float]:
        out = await self.pop_output()
        return out, True, 0.01


def _install_fake_process_task(monkeypatch: pytest.MonkeyPatch, captured: list[dict[str, Any]], output: str = "ok") -> None:
    class FakeProcessTask:
        def __init__(self, executable: str, args: list[str], cwd: Any = None, env: Any = None, **kwargs: Any) -> None:
            self.stream = _FakeStream(output=output, exit_code=0)
            captured.append({"executable": executable, "args": list(args), "cwd": cwd, "env": env, "kw": kwargs, "task": self})

        async def start(self, session: Any, kind: str) -> str:
            return f"fake_{len(captured)}"

        async def wait_with_monitor(self, timeout: float) -> tuple[bool, float, bool]:
            return True, 0.01, False

        async def thread_is_alive(self) -> bool:
            return False

    monkeypatch.setattr(pwsh_tool, "ProcessTask", FakeProcessTask)


def _patch_tool_call_context(monkeypatch: pytest.MonkeyPatch) -> None:
    import kimi_cli.soul.toolset as toolset_mod

    fake_call = SimpleNamespace(id="tc_pwsh_1", function=SimpleNamespace(name="pwsh"))
    monkeypatch.setattr(toolset_mod, "get_current_tool_call_or_none", lambda: fake_call)


# ---------------------------------------------------------------------------
# Discovery & locating install.py
# ---------------------------------------------------------------------------


def test_local_pwsh_candidate_path_uses_kimi_share_dir(win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KIMI_SHARE_DIR", str(tmp_path / "myshare"))
    assert pwsh_tool._local_pwsh_candidate_path() == tmp_path / "myshare" / "bin" / "pwsh.exe"


def test_find_pwsh_discovers_local_shared_bin_pwsh(win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KIMI_SHARE_DIR", str(tmp_path / "share"))
    local_pwsh = pwsh_tool._local_pwsh_candidate_path()
    local_pwsh.parent.mkdir(parents=True, exist_ok=True)
    local_pwsh.write_bytes(b"MZ fake")

    monkeypatch.setattr(pwsh_tool, "_where_candidates", lambda _name: [])
    monkeypatch.setattr(pwsh_tool, "_common_fixed_pwsh_paths", list)
    monkeypatch.setattr(pwsh_tool.shutil, "which", lambda *_a, **_k: None)
    monkeypatch.setattr(pwsh_tool, "_pwsh_major_version", lambda p: 7 if p == str(local_pwsh) else None)

    assert find_pwsh() == str(local_pwsh)


def test_locate_install_py_finds_repo_script() -> None:
    found = pwsh_tool._locate_install_py()
    assert found is not None
    assert found.name == "install.py"
    assert pwsh_tool._looks_like_kimix_install_py(found) is True


def test_locate_install_py_honors_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom = tmp_path / "install.py"
    custom.write_text("def install_powershell_local(:\n", encoding="utf-8")
    monkeypatch.setenv("KIMIX_INSTALL_PY", str(custom))
    # Explicit env override is trusted as a path when it exists.
    assert pwsh_tool._locate_install_py() == custom


# ---------------------------------------------------------------------------
# Subprocess runner for install.py --install-powershell-local
# ---------------------------------------------------------------------------


def test_install_helper_invokes_install_py_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_pwsh = tmp_path / "bin" / "pwsh.exe"
    fake_pwsh.parent.mkdir(parents=True)
    fake_pwsh.write_bytes(b"MZ")
    monkeypatch.setattr(pwsh_tool, "_locate_install_py", lambda: tmp_path / "install.py")
    (tmp_path / "install.py").write_text("# install.py", encoding="utf-8")

    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout=f"ok\nPWSH_PATH={fake_pwsh}\n", stderr="")

    monkeypatch.setattr(pwsh_tool.subprocess, "run", fake_run)
    assert pwsh_tool._install_pwsh_local_via_install_py() == str(fake_pwsh)
    cmd, kwargs = calls[0]
    assert cmd[1:] == [str(tmp_path / "install.py"), "--install-powershell-local"]
    assert cmd[0] == sys.executable
    assert kwargs["stdin"] == subprocess.DEVNULL
    assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
    assert kwargs["cwd"] == str(tmp_path)


@pytest.mark.parametrize(
    "outcome",
    [
        subprocess.CompletedProcess(args=["x"], returncode=1, stdout="", stderr="boom"),
        subprocess.CompletedProcess(args=["x"], returncode=0, stdout="no marker line\n", stderr=""),
        subprocess.TimeoutExpired(cmd=["x"], timeout=1),
        OSError("cannot spawn python"),
    ],
)
def test_install_helper_returns_none_on_subprocess_failure(monkeypatch: pytest.MonkeyPatch, outcome: Any) -> None:
    monkeypatch.setattr(pwsh_tool, "_locate_install_py", lambda: Path(__file__).resolve().parent.parent / "install.py")

    def fake_run(*_a: Any, **_k: Any) -> Any:
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(pwsh_tool.subprocess, "run", fake_run)
    assert pwsh_tool._install_pwsh_local_via_install_py() is None


# ---------------------------------------------------------------------------
# First process start: install path
# ---------------------------------------------------------------------------


async def test_first_start_installs_locally_via_install_py_and_runs_ps7(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_pwsh = tmp_path / "share" / "bin" / "pwsh.exe"
    fake_pwsh.parent.mkdir(parents=True)
    fake_pwsh.write_bytes(b"MZ fake")
    state = {"installed": False}

    def fake_find_pwsh() -> str | None:
        return str(fake_pwsh) if state["installed"] else None

    monkeypatch.setattr(pwsh_tool, "find_pwsh", fake_find_pwsh)
    install_calls: list[int] = []

    def fake_install() -> str | None:
        install_calls.append(1)
        time.sleep(0.05)
        state["installed"] = True
        return str(fake_pwsh)

    monkeypatch.setattr(pwsh_tool, "_install_pwsh_local_via_install_py", fake_install)

    approval = SimpleNamespace(request=AsyncMock(return_value=ApprovalResult(True)), is_auto_approve=lambda: False)
    _patch_tool_call_context(monkeypatch)
    captured: list[dict[str, Any]] = []
    _install_fake_process_task(monkeypatch, captured)

    session = _make_session(tmp_path)
    tool = Powershell(session, _make_runtime(approval))  # type: ignore[arg-type]
    assert tool._pwsh_path is None  # not installed yet at load time

    # Two concurrent first calls share a single install run.
    t2 = Powershell(session, _make_runtime(approval))  # type: ignore[arg-type]
    res1, res2 = await asyncio.gather(
        tool(PowershellParams(command=PS7_CMD)),
        t2(PowershellParams(command=PS7_CMD)),
    )
    assert isinstance(res1, ToolOk) and isinstance(res2, ToolOk)
    assert install_calls == [1]
    assert approval.request.await_count == 1
    assert approval.request.await_args.args[1] == "pwsh:install_powershell"
    assert all(c["executable"] == str(fake_pwsh) for c in captured)
    # PS7 syntax is NOT transformed when pwsh 7 runs.
    assert all("? 1 : 0" in c["args"][-1] for c in captured)

    # Subsequent call keeps using pwsh without prompting or reinstalling.
    res3 = await tool(PowershellParams(command=PS7_CMD))
    assert isinstance(res3, ToolOk)
    assert install_calls == [1]
    assert approval.request.await_count == 1


async def test_first_start_uses_reported_pwsh_path_when_find_pwsh_lags(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_pwsh = tmp_path / "share" / "bin" / "pwsh.exe"
    fake_pwsh.parent.mkdir(parents=True)
    fake_pwsh.write_bytes(b"MZ fake")
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    monkeypatch.setattr(pwsh_tool, "_install_pwsh_local_via_install_py", lambda: str(fake_pwsh))
    monkeypatch.setattr(pwsh_tool, "_pwsh_major_version", lambda p: 7 if p == str(fake_pwsh) else None)

    approval = SimpleNamespace(request=AsyncMock(return_value=ApprovalResult(True)), is_auto_approve=lambda: False)
    _patch_tool_call_context(monkeypatch)
    captured: list[dict[str, Any]] = []
    _install_fake_process_task(monkeypatch, captured)

    tool = Powershell(_make_session(tmp_path), _make_runtime(approval))  # type: ignore[arg-type]
    res = await tool(PowershellParams(command=PS7_CMD))
    assert isinstance(res, ToolOk)
    assert captured[0]["executable"] == str(fake_pwsh)
    assert "? 1 : 0" in captured[0]["args"][-1]


# ---------------------------------------------------------------------------
# Refusal / failure -> compatible layer (PowerShell 5.1 + pwsh_transform)
# ---------------------------------------------------------------------------


async def test_user_refusal_warns_and_goes_through_compat_layer_once(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    monkeypatch.setattr(shell_common, "find_powershell_fallback", lambda: PS51_PATH)
    monkeypatch.setattr(
        pwsh_tool,
        "_install_pwsh_local_via_install_py",
        lambda: pytest.fail("install must not run after user refusal"),
    )

    approval = SimpleNamespace(
        request=AsyncMock(return_value=ApprovalResult(False, "prefer not to install")),
        is_auto_approve=lambda: False,
    )
    _patch_tool_call_context(monkeypatch)
    captured: list[dict[str, Any]] = []
    _install_fake_process_task(monkeypatch, captured)

    tool = Powershell(_make_session(tmp_path), _make_runtime(approval))  # type: ignore[arg-type]
    res = await tool(PowershellParams(command=PS7_CMD))

    assert isinstance(res, ToolOk)
    err = capsys.readouterr().err
    assert "WARNING:" in err and "compatibility layer" in err and "5.1" in err
    assert "compatibility layer" in res.output  # [note] surfaced to model/user too
    assert captured[0]["executable"] == PS51_PATH
    assert "$ok = if ($true) { 1 } else { 0 }" in captured[0]["args"][-1]
    assert "? 1 : 0" not in captured[0]["args"][-1]

    # A second call in the same process does not prompt again.
    res2 = await tool(PowershellParams(command=PS7_CMD))
    assert isinstance(res2, ToolOk)
    assert approval.request.await_count == 1
    assert "compatibility layer" not in capsys.readouterr().err  # warned once per process
    assert captured[1]["executable"] == PS51_PATH


async def test_refusal_decision_shared_across_tool_instances(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    monkeypatch.setattr(shell_common, "find_powershell_fallback", lambda: PS51_PATH)
    approval = SimpleNamespace(
        request=AsyncMock(return_value=ApprovalResult(False)),
        is_auto_approve=lambda: False,
    )
    _patch_tool_call_context(monkeypatch)
    captured: list[dict[str, Any]] = []
    _install_fake_process_task(monkeypatch, captured)

    session = _make_session(tmp_path)
    t1 = Powershell(session, _make_runtime(approval))  # type: ignore[arg-type]
    t2 = Powershell(session, _make_runtime(approval))  # type: ignore[arg-type]
    r1, r2 = await asyncio.gather(
        t1(PowershellParams(command="Get-Date")),
        t2(PowershellParams(command="Get-Date")),
    )
    assert isinstance(r1, ToolOk) and isinstance(r2, ToolOk)
    assert approval.request.await_count == 1
    assert all(c["executable"] == PS51_PATH for c in captured)


async def test_install_failure_warns_and_uses_compat_layer(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    monkeypatch.setattr(shell_common, "find_powershell_fallback", lambda: PS51_PATH)
    monkeypatch.setattr(pwsh_tool, "_install_pwsh_local_via_install_py", lambda: None)
    approval = SimpleNamespace(request=AsyncMock(return_value=ApprovalResult(True)), is_auto_approve=lambda: False)
    _patch_tool_call_context(monkeypatch)
    captured: list[dict[str, Any]] = []
    _install_fake_process_task(monkeypatch, captured)

    tool = Powershell(_make_session(tmp_path), _make_runtime(approval))  # type: ignore[arg-type]
    res = await tool(PowershellParams(command="Write-Output hi && Write-Output bye"))
    assert isinstance(res, ToolOk)
    assert "could not be installed locally" in capsys.readouterr().err
    assert "compatibility layer" in res.output
    assert captured[0]["executable"] == PS51_PATH
    assert "if ($?)" in captured[0]["args"][-1]


async def test_no_pwsh_and_no_powershell_fallback_returns_tool_error(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    monkeypatch.setattr(shell_common, "find_powershell_fallback", lambda: None)
    approval = SimpleNamespace(request=AsyncMock(return_value=ApprovalResult(False)), is_auto_approve=lambda: False)
    _patch_tool_call_context(monkeypatch)

    tool = Powershell(_make_session(tmp_path), _make_runtime(approval))  # type: ignore[arg-type]
    res = await tool(PowershellParams(command="Get-Date"))
    assert isinstance(res, ToolError)
    assert res.brief == "PowerShell unavailable"


async def test_background_mode_refusal_uses_compat_layer_and_carries_warning(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    monkeypatch.setattr(shell_common, "find_powershell_fallback", lambda: PS51_PATH)
    approval = SimpleNamespace(request=AsyncMock(return_value=ApprovalResult(False)), is_auto_approve=lambda: False)
    _patch_tool_call_context(monkeypatch)
    captured: list[dict[str, Any]] = []
    _install_fake_process_task(monkeypatch, captured)

    tool = Powershell(_make_session(tmp_path), _make_runtime(approval))  # type: ignore[arg-type]
    res = await tool(PowershellParams(command=PS7_CMD, mode="send"))
    assert isinstance(res, ToolOk)
    assert captured[0]["executable"] == PS51_PATH
    assert "$ok = if ($true)" in captured[0]["args"][-1]
    assert "compatibility layer" in res.message


async def test_allow_fallback_flag_skips_install_prompt(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    monkeypatch.setattr(shell_common, "find_powershell_fallback", lambda: PS51_PATH)
    monkeypatch.setattr(
        pwsh_tool,
        "_install_pwsh_local_via_install_py",
        lambda: pytest.fail("allow_windows_powershell_fallback=True opts into compatible layer directly"),
    )
    approval = SimpleNamespace(request=AsyncMock(), is_auto_approve=lambda: False)
    captured: list[dict[str, Any]] = []
    _install_fake_process_task(monkeypatch, captured)

    tool = Powershell(_make_session(tmp_path), _make_runtime(approval, allow_fallback=True))  # type: ignore[arg-type]
    assert tool._pwsh_bootstrap_done is True
    assert "falling back to Windows PowerShell 5.1" in capsys.readouterr().err

    res = await tool(PowershellParams(command=PS7_CMD))
    assert isinstance(res, ToolOk)
    approval.request.assert_not_awaited()
    assert captured[0]["executable"] == PS51_PATH
    assert "$ok = if ($true)" in captured[0]["args"][-1]


@pytest.mark.parametrize("mode", ["env", "shell_config"])
async def test_auto_install_disabled_goes_through_compat_layer_with_warning(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    monkeypatch.setattr(shell_common, "find_powershell_fallback", lambda: PS51_PATH)
    custom_config = {"config_json": {}}
    if mode == "env":
        monkeypatch.setenv("KIMIX_PWSH_AUTO_INSTALL", "0")
    else:
        custom_config = {"config_json": {"shell": {"auto_install_pwsh": False}}}

    approval = SimpleNamespace(request=AsyncMock(), is_auto_approve=lambda: False)
    captured: list[dict[str, Any]] = []
    _install_fake_process_task(monkeypatch, captured)

    tool = Powershell(_make_session(tmp_path, custom_config), _make_runtime(approval))  # type: ignore[arg-type]
    res = await tool(PowershellParams(command=PS7_CMD))
    assert isinstance(res, ToolOk)
    approval.request.assert_not_awaited()
    assert "compatibility layer" in capsys.readouterr().err
    assert captured[0]["executable"] == PS51_PATH


async def test_hardline_blocked_command_does_not_prompt_or_install(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    approval = SimpleNamespace(request=AsyncMock(), is_auto_approve=lambda: False)
    monkeypatch.setattr(
        pwsh_tool,
        "_install_pwsh_local_via_install_py",
        lambda: pytest.fail("blocked command must not trigger install"),
    )

    tool = Powershell(_make_session(tmp_path), _make_runtime(approval))  # type: ignore[arg-type]
    res = await tool(PowershellParams(command="rm -rf /"))
    assert isinstance(res, ToolError)
    approval.request.assert_not_awaited()


async def test_noninteractive_config_defaults_to_local_install_without_approval(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_pwsh = tmp_path / "share" / "bin" / "pwsh.exe"
    fake_pwsh.parent.mkdir(parents=True)
    fake_pwsh.write_bytes(b"MZ fake")
    state = {"installed": False}

    def fake_find_pwsh() -> str | None:
        return str(fake_pwsh) if state["installed"] else None

    def fake_install() -> str | None:
        state["installed"] = True
        return str(fake_pwsh)

    monkeypatch.setattr(pwsh_tool, "find_pwsh", fake_find_pwsh)
    monkeypatch.setattr(pwsh_tool, "_install_pwsh_local_via_install_py", fake_install)
    approval = SimpleNamespace(request=AsyncMock(), is_auto_approve=lambda: False)
    _patch_tool_call_context(monkeypatch)
    captured: list[dict[str, Any]] = []
    _install_fake_process_task(monkeypatch, captured)

    runtime = _make_runtime(approval)
    runtime.config.loop_control.non_interactive = True  # type: ignore[attr-defined]
    tool = Powershell(_make_session(tmp_path), runtime)  # type: ignore[arg-type]
    res = await tool(PowershellParams(command="Get-Date"))
    assert isinstance(res, ToolOk)
    approval.request.assert_not_awaited()
    assert captured[0]["executable"] == str(fake_pwsh)


async def test_stdin_tty_prompt_refusal_uses_compat_layer(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    monkeypatch.setattr(shell_common, "find_powershell_fallback", lambda: PS51_PATH)

    class FakeTty:
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(pwsh_tool.sys, "stdin", FakeTty())
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    captured: list[dict[str, Any]] = []
    _install_fake_process_task(monkeypatch, captured)

    # runtime=None -> no Approval service -> falls back to stdin prompt.
    tool = Powershell(_make_session(tmp_path), None)  # type: ignore[arg-type]
    res = await tool(PowershellParams(command=PS7_CMD))
    assert isinstance(res, ToolOk)
    assert captured[0]["executable"] == PS51_PATH
    assert "compatibility layer" in res.output


def test_windows_missing_pwsh_with_bash_preference_skips_tool(
    win32_host: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
    with pytest.raises(SkipThisTool):
        Powershell(_make_session(tmp_path), _make_runtime(None, default_shell="bash"))  # type: ignore[arg-type]
