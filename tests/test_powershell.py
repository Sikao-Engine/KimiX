"""Tests for the PowerShell tool interactive mode and shared ProcessTask behavior."""

import asyncio
import os
import shutil
import subprocess
import sys
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from kimi_cli.session import Session

from kimi_agent_sdk import ToolError, ToolOk
from kimi_cli.tools.background.utils import TaskData, _pop_task_data
from kimi_cli.tools.common import ProcessTask, _rtk_binary_path
from kimi_cli.tools.file.bash import Powershell
from kimi_cli.tools.file.bash.pwsh_tool import _PWSH_CONSOLE_INIT, PowershellParams, find_pwsh


def _pwsh_is_available() -> bool:
    """Return True when a real PowerShell can run on this host.

    Host-capability probe (Windows only, mirroring the tool's platform gate):
    PowerShell 7 via ``find_pwsh`` or the Windows PowerShell fallback.  The
    probe deliberately ignores shell *selection* — with the default
    Git-Bash-first policy the tool is disabled whenever bash exists, but the
    integration tests below execute real pwsh directly and only need
    PowerShell itself to be installed.
    """
    if sys.platform != "win32":
        return False
    if find_pwsh() is not None:
        return True
    return (
        shutil.which("powershell.exe") is not None
        or shutil.which("powershell") is not None
    )


PWSH_AVAILABLE = _pwsh_is_available()


FAKE_PWSH = r"C:\pwsh\pwsh.exe"


def _force_pwsh_enabled() -> Any:
    """Make the Powershell tool constructible on any host, mocked tests only.

    ``Powershell.__init__`` raises ``SkipThisTool`` unless a real PowerShell
    executable is found (``find_pwsh`` for PowerShell 7, else the Windows
    PowerShell 5.1 fallback).  The unit tests below mock every real
    interaction (``ProcessTask``, subprocesses), so pointing ``find_pwsh`` at a
    fake path is enough to instantiate the tool deterministically.
    """
    return patch("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", return_value=FAKE_PWSH)


@pytest.fixture
def mock_session() -> MagicMock:
    session = MagicMock(spec=Session)
    session.custom_data = {}
    session.custom_config.get.return_value = {}
    return session


@pytest.fixture(autouse=True)
def cleanup_task_data(mock_session: MagicMock) -> Any:
    yield
    _pop_task_data(mock_session)


# ============================================================================
# PowershellParams validation
# ============================================================================


# ============================================================================
# Powershell.description — pwsh_tool.md guidance text
# ============================================================================


# ============================================================================
# Argument building
# ============================================================================

class TestPowershellArgumentBuilding:
    @pytest.fixture(autouse=True)
    def _pwsh_enabled(self) -> Any:
        with _force_pwsh_enabled():
            yield

    @pytest.fixture
    def mock_session(self) -> MagicMock:
        session = MagicMock(spec=Session)
        session.custom_data = {}
        session.custom_config.get.return_value = {}
        return session

    async def test_non_interactive_args(self, mock_session: MagicMock) -> None:
        with patch("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", return_value=r"C:\pwsh\pwsh.exe"):
            pwsh = Powershell(session=mock_session)

        with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
            mock_instance = MagicMock()
            mock_instance.start = MagicMock(return_value=asyncio.Future())
            mock_instance.start.return_value.set_result("pwsh-test-id")
            mock_instance.wait_with_monitor = MagicMock(return_value=asyncio.Future())
            mock_instance.wait_with_monitor.return_value.set_result((False, 0.0, False))
            mock_instance.thread_is_alive = MagicMock(return_value=asyncio.Future())
            mock_instance.thread_is_alive.return_value.set_result(False)
            mock_instance.stream = MagicMock()
            mock_instance.stream.pop_output = MagicMock(return_value=asyncio.Future())
            mock_instance.stream.pop_output.return_value.set_result("mock output")
            mock_instance.stream.success = MagicMock(return_value=asyncio.Future())
            mock_instance.stream.success.return_value.set_result(True)
            mock_instance.stream.exit_code = 0
            mock_instance.stream.process_elapsed = None
            mock_pt.return_value = mock_instance

            params = PowershellParams(cmd="Get-Location")
            result = await pwsh(params)

            assert isinstance(result, ToolOk)
            args = mock_pt.call_args
            assert "-NonI" in args[0][1]
            assert "-NoExit" not in args[0][1]
            assert "-Command" in args[0][1] or "-C" in args[0][1]
            assert isinstance(args[0][3], dict) and "PATH" in args[0][3]
            assert args.kwargs.get("append_newline", False) is False

    async def test_non_interactive_failure_reports_clean_exit_code(
        self, mock_session: MagicMock
    ) -> None:
        with patch(
            "kimi_cli.tools.file.bash.pwsh_tool.find_pwsh",
            return_value=r"C:\pwsh\pwsh.exe",
        ):
            pwsh = Powershell(session=mock_session)
        with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
            mock_instance = MagicMock()
            mock_instance.start = MagicMock(return_value=asyncio.Future())
            mock_instance.start.return_value.set_result("pwsh-fail-id")
            mock_instance.wait_with_monitor = MagicMock(return_value=asyncio.Future())
            mock_instance.wait_with_monitor.return_value.set_result((False, 0.0, False))
            mock_instance.thread_is_alive = MagicMock(return_value=asyncio.Future())
            mock_instance.thread_is_alive.return_value.set_result(False)
            mock_instance.stream = MagicMock()
            mock_instance.stream.pop_output = MagicMock(return_value=asyncio.Future())
            mock_instance.stream.pop_output.return_value.set_result(
                "Write-Error: Exception: boom"
            )
            mock_instance.stream.success = MagicMock(return_value=asyncio.Future())
            mock_instance.stream.success.return_value.set_result(False)
            mock_instance.stream.exit_code = 1
            mock_instance.stream.process_elapsed = None
            mock_pt.return_value = mock_instance
            result = await pwsh(PowershellParams(cmd='throw "boom"'))
        assert isinstance(result, ToolError)
        assert result.message == "Exit code: 1"
        assert result.brief == "Exit code 1"
        assert "Write-Error: Exception: boom" in result.output
        assert "exit_code:" not in result.output
        assert result.extras == {"exit_code": 1, "self_bounded": True}

    async def test_no_match_retains_expected_exit(self, mock_session: MagicMock) -> None:
        with (
            patch("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", return_value="pwsh"),
            patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask", return_value=AsyncMock()) as process,
        ):
            task = process.return_value
            task.start.return_value = "pwsh_search"
            task.wait_with_monitor.return_value = (False, 0.01, False)
            task.thread_is_alive.return_value = False
            task.stream.pop_output.return_value = ""
            task.stream.success.return_value = False
            task.stream.exit_code = 1
            task.stream.process_elapsed = None
            result = await Powershell(session=mock_session)(PowershellParams(cmd="rg missing file"))
        assert isinstance(result, ToolError)
        assert result.is_error is True
        assert result.message == "Exit code: 1"
        assert result.extras == {"exit_code": 1, "self_bounded": True}

    async def test_interactive_args_with_cmd(self, mock_session: MagicMock) -> None:
        with patch("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", return_value=r"C:\pwsh\pwsh.exe"):
            pwsh = Powershell(session=mock_session)

        with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
            mock_instance = MagicMock()
            mock_instance.start = MagicMock(return_value=asyncio.Future())
            mock_instance.start.return_value.set_result("pwsh-interactive-id")
            mock_pt.return_value = mock_instance

            params = PowershellParams(cmd="Read-Host 'Name'", mode="interactive")
            result = await pwsh(params)

            assert isinstance(result, ToolOk)
            args = mock_pt.call_args
            ps_args = args[0][1]
            assert "-NonI" not in ps_args
            assert "-NoExit" in ps_args
            assert "-Command" in ps_args or "-C" in ps_args
            assert any("Read-Host 'Name'" in arg for arg in ps_args)
            assert args.kwargs.get("append_newline") is True or args[0][4] is True

    async def test_interactive_args_without_cmd(self, mock_session: MagicMock) -> None:
        with patch("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", return_value=r"C:\pwsh\pwsh.exe"):
            pwsh = Powershell(session=mock_session)

        with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
            mock_instance = MagicMock()
            mock_instance.start = MagicMock(return_value=asyncio.Future())
            mock_instance.start.return_value.set_result("pwsh-interactive-id")
            mock_pt.return_value = mock_instance

            params = PowershellParams(cmd="", mode="interactive")
            result = await pwsh(params)

            assert isinstance(result, ToolOk)
            args = mock_pt.call_args
            ps_args = args[0][1]
            assert ps_args == ["-NoP", "-Exec", "Bypass", "-NoL", "-NoExit", "-Command", _PWSH_CONSOLE_INIT]

    async def test_interactive_returns_immediately(self, mock_session: MagicMock) -> None:
        with patch("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", return_value=r"C:\pwsh\pwsh.exe"):
            pwsh = Powershell(session=mock_session)

        with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
            mock_instance = MagicMock()
            mock_instance.start = MagicMock(return_value=asyncio.Future())
            mock_instance.start.return_value.set_result("task-123")
            mock_pt.return_value = mock_instance

            params = PowershellParams(cmd="", mode="interactive")
            result = await pwsh(params)

            assert isinstance(result, ToolOk)
            assert "task-123" in result.message
            assert "task_id" in result.message
            assert "job_output" in result.message
            mock_instance.wait.assert_not_called()


# ============================================================================
# ProcessTask newline appending
# ============================================================================

class TestProcessTaskAppendNewline:
    def test_appends_newline_when_enabled(self) -> None:
        task = ProcessTask("cmd.exe", ["/c", "echo hello"], append_newline=True)
        # Drive data through the internal queue by calling input on an unstarted task.
        # _input_function waits for the process ref; simulate a fake running process.
        fake_proc = MagicMock()
        fake_proc.stdin = MagicMock()
        fake_proc.returncode = None
        task._process_ref = fake_proc

        async def _send() -> bool:
            return await task._input_function("hello")

        assert asyncio.run(_send()) is True
        assert task._input_queue.get_nowait() == "hello\n"

    def test_no_append_when_disabled(self) -> None:
        task = ProcessTask("cmd.exe", ["/c", "echo hello"], append_newline=False)
        fake_proc = MagicMock()
        fake_proc.stdin = MagicMock()
        fake_proc.returncode = None
        task._process_ref = fake_proc

        async def _send() -> bool:
            return await task._input_function("hello")

        assert asyncio.run(_send()) is True
        assert task._input_queue.get_nowait() == "hello"

    def test_no_double_newline(self) -> None:
        task = ProcessTask("cmd.exe", ["/c", "echo hello"], append_newline=True)
        fake_proc = MagicMock()
        fake_proc.stdin = MagicMock()
        fake_proc.returncode = None
        task._process_ref = fake_proc

        async def _send() -> bool:
            return await task._input_function("hello\n")

        assert asyncio.run(_send()) is True
        assert task._input_queue.get_nowait() == "hello\n"


# ============================================================================
# Powershell session continuation / wait_for_pattern
# ============================================================================

class TestPowershellSessionContinuation:
    @pytest.fixture(autouse=True)
    def _pwsh_enabled(self) -> Any:
        with _force_pwsh_enabled():
            yield

    @pytest.fixture
    def pwsh_instance(self, mock_session: MagicMock) -> Powershell:
        with patch("kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", return_value=r"C:\pwsh\pwsh.exe"):
            return Powershell(session=mock_session)

    async def test_continue_nonexistent_task_lists_available(self, pwsh_instance: Powershell) -> None:
        from unittest.mock import AsyncMock

        data = TaskData()
        stream = AsyncMock()
        stream.is_started = AsyncMock(return_value=True)
        data.tasks = {"pwsh_alive": stream}
        pwsh_instance._session.custom_data["background_task_data"] = data

        result = await pwsh_instance(PowershellParams(cmd="Write-Host hi", task_id="missing"))
        assert isinstance(result, ToolError)
        assert "missing" in result.message
        assert "pwsh_alive" in result.message

    async def test_invalid_wait_for_pattern_returns_error(self, pwsh_instance: Powershell) -> None:
        result = await pwsh_instance(PowershellParams(cmd="Get-Date", wait_for_pattern="["))
        assert isinstance(result, ToolError)
        assert "Invalid wait_for_pattern" in result.message

    async def test_continue_session_sends_input_and_returns_block(self, pwsh_instance: Powershell) -> None:
        from unittest.mock import AsyncMock

        data = TaskData()
        stream = AsyncMock()
        stream.is_started = AsyncMock(return_value=True)
        stream.pop_output = AsyncMock(return_value="")
        stream.input = AsyncMock(return_value=True)
        stream.wait_for_output = AsyncMock(return_value=("hello output", True, 0.12))
        stream.thread_is_alive = AsyncMock(return_value=True)
        stream.success = AsyncMock(return_value=True)
        data.tasks = {"pwsh_42": stream}
        pwsh_instance._session.custom_data["background_task_data"] = data

        result = await pwsh_instance(
            PowershellParams(cmd="Write-Host hello", task_id="pwsh_42", wait_for_pattern="hello")
        )

        assert isinstance(result, ToolOk)
        assert "pwsh_42" in result.output
        assert "status: running" in result.output
        assert "wait_matched: true" in result.output
        stream.input.assert_awaited_once_with("Write-Host hello\n")


# ============================================================================
# Integration tests
# ============================================================================
@pytest.mark.skipif(
    not PWSH_AVAILABLE,
    reason="requires a real PowerShell",
)
class TestPwshExitCodeWrapper:
    """The one-shot wrapper must not report a failed last command as success.

    ``Write-Error`` / a failed cmdlet is a *non-terminating* error: it does not
    throw, and ``$LASTEXITCODE`` stays null.  The old wrapper ended with
    ``exit $LASTEXITCODE`` (``$null`` -> 0), so the tool reported success.
    """

    @staticmethod
    def _run(command: str) -> int:
        from kimi_cli.tools.file.bash.shell_common import (
            PWSH_ONESHOT_FLAGS,
            wrap_pwsh_command,
        )

        executable = (
            find_pwsh() or shutil.which("powershell.exe") or shutil.which("powershell")
        )
        proc = subprocess.run(
            [executable, *PWSH_ONESHOT_FLAGS, "-Command", wrap_pwsh_command(command)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        return proc.returncode

    def test_non_terminating_error_exits_nonzero(self) -> None:
        assert self._run('Write-Error "boom"') == 1

    def test_failed_cmdlet_exits_nonzero(self) -> None:
        assert self._run(r"Get-Item C:\kimi_no_such_path_xyz") == 1

    def test_error_then_success_is_zero(self) -> None:
        # PowerShell's documented -Command rule: the code follows the last
        # executed command, and that command succeeded.
        assert self._run('Write-Error "boom"; Write-Output done') == 0

    def test_native_exit_code_is_preserved(self) -> None:
        assert self._run("cmd /c exit 7") == 7


@pytest.mark.skipif(
    not PWSH_AVAILABLE,
    reason="PowerShell tool is not available on this platform",
)
class TestPowershellInteractiveIntegration:
    # No gate bypass is needed: the tool enables itself whenever a real
    # PowerShell executable (pwsh 7 or the 5.1 fallback) exists on the host.

    async def test_interactive_read_host(self, mock_session: MagicMock) -> None:
        pwsh = Powershell(session=mock_session)
        params = PowershellParams(cmd="Read-Host -Prompt 'Name'", mode="interactive")
        result = await pwsh(params)
        assert isinstance(result, ToolOk)
        task_id = result.message.split("`")[1]

        task_data = mock_session.custom_data.get("background_task_data")
        assert task_data is not None
        task = task_data.tasks.get(task_id)
        assert task is not None

        await task.input("Alice")
        # Poll for output with timeout instead of fixed sleep to handle CI/load variations
        output = ""
        for _ in range(20):
            await asyncio.sleep(0.1)
            output = await task.get_output()
            if "Alice" in output:
                break
        assert "Alice" in output, f"Expected 'Alice' in output, got: {output!r}"

        await task.input("exit")
        await task.wait(timeout=5)

    async def test_persistent_repl_session(self, mock_session: MagicMock) -> None:
        pwsh = Powershell(session=mock_session)
        params = PowershellParams(cmd="", mode="interactive")
        result = await pwsh(params)
        assert isinstance(result, ToolOk)
        task_id = result.message.split("`")[1]

        task_data = mock_session.custom_data.get("background_task_data")
        assert task_data is not None
        task = task_data.tasks.get(task_id)
        assert task is not None

        await task.input("Write-Output hello")
        # Poll for output with timeout instead of fixed sleep to handle CI/load variations
        output = ""
        for _ in range(20):
            await asyncio.sleep(0.1)
            output = await task.get_output()
            if "hello" in output:
                break
        assert "hello" in output, f"Expected 'hello' in output, got: {output!r}"

        await task.input("$x = 42")
        await asyncio.sleep(0.2)
        await task.input("Write-Output $x")
        # Poll for output
        output = ""
        for _ in range(20):
            await asyncio.sleep(0.1)
            output = await task.get_output()
            if "42" in output:
                break
        assert "42" in output, f"Expected '42' in output, got: {output!r}"

        await task.input("exit")
        await task.wait(timeout=5)

    async def test_non_interactive_unchanged(self, mock_session: MagicMock) -> None:
        pwsh = Powershell(session=mock_session)
        params = PowershellParams(cmd="Write-Output noninteractive")
        result = await pwsh(params)
        assert isinstance(result, ToolOk)
        assert "noninteractive" in result.output

    async def test_interactive_start_with_wait_for_pattern(self, mock_session: MagicMock) -> None:
        pwsh = Powershell(session=mock_session)
        params = PowershellParams(
            cmd="Write-Host hello", interactive=True, wait_for_pattern="hello", timeout=10
        )
        result = await pwsh(params)
        assert isinstance(result, ToolOk)
        assert "pwsh" in result.output
        assert "status:" in result.output
        assert "wait_matched: true" in result.output
        assert "hello" in result.output

        task_id = result.output.split("task_id: ", 1)[1].split("\n", 1)[0]
        exit_result = await pwsh(PowershellParams(cmd="exit", task_id=task_id, timeout=5))
        assert isinstance(exit_result, ToolOk)
        assert "status: completed" in exit_result.output


# ============================================================================
# RTK rewrite path
# ============================================================================

class TestPowershellRtkRewrite:
    @pytest.fixture(autouse=True)
    def _pwsh_enabled(self) -> Any:
        with _force_pwsh_enabled():
            yield

    @pytest.fixture
    def mock_session(self) -> MagicMock:
        session = MagicMock(spec=Session)
        session.custom_data = {}
        session.custom_config.get.return_value = {}
        return session

    async def test_pwsh_rtk_rewrite_is_disabled_by_default(
        self, mock_session: MagicMock
    ) -> None:
        """rtk command rewriting must be opt-in (``shell.rtk_rewrite``, default false)."""
        with patch(
            "kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", return_value=r"C:\pwsh\pwsh.exe"
        ):
            pwsh = Powershell(session=mock_session)
        assert pwsh._rtk_rewrite_enabled is False

    async def test_pwsh_rewrites_known_command_to_bare_rtk(
        self, mock_session: MagicMock
    ) -> None:
        _rtk_binary_path.cache_clear()
        with patch("kimi_cli.tools.common._rtk_available", return_value=True), patch(
            "kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", return_value=r"C:\pwsh\pwsh.exe"
        ):
            mock_session.custom_config.get.return_value = {
                "shell": {"rtk_rewrite": True}
            }
            pwsh = Powershell(session=mock_session)

            with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
                mock_instance = MagicMock()
                mock_instance.start = MagicMock(return_value=asyncio.Future())
                mock_instance.start.return_value.set_result("pwsh-rtk-id")
                mock_instance.wait = MagicMock(return_value=asyncio.Future())
                mock_instance.wait.return_value.set_result(None)
                mock_instance.wait_with_monitor = MagicMock(return_value=asyncio.Future())
                mock_instance.wait_with_monitor.return_value.set_result((False, 0.0, False))
                mock_instance.thread_is_alive = MagicMock(return_value=asyncio.Future())
                mock_instance.thread_is_alive.return_value.set_result(False)
                mock_instance.stream = MagicMock()
                mock_instance.stream.pop_output = MagicMock(return_value=asyncio.Future())
                mock_instance.stream.pop_output.return_value.set_result("mock output")
                mock_instance.stream.success = MagicMock(return_value=asyncio.Future())
                mock_instance.stream.success.return_value.set_result(True)
                mock_instance.stream.exit_code = 0
                mock_instance.stream.process_elapsed = None
                mock_pt.return_value = mock_instance

                params = PowershellParams(cmd="git status")
                result = await pwsh(params)

                assert isinstance(result, ToolOk)
                args = mock_pt.call_args
                assert "& rtk git status" in args[0][1][-1]
                # S-A clean return: message is empty and output is plain combined text.
                assert result.message == ""
                assert result.output == "mock output"

    async def test_pwsh_compound_command_skips_rtk_for_safety(
        self, mock_session: MagicMock
    ) -> None:
        # Multi-segment commands are NOT rtk-wrapped: rtk cannot guarantee
        # newline-terminated output, so wrapping a segment followed by more
        # output glues lines together and misleads the model.  The command
        # must reach pwsh unchanged.
        _rtk_binary_path.cache_clear()
        with patch("kimi_cli.tools.common._rtk_available", return_value=True), patch(
            "kimi_cli.tools.file.bash.pwsh_tool.find_pwsh", return_value=r"C:\pwsh\pwsh.exe"
        ):
            pwsh = Powershell(session=mock_session)

            with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
                mock_instance = MagicMock()
                mock_instance.start = MagicMock(return_value=asyncio.Future())
                mock_instance.start.return_value.set_result("pwsh-rtk-id")
                mock_instance.wait = MagicMock(return_value=asyncio.Future())
                mock_instance.wait.return_value.set_result(None)
                mock_instance.wait_with_monitor = MagicMock(return_value=asyncio.Future())
                mock_instance.wait_with_monitor.return_value.set_result((False, 0.0, False))
                mock_instance.thread_is_alive = MagicMock(return_value=asyncio.Future())
                mock_instance.thread_is_alive.return_value.set_result(False)
                mock_instance.stream = MagicMock()
                mock_instance.stream.pop_output = MagicMock(return_value=asyncio.Future())
                mock_instance.stream.pop_output.return_value.set_result("mock output")
                mock_instance.stream.success = MagicMock(return_value=asyncio.Future())
                mock_instance.stream.success.return_value.set_result(True)
                mock_instance.stream.exit_code = 0
                mock_instance.stream.process_elapsed = None
                mock_pt.return_value = mock_instance

                params = PowershellParams(cmd="git status; cargo test")
                result = await pwsh(params)

                assert isinstance(result, ToolOk)
                args = mock_pt.call_args
                # Not rewritten: the compound command reaches pwsh unchanged.
                assert "& rtk git status; & rtk cargo test" not in args[0][1][-1]
                assert "rtk" not in result.message


# ============================================================================
# Shell enhancement wiring: hardline floor + cwd/workdir (WP1/WP2)
# ============================================================================

class TestPowershellSafetyWiring:
    @pytest.fixture(autouse=True)
    def _pwsh_enabled(self) -> Any:
        with _force_pwsh_enabled():
            yield

    @pytest.fixture
    def pwsh_instance(self, mock_session: MagicMock) -> Powershell:
        with patch(
            "kimi_cli.tools.file.bash.pwsh_tool.find_pwsh",
            return_value=r"C:\pwsh\pwsh.exe",
        ):
            return Powershell(session=mock_session)

    def test_removed_params_are_not_exposed(self) -> None:
        """PR-E S-A exposes only command/workdir/timeout; compat keys stay accepted."""
        schema = PowershellParams.model_json_schema()
        props = schema["properties"]
        assert set(props) == {"command", "workdir", "timeout"}
        assert schema["required"] == ["command"]
        for gone in (
            "cwd",
            "deduplicate_output",
            "token_kill",
            "description",
            "sandbox_permissions",
            "justification",
            "run_in_background",
            "mode",
            "task_id",
            "wait_for_pattern",
            "max_lines",
        ):
            assert gone not in props, f"{gone} must not be advertised in PowershellParams"
        # Hidden compat params still validate and normalize.
        assert PowershellParams(command="x", run_in_background=True).mode == "send"
        assert PowershellParams(command="x", mode="send").mode == "send"

    async def test_process_task_uses_session_workdir_by_default(self, pwsh_instance: Powershell) -> None:
        """Default workdir resolves to the session working directory (never None cwd)."""
        mock_instance = MagicMock()
        mock_instance.start = AsyncMock(return_value="pwsh-cwd-id")
        mock_instance.wait_with_monitor = AsyncMock(return_value=(False, 0.0, False))
        mock_instance.thread_is_alive = AsyncMock(return_value=False)
        mock_instance.stream = MagicMock()
        mock_instance.stream.pop_output = AsyncMock(return_value="")
        mock_instance.stream.success = AsyncMock(return_value=True)
        mock_instance.stream.exit_code = 0
        mock_instance.stream.process_elapsed = None
        with patch(
            "kimi_cli.tools.file.bash.pwsh_tool.ProcessTask",
            return_value=mock_instance,
        ) as mock_pt:
            result = await pwsh_instance(PowershellParams(cmd="Get-Location"))
        assert isinstance(result, ToolOk)
        assert mock_pt.call_args.args[2] == os.getcwd()

    async def test_hardline_blocked_before_process_task(
        self, pwsh_instance: Powershell
    ) -> None:
        with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
            result = await pwsh_instance(PowershellParams(cmd="rm -rf /"))
        assert isinstance(result, ToolError)
        assert result.brief == "Blocked (hardline)"
        assert "hardline" in result.message
        mock_pt.assert_not_called()

    async def test_hardline_obfuscated_blocked(self, pwsh_instance: Powershell) -> None:
        with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
            result = await pwsh_instance(PowershellParams(cmd="Rm -Rf /"))
        assert isinstance(result, ToolError)
        assert result.brief == "Blocked (hardline)"
        mock_pt.assert_not_called()

    async def test_self_kill_guard_blocks_own_pid(
        self, pwsh_instance: Powershell
    ) -> None:
        with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
            result = await pwsh_instance(
                PowershellParams(cmd=f"Stop-Process -Id {os.getpid()}")
            )
        assert isinstance(result, ToolError)
        assert result.brief == "Blocked (agent-process guard)"
        assert str(os.getpid()) in result.message
        mock_pt.assert_not_called()

    async def test_self_kill_guard_blocks_own_image_name(
        self, pwsh_instance: Powershell
    ) -> None:
        stem = os.path.splitext(os.path.basename(sys.executable))[0]
        with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
            result = await pwsh_instance(
                PowershellParams(cmd=f"Stop-Process -Name {stem}")
            )
        assert isinstance(result, ToolError)
        assert result.brief == "Blocked (agent-process guard)"
        mock_pt.assert_not_called()

    async def test_self_kill_guard_blocks_foreach_loop_pid_target(
        self, pwsh_instance: Powershell
    ) -> None:
        # PID reached only through a PowerShell ``foreach`` loop variable.
        cmd = f"foreach ($pid in {os.getpid()},99999) {{ Stop-Process -Id $pid }}"
        with patch("kimi_cli.tools.file.bash.pwsh_tool.ProcessTask") as mock_pt:
            result = await pwsh_instance(PowershellParams(cmd=cmd))
        assert isinstance(result, ToolError)
        assert result.brief == "Blocked (agent-process guard)"
        assert str(os.getpid()) in result.message
        mock_pt.assert_not_called()

    async def test_self_kill_guard_skipped_when_config_disabled(
        self, mock_session: MagicMock
    ) -> None:
        mock_session.custom_config.get.return_value = {"shell": {"self_kill_guard": False}}
        with patch(
            "kimi_cli.tools.file.bash.pwsh_tool.find_pwsh",
            return_value=r"C:\pwsh\pwsh.exe",
        ):
            pwsh = Powershell(session=mock_session)
        mock_instance = MagicMock()
        mock_instance.start = AsyncMock(return_value="pwsh-selfkill-id")
        mock_instance.wait_with_monitor = AsyncMock(return_value=(False, 0.0, False))
        mock_instance.thread_is_alive = AsyncMock(return_value=False)
        mock_instance.stream = MagicMock()
        mock_instance.stream.pop_output = AsyncMock(return_value="")
        mock_instance.stream.success = AsyncMock(return_value=True)
        mock_instance.stream.exit_code = 0
        mock_instance.stream.process_elapsed = None
        with patch(
            "kimi_cli.tools.file.bash.pwsh_tool.ProcessTask",
            return_value=mock_instance,
        ) as mock_pt:
            result = await pwsh(
                PowershellParams(cmd=f"Stop-Process -Id {os.getpid()}")
            )
        assert isinstance(result, ToolOk)
        mock_pt.assert_called_once()
