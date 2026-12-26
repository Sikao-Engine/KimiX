"""Ctrl+C ends the interactive CLI, including work dispatched from /txt."""

from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from kimi_cli.tools import common
from kimix.cli_impl import args, commands, core, init, ipc, utils
from kimix.utils import _globals, config, prompting


@pytest.mark.parametrize(
    ("lines", "turns"),
    [
        pytest.param([KeyboardInterrupt()], 0, id="idle"),
        pytest.param(["/goal", KeyboardInterrupt()], 0, id="multiline"),
        pytest.param(["/init", "", KeyboardInterrupt()], 0, id="init"),
        pytest.param(["ordinary prompt"], 1, id="prompt"),
        pytest.param(["/txt", "/goal", "first", "/goal", "second", "/end"], 1, id="queued-goals"),
        pytest.param(["script.py"], 0, id="script"),
        pytest.param(["/code:script.py"], 0, id="code"),
        pytest.param(["/exit"], 0, id="exit"),
        pytest.param([EOFError()], 0, id="eof"),
    ],
)
def test_single_interrupt_exits_and_cleans_up(
    lines: list[str | BaseException],
    turns: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session = Mock(close=AsyncMock(), loop_stopped=False, _loop_stopped=False)
    session._cli.session.state = None
    monkeypatch.setattr(_globals, "_default_session", session)
    monkeypatch.setattr(_globals, "_default_role", object())
    monkeypatch.setattr(_globals, "_cli_sessions", {})
    monkeypatch.setattr(core.constants, "curr_dir", tmp_path)
    monkeypatch.setattr(init, "_DEFAULT_CONFIG_PATH", tmp_path / "default_config.json")
    monkeypatch.setattr(core, "_create_default_session", lambda _: session)
    monkeypatch.setattr(core, "_prewarm_provider_sdk", lambda: None)
    monkeypatch.setattr(core, "sync_all", Mock())
    monkeypatch.setattr(commands, "sync_all", Mock())
    monkeypatch.setattr(commands, "exec_ctx", {})
    monkeypatch.setattr(core, "exec_ctx", {})
    cleanup = Mock()
    monkeypatch.setattr(common, "cleanup_temp_folder", cleanup)
    (tmp_path / "script.py").write_text("raise KeyboardInterrupt\n", encoding="utf-8")

    # Raise inside the running provider turn, where an interrupt used to be
    # converted into a failed prompt and the next queued goal still ran.
    attempts = AsyncMock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(prompting, "_run_prompt_attempts", attempts)
    server = ipc.CLIIPCServer(tmp_path / ".kimix_cache", tmp_path)
    read = Mock(side_effect=[*lines, EOFError()])
    monkeypatch.setattr(server, "read_input", read)
    monkeypatch.setattr(core, "CLIIPCServer", lambda *_: server)

    core._client_cli()

    output = capsys.readouterr()
    assert output.out.count("bye!") == 1
    assert "prompt failed" not in output.out
    assert "Traceback" not in output.err
    assert attempts.await_count == turns
    assert read.call_count == len(lines)
    session.close.assert_awaited_once_with()
    assert session._cli.session.id in _globals._cli_sessions
    cleanup.assert_called_once_with()
    assert _globals._default_session is None
    assert _globals._default_role is None
    assert not _globals._cli_exit_on_interrupt.get()
    assert not server.busy
    assert not server.path.exists()
    assert utils._active_ipc_server is None
    assert not init._DEFAULT_CONFIG_PATH.exists()


def test_first_run_interrupt_does_not_start_a_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(args, "__file__", str(tmp_path / "cli_impl" / "args.py"))
    monkeypatch.setattr(args.base, "_default_provider", None)
    monkeypatch.setattr(args.sys, "stdin", Mock(isatty=lambda: True))
    monkeypatch.setattr(init, "_input", Mock(side_effect=KeyboardInterrupt))

    def setup():
        args._maybe_run_default_config_init(Mock(config=None))
        pytest.fail("setup continued after Ctrl+C")

    monkeypatch.setattr(core, "set_arg", setup)
    core._run_cli()
    assert capsys.readouterr().out.count("bye!") == 1


def test_connect_interrupt_says_goodbye_once(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(core, "discover_servers", lambda *a, **kw: [Mock(pid=42)])
    monkeypatch.setattr(core.sys, "stdin", Mock(isatty=lambda: True))
    monkeypatch.setattr(core, "_input", Mock(side_effect=KeyboardInterrupt))
    core._connect_cli("")
    assert capsys.readouterr().out.count("bye!") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("rotate", [True, False], ids=["next-api-key", "backup-provider"])
async def test_cli_interrupt_during_failover_stops_retries(
    monkeypatch: pytest.MonkeyPatch, rotate: bool
) -> None:
    attempts = AsyncMock(side_effect=[RuntimeError("primary down"), KeyboardInterrupt()])
    monkeypatch.setattr(prompting, "_run_prompt_attempts", attempts)
    monkeypatch.setattr(prompting, "_rotate_api_key_after_failure", AsyncMock(return_value=rotate))
    monkeypatch.setattr(prompting, "_get_active_provider_dict", lambda _: {"model": "primary"})
    monkeypatch.setattr(prompting, "_switch_session_provider", AsyncMock(return_value=True))
    monkeypatch.setattr(config, "get_backup_providers", lambda: [{"model": "backup"}])
    with _globals._cli_exit_on_interrupt.set(True), pytest.raises(KeyboardInterrupt):
        await prompting._run_single_prompt(
            Mock(_cancel_event=None), "hello", None, None, False, False
        )
    assert attempts.await_count == 2


@pytest.mark.asyncio
async def test_plan_reader_interrupt_reaches_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(utils, "_input", Mock(side_effect=KeyboardInterrupt))
    with _globals._cli_exit_on_interrupt.set(True), pytest.raises(KeyboardInterrupt):
        await prompting._ask_user("Implement the plan?")
