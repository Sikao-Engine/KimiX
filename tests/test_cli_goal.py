"""The /goal command owns one multiline block in the current session."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from kimi_cli.config import cli_goal_mode, verification_enabled

from kimix.cli_impl import commands, constants, utils
from kimix.utils import prompting


@pytest.fixture
def submit(monkeypatch: pytest.MonkeyPatch) -> Mock:
    prompt = Mock()
    monkeypatch.setattr(commands, "prompt", prompt)
    monkeypatch.setattr(commands, "get_default_session", lambda: "current")
    return prompt


@pytest.mark.parametrize("end", ["/end", "/e"])
@pytest.mark.parametrize("command", ["goal", "g"])
def test_goal_submits_one_multiline_prompt(
    monkeypatch: pytest.MonkeyPatch, submit: Mock, end: str, command: str
) -> None:
    assert "/goal" in constants.HELP_STR
    assert "goal" in commands._command_map_keys
    assert "g" in commands._command_map_keys
    lines = ["Make a change", "", "  then verify it", end]
    monkeypatch.setattr(commands, "_input", lambda *_: lines.pop(0))
    assert commands._command_map[command]([command], []) == (None, False)
    submit.assert_called_once_with(
        prompt_str="Make a change\n\n  then verify it",
        session="current",
        format_output=True,
        goal=True,
    )


def test_txt_queues_goals_started_with_alias(
    monkeypatch: pytest.MonkeyPatch, submit: Mock
) -> None:
    lines = ["/g", "first", "/goal", "second", "/g", "third", "/e"]
    monkeypatch.setattr(commands, "_input", lambda *_: lines.pop(0))
    queue: list[str] = []
    commands._cmd_txt(["txt"], queue)
    assert queue == [
        "/g", "first", "/end",
        "/goal", "second", "/end",
        "/g", "third", "/end",
    ]
    for _ in range(3):
        cmd = queue.pop(0)
        assert commands._command_map[cmd[1:]]([cmd[1:]], queue) == (None, False)
    assert queue == []
    assert submit.call_args_list == [
        call(prompt_str=text, session="current", format_output=True, goal=True)
        for text in ("first", "second", "third")
    ]


@pytest.mark.parametrize("lines", [["draft", "/cancel"], ["draft", "/cl"], [" ", "/end"]])
def test_cancelled_or_empty_goal_does_not_submit(submit: Mock, lines: list[str]) -> None:
    assert commands._cmd_goal(["goal"], lines) == (None, False)
    submit.assert_not_called()


def test_txt_separates_goals_and_following_commands(
    monkeypatch: pytest.MonkeyPatch, submit: Mock
) -> None:
    lines = ["/goal", "first", "second", "/goal", "next", "/help", "/e"]
    monkeypatch.setattr(commands, "_input", lambda *_: lines.pop(0))
    queue: list[str] = []
    commands._cmd_txt(["txt"], queue)
    assert queue == ["/goal", "first\nsecond", "/end", "/goal", "next", "/end", "/help"]
    for _ in range(2):
        assert queue.pop(0) == "/goal"
        commands._cmd_goal(["goal"], queue)
    assert queue == ["/help"]
    assert submit.call_args_list == [
        call(prompt_str=text, session="current", format_output=True, goal=True)
        for text in ("first\nsecond", "next")
    ]


def test_goal_failure_keeps_next_command(submit: Mock, capsys: pytest.CaptureFixture[str]) -> None:
    submit.side_effect = RuntimeError("provider unavailable")
    queue = ["do work", "/end", "/help"]
    assert commands._cmd_goal(["goal"], queue) == (None, False)
    assert "provider unavailable" in capsys.readouterr().out
    assert queue == ["/help"]


def test_interrupted_goal_releases_terminal(monkeypatch: pytest.MonkeyPatch, submit: Mock) -> None:
    server = Mock()
    monkeypatch.setattr(utils, "_active_ipc_server", server)
    submit.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        commands._cmd_goal(["goal"], ["try it", "/end"])
    assert server.set_busy.call_args_list == [call(True), call(False)]


def test_goal_scope_applies_to_goal_only_and_ends_before_next_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = SimpleNamespace(
        _cli=SimpleNamespace(
            soul=SimpleNamespace(
                _loop_control=SimpleNamespace(non_interactive=True, cli_closing_reminder_rounds=0)
            )
        )
    )
    monkeypatch.setattr(commands, "get_default_session", lambda: session)
    monkeypatch.setattr(prompting.base._stream, "print_word", lambda *_: None)
    observed = []

    async def submit(_session, text, *args, **kwargs):
        observed.append((text, cli_goal_mode.get()))
        return True

    monkeypatch.setattr(prompting, "_run_single_prompt", submit)
    commands._cmd_goal(["goal"], ["checked", "/end"])
    assert cli_goal_mode.get() is None
    prompting.prompt("ordinary", session=session)
    assert observed == [("checked", True), ("ordinary", False)]
    assert cli_goal_mode.get() is None


@pytest.mark.asyncio
async def test_cancelled_goal_does_not_affect_concurrent_regular_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    finished = asyncio.Event()

    async def submit(_session, text, *args, **kwargs):
        if text == "checked":
            started.set()
            await finished.wait()
            assert verification_enabled(False)
            raise asyncio.CancelledError
        await started.wait()
        finished.set()
        assert not verification_enabled(True)
        return True

    monkeypatch.setattr(prompting, "_run_single_prompt", submit)
    monkeypatch.setattr(prompting.base._stream, "print_word", lambda *_: None)

    async def run_goal():
        with pytest.raises(asyncio.CancelledError):
            await prompting.prompt_async("checked", session=Mock(), goal=True)
        assert cli_goal_mode.get() is None

    await asyncio.wait_for(
        asyncio.gather(
            run_goal(),
            prompting.prompt_async("regular", session=Mock()),
        ),
        timeout=5,
    )
