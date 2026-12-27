from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest
from kosong.message import TextPart

from kimi_cli.llm import LoopDetectedError

import kimix.utils.prompting as prompt_mod
_PROMPT_MODULE = prompt_mod.__name__


@dataclass
class FakeStatus:
    context_usage: float = 0.0
    context_tokens: int = 0


class FakeSession:
    def __init__(
        self,
        parts: list[Any] | None = None,
        raises_at: int | None = None,
    ) -> None:
        self.status = FakeStatus()
        self._cancel_event = None
        self.cancelled = False
        self.parts = parts or []
        self.raises_at = raises_at

    async def prompt(self, prompt_str: str, *, merge_wire_messages: bool = False) -> Any:
        if False:
            yield None
        for i, part in enumerate(self.parts):
            if i == self.raises_at:
                raise LoopDetectedError("loop detected")
            yield part

    def cancel(self) -> None:
        self.cancelled = True


def _record_sleeps(monkeypatch: Any) -> list[tuple[str, float]]:
    """Record ``asyncio.sleep`` calls as ``(calling module, seconds)``.

    The sleep is patched on the global ``asyncio`` module, so *any* coroutine in
    the loop can record here -- including a background task leaked by an earlier
    test.  Callers must therefore scope their assertion to the module under
    test (see ``_prompt_sleeps``) instead of comparing the whole list.
    """
    import sys

    sleeps: list[tuple[str, float]] = []

    async def _fake_sleep(seconds: float) -> None:
        sleeps.append((sys._getframe(1).f_globals.get("__name__", ""), seconds))

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)
    return sleeps


def _prompt_sleeps(sleeps: list[tuple[str, float]]) -> list[float]:
    """Only the sleeps taken by the module under test."""
    return [seconds for module, seconds in sleeps if module == _PROMPT_MODULE]


def _suppress_output(monkeypatch: Any) -> list[str]:
    printed: list[str] = []

    def _capture(text: str, *args: Any, **kwargs: Any) -> None:
        printed.append(text)

    monkeypatch.setattr(prompt_mod.base._stream, "colorful_print_word", _capture)
    monkeypatch.setattr(prompt_mod.base._stream, "print_word", lambda *args, **kwargs: None)
    monkeypatch.setattr(prompt_mod, "_print_usage", lambda *args, **kwargs: None)
    return printed


@pytest.mark.asyncio
async def test_run_prompt_iter_handles_word_loop_without_retries(monkeypatch: Any) -> None:
    """A high-level word loop discards the output and ends gracefully without
    transient retries or cancelling/closing the session."""
    monkeypatch.delenv("KIMIX_LOOP_DETECTION_ENABLED", raising=False)
    monkeypatch.setenv("KIMIX_LOOP_WORD_THRESHOLD", "5")
    printed = _suppress_output(monkeypatch)
    sleeps = _record_sleeps(monkeypatch)

    parts = [TextPart(text="loop ")] * 60
    session = FakeSession(parts=parts)

    result = await prompt_mod._run_single_prompt(
        session, "hi", output_function=None, cancel_callable=None,
        merge_wire_messages=False, info_print=False,
    )

    assert result is False
    assert not session.cancelled
    assert any("Loop detected" in text for text in printed)
    assert any("session and prior progress are intact" in text for text in printed)
    assert _prompt_sleeps(sleeps) == []


@pytest.mark.asyncio
async def test_cli_respects_session_stream_guard_opt_out(monkeypatch: Any) -> None:
    from types import SimpleNamespace

    from kimi_cli.config import LoopControl
    from kimi_cli.llm import TextLoopDetector

    monkeypatch.delenv("KIMIX_LOOP_DETECTION_ENABLED", raising=False)
    _suppress_output(monkeypatch)
    session = FakeSession(parts=[TextPart(text="x" * 600)])
    control = LoopControl(stream_loop_guard_enabled=False)
    session._cli = SimpleNamespace(soul=SimpleNamespace(_loop_control=control))
    result = await prompt_mod._run_single_prompt(
        session, "hi", output_function=None, cancel_callable=None,
        merge_wire_messages=False, info_print=False,
    )
    assert result is True
    assert TextLoopDetector.enabled()


@pytest.mark.asyncio
async def test_run_prompt_iter_handles_low_level_loop_detected_error(monkeypatch: Any) -> None:
    """A LoopDetectedError raised inside the stream ends gracefully without retries."""
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    printed = _suppress_output(monkeypatch)
    sleeps = _record_sleeps(monkeypatch)

    parts = [TextPart(text="hello ")] * 10
    session = FakeSession(parts=parts, raises_at=5)

    result = await prompt_mod._run_single_prompt(
        session, "hi", output_function=None, cancel_callable=None,
        merge_wire_messages=False, info_print=False,
    )

    assert result is False
    assert not session.cancelled
    assert any("Loop detected" in text for text in printed)
    assert any("session and prior progress are intact" in text for text in printed)
    assert _prompt_sleeps(sleeps) == []


@pytest.mark.asyncio
async def test_run_single_prompt_reasoning_loop_fails_over_to_backup_model(
    monkeypatch: Any,
) -> None:
    """When in-soul nudges fail, a reasoning loop (>1000 repeats) fails over to
    a configured *backup model* so the session continues, skipping same-URL
    account rotation and transient retry sleeps."""
    from unittest.mock import AsyncMock

    from kosong.message import ThinkPart

    import kimix.base as base

    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    printed = _suppress_output(monkeypatch)
    sleeps = _record_sleeps(monkeypatch)
    monkeypatch.setattr(prompt_mod, "print_agent_json", AsyncMock())

    backups = [
        {
            "role": "backup",
            "model": "backup-model",
            "type": "openai_legacy",
            "url": "https://backup.example/v1",
            "api_key": "sk-backup",
        }
    ]
    monkeypatch.setattr(base, "_default_sub_providers", backups)
    switch_provider = AsyncMock(return_value=True)
    rotate_key = AsyncMock(return_value=True)
    monkeypatch.setattr(prompt_mod, "_switch_session_provider", switch_provider)
    monkeypatch.setattr(prompt_mod, "_rotate_api_key_after_failure", rotate_key)

    looping_part = ThinkPart(think="Wait, let me check that again. " * 1000)

    class _RecoveringOnBackupSession(FakeSession):
        async def prompt(self, prompt_str: str, *, merge_wire_messages: bool = False) -> Any:
            if prompt_str == "hi" and not getattr(self, "_on_backup", False):
                yield looping_part
                return
            yield TextPart(text="Answered on backup model.")

    session = _RecoveringOnBackupSession()

    async def _switch(sess: Any, provider_dict: dict[str, Any]) -> bool:
        sess._on_backup = True
        return True

    switch_provider.side_effect = _switch
    result = await prompt_mod._run_single_prompt(
        session, "hi", output_function=None, cancel_callable=None,
        merge_wire_messages=False, info_print=False,
    )

    assert result is True
    assert not session.cancelled
    assert _prompt_sleeps(sleeps) == []
    switch_provider.assert_awaited_once()
    assert switch_provider.await_args.args[1]["model"] == "backup-model"
    rotate_key.assert_not_called()
    assert any("Switching to backup provider: backup-model" in t for t in printed)
    assert not any("stopping session." in t for t in printed)


@pytest.mark.asyncio
async def test_prompt_async_skips_todo_reminders_and_failure_spam_after_loop(
    monkeypatch: Any,
) -> None:
    """When no backup recovers a loop, ``prompt_async`` prints the graceful
    continuation message, skips todo reminders, and suppresses 'prompt failed.'."""
    from unittest.mock import AsyncMock

    import kimix.base as base

    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setattr(base, "_default_sub_providers", [])
    printed = _suppress_output(monkeypatch)
    monkeypatch.setattr(prompt_mod, "print_agent_json", AsyncMock())
    monkeypatch.setattr(prompt_mod, "print_agent_json_flush_text", lambda *a, **k: None)
    run_single_spy = AsyncMock(wraps=prompt_mod._run_single_prompt)
    monkeypatch.setattr(prompt_mod, "_run_single_prompt", run_single_spy)
    monkeypatch.setattr(prompt_mod, "_reset_tried_api_keys", lambda session: None)
    clear_todos = AsyncMock()
    monkeypatch.setattr(prompt_mod, "_clear_session_todos", clear_todos)

    session = FakeSession(parts=[TextPart(text="same sentence. " * 1000)])

    await prompt_mod.prompt_async(
        "hi",
        session=session,
        info_print=False,
        goal=True,
    )

    run_single_spy.assert_awaited_once()
    assert run_single_spy.await_args.args[0] is session
    assert run_single_spy.await_args.args[1] == "hi"
    clear_todos.assert_awaited_once()
    assert not session.cancelled
    assert any("Loop detected" in text for text in printed)
    assert any("session and prior progress are intact" in text for text in printed)
    assert not any("prompt failed." in text for text in printed)
    assert not any("Todo review" in text for text in printed)


@pytest.mark.asyncio
@pytest.mark.parametrize("loop_stopped", [True, False])
@pytest.mark.parametrize("goal", [False, True])
async def test_prompt_async_loop_stopped_flag_controls_failure_print_without_reminders(
    monkeypatch: Any,
    loop_stopped: bool,
    goal: bool,
) -> None:
    """A False ``_run_single_prompt`` result never triggers reminder follow-ups;
    ``_loop_stopped`` alone decides whether ``prompt failed.`` is suppressed.
    """
    from unittest.mock import AsyncMock

    from kimi_cli.config import cli_goal_mode

    printed = _suppress_output(monkeypatch)
    session = FakeSession()
    if loop_stopped:
        session._loop_stopped = True
    run_single = AsyncMock(return_value=False)
    monkeypatch.setattr(prompt_mod, "_run_single_prompt", run_single)
    clear_todos = AsyncMock()
    monkeypatch.setattr(prompt_mod, "_clear_session_todos", clear_todos)

    prior_goal = cli_goal_mode.get()
    await prompt_mod.prompt_async("hi", session=session, info_print=False, goal=goal)

    run_single.assert_awaited_once()
    assert run_single.await_args.args[0] is session
    assert run_single.await_args.args[1] == "hi"
    assert cli_goal_mode.get() is prior_goal
    clear_todos.assert_awaited_once()
    assert sum("prompt failed." in text for text in printed) == (0 if loop_stopped else 1)
    assert not any("Todo review" in text for text in printed)


@pytest.mark.asyncio
async def test_session_manager_loop_without_backup_ends_gracefully_and_continues(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    """``SessionManager.prompt`` emits a graceful assistant fallback when a loop
    cannot be recovered, returns to ``idle``, and accepts the next prompt on
    the same session."""
    from unittest.mock import AsyncMock

    import kimix.base as base
    from kimix.server.session_manager import SessionManager

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(base, "_default_sub_providers", [])
    rotate_key = AsyncMock(return_value=None)
    monkeypatch.setattr("kimix.utils.api_keys.rotate_api_key", rotate_key)

    calls = 0

    class _LoopOnceSession:
        _cancel_event = None
        _loop_stopped = False
        status = FakeStatus()

        async def prompt(self, prompt_str: str, *, merge_wire_messages: bool = False) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                self._loop_stopped = True
                raise LoopDetectedError(
                    "LLM provider loop detected in reasoning stream: sentence repeated 1000 times"
                )
            yield TextPart(text="Continued on the next turn.")

        def cancel(self) -> None:
            pass

    sdk_session = _LoopOnceSession()
    monkeypatch.setattr(
        "kimix.server.session_manager._create_session_async",
        AsyncMock(return_value=sdk_session),
    )
    manager = SessionManager()
    info = await manager.create_session(title="Loop graceful test")

    result = await manager.prompt(info.id, "hello")

    assert calls == 1
    rotate_key.assert_not_called()
    finish_parts = [p for p in result["parts"] if p.get("type") == "step-finish"]
    assert finish_parts and finish_parts[-1]["reason"] == "stop"
    text_parts = [p["text"] for p in result["parts"] if p.get("type") == "text"]
    assert any("session and prior progress are intact" in t for t in text_parts)
    assert manager._get_entry(info.id).status.type == "idle"

    # The session is NOT dead: the next user prompt continues normally.
    result2 = await manager.prompt(info.id, "try again")
    assert calls == 2
    text_parts2 = [p["text"] for p in result2["parts"] if p.get("type") == "text"]
    assert any("Continued on the next turn." in t for t in text_parts2)
    assert manager._get_entry(info.id).status.type == "idle"


@pytest.mark.asyncio
async def test_session_manager_loop_fails_over_to_backup_provider(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    """When the primary model keeps looping after in-soul nudges, the web
    SessionManager switches to a configured backup model and finishes the turn."""
    from unittest.mock import AsyncMock

    import kimix.base as base
    from kimix.server.session_manager import SessionManager

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        base,
        "_default_sub_providers",
        [
            {
                "role": "backup",
                "model": "backup-srv",
                "type": "openai_legacy",
                "url": "https://backup.example/v1",
                "max_context_size": 128000,
                "api_key": "sk-backup",
            }
        ],
    )
    on_backup = False

    async def _fake_switch(session: Any, provider_dict: dict[str, Any]) -> bool:
        nonlocal on_backup
        on_backup = True
        return True

    monkeypatch.setattr("kimix.utils.prompting._switch_session_provider", _fake_switch)

    class _LoopPrimarySession:
        _cancel_event = None
        _loop_stopped = False
        status = FakeStatus()

        async def prompt(self, prompt_str: str, *, merge_wire_messages: bool = False) -> Any:
            if not on_backup:
                raise LoopDetectedError(
                    "LLM provider loop detected in reasoning stream: sentence repeated 1000 times"
                )
            yield TextPart(text="Recovered via backup-srv")

        def cancel(self) -> None:
            pass

    monkeypatch.setattr(
        "kimix.server.session_manager._create_session_async",
        AsyncMock(return_value=_LoopPrimarySession()),
    )
    manager = SessionManager()
    info = await manager.create_session(title="Loop failover test")

    result = await manager.prompt(info.id, "hello")

    assert on_backup is True
    finish_parts = [p for p in result["parts"] if p.get("type") == "step-finish"]
    assert finish_parts and finish_parts[-1]["reason"] == "stop"
    text_parts = [p["text"] for p in result["parts"] if p.get("type") == "text"]
    assert any("Recovered via backup-srv" in t for t in text_parts)
    assert manager._get_entry(info.id).status.type == "idle"



# ---------------------------------------------------------------------------
# High-level prompt detector channel / step-boundary isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_detector_separates_text_and_reasoning_channels(
    monkeypatch: Any,
) -> None:
    """Identical sentences split between reasoning and text never combine."""
    from unittest.mock import AsyncMock

    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setenv("KIMIX_LOOP_PHRASE_THRESHOLD", "4")
    printed = _suppress_output(monkeypatch)
    monkeypatch.setattr(prompt_mod, "print_agent_json", AsyncMock())

    from kosong.message import ThinkPart

    parts = (
        [ThinkPart(think="Same line.\n")] * 3
        + [TextPart(text="Same line.\n")] * 3
    ) * 5
    session = FakeSession(parts=parts)

    result = await prompt_mod._run_single_prompt(
        session, "hi", output_function=None, cancel_callable=None,
        merge_wire_messages=False, info_print=False,
    )

    assert result is True
    assert not any("Loop detected" in text for text in printed)


@pytest.mark.asyncio
async def test_prompt_detector_resets_at_step_and_tool_boundaries(
    monkeypatch: Any,
) -> None:
    """Repeats separated by StepBegin / StepInterrupted / ReasoningBegin or tool
    events (e.g. after an in-soul loop recovery) start from fresh state."""
    from unittest.mock import AsyncMock

    from kosong.message import ThinkPart

    from kimi_cli.wire.types import ReasoningBegin, StepBegin, StepInterrupted

    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setenv("KIMIX_LOOP_PHRASE_THRESHOLD", "4")
    printed = _suppress_output(monkeypatch)
    monkeypatch.setattr(prompt_mod, "print_agent_json", AsyncMock())

    parts: list[Any] = []
    for step in range(1, 7):
        parts.append(StepBegin(n=step))
        parts.append(ReasoningBegin())
        parts.extend([ThinkPart(think="Same line.\n")] * 3)
        parts.append(StepInterrupted())
        parts.extend([TextPart(text="Same line.\n")] * 3)

    session = FakeSession(parts=parts)
    result = await prompt_mod._run_single_prompt(
        session, "hi", output_function=None, cancel_callable=None,
        merge_wire_messages=False, info_print=False,
    )

    assert result is True
    assert not any("Loop detected" in text for text in printed)


@pytest.mark.asyncio
async def test_prompt_detector_ignores_ellipses_false_positive(
    monkeypatch: Any,
) -> None:
    """End-to-end regression for the reported 'sentence repeated 1000 times in
    stream: .\u0027' false positive on normal reasoning with ellipses."""
    from unittest.mock import AsyncMock

    from kosong.message import ThinkPart

    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    printed = _suppress_output(monkeypatch)
    monkeypatch.setattr(prompt_mod, "print_agent_json", AsyncMock())

    parts = [
        ThinkPart(think="Hmm... let me think about this carefully.\n")
        for _ in range(600)
    ]
    session = FakeSession(parts=parts)

    result = await prompt_mod._run_single_prompt(
        session, "hi", output_function=None, cancel_callable=None,
        merge_wire_messages=False, info_print=False,
    )

    assert result is True
    assert not session.cancelled
    assert not any("Loop detected" in text for text in printed)
