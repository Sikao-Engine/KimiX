from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest
from kosong.chat_provider import APIStatusError

import kimix.utils.prompting as prompt_mod


@dataclass
class FakeStatus:
    context_usage: float = 0.0
    context_tokens: int = 0


class FakeSession:
    def __init__(self, raises: Exception | None = None) -> None:
        self.status = FakeStatus()
        self._cancel_event = None
        self.cancelled = False
        self.raises = raises

    async def prompt(self, prompt_str: str, *, merge_wire_messages: bool = False) -> Any:
        if self.raises is not None:
            raise self.raises
        # Force this into an async generator that yields nothing.
        if False:
            yield None

    def cancel(self) -> None:
        self.cancelled = True


def _suppress_output(monkeypatch: Any) -> list[str]:
    printed: list[str] = []

    def _capture(text: str, *args: Any, **kwargs: Any) -> None:
        printed.append(text)

    monkeypatch.setattr(prompt_mod.base._stream, "colorful_print_word", _capture)
    monkeypatch.setattr(prompt_mod.base._stream, "print_word", lambda *args, **kwargs: None)
    monkeypatch.setattr(prompt_mod, "_print_usage", lambda *args, **kwargs: None)
    return printed


@pytest.mark.asyncio
async def test_run_single_prompt_propagates_api_status_error(monkeypatch: Any) -> None:
    """A 429 from the low-level layer must not trigger the old high-level backoff."""
    printed = _suppress_output(monkeypatch)
    sleeps: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    session = FakeSession(raises=APIStatusError(429, "rate limited"))

    with pytest.raises(APIStatusError, match="rate limited"):
        await prompt_mod._run_single_prompt(
            session, "hi", output_function=None, cancel_callable=None,
            merge_wire_messages=False, info_print=False,
        )

    # No high-level "Rate limited" message or status-code string matching.
    assert not any("Rate limited" in text for text in printed)
    # 429 is handled by the low-level layer; the high-level utility must not sleep.
    assert sleeps == []
    assert session.cancelled


@pytest.mark.asyncio
async def test_run_single_prompt_propagates_non_retryable_400(monkeypatch: Any) -> None:
    """A 400 Bad Request must not be retried at the high level."""
    printed = _suppress_output(monkeypatch)
    sleeps: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    session = FakeSession(raises=APIStatusError(400, "bad request"))

    with pytest.raises(APIStatusError, match="bad request"):
        await prompt_mod._run_single_prompt(
            session, "hi", output_function=None, cancel_callable=None,
            merge_wire_messages=False, info_print=False,
        )

    assert not any("Rate limited" in text for text in printed)
    # 400 is not retried at the high level.
    assert sleeps == []
    assert session.cancelled


# ---------------------------------------------------------------------------
# prompt_async propagates prompt failures without swallowing or reminder loops
# ---------------------------------------------------------------------------


class _ClosedSession(FakeSession):
    """A session that was torn down under the prompt (interrupt/cascade)."""

    def __init__(self) -> None:
        super().__init__(raises=None)
        self._closed = True

    async def prompt(self, prompt_str: str, *, merge_wire_messages: bool = False) -> Any:
        # The SDK raises this before it even starts streaming.
        from kimi_agent_sdk import SessionStateError

        raise SessionStateError("Session is closed")
        if False:  # pragma: no cover - keeps this an async generator
            yield None


@pytest.mark.asyncio
async def test_prompt_async_does_not_report_a_closed_session_as_an_error(
    monkeypatch: Any,
) -> None:
    """A closed-session exception propagates without "Prompt error" / "prompt failed." spam.

    ``prompt_async`` no longer swallows prompt exceptions into red console lines;
    the error reaches the caller once while ``finally`` cleanup and ContextVar
    restoration still run.
    """
    from kimi_agent_sdk import SessionStateError
    from kimi_cli.config import cli_goal_mode

    printed = _suppress_output(monkeypatch)
    session = _ClosedSession()
    cleared: list[Any] = []

    async def _fake_clear(s: Any) -> None:
        cleared.append(s)

    monkeypatch.setattr(prompt_mod, "_clear_session_todos", _fake_clear)

    with pytest.raises(SessionStateError, match="Session is closed"):
        await prompt_mod.prompt_async(
            prompt_str="hi",
            session=session,
            info_print=False,
            goal=True,
        )

    assert cleared == [session]
    assert cli_goal_mode.get() is None
    joined = "\n".join(str(text) for text in printed)
    assert "Prompt error" not in joined
    assert "prompt failed." not in joined
    assert "Session is closed" not in joined


@pytest.mark.asyncio
async def test_prompt_async_propagates_live_session_failure(monkeypatch: Any) -> None:
    """Control probe: a failure on a *live* session propagates to the caller."""
    from kimi_cli.config import cli_goal_mode

    printed = _suppress_output(monkeypatch)
    session = FakeSession(raises=RuntimeError("provider exploded"))
    session._closed = False

    with pytest.raises(RuntimeError, match="provider exploded"):
        await prompt_mod.prompt_async(
            prompt_str="hi",
            session=session,
            info_print=False,
            goal=True,
        )

    assert cli_goal_mode.get() is None
    joined = "\n".join(str(text) for text in printed)
    assert "Prompt error" not in joined
    assert "prompt failed." not in joined


@pytest.mark.asyncio
async def test_prompt_async_prints_prompt_failed_once_on_false_return_without_reminders(
    monkeypatch: Any,
) -> None:
    """When ``_run_single_prompt`` returns False (not loop-stop), it prints once and stops."""
    from kimi_cli.config import cli_goal_mode

    printed = _suppress_output(monkeypatch)
    session = FakeSession()
    session._closed = False
    calls: list[str] = []

    async def _fake_single(*args: Any, **kwargs: Any) -> bool:
        calls.append(str(args[1]))
        return False

    monkeypatch.setattr(prompt_mod, "_run_single_prompt", _fake_single)

    await prompt_mod.prompt_async(
        prompt_str="hi",
        session=session,
        info_print=False,
        goal=True,
    )

    assert calls == ["hi"]
    assert cli_goal_mode.get() is None
    joined = "\n".join(str(text) for text in printed)
    assert joined.count("prompt failed.") == 1
    assert "Todo review" not in joined
