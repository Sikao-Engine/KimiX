"""Regression: Ctrl+C during a prompt must actually stop the session's turn.

The synchronous ``prompt()`` drives the process event loop via
``run_on_event_loop`` → ``loop.run_until_complete``. A Ctrl+C arriving while
the agent turn is running is raised in the main thread inside the loop
machinery (parked in ``select``), so the KeyboardInterrupt escapes
``run_until_complete`` *without* unwinding the prompt coroutine: the
``except KeyboardInterrupt: session.cancel()`` branch in
``_run_prompt_attempts`` never runs and the turn task stays pending on the
process loop. Observable damage before the fix:

- the session's ``_cancel_event`` was never cleared, so the next prompt
  failed with ``SessionStateError("Session is already running")``;
- the abandoned turn resumed streaming whenever the loop was next driven.

These tests pin the fixed contract: the KeyboardInterrupt propagates to the
caller (the CLI loop prints "Keyboard Interrupt."), the turn is cancelled and
fully unwound, and the session is immediately reusable.
"""

from __future__ import annotations

import asyncio
import importlib
from dataclasses import dataclass
from typing import Any

import pytest
from kimi_cli.wire.types import TextPart

from kimix.utils.event_loop import get_process_event_loop

prompt_mod = importlib.import_module("kimix.utils.prompt")


@dataclass
class FakeStatus:
    context_usage: float = 0.0
    context_tokens: int = 0


class FakeSession:
    """Mimics ``kimi_agent_sdk.Session``'s cancel-event lifecycle.

    ``prompt`` installs a fresh ``_cancel_event`` and clears it in a
    ``finally`` — exactly like the SDK session — so the test can assert the
    interrupted turn really released the session.
    """

    def __init__(self) -> None:
        self.status = FakeStatus()
        self.custom_data: dict[str, Any] = {}
        self.custom_config: dict[str, Any] = {}
        self._cancel_event: asyncio.Event | None = None
        self._cli = None
        self._closed = False
        self.prompt_calls = 0
        self.turn_unwound = False

    async def prompt(self, prompt_str: str, *, merge_wire_messages: bool = False) -> Any:
        loop = asyncio.get_running_loop()
        self.prompt_calls += 1
        cancel_event = asyncio.Event()
        self._cancel_event = cancel_event
        try:
            if self.prompt_calls == 1:
                # First turn: stream forever (mimics waiting on the LLM), and
                # deliver Ctrl+C from a loop callback shortly after starting.
                loop.call_later(0.1, _raise_keyboard_interrupt)
                while True:
                    await asyncio.sleep(0.02)
                    yield TextPart(text="chunk")
            else:
                yield TextPart(text="ok")
        finally:
            # Mirrors Session.prompt: the cancel event is released when the
            # turn unwinds, whatever the reason.
            if self._cancel_event is cancel_event:
                self._cancel_event = None
            self.turn_unwound = True

    def cancel(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()


def _raise_keyboard_interrupt() -> None:
    raise KeyboardInterrupt


@pytest.fixture()
def printed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Silence the prompt's stream output and record everything it prints."""
    messages: list[str] = []

    def _capture(text: str, *args: Any, **kwargs: Any) -> None:
        messages.append(text)

    monkeypatch.setattr(prompt_mod.base._stream, "colorful_print_word", _capture)
    monkeypatch.setattr(prompt_mod.base._stream, "print_word", lambda *a, **k: None)
    monkeypatch.setattr(prompt_mod, "_print_usage", lambda *a, **k: None)
    return messages


def test_ctrl_c_during_prompt_cancels_turn_and_keeps_session_usable(printed: list[str]) -> None:
    session = FakeSession()

    with pytest.raises(KeyboardInterrupt):
        prompt_mod.prompt(
            "hello",
            session=session,
            ensure_todo_finished=False,
            info_print=False,
        )

    # The turn was cancelled and unwound (not abandoned mid-flight)...
    assert session.turn_unwound, "prompt turn was left suspended after Ctrl+C"
    # ...the session released its cancel event (no "Session is already
    # running" on the next prompt)...
    assert session._cancel_event is None
    # ...and no zombie task is left on the process loop to resume later.
    pending = [t for t in asyncio.all_tasks(get_process_event_loop()) if not t.done()]
    assert pending == []

    # The very next prompt on the same session runs to completion.
    prompt_mod.prompt(
        "again",
        session=session,
        ensure_todo_finished=False,
        info_print=False,
    )
    assert session.prompt_calls == 2
    assert not any("already running" in message for message in printed), printed
