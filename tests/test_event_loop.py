"""Unit tests for the process-lifetime event loop helper."""

from __future__ import annotations

import asyncio

import pytest

from kimix.utils.event_loop import (
    close_process_event_loop,
    get_process_event_loop,
    run_on_event_loop,
)


def test_get_process_event_loop_is_stable() -> None:
    loop = get_process_event_loop()
    assert loop is get_process_event_loop()
    assert asyncio.get_event_loop() is loop  # legacy call sites see the live loop
    assert not loop.is_closed()


async def _current_loop() -> asyncio.AbstractEventLoop:
    return asyncio.get_running_loop()


def test_run_on_event_loop_reuses_one_loop() -> None:
    first = run_on_event_loop(_current_loop())
    second = run_on_event_loop(_current_loop())
    assert first is second
    assert not first.is_closed()


def test_run_on_event_loop_returns_result_and_keeps_loop_bound_state() -> None:
    async def _make_waiter() -> asyncio.Future[str]:
        future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        future.add_done_callback(lambda _f: None)
        return future

    async def _resolve(future: asyncio.Future[str], value: str) -> str:
        future.set_result(value)
        return await future

    waiter = run_on_event_loop(_make_waiter())
    # The waiter was created on the process loop; resolving it from a *later*
    # conversation on the same loop must not raise "Event loop is closed".
    assert run_on_event_loop(_resolve(waiter, "done")) == "done"


def test_close_process_event_loop_allows_a_fresh_loop() -> None:
    loop = get_process_event_loop()
    close_process_event_loop()
    assert loop.is_closed()
    replacement = get_process_event_loop()
    assert replacement is not loop
    assert not replacement.is_closed()


def test_run_on_event_loop_from_inside_a_loop_falls_back() -> None:
    async def _outer() -> int:
        # Called while a loop is already running: blocking on the process loop
        # would deadlock, so the helper uses its worker-thread fallback.
        return run_on_event_loop(_inner())

    async def _inner() -> int:
        return 42

    assert asyncio.run(_outer()) == 42


# --------------------------------------------------------------------------- #
# Ctrl+C during a run: the KeyboardInterrupt is raised in the main thread
# wherever the interpreter happens to be — usually inside the loop machinery,
# *not* inside the running coroutine — so it escapes ``run_until_complete``
# without unwinding the task. ``run_on_event_loop`` must cancel and drain the
# interrupted task instead of leaving it pending on the process loop (where it
# would silently resume on the next call and, for a prompt, keep the session
# in "already running" state forever).
# --------------------------------------------------------------------------- #
def _raise_keyboard_interrupt() -> None:
    raise KeyboardInterrupt


def _pending_tasks() -> list[asyncio.Task[object]]:
    return [task for task in asyncio.all_tasks(get_process_event_loop()) if not task.done()]


def test_keyboard_interrupt_in_loop_machinery_cancels_and_drains_task() -> None:
    """Ctrl+C landing in the loop (not the coroutine) must still stop the work."""
    unwound = False
    iterations = 0

    async def _turn() -> None:
        nonlocal unwound, iterations
        loop = asyncio.get_running_loop()
        # Deliver the interrupt from a loop callback: the KeyboardInterrupt is
        # raised by the loop machinery while the task is suspended — exactly
        # where a real Ctrl+C lands when the loop is parked in select().
        loop.call_later(0.1, _raise_keyboard_interrupt)
        try:
            for _ in range(10_000):
                iterations += 1
                await asyncio.sleep(0.02)
        finally:
            # The cancellation cascade (``finally`` blocks such as the prompt
            # path's session-cancel cleanup) must run before KI propagates.
            unwound = True

    with pytest.raises(KeyboardInterrupt):
        run_on_event_loop(_turn())

    assert unwound, "interrupted task was abandoned without running its cleanup"
    assert _pending_tasks() == [], "interrupted task left pending on the process loop"

    # The interrupted turn must not resume when the loop is driven again...
    iterations_after_interrupt = iterations
    run_on_event_loop(asyncio.sleep(0.1))
    assert iterations == iterations_after_interrupt
    # ...and the loop stays usable for the next conversation.
    assert run_on_event_loop(_current_loop()) is get_process_event_loop()


def test_keyboard_interrupt_inside_coroutine_propagates_without_zombie() -> None:
    """Ctrl+C landing inside the coroutine: KI propagates, no task is left over."""

    async def _boom() -> None:
        await asyncio.sleep(0)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_on_event_loop(_boom())

    assert _pending_tasks() == []
    assert run_on_event_loop(_current_loop()) is get_process_event_loop()


def test_keyboard_interrupt_drain_is_bounded_when_task_ignores_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A task that refuses to unwind must not hang Ctrl+C forever."""
    from kimix.utils import event_loop as event_loop_mod

    monkeypatch.setattr(event_loop_mod, "_INTERRUPT_DRAIN_TIMEOUT", 0.1)
    never_unwinds = False
    stop_stubborn = False

    async def _stubborn() -> None:
        nonlocal never_unwinds
        loop = asyncio.get_running_loop()
        loop.call_later(0.05, _raise_keyboard_interrupt)
        while not stop_stubborn:
            try:
                await asyncio.sleep(0.02)
            except asyncio.CancelledError:
                # Ignore cancellation: the drain must give up after the
                # (monkeypatched) timeout and let the KeyboardInterrupt out.
                never_unwinds = True
                continue

    with pytest.raises(KeyboardInterrupt):
        run_on_event_loop(_stubborn())

    assert never_unwinds
    # The stubborn task is still pending; let it exit for real so later tests
    # on the shared process loop are not disturbed.
    stop_stubborn = True
    run_on_event_loop(asyncio.sleep(0.1))
    assert _pending_tasks() == []
