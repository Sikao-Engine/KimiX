"""Unit tests for the cross-loop keyed async lock registry."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from kimi_cli.utils.keyed_lock import KeyedLock, keyed_lock, keyed_locks


async def _wait_until(pred, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not pred():
        if loop.time() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.005)


async def test_same_loop_serializes() -> None:
    lock = KeyedLock()
    order: list[str] = []
    active = 0
    max_active = 0
    first_entered = asyncio.Event()
    allow_first_exit = asyncio.Event()

    async def first() -> None:
        nonlocal active, max_active
        async with lock.hold("k"):
            active += 1
            max_active = max(max_active, active)
            order.append("first-enter")
            first_entered.set()
            await allow_first_exit.wait()
            order.append("first-exit")
            active -= 1

    async def second() -> None:
        nonlocal active, max_active
        await first_entered.wait()
        async with lock.hold("k"):
            active += 1
            max_active = max(max_active, active)
            order.append("second-enter")
            await asyncio.sleep(0)
            order.append("second-exit")
            active -= 1

    t1 = asyncio.create_task(first())
    t2 = asyncio.create_task(second())
    await first_entered.wait()
    await asyncio.sleep(0.05)
    assert order == ["first-enter"]
    allow_first_exit.set()
    await asyncio.wait_for(asyncio.gather(t1, t2), timeout=5)
    assert max_active == 1
    assert order == ["first-enter", "first-exit", "second-enter", "second-exit"]
    assert lock._held == set()
    assert lock._waiters == {}
    assert lock._owners == {}


async def test_different_keys_run_concurrently() -> None:
    lock = KeyedLock()
    allow_exit = asyncio.Event()
    a_entered = asyncio.Event()

    async def holder_a() -> None:
        async with lock.hold("k1"):
            a_entered.set()
            await allow_exit.wait()

    async def holder_b() -> str:
        await a_entered.wait()
        async with lock.hold("k2"):
            return "done"

    t1 = asyncio.create_task(holder_a())
    t2 = asyncio.create_task(holder_b())
    await a_entered.wait()
    assert await asyncio.wait_for(t2, timeout=5) == "done"
    allow_exit.set()
    await asyncio.wait_for(t1, timeout=5)
    assert lock._held == set()


def test_cross_thread_cross_loop_serializes() -> None:
    lock = KeyedLock()
    a_entered = threading.Event()
    release_a = threading.Event()
    b_entered = threading.Event()
    overlap: list[bool] = []
    errors: list[BaseException] = []

    def run_a() -> None:
        async def main() -> None:
            try:
                async with lock.hold("k"):
                    a_entered.set()
                    while not release_a.is_set():
                        await asyncio.sleep(0.005)
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        asyncio.run(main())

    def run_b() -> None:
        async def main() -> None:
            try:
                assert await asyncio.to_thread(a_entered.wait, 5)
                async with lock.hold("k"):
                    if not release_a.is_set():
                        overlap.append(True)
                    b_entered.set()
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        asyncio.run(main())

    t_a = threading.Thread(target=run_a)
    t_b = threading.Thread(target=run_b)
    t_a.start()
    assert a_entered.wait(5)
    t_b.start()
    # Wait until B is actually queued behind A.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with lock._mutex:
            if lock._waiters.get("k"):
                break
        time.sleep(0.005)
    else:
        pytest.fail("B never queued for the lock")
    assert b_entered.wait(0.1) is False
    release_a.set()
    assert b_entered.wait(5)
    t_a.join(5)
    t_b.join(5)
    assert not t_a.is_alive() and not t_b.is_alive()
    assert errors == []
    assert overlap == []
    assert lock._held == set()
    assert lock._waiters == {}


async def test_cancel_while_queued() -> None:
    lock = KeyedLock()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def holder() -> None:
        async with lock.hold("k"):
            entered.set()
            await release.wait()

    h = asyncio.create_task(holder())
    await entered.wait()

    async def waiter() -> str:
        async with lock.hold("k"):
            return "b"

    b = asyncio.create_task(waiter())
    await _wait_until(lambda: bool(lock._waiters.get("k")))
    b.cancel()
    with pytest.raises(asyncio.CancelledError):
        await b
    await _wait_until(lambda: not lock._waiters.get("k"))

    c = asyncio.create_task(waiter())
    await _wait_until(lambda: bool(lock._waiters.get("k")))
    release.set()
    assert await asyncio.wait_for(c, timeout=5) == "b"
    await asyncio.wait_for(h, timeout=5)
    assert lock._held == set()
    assert lock._waiters == {}


async def test_cancel_after_grant_hands_off() -> None:
    lock = KeyedLock()
    await lock.acquire("k")

    async def waiter(name: str, entered: asyncio.Event) -> str:
        async with lock.hold("k"):
            entered.set()
            await asyncio.sleep(0)
            return name

    entered_b = asyncio.Event()
    b = asyncio.create_task(waiter("b", entered_b))
    await _wait_until(lambda: len(lock._waiters.get("k", ())) == 1)
    c = asyncio.create_task(waiter("c", asyncio.Event()))
    await _wait_until(lambda: len(lock._waiters.get("k", ())) == 2)

    lock.release("k")  # grants to B; wakeup callback scheduled
    b.cancel()
    with pytest.raises(asyncio.CancelledError):
        await b
    assert await asyncio.wait_for(c, timeout=5) == "c"
    assert lock._held == set()
    assert lock._waiters == {}


async def test_hold_many_sorted_deduped_no_deadlock() -> None:
    lock = KeyedLock()
    events: list[str] = []

    async def run(keys: list[str], tag: str) -> None:
        async with lock.hold_many(keys):
            events.append(f"{tag}-in")
            await asyncio.sleep(0.01)
            events.append(f"{tag}-out")

    await asyncio.wait_for(
        asyncio.gather(run(["b", "a"], "one"), run(["a", "b", "a"], "two")),
        timeout=5,
    )
    assert events in (
        ["one-in", "one-out", "two-in", "two-out"],
        ["two-in", "two-out", "one-in", "one-out"],
    )
    assert lock._held == set()
    assert lock._waiters == {}


async def test_closed_waiting_loop_does_not_break_next_waiter() -> None:
    lock = KeyedLock()
    await lock.acquire("k")

    def queue_on_dead_loop() -> None:
        dead_loop = asyncio.new_event_loop()

        async def queued_forever() -> None:
            await lock.acquire("k")

        task = dead_loop.create_task(queued_forever())
        dead_loop.run_until_complete(asyncio.sleep(0))
        dead_loop.run_until_complete(asyncio.sleep(0))
        with lock._mutex:
            assert lock._waiters.get("k")
        task._log_destroy_pending = False  # type: ignore[attr-defined]
        dead_loop.close()

    await asyncio.to_thread(queue_on_dead_loop)

    entered = asyncio.Event()

    async def live() -> str:
        async with lock.hold("k"):
            entered.set()
            return "live"

    live_task = asyncio.create_task(live())
    await _wait_until(lambda: len(lock._waiters.get("k", ())) == 2)
    lock.release("k")
    await asyncio.wait_for(entered.wait(), timeout=5)
    assert await asyncio.wait_for(live_task, timeout=5) == "live"
    assert lock._held == set()
    assert lock._waiters == {}


async def test_idle_cleanup_after_many_keys() -> None:
    lock = KeyedLock()
    for i in range(200):
        async with lock.hold(f"many-{i}"):
            pass
    assert lock._held == set()
    assert lock._waiters == {}
    assert lock._owners == {}


async def test_non_reentrant_raises() -> None:
    lock = KeyedLock()
    async with lock.hold("k"):
        with pytest.raises(RuntimeError):
            async with lock.hold("k"):
                pass  # pragma: no cover
    assert lock._held == set()


async def test_default_registry_helpers() -> None:
    async with keyed_lock("test:default:single"):
        pass
    async with keyed_locks(["test:default:b", "test:default:a", "test:default:b"]):
        pass
