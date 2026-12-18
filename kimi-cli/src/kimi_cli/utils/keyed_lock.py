"""Process-wide keyed async locks that work across event loops and threads.

Tool calls can run concurrently on one event loop (parallel LLM tool calls,
PTC ``tools.batch``) *and* on different event loops in different worker
threads (one thread/loop per session in the server).  A plain ``asyncio.Lock``
is bound to a single loop and cannot coordinate those cases.

This module implements a keyed lock registry whose tiny state transitions are
guarded by a ``threading.Lock``; waiters are queued per key and woken on their
own loop via ``loop.call_soon_threadsafe``.  The registry never holds the
threading lock across an ``await``.

The lock is intentionally **non-reentrant**: nesting ``keyed_lock(same_key)``
inside a body that already holds ``same_key`` raises ``RuntimeError`` instead
of deadlocking.  Use :func:`keyed_locks` (which deduplicates and sorts keys)
when one operation touches several keys.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections import deque
from collections.abc import AsyncIterator, Iterable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass


@dataclass
class _Waiter:
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[None]
    owner: tuple[int, int]
    granted: bool = False


def _resolve_waiter(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


class KeyedLock:
    """Cross-loop, cross-thread keyed async lock registry."""

    def __init__(self) -> None:
        self._mutex = threading.Lock()
        self._held: set[str] = set()
        self._owners: dict[str, tuple[int, int]] = {}
        self._waiters: dict[str, deque[_Waiter]] = {}

    async def acquire(self, key: str) -> None:
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        owner = (id(loop), id(task) if task is not None else 0)

        with self._mutex:
            if key not in self._held:
                self._held.add(key)
                self._owners[key] = owner
                return
            if self._owners.get(key) == owner:
                raise RuntimeError(f"keyed_lock({key!r}) is not reentrant")
            waiter = _Waiter(loop=loop, future=loop.create_future(), owner=owner)
            self._waiters.setdefault(key, deque()).append(waiter)

        try:
            await waiter.future
        except BaseException:
            # Either cancelled while still queued (drop the waiter) or granted
            # and then cancelled before the body ran (hand the key off).
            self._abandon_waiter(key, waiter)
            raise

    def release(self, key: str) -> None:
        with self._mutex:
            self._hand_off_locked(key)

    def _abandon_waiter(self, key: str, waiter: _Waiter) -> None:
        with self._mutex:
            if waiter.granted:
                self._hand_off_locked(key)
                return
            queue = self._waiters.get(key)
            if queue is None:
                return
            with contextlib.suppress(ValueError):
                queue.remove(waiter)
            if not queue:
                self._waiters.pop(key, None)

    def _hand_off_locked(self, key: str) -> None:
        """Transfer *key* to the next live waiter or mark it free.

        Caller must hold ``self._mutex``.
        """
        queue = self._waiters.get(key)
        while queue:
            waiter = queue.popleft()
            if waiter.granted or waiter.future.done():
                continue
            if waiter.loop.is_closed():
                continue
            try:
                waiter.loop.call_soon_threadsafe(_resolve_waiter, waiter.future)
            except RuntimeError:
                # Loop closed between the check and the callback scheduling.
                continue
            waiter.granted = True
            self._owners[key] = waiter.owner
            if not queue:
                self._waiters.pop(key, None)
            return
        if queue is not None:
            self._waiters.pop(key, None)
        self._held.discard(key)
        self._owners.pop(key, None)

    @asynccontextmanager
    async def hold(self, key: str) -> AsyncIterator[None]:
        await self.acquire(key)
        try:
            yield
        finally:
            self.release(key)

    @asynccontextmanager
    async def hold_many(self, keys: Iterable[str]) -> AsyncIterator[None]:
        ordered = sorted(set(keys))
        acquired: list[str] = []
        try:
            for key in ordered:
                await self.acquire(key)
                acquired.append(key)
            yield
        finally:
            for key in reversed(acquired):
                self.release(key)


_default_registry = KeyedLock()


def keyed_lock(key: str) -> AbstractAsyncContextManager[None]:
    """Acquire the process-wide lock for *key* (non-reentrant)."""
    return _default_registry.hold(key)


def keyed_locks(keys: Iterable[str]) -> AbstractAsyncContextManager[None]:
    """Acquire several process-wide locks in sorted, deduplicated order."""
    return _default_registry.hold_many(keys)
