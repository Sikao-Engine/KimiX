"""Foreground/background LLM request coordination (MiniMax Code §3.5 safety).

The asynchronous compaction manager (§3.5) runs a *background* summarization
LLM call while the session keeps going.  That is only safe when the background
call can never delay an interactive request: providers frequently allow a
single in-flight request per key (or per proxy connection), and a background
call that grabs that slot makes the user's turn sit behind a full-history
prefill — the CLI prints ``Start...`` and then produces no token for minutes,
until the provider times the request out.

:class:`LLMRequestGate` gives the interactive path hard priority:

* Background work waits until no foreground request is in flight and no other
  background request is running (at most one background request at a time).
* A foreground request **preempts** any in-flight background request: the
  background task is cancelled, its connection released, and the interactive
  request issued immediately.  A cancelled background compaction is simply
  retried later (the manager re-arms on the next turn boundary).

The gate is deliberately loop-agnostic (plain attribute polling, no
``asyncio.Lock``/``Event`` instances cached across loops), because the CLI
keeps one process-wide event loop alive across turns while tests and embedders
may drive the same gate from a short-lived loop.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

_BACKGROUND_POLL_INTERVAL_S = 0.02
"""How often a waiting background request re-checks the gate (~50 Hz max)."""


@dataclass(slots=True)
class GateStats:
    """Cheap counters for diagnostics/tests."""

    preemptions: int = 0
    """Background requests cancelled because a foreground request arrived."""
    background_runs: int = 0
    """Completed (or cancelled) background critical sections."""


class LLMRequestGate:
    """Serialize foreground requests ahead of background requests."""

    def __init__(self, *, poll_interval_s: float = _BACKGROUND_POLL_INTERVAL_S) -> None:
        self._foreground_depth = 0
        self._background_task: asyncio.Task[object] | None = None
        self._poll_interval_s = max(0.001, poll_interval_s)
        self.stats = GateStats()

    # ── state ─────────────────────────────────────────────────────────────
    @property
    def foreground_depth(self) -> int:
        """Number of foreground requests currently in flight."""
        return self._foreground_depth

    @property
    def foreground_active(self) -> bool:
        return self._foreground_depth > 0

    @property
    def background_active(self) -> bool:
        task = self._background_task
        return task is not None and not task.done()

    @property
    def idle(self) -> bool:
        """True when neither kind of request is in flight."""
        return self._foreground_depth == 0 and not self.background_active

    # ── preemption ────────────────────────────────────────────────────────
    def preempt_background(self) -> bool:
        """Cancel an in-flight background request so the provider slot is free.

        Returns True when a live background request was actually cancelled.
        Never raises; cancellation is delivered on the next loop iteration.
        """
        task = self._background_task
        if task is None or task.done():
            return False
        self.stats.preemptions += 1
        task.cancel()
        return True

    # ── critical sections ─────────────────────────────────────────────────
    @asynccontextmanager
    async def foreground(self) -> AsyncIterator[None]:
        """Mark the enclosing block as an interactive (user-turn) request."""
        self.preempt_background()
        self._foreground_depth += 1
        try:
            yield
        finally:
            self._foreground_depth = max(0, self._foreground_depth - 1)

    @asynccontextmanager
    async def background(self) -> AsyncIterator[None]:
        """Run background work only while the provider is otherwise idle."""
        current = asyncio.current_task()
        while self._foreground_depth > 0 or self.background_active:
            await asyncio.sleep(self._poll_interval_s)
        self._background_task = current
        self.stats.background_runs += 1
        try:
            yield
        finally:
            if self._background_task is current:
                self._background_task = None

    # ── diagnostics ───────────────────────────────────────────────────────
    def snapshot(self) -> dict[str, object]:
        """Compact state snapshot for error logs / tests."""
        return {
            "foreground_depth": self._foreground_depth,
            "background_active": self.background_active,
            "preemptions": self.stats.preemptions,
            "background_runs": self.stats.background_runs,
        }


__all__ = ["GateStats", "LLMRequestGate"]