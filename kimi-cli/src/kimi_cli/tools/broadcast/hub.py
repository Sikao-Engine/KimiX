"""In-process wake-ups so a published broadcast reaches sibling sessions at once.

The shared SQLite bus (:mod:`kimi_cli.tools.broadcast.bus`) is the only channel
between *processes*, and a database file cannot notify a reader: a remote session
sees a new message on its next poll tick.  Inside one process we do not have to
accept that latency.  The root soul and every subagent soul it spawns share this
process (one ``Runtime`` and one event loop each, one *context* each) and all
poll the same database, so the publishing session can simply wake them:

``broadcast`` tool -> ``notify_local`` -> each sibling's wake hook -> the sibling
poller's ``asyncio.Event`` -> an immediate poll tick -> steer -> context.

The registry is keyed by ``Runtime.broadcast_endpoint`` -- one id per agent
session (root or subagent) -- because the reader's own publishes must stay
filtered out while its siblings' publishes must not (see
:func:`kimi_cli.tools.broadcast.bus.remember_local_publish`).

Everything here is best effort and failure-isolated: registering, unregistering
and waking never raise, never block, and are safe to call from any thread.  A
failed wake only costs latency, because the durable cursor
(``KimiSoul._broadcast_last_time``) still delivers the message on the next tick.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from kimi_cli import logger
from kimi_cli.tools.broadcast.bus import normalized_db_path

__all__ = [
    "WakeHook",
    "clear_agents",
    "notify_local",
    "subscribed_endpoints",
    "subscribe_agent",
    "unsubscribe_agent",
]


type WakeHook = Callable[[], None]
"""Callable that asks one session to poll the bus now (thread-safe, no raises)."""


@dataclass(frozen=True, slots=True)
class _Agent:
    """One subscribed agent session of this process."""

    endpoint: str
    db_path: str
    wake: WakeHook


_LOCK = threading.Lock()
_AGENTS: dict[str, _Agent] = {}


def subscribe_agent(
    *,
    endpoint: str,
    db_path: str | Path,
    wake: WakeHook,
) -> None:
    """Register *wake* as the wake hook of *endpoint* (replacing a previous one).

    Called when a soul starts its poller; the same soul may run several times
    (one event loop per prompt), and each run installs a fresh hook.
    """
    entry = _Agent(endpoint=endpoint, db_path=normalized_db_path(db_path), wake=wake)
    with _LOCK:
        _AGENTS[endpoint] = entry


def unsubscribe_agent(endpoint: str) -> None:
    """Drop *endpoint* from the registry (no-op when it was never registered)."""
    with _LOCK:
        _AGENTS.pop(endpoint, None)


def subscribed_endpoints() -> list[str]:
    """Return the registered endpoint ids (tests / diagnostics)."""
    with _LOCK:
        return sorted(_AGENTS)


def clear_agents() -> None:
    """Forget every registered endpoint (tests)."""
    with _LOCK:
        _AGENTS.clear()


def notify_local(*, db_path: str | Path, publisher: str) -> int:
    """Wake every *other* session of this process that polls *db_path*.

    Args:
        db_path: Shared broadcast database the message landed in.
        publisher: Endpoint id of the publishing session, which is skipped (it
            must never read its own message back).

    Returns:
        The number of sessions woken.  Zero is normal and harmless: no sibling is
        running a poller (e.g. a single-agent process) or the message is only
        meant for other processes, which pick it up on their next poll tick.
    """
    target = normalized_db_path(db_path)
    with _LOCK:
        hooks = [
            agent.wake
            for agent in _AGENTS.values()
            if agent.db_path == target and agent.endpoint != publisher
        ]
    woken = 0
    for hook in hooks:
        # Never hold the registry lock while calling out: a hook marshals onto
        # another event loop and may block on it for a moment.
        try:
            hook()
        except Exception as exc:  # noqa: BLE001 — a failed wake must not break the publish
            logger.opt(exception=exc).debug(
                "Broadcast wake hook failed; the sibling session will poll later"
            )
            continue
        woken += 1
    return woken
