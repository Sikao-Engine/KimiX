"""In-process wake-up registry tests (``tools/broadcast/hub.py``).

The hub is what makes a broadcast reach the *other sessions of the same process*
(the root soul and each subagent soul) as soon as it is published instead of on
their next poll tick.  These probes pin the registry contract the soul relies on:

* only the publisher is skipped, every other subscribed session is woken;
* the registry is scoped per database file (a sibling work dir is not woken);
* unsubscribing stops the wakes, re-subscribing replaces the previous hook;
* a failing wake hook never blocks the remaining sessions and never raises;
* waking is thread-safe (the publisher may run on another thread/loop).
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest
from kimi_cli.tools.broadcast.hub import (
    clear_agents,
    notify_local,
    subscribe_agent,
    subscribed_endpoints,
    unsubscribe_agent,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    clear_agents()
    yield
    clear_agents()


def _recorder(wakes: list[str], name: str):
    def wake() -> None:
        wakes.append(name)

    return wake


def test_notify_wakes_every_other_session(tmp_path: Path) -> None:
    wakes: list[str] = []
    db_path = tmp_path / "_broadcast.db"
    subscribe_agent(endpoint="root", db_path=db_path, wake=_recorder(wakes, "root"))
    subscribe_agent(endpoint="sub-a", db_path=db_path, wake=_recorder(wakes, "sub-a"))
    subscribe_agent(endpoint="sub-b", db_path=db_path, wake=_recorder(wakes, "sub-b"))

    woken = notify_local(db_path=db_path, publisher="root")

    assert woken == 2
    assert sorted(wakes) == ["sub-a", "sub-b"], "the publisher must not be woken"


def test_notify_is_scoped_per_database(tmp_path: Path) -> None:
    wakes: list[str] = []
    subscribe_agent(
        endpoint="here", db_path=tmp_path / "a" / "_broadcast.db", wake=_recorder(wakes, "here")
    )
    subscribe_agent(
        endpoint="there", db_path=tmp_path / "b" / "_broadcast.db", wake=_recorder(wakes, "there")
    )

    assert notify_local(db_path=tmp_path / "a" / "_broadcast.db", publisher="peer") == 1

    assert wakes == ["here"], "a session of another work dir must not be woken"


def test_database_paths_are_compared_normalized(tmp_path: Path) -> None:
    wakes: list[str] = []
    (tmp_path / "work").mkdir()
    subscribe_agent(
        endpoint="sibling",
        db_path=str(tmp_path / "work" / ".." / "work" / "_broadcast.db"),
        wake=_recorder(wakes, "sibling"),
    )

    assert notify_local(db_path=tmp_path / "work" / "_broadcast.db", publisher="peer") == 1
    assert wakes == ["sibling"]


def test_unsubscribe_stops_the_wakes(tmp_path: Path) -> None:
    wakes: list[str] = []
    db_path = tmp_path / "_broadcast.db"
    subscribe_agent(endpoint="sibling", db_path=db_path, wake=_recorder(wakes, "sibling"))
    assert subscribed_endpoints() == ["sibling"]

    unsubscribe_agent("sibling")

    assert notify_local(db_path=db_path, publisher="peer") == 0
    assert wakes == []
    assert subscribed_endpoints() == []
    unsubscribe_agent("sibling")  # idempotent


def test_resubscribe_replaces_the_previous_hook(tmp_path: Path) -> None:
    """A soul installs a fresh hook on every turn; the old one must not linger."""
    wakes: list[str] = []
    db_path = tmp_path / "_broadcast.db"
    subscribe_agent(endpoint="sibling", db_path=db_path, wake=_recorder(wakes, "old"))
    subscribe_agent(endpoint="sibling", db_path=db_path, wake=_recorder(wakes, "new"))

    assert notify_local(db_path=db_path, publisher="peer") == 1
    assert wakes == ["new"]


def test_notify_without_sinks_returns_zero(tmp_path: Path) -> None:
    assert notify_local(db_path=tmp_path / "_broadcast.db", publisher="peer") == 0


def test_a_failing_wake_hook_does_not_block_the_others(tmp_path: Path) -> None:
    wakes: list[str] = []
    db_path = tmp_path / "_broadcast.db"

    def broken() -> None:
        raise RuntimeError("this session's loop is gone")

    subscribe_agent(endpoint="broken", db_path=db_path, wake=broken)
    subscribe_agent(endpoint="healthy", db_path=db_path, wake=_recorder(wakes, "healthy"))

    assert notify_local(db_path=db_path, publisher="peer") == 1
    assert wakes == ["healthy"]


async def test_notify_from_a_worker_thread_wakes_the_loop(tmp_path: Path) -> None:
    """The publisher may run on another thread: waking must be thread-safe."""
    loop = asyncio.get_running_loop()
    wake = asyncio.Event()
    db_path = tmp_path / "_broadcast.db"
    subscribe_agent(
        endpoint="sibling",
        db_path=db_path,
        wake=lambda: loop.call_soon_threadsafe(wake.set),
    )

    publisher = threading.Thread(
        target=notify_local, kwargs={"db_path": db_path, "publisher": "peer"}
    )
    publisher.start()
    publisher.join(timeout=5.0)

    await asyncio.wait_for(wake.wait(), timeout=2.0)
    assert wake.is_set()
