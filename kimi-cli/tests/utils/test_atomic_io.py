"""Unit tests for atomic whole-file publication helpers."""

from __future__ import annotations

import asyncio
import errno
import os
import stat
import threading

import pytest

from kimi_cli.utils import io as io_mod
from kimi_cli.utils.io import (
    atomic_write_bytes,
    atomic_write_text,
    atomic_write_text_async,
)
from kimi_cli.utils.keyed_lock import keyed_lock


def test_atomic_write_text_create_and_overwrite(tmp_path) -> None:
    p = tmp_path / "a.txt"
    atomic_write_text(p, "héllo")
    assert p.read_text(encoding="utf-8") == "héllo"
    atomic_write_text(p, "wörld")
    assert p.read_text(encoding="utf-8") == "wörld"
    assert [entry.name for entry in tmp_path.iterdir()] == ["a.txt"]


def test_atomic_write_bytes_basic(tmp_path) -> None:
    p = tmp_path / "b.bin"
    atomic_write_bytes(p, b"\x00\x01\x02")
    assert p.read_bytes() == b"\x00\x01\x02"
    atomic_write_bytes(p, b"\xff" * 10)
    assert p.read_bytes() == b"\xff" * 10
    assert [entry.name for entry in tmp_path.iterdir()] == ["b.bin"]


def test_encoding_failure_before_touch(tmp_path) -> None:
    p = tmp_path / "a.txt"
    p.write_text("old", encoding="utf-8")
    with pytest.raises(UnicodeEncodeError):
        atomic_write_text(p, "é", encoding="ascii")
    assert p.read_text(encoding="utf-8") == "old"
    assert [entry.name for entry in tmp_path.iterdir()] == ["a.txt"]


def test_replace_failure_cleans_temp_and_keeps_target(tmp_path, monkeypatch) -> None:
    p = tmp_path / "a.txt"
    p.write_text("old", encoding="utf-8")

    def boom(src, dst):
        raise OSError(errno.EIO, "disk failure")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        atomic_write_text(p, "new")
    assert p.read_text(encoding="utf-8") == "old"
    assert [entry.name for entry in tmp_path.iterdir()] == ["a.txt"]


def test_replace_retries_sharing_violation(tmp_path, monkeypatch) -> None:
    p = tmp_path / "a.txt"
    p.write_text("old", encoding="utf-8")
    real_replace = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "sharing violation")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    monkeypatch.setattr(io_mod.time, "sleep", lambda _seconds: None)
    atomic_write_text(p, "new")
    assert calls["n"] == 3
    assert p.read_text(encoding="utf-8") == "new"
    assert [entry.name for entry in tmp_path.iterdir()] == ["a.txt"]


def test_replace_retry_exhaustion_cleans_temp(tmp_path, monkeypatch) -> None:
    p = tmp_path / "a.txt"
    p.write_text("old", encoding="utf-8")
    calls = {"n": 0}

    def always_fail(src, dst):
        calls["n"] += 1
        raise PermissionError(13, "sharing violation")

    monkeypatch.setattr(os, "replace", always_fail)
    monkeypatch.setattr(io_mod.time, "sleep", lambda _seconds: None)
    with pytest.raises(PermissionError):
        atomic_write_text(p, "new")
    assert calls["n"] == io_mod._REPLACE_ATTEMPTS
    assert p.read_text(encoding="utf-8") == "old"
    assert [entry.name for entry in tmp_path.iterdir()] == ["a.txt"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_preserve_mode_posix(tmp_path) -> None:
    p = tmp_path / "a.sh"
    p.write_text("old", encoding="utf-8")
    p.chmod(0o644)
    atomic_write_text(p, "new", preserve_mode=True)
    assert stat.S_IMODE(p.stat().st_mode) == 0o644


async def test_async_cancel_waits_for_inflight_write(tmp_path, monkeypatch) -> None:
    p = tmp_path / "a.txt"
    p.write_text("old", encoding="utf-8")

    real_atomic = io_mod.atomic_write_text
    started = threading.Event()
    proceed = threading.Event()
    finished = threading.Event()

    def blocking_write(path, text, **kwargs):
        started.set()
        assert proceed.wait(5)
        real_atomic(path, text, **kwargs)
        finished.set()

    monkeypatch.setattr(io_mod, "atomic_write_text", blocking_write)

    async def writer() -> None:
        async with keyed_lock("test:cancel:io"):
            await atomic_write_text_async(p, "new")

    task = asyncio.create_task(writer())
    assert await asyncio.to_thread(started.wait, 5)
    task.cancel()
    # Give the cancellation a chance to propagate into the writer.
    await asyncio.sleep(0.05)

    entered = asyncio.Event()

    async def waiter() -> None:
        async with keyed_lock("test:cancel:io"):
            entered.set()

    w = asyncio.create_task(waiter())
    await asyncio.sleep(0.05)
    # The lock must still be held while the worker thread is in flight.
    assert not entered.is_set()

    proceed.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(entered.wait(), 5)
    await asyncio.wait_for(w, 5)
    assert finished.is_set()
    assert p.read_text(encoding="utf-8") == "new"
    assert [entry.name for entry in tmp_path.iterdir()] == ["a.txt"]
