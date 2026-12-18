"""Concurrency tests for swarm best-of-N workspace application."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from kimi_cli.tools.concurrency import locked_atomic_write_text
from kimi_cli.tools.swarm import best_of_n
from kimi_cli.tools.swarm.best_of_n import (
    SampleCandidate,
    apply_diff_to_workspace_async,
)


async def test_copy_mode_apply_copies_atomically_under_lock(tmp_path: Path) -> None:
    main = tmp_path / "main"
    winner = tmp_path / "winner"
    main.mkdir()
    winner.mkdir()
    (main / "extra.txt").write_text("keep me", encoding="utf-8")
    (main / "shared.txt").write_text("old", encoding="utf-8")
    new_content = ("N" * 500 + "\n") * 100
    (winner / "shared.txt").write_text(new_content, encoding="utf-8")
    (winner / "added.txt").write_text("added", encoding="utf-8")
    # Ignored dirs/files must not be copied back.
    (winner / ".git").mkdir()
    (winner / ".git" / "config").write_text("git", encoding="utf-8")
    (winner / "__pycache__").mkdir()
    (winner / "__pycache__" / "x.pyc").write_bytes(b"\x00\x01")

    candidate = SampleCandidate(index=0, work_dir=winner, success=True)
    other_payload = ("O" * 500 + "\n") * 100
    r_apply, r_write = await asyncio.wait_for(
        asyncio.gather(
            apply_diff_to_workspace_async(candidate, main, "copy"),
            locked_atomic_write_text(main / "shared.txt", other_payload),
        ),
        timeout=20,
    )
    assert r_apply is None
    assert r_write is None
    assert (main / "shared.txt").read_text(encoding="utf-8") in (
        new_content,
        other_payload,
    )
    assert (main / "added.txt").read_text(encoding="utf-8") == "added"
    assert (main / "extra.txt").read_text(encoding="utf-8") == "keep me"
    assert not (main / ".git").exists()
    assert not (main / "__pycache__").exists()
    leftovers = [p.name for p in main.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


async def test_worktree_mode_apply_under_lock_and_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = tmp_path / "main"
    winner = tmp_path / "winner"
    main.mkdir()
    winner.mkdir()
    (main / "changed.txt").write_text("OLD_CONTENT", encoding="utf-8")
    (main / "deleted.txt").write_text("gone soon", encoding="utf-8")
    (main / "extra.txt").write_text("extra", encoding="utf-8")
    (winner / "changed.txt").write_text("NEW_CONTENT", encoding="utf-8")
    (winner / "untracked.txt").write_text("brand new", encoding="utf-8")

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["git", "diff"]:
            return SimpleNamespace(stdout="changed.txt\ndeleted.txt\n")
        if cmd[:2] == ["git", "ls-files"]:
            return SimpleNamespace(stdout="untracked.txt\n")
        raise AssertionError(f"unexpected git command: {cmd}")

    monkeypatch.setattr(best_of_n.subprocess, "run", fake_run)

    entered = threading.Event()
    release = threading.Event()
    real_copy = best_of_n._copy_file_atomic

    def slow_copy(src: Path, dst: Path) -> None:
        entered.set()
        assert release.wait(5)
        real_copy(src, dst)

    monkeypatch.setattr(best_of_n, "_copy_file_atomic", slow_copy)
    candidate = SampleCandidate(index=0, work_dir=winner, success=True)

    task = asyncio.create_task(apply_diff_to_workspace_async(candidate, main, "worktree"))
    assert await asyncio.to_thread(entered.wait, 5)
    # Old content is fully visible until the atomic replace happens.
    assert (main / "changed.txt").read_text(encoding="utf-8") == "OLD_CONTENT"
    release.set()
    await asyncio.wait_for(task, timeout=15)
    assert (main / "changed.txt").read_text(encoding="utf-8") == "NEW_CONTENT"
    assert (main / "untracked.txt").read_text(encoding="utf-8") == "brand new"
    assert not (main / "deleted.txt").exists()
    assert (main / "extra.txt").read_text(encoding="utf-8") == "extra"


def test_sync_apply_keeps_same_outcome(tmp_path: Path) -> None:
    main = tmp_path / "main"
    winner = tmp_path / "winner"
    main.mkdir()
    winner.mkdir()
    (main / "extra.txt").write_text("extra", encoding="utf-8")
    (winner / "new.txt").write_text("new", encoding="utf-8")
    candidate = SampleCandidate(index=0, work_dir=winner, success=True)
    best_of_n.apply_diff_to_workspace(candidate, main, "copy")
    assert (main / "new.txt").read_text(encoding="utf-8") == "new"
    assert (main / "extra.txt").read_text(encoding="utf-8") == "extra"
