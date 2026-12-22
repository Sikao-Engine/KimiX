"""Tests for the shared cross-process advisory lock helper."""

from __future__ import annotations

from pathlib import Path

from kimi_cli.utils.file_lock import cross_process_lock


def test_cross_process_lock_acquires_creates_and_releases(tmp_path: Path) -> None:
    lock_path = tmp_path / "nested" / "ledger.lock"
    with cross_process_lock(lock_path, timeout=0.5) as acquired:
        assert acquired is True
        assert lock_path.exists()
    with cross_process_lock(lock_path, timeout=0.5) as reacquired:
        assert reacquired is True
