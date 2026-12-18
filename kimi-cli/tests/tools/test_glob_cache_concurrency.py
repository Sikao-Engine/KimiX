"""Concurrency test for the process-global gitignore cache."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from kimi_cli.tools.file import glob as glob_mod


def test_gitignore_cache_concurrent_refresh_and_invalidate(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    gi = root / ".gitignore"
    gi.write_text("*.log\n", encoding="utf-8")

    stop = threading.Event()
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def reader() -> None:
        barrier.wait(10)
        try:
            for _ in range(150):
                rules = glob_mod._get_gitignore_rules(root)
                assert isinstance(rules, list)
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def invalidator() -> None:
        barrier.wait(10)
        try:
            for i in range(60):
                gi.write_text("*.log\n" if i % 2 == 0 else "*.tmp\n", encoding="utf-8")
                glob_mod.invalidate_gitignore_cache(str(gi))
                time.sleep(0)
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    def watcher() -> None:
        barrier.wait(10)
        try:
            while not stop.is_set():
                with glob_mod._GITIGNORE_CACHE_LOCK:
                    list(glob_mod._GITIGNORE_CACHE.items())
                time.sleep(0)
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [
        threading.Thread(target=reader),
        threading.Thread(target=reader),
        threading.Thread(target=invalidator),
        threading.Thread(target=watcher),
    ]
    for t in threads:
        t.start()
    threads[1].join(20)
    threads[2].join(20)
    stop.set()
    threads[0].join(20)
    threads[3].join(20)
    assert not any(t.is_alive() for t in threads)
    assert errors == []

    # Final state reflects the latest .gitignore contents after invalidation.
    gi.write_text("*.final\n", encoding="utf-8")
    glob_mod.invalidate_gitignore_cache(str(gi))
    rules = glob_mod._get_gitignore_rules(root)
    assert glob_mod._is_ignored_by_gitignore(root / "x.final", rules, root)
    assert not glob_mod._is_ignored_by_gitignore(root / "x.log", rules, root)
