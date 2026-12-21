"""Concurrency tests for the shared temp-file helpers in common.py."""

from __future__ import annotations

import asyncio
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kaos.path import KaosPath
from kimi_cli.tools import common


def test_create_script_file_thread_safe(temp_work_dir: KaosPath) -> None:
    n = 32
    barrier = threading.Barrier(n)
    contents = {i: f"print({i})\n" for i in range(n)}

    def call(i: int) -> tuple[int, str]:
        barrier.wait(10)
        return i, common._create_script_file(contents[i], ext=".py")

    with ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(call, range(n)))

    paths = [p for _, p in results]
    assert len(set(paths)) == n
    for i, p in results:
        assert Path(p).exists()
        assert Path(p).read_text(encoding="utf-8") == contents[i]


async def test_async_export_unique_names(temp_work_dir: KaosPath) -> None:
    results = await asyncio.gather(
        *[
            common._export_to_temp_file_async(None, f"payload-{i}", ext=".txt")
            for i in range(16)
        ]
    )
    names = [name for name, _ in results]
    assert len(set(names)) == 16
    assert all(new_id for _, new_id in results)
    for i, (name, _) in enumerate(results):
        assert Path(name).read_text(encoding="utf-8") == f"payload-{i}"
    normalized = names[0].replace("\\", "/")
    assert re.search(r"(?:^|/)\.kimix_cache/tmp_\d+/\d+\.txt$", normalized)


async def test_async_export_same_key_appends_atomically(
    temp_work_dir: KaosPath,
) -> None:
    key = Path(f"shared-{uuid.uuid4().hex}")
    chunks = [f"[chunk-{i:02d}]" for i in range(12)]
    results = await asyncio.gather(
        *[
            common._export_to_temp_file_async(key, chunk, ext=".txt")
            for chunk in chunks
        ]
    )
    names = {name for name, _ in results}
    assert len(names) == 1
    final = Path(names.pop()).read_text(encoding="utf-8")
    assert len(final) == sum(len(c) for c in chunks)
    for chunk in chunks:
        assert final.count(chunk) == 1


async def test_async_export_same_key_across_threads_and_loops(
    temp_work_dir: KaosPath,
) -> None:
    key = Path(f"shared-threads-{uuid.uuid4().hex}")
    chunks = [f"<chunk-{i:02d}>" for i in range(10)]
    errors: list[BaseException] = []
    names: list[str] = []
    lock = threading.Lock()

    def worker(subset: list[str]) -> None:
        async def main() -> None:
            for chunk in subset:
                name, _ = await common._export_to_temp_file_async(
                    key, chunk, ext=".txt"
                )
                with lock:
                    names.append(name)

        try:
            asyncio.run(main())
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(chunks[:5],)),
        threading.Thread(target=worker, args=(chunks[5:],)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(15)
    assert not any(t.is_alive() for t in threads)
    assert errors == []
    assert len(set(names)) == 1
    final = Path(names[0]).read_text(encoding="utf-8")
    assert len(final) == sum(len(c) for c in chunks)
    for chunk in chunks:
        assert final.count(chunk) == 1


def test_sync_export_same_key_thread_safe(temp_work_dir: KaosPath) -> None:
    key = Path(f"sync-shared-{uuid.uuid4().hex}")
    chunks = [f"[s{i:02d}]" for i in range(16)]
    barrier = threading.Barrier(len(chunks))

    def call(chunk: str) -> tuple[str, bool]:
        barrier.wait(10)
        return common._export_to_temp_file(key, chunk, ext=".txt")

    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        results = list(ex.map(call, chunks))
    names = {name for name, _ in results}
    assert len(names) == 1
    final = Path(names.pop()).read_text(encoding="utf-8")
    assert len(final) == sum(len(c) for c in chunks)
    for chunk in chunks:
        assert final.count(chunk) == 1


def test_sync_unique_export_does_not_register_path_lock() -> None:
    before = len(common._SYNC_TEMP_LOCKS)
    for i in range(4):
        name, new_id = common._export_to_temp_file(None, f"unique-{i}", ext=".nested")
        assert new_id
        assert Path(name).read_text(encoding="utf-8") == f"unique-{i}"
    assert len(common._SYNC_TEMP_LOCKS) == before


def test_new_keyed_export_overwrites_stale_temp_file() -> None:
    ext = ".stale-sync"
    with common._TEMP_LOCK:
        stale_id = common._temp_idx
    stale = common._temp_folder / f"{stale_id}{ext}"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("stale", encoding="utf-8")
    key = Path(f"stale-key-{uuid.uuid4().hex}")
    name, new_id = common._export_to_temp_file(key, "fresh", ext=ext)
    assert new_id
    assert Path(name).read_text(encoding="utf-8") == "fresh"


async def test_new_keyed_async_export_overwrites_stale_temp_file() -> None:
    ext = ".stale-async"
    with common._TEMP_LOCK:
        stale_id = common._temp_idx
    stale = common._temp_folder / f"{stale_id}{ext}"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("stale", encoding="utf-8")
    key = Path(f"stale-key-{uuid.uuid4().hex}")
    name, new_id = await common._export_to_temp_file_async(key, "fresh", ext=ext)
    assert new_id
    assert Path(name).read_text(encoding="utf-8") == "fresh"
