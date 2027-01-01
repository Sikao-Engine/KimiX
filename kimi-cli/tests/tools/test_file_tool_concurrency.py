"""Concurrency tests for the file tools (write/edit/read)."""

from __future__ import annotations

import asyncio
import dataclasses
import threading
from pathlib import Path

import pytest

from kaos.path import KaosPath
from kimi_cli.file_mtine import FileMTime
from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval
from kimi_cli.tools.file import EditFile
from kimi_cli.tools.file.conflict_detect import get_conflict_history
from kimi_cli.tools.file.edit.params import EditParams, ReplaceEditItem
from kimi_cli.tools.file.read import Params as ReadParams
from kimi_cli.tools.file.read import ReadFile
from kimi_cli.tools.file.write import Params as WriteParams
from kimi_cli.tools.file.write import WriteFile
from kimi_cli.vfs import VFS
from kimi_cli.wire.file import WireFile
from tests.conftest import tool_call_context


def _clone_session(session: Session, share_dir: Path, session_id: str) -> Session:
    return dataclasses.replace(
        session,
        id=session_id,
        context_file=share_dir / f"{session_id}.context.jsonl",
        wire_file=WireFile(path=share_dir / f"{session_id}.wire.jsonl"),
        file_mtime=FileMTime(),
        file_snapshot_store=None,
        conflict_history=None,
    )


class _BlockingApproval:
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def request(self, *args, **kwargs):
        self.entered.set()
        await self.release.wait()
        return True


async def test_concurrent_overwrites_preserve_completeness(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
) -> None:
    path = temp_work_dir / "race.txt"
    payload_a = ("A" * 1024 + "\n") * 256
    payload_b = ("B" * 1024 + "\n") * 256
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            write_file_tool(WriteParams(path=str(path), content=payload_a)),
            write_file_tool(WriteParams(path=str(path), content=payload_b)),
        ),
        timeout=15,
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    final = await path.read_text(encoding="utf-8")
    assert final in (payload_a, payload_b)


async def test_concurrent_appends_retain_both(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
) -> None:
    path = temp_work_dir / "append.txt"
    await path.write_text("start\n", encoding="utf-8")
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            write_file_tool(
                WriteParams(path=str(path), content="A-chunk\n", mode="append")
            ),
            write_file_tool(
                WriteParams(path=str(path), content="B-chunk\n", mode="append")
            ),
        ),
        timeout=15,
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    final = await path.read_text(encoding="utf-8")
    assert final in (
        "start\nA-chunk\nB-chunk\n",
        "start\nB-chunk\nA-chunk\n",
    )
    # Clean append outputs carry no size/verification boilerplate; bytes total 22.
    assert r1.message == "" and r2.message == ""
    assert r1.output.startswith("Appended to file: append.txt")
    assert r2.output.startswith("Appended to file: append.txt")
    assert len(final.encode("utf-8")) == 22


async def test_concurrent_appends_when_file_missing(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
) -> None:
    path = temp_work_dir / "new_append.txt"
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            write_file_tool(WriteParams(path=str(path), content="one\n", mode="append")),
            write_file_tool(WriteParams(path=str(path), content="two\n", mode="append")),
        ),
        timeout=15,
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    final = await path.read_text(encoding="utf-8")
    assert final in ("one\ntwo\n", "two\none\n")


async def test_concurrent_edits_non_overlapping_anchors(
    edit_file_tool: EditFile, temp_work_dir: KaosPath
) -> None:
    path = temp_work_dir / "edits.txt"
    await path.write_text("one\ntwo\n", encoding="utf-8")
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            edit_file_tool(
                EditParams(
                    path=str(path),
                    mode="replace",
                    edits=[ReplaceEditItem(old="one", new="ONE")],
                )
            ),
            edit_file_tool(
                EditParams(
                    path=str(path),
                    mode="replace",
                    edits=[ReplaceEditItem(old="two", new="TWO")],
                )
            ),
        ),
        timeout=15,
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    assert await path.read_text(encoding="utf-8") == "ONE\nTWO\n"


async def test_concurrent_edits_same_anchor(
    edit_file_tool: EditFile, temp_work_dir: KaosPath
) -> None:
    path = temp_work_dir / "same.txt"
    await path.write_text("one\ntwo\n", encoding="utf-8")
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            edit_file_tool(
                EditParams(
                    path=str(path),
                    mode="replace",
                    edits=[ReplaceEditItem(old="one", new="AAA")],
                )
            ),
            edit_file_tool(
                EditParams(
                    path=str(path),
                    mode="replace",
                    edits=[ReplaceEditItem(old="one", new="BBB")],
                )
            ),
        ),
        timeout=15,
    )
    successes = [r for r in (r1, r2) if not r.is_error]
    failures = [r for r in (r1, r2) if r.is_error]
    assert len(successes) == 1
    assert len(failures) == 1
    assert (
        failures[0].brief == "No replacements made"
        and "Could not find old_string" in failures[0].message
    ) or "stale" in failures[0].message.lower()
    final = await path.read_text(encoding="utf-8")
    assert final in ("AAA\ntwo\n", "BBB\ntwo\n")


async def test_write_overwrite_vs_edit(
    write_file_tool: WriteFile, edit_file_tool: EditFile, temp_work_dir: KaosPath
) -> None:
    path = temp_work_dir / "mixed.txt"
    await path.write_text("one\ntwo\n", encoding="utf-8")
    r_write, r_edit = await asyncio.wait_for(
        asyncio.gather(
            write_file_tool(WriteParams(path=str(path), content="NEW\n")),
            edit_file_tool(
                EditParams(
                    path=str(path),
                    mode="replace",
                    edits=[ReplaceEditItem(old="one", new="ONE")],
                )
            ),
        ),
        timeout=15,
    )
    assert not r_write.is_error, r_write.message
    final = await path.read_text(encoding="utf-8")
    assert final in ("NEW\n", "ONE\ntwo\n")
    if not r_edit.is_error:
        assert final == "ONE\ntwo\n"
    else:
        assert final == "NEW\n"


async def test_concurrent_sloppy_edits_reversed_targets(
    edit_file_tool: EditFile, temp_work_dir: KaosPath
) -> None:
    a = temp_work_dir / "a.txt"
    b = temp_work_dir / "b.txt"
    await a.write_text("a1 = one\na2 = two\n", encoding="utf-8")
    await b.write_text("b1 = one\nb2 = two\n", encoding="utf-8")
    sloppy_a = (
        f"§{a}\n"
        "a1 = ⟪one│ONE⟫\n"
        f"§{b}\n"
        "b1 = ⟪one│ONE⟫\n"
    )
    sloppy_b = (
        f"§{b}\n"
        "b2 = ⟪two│TWO⟫\n"
        f"§{a}\n"
        "a2 = ⟪two│TWO⟫\n"
    )
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            edit_file_tool(EditParams(input=sloppy_a)),
            edit_file_tool(EditParams(input=sloppy_b)),
        ),
        timeout=15,
    )
    # Locks are acquired in one canonical order and held for both files, so
    # reversed target lists cannot deadlock.  The second serialized sloppy
    # call then hits the existing staleness guard ("written after the last
    # read") before writing anything: exactly one call succeeds.
    successes = [r for r in (r1, r2) if not r.is_error]
    failures = [r for r in (r1, r2) if r.is_error]
    assert len(successes) == 1, [r.message for r in (r1, r2)]
    assert len(failures) == 1
    assert "changed externally or was written after the last read" in failures[0].message
    final_a = await a.read_text(encoding="utf-8")
    final_b = await b.read_text(encoding="utf-8")
    if not r1.is_error:
        assert final_a == "a1 = ONE\na2 = two\n"
        assert final_b == "b1 = ONE\nb2 = two\n"
    else:
        assert final_a == "a1 = one\na2 = TWO\n"
        assert final_b == "b1 = one\nb2 = TWO\n"


async def test_sloppy_concurrent_with_edit(
    edit_file_tool: EditFile, temp_work_dir: KaosPath
) -> None:
    a = temp_work_dir / "sa.txt"
    b = temp_work_dir / "sb.txt"
    await a.write_text("a1 = one\na2 = two\n", encoding="utf-8")
    await b.write_text("b1 = one\nb2 = two\n", encoding="utf-8")
    sloppy = (
        f"§{a}\n"
        "a2 = ⟪two│TWO⟫\n"
        f"§{b}\n"
        "b2 = ⟪two│TWO⟫\n"
    )
    r_sloppy, r_edit = await asyncio.wait_for(
        asyncio.gather(
            edit_file_tool(EditParams(input=sloppy)),
            edit_file_tool(
                EditParams(
                    path=str(a),
                    mode="replace",
                    edits=[ReplaceEditItem(old="one", new="ONE")],
                )
            ),
        ),
        timeout=15,
    )
    assert not r_sloppy.is_error, r_sloppy.message
    assert not r_edit.is_error, r_edit.message
    assert await a.read_text(encoding="utf-8") == "a1 = ONE\na2 = TWO\n"
    assert await b.read_text(encoding="utf-8") == "b1 = one\nb2 = TWO\n"


OURS = "<" * 7
SEP = "=" * 7
THEIRS = ">" * 7


def _conflicted(before: str = "top", after: str = "bottom") -> str:
    return (
        f"{before}\n{OURS} HEAD\nours side\n{SEP}\n"
        f"theirs side\n{THEIRS} feature/x\n{after}\n"
    )


async def test_conflict_uri_write_concurrent_with_edit(
    write_file_tool: WriteFile,
    edit_file_tool: EditFile,
    read_file_tool: ReadFile,
    session: Session,
    temp_work_dir: KaosPath,
) -> None:
    path = temp_work_dir / "conf.txt"
    await path.write_text(_conflicted(), encoding="utf-8")
    await read_file_tool(ReadParams(path=str(path)))
    assert get_conflict_history(session).entries()

    r_conflict, r_edit = await asyncio.wait_for(
        asyncio.gather(
            write_file_tool(
                WriteParams(
                    file_path=f"{path}:conflict://1",
                    content="@ours",
                    mode="overwrite",
                )
            ),
            edit_file_tool(
                EditParams(
                    path=str(path),
                    mode="replace",
                    edits=[ReplaceEditItem(old="bottom", new="BOTTOM")],
                    allow_conflicts=True,
                )
            ),
        ),
        timeout=15,
    )
    assert not r_conflict.is_error, r_conflict.message
    assert not r_edit.is_error, r_edit.message
    final = await path.read_text(encoding="utf-8")
    assert "ours side" in final
    assert "BOTTOM" in final
    assert OURS not in final and THEIRS not in final
    assert get_conflict_history(session).entries() == []


async def test_bulk_conflict_uri_write_concurrent_with_other_writes(
    write_file_tool: WriteFile,
    edit_file_tool: EditFile,
    read_file_tool: ReadFile,
    session: Session,
    temp_work_dir: KaosPath,
) -> None:
    f1 = temp_work_dir / "bulk1.txt"
    f2 = temp_work_dir / "bulk2.txt"
    await f1.write_text(_conflicted(), encoding="utf-8")
    await f2.write_text(_conflicted(), encoding="utf-8")
    await read_file_tool(ReadParams(path=[str(f1), str(f2)]))
    assert len(get_conflict_history(session).entries()) == 2

    r_bulk, r_edit = await asyncio.wait_for(
        asyncio.gather(
            write_file_tool(
                WriteParams(
                    file_path="conflict://*",
                    content="@ours",
                    mode="overwrite",
                )
            ),
            edit_file_tool(
                EditParams(
                    path=str(f1),
                    mode="replace",
                    edits=[ReplaceEditItem(old="top", new="TOP")],
                    allow_conflicts=True,
                )
            ),
        ),
        timeout=15,
    )
    assert not r_bulk.is_error, r_bulk.message
    assert not r_edit.is_error, r_edit.message
    for f in (f1, f2):
        text = await f.read_text(encoding="utf-8")
        assert OURS not in text and THEIRS not in text
        assert "ours side" in text
    assert "TOP" in await f1.read_text(encoding="utf-8")
    assert get_conflict_history(session).entries() == []


async def test_read_during_write_never_torn(
    write_file_tool: WriteFile,
    read_file_tool: ReadFile,
    session: Session,
    temp_work_dir: KaosPath,
) -> None:
    path = temp_work_dir / "large.txt"
    old_content = "OLD\n" + ("o" * 100 + "\n") * 1500
    new_content = "NEW\n" + ("n" * 100 + "\n") * 1500
    await path.write_text(old_content, encoding="utf-8")

    r_write, r_read = await asyncio.wait_for(
        asyncio.gather(
            write_file_tool(WriteParams(path=str(path), content=new_content)),
            read_file_tool(ReadParams(path=str(path), n_lines=1500)),
        ),
        timeout=20,
    )
    assert not r_write.is_error, r_write.message
    assert not r_read.is_error, r_read.message
    output = r_read.output
    assert ("OLD" in output) != ("NEW" in output)
    assert ("o" * 10 in output) != ("n" * 10 in output)

    final = await path.read_text(encoding="utf-8")
    assert final in (old_content, new_content)
    key = session.file_mtime._resolve(str(path))
    assert session.file_mtime._read_times.get(key) == Path(str(path)).stat().st_mtime


async def test_cancellation_releases_path_lock(
    runtime: Runtime, session: Session, temp_work_dir: KaosPath
) -> None:
    path = temp_work_dir / "cancel.txt"
    approval = _BlockingApproval()
    tool = WriteFile(runtime, approval, session)  # type: ignore[arg-type]
    with tool_call_context("WriteFile"):
        task = asyncio.create_task(
            tool(WriteParams(path=str(path), content="blocked"))
        )
        await asyncio.wait_for(approval.entered.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # The lock must be free again: an immediate write to the same file
        # succeeds instead of hanging.
        approval.release.set()
        ok = await asyncio.wait_for(
            tool(WriteParams(path=str(path), content="after-cancel")),
            timeout=5,
        )
        assert not ok.is_error, ok.message
    assert await path.read_text(encoding="utf-8") == "after-cancel"
    assert sorted(
        e.name for e in Path(str(temp_work_dir)).iterdir() if e.is_file()
    ) == ["cancel.txt"]


async def test_lock_held_through_parse_guard(
    edit_file_tool: EditFile,
    session: Session,
    temp_work_dir: KaosPath,
    monkeypatch,
) -> None:
    from kimi_cli.tools.file.edit.modes import replace as replace_mod

    path = temp_work_dir / "guard.txt"
    await path.write_text("alpha\nbeta\n", encoding="utf-8")

    allow_finish = asyncio.Event()
    finish_started = asyncio.Event()

    class _SlowGuard:
        reverted: dict = {}

        async def observe_applied(self, *args, **kwargs):
            return None

        async def finish(self, **kwargs):
            finish_started.set()
            await allow_finish.wait()
            return []

    monkeypatch.setattr(
        replace_mod, "create_edit_parse_guard", lambda *a, **k: _SlowGuard()
    )

    task_a = asyncio.create_task(
        edit_file_tool(
            EditParams(
                path=str(path),
                mode="replace",
                edits=[ReplaceEditItem(old="alpha", new="ALPHA")],
            )
        )
    )
    await asyncio.wait_for(finish_started.wait(), timeout=5)
    task_b = asyncio.create_task(
        edit_file_tool(
            EditParams(
                path=str(path),
                mode="replace",
                edits=[ReplaceEditItem(old="beta", new="BETA")],
            )
        )
    )
    await asyncio.sleep(0.05)
    assert not task_b.done()
    allow_finish.set()
    r_a, r_b = await asyncio.wait_for(asyncio.gather(task_a, task_b), timeout=10)
    assert not r_a.is_error, r_a.message
    assert not r_b.is_error, r_b.message
    assert await path.read_text(encoding="utf-8") == "ALPHA\nBETA\n"


async def test_cross_thread_cross_loop_serialization(
    runtime: Runtime,
    approval: Approval,
    session: Session,
    temp_share_dir: Path,
    temp_work_dir: KaosPath,
) -> None:
    path = temp_work_dir / "threads.txt"
    session2 = _clone_session(session, temp_share_dir, "test-thread-2")
    tool1 = WriteFile(runtime, approval, session)
    tool2 = WriteFile(runtime, approval, session2)
    barrier = threading.Barrier(2)
    outcomes: dict[int, list[bool]] = {1: [], 2: []}
    errors: list[BaseException] = []

    def run_tool(index: int, tool: WriteFile) -> None:
        async def main() -> None:
            await asyncio.to_thread(barrier.wait, 5)
            for i in range(5):
                res = await tool(
                    WriteParams(
                        path=str(path),
                        content=f"T{index}-{i}\n",
                        mode="append",
                    )
                )
                outcomes[index].append(res.is_error)

        try:
            with tool_call_context("WriteFile"):
                asyncio.run(main())
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [
        threading.Thread(target=run_tool, args=(1, tool1)),
        threading.Thread(target=run_tool, args=(2, tool2)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert all(not t.is_alive() for t in threads)
    assert errors == []
    assert outcomes[1] == [False] * 5
    assert outcomes[2] == [False] * 5
    final = await path.read_text(encoding="utf-8")
    lines = final.splitlines()
    assert len(lines) == 10
    for i in range(5):
        assert lines.count(f"T1-{i}") == 1
        assert lines.count(f"T2-{i}") == 1


async def test_sloppy_vfs_reads_and_writes_virtual_physical_path(
    runtime: Runtime,
    approval: Approval,
    session: Session,
    temp_work_dir: KaosPath,
    tmp_path: Path,
) -> None:
    work = Path(str(temp_work_dir))
    original = work / "vfs_sloppy.txt"
    original.write_text("a = one\nb = two\n", encoding="utf-8")
    virtual_root = tmp_path / "vfs_sloppy_virtual"
    vfs = VFS(virtual_root, work)
    tool = EditFile(runtime, approval, session, vfs=vfs)
    with tool_call_context("EditFile"):
        result = await asyncio.wait_for(
            tool(EditParams(input=f"§{original}\na = ⟪one│ONE⟫\n")),
            timeout=15,
        )
    assert not result.is_error, result.message
    virtual = virtual_root / "vfs_sloppy.txt"
    assert virtual.read_text(encoding="utf-8") == "a = ONE\nb = two\n"
    # The shared base file is untouched until VFS merge; the edit went to the
    # resolved physical target instead of bypassing the overlay.
    assert original.read_text(encoding="utf-8") == "a = one\nb = two\n"
