"""Concurrency tests for the plan file tools (write_plan/edit_plan/read_plan)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import kimi_cli.tools.note as note_mod
from kimi_cli.session import Session
from kimi_cli.tools.note import (
    Edit,
    EditPlanParams,
    ReadPlanParams,
    WritePlanParams,
    edit_plan,
    read_plan,
    write_plan,
)


@pytest.fixture
def plan_tools(session: Session, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(note_mod, "_enable_plan", True)
    plan_path = tmp_path / "plan.md"
    session.custom_data["plan_writing_path"] = plan_path
    return (
        plan_path,
        write_plan(session=session),
        edit_plan(session=session),
        read_plan(session=session),
    )


async def test_concurrent_write_plan_overwrites(plan_tools) -> None:
    plan_path, writer, _, _ = plan_tools
    payload_a = ("A" * 200 + "\n") * 200
    payload_b = ("B" * 200 + "\n") * 200
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            writer(WritePlanParams(content=payload_a)),
            writer(WritePlanParams(content=payload_b)),
        ),
        timeout=15,
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    assert plan_path.read_text(encoding="utf-8") in (payload_a, payload_b)


async def test_concurrent_write_plan_appends(plan_tools) -> None:
    plan_path, writer, _, _ = plan_tools
    plan_path.write_text("start\n", encoding="utf-8")
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            writer(WritePlanParams(content="chunk-A\n", mode="append")),
            writer(WritePlanParams(content="chunk-B\n", mode="append")),
        ),
        timeout=15,
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    final = plan_path.read_text(encoding="utf-8")
    assert final in (
        "start\nchunk-A\nchunk-B\n",
        "start\nchunk-B\nchunk-A\n",
    )


async def test_concurrent_edit_plan_non_overlapping(plan_tools) -> None:
    plan_path, _, editor, _ = plan_tools
    plan_path.write_text("one\ntwo\n", encoding="utf-8")
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            editor(EditPlanParams(edit=Edit(old="one", new="ONE"))),
            editor(EditPlanParams(edit=Edit(old="two", new="TWO"))),
        ),
        timeout=15,
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    assert plan_path.read_text(encoding="utf-8") == "ONE\nTWO\n"


async def test_concurrent_edit_plan_same_anchor(plan_tools) -> None:
    plan_path, _, editor, _ = plan_tools
    plan_path.write_text("one\ntwo\n", encoding="utf-8")
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            editor(EditPlanParams(edit=Edit(old="one", new="AAA"))),
            editor(EditPlanParams(edit=Edit(old="one", new="BBB"))),
        ),
        timeout=15,
    )
    successes = [r for r in (r1, r2) if not r.is_error]
    failures = [r for r in (r1, r2) if r.is_error]
    assert len(successes) == 1
    assert len(failures) == 1
    assert "No replacements" in failures[0].message
    assert plan_path.read_text(encoding="utf-8") in ("AAA\ntwo\n", "BBB\ntwo\n")


async def test_concurrent_write_plan_and_edit_plan(plan_tools) -> None:
    plan_path, writer, editor, _ = plan_tools
    plan_path.write_text("one\ntwo\n", encoding="utf-8")
    r_write, r_edit = await asyncio.wait_for(
        asyncio.gather(
            writer(WritePlanParams(content="NEW\n")),
            editor(EditPlanParams(edit=Edit(old="one", new="ONE"))),
        ),
        timeout=15,
    )
    assert not r_write.is_error, r_write.message
    final = plan_path.read_text(encoding="utf-8")
    assert final in ("NEW\n", "ONE\ntwo\n")
    if not r_edit.is_error:
        assert final in ("NEW\n", "ONE\ntwo\n")


async def test_concurrent_read_plan_during_overwrites(plan_tools) -> None:
    plan_path, writer, _, reader = plan_tools
    versions = [
        f"VERSION_{i}_START\n"
        + "".join(f"v{i}-line-{j}\n" for j in range(80))
        + f"VERSION_{i}_END\n"
        for i in range(4)
    ]
    plan_path.write_text(versions[0], encoding="utf-8")

    async def write_loop() -> None:
        for version in versions:
            res = await writer(WritePlanParams(content=version))
            assert not res.is_error, res.message

    async def read_loop() -> None:
        for _ in range(12):
            res = await reader(ReadPlanParams(max_char=60000))
            assert not res.is_error, res.message
            out = res.output
            found = [i for i in range(4) if f"VERSION_{i}_START" in out]
            assert len(found) == 1, out[:300]
            i = found[0]
            assert f"VERSION_{i}_END" in out
            assert all(
                f"VERSION_{j}_" not in out for j in range(4) if j != i
            )

    await asyncio.wait_for(
        asyncio.gather(write_loop(), read_loop(), read_loop(), read_loop()),
        timeout=20,
    )


async def test_missing_plan_file_errors_unchanged(plan_tools) -> None:
    plan_path, _, editor, reader = plan_tools
    assert not plan_path.exists()
    r_read = await reader(ReadPlanParams())
    assert r_read.is_error
    assert "does not exist" in r_read.message
    r_edit = await editor(EditPlanParams(edit=Edit(old="a", new="b")))
    assert r_edit.is_error
    assert "does not exist" in r_edit.message
