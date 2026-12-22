"""Atomic write tests (D11) for write/edit tools and the io helper.

A failed ``os.replace`` mid-write must leave the original target file intact
and leave zero ``.tmp`` leftovers; WriteFile/EditFile must take the atomic
local path end to end.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from kaos.path import KaosPath

from kimi_cli.tools.file.edit import EditFile
from kimi_cli.tools.file.edit.params import EditParams
from kimi_cli.tools.file.write import Params as WriteParams
from kimi_cli.tools.file.write import WriteFile
from kimi_cli.utils import io as io_mod


def _tmp_leftovers(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".tmp"))


def _failing_replace(src: object, dst: object) -> None:
    raise OSError(errno.EIO, "disk failure")


def _make_session(tmp_path: Path) -> MagicMock:
    session = MagicMock()
    session.custom_data = {}
    session.custom_config = {"config_json": {}}
    session.id = "atomic-write-test"
    session.work_dir = KaosPath(str(tmp_path))
    session.file_mtime = MagicMock()
    session.file_mtime.mark_dirty = MagicMock(return_value=True)
    return session


def _make_runtime(tmp_path: Path) -> MagicMock:
    runtime = MagicMock()
    runtime.builtin_args.KIMI_WORK_DIR = KaosPath(str(tmp_path))
    runtime.additional_dirs = []
    return runtime


def _write_tool(tmp_path: Path) -> WriteFile:
    approval = AsyncMock()
    approval.request = AsyncMock(return_value=True)
    return WriteFile(runtime=_make_runtime(tmp_path), approval=approval, session=_make_session(tmp_path))


def _edit_tool(tmp_path: Path) -> EditFile:
    approval = AsyncMock()
    approval.request = AsyncMock(return_value=True)
    return EditFile(runtime=_make_runtime(tmp_path), approval=approval, session=_make_session(tmp_path))


# ---------------------------------------------------------------------------
# io helper: mid-write os.replace failure
# ---------------------------------------------------------------------------


def test_atomic_write_text_replace_failure_keeps_target_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "data.txt"
    target.write_text("ORIGINAL", encoding="utf-8")
    monkeypatch.setattr(os, "replace", _failing_replace)

    with pytest.raises(OSError):
        io_mod.atomic_write_text(target, "NEW CONTENT")

    assert target.read_text(encoding="utf-8") == "ORIGINAL"
    assert _tmp_leftovers(tmp_path) == []


def test_atomic_write_text_async_uses_atomic_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "async.txt"
    target.write_text("ORIGINAL", encoding="utf-8")
    monkeypatch.setattr(os, "replace", _failing_replace)

    import asyncio

    with pytest.raises(OSError):
        asyncio.run(io_mod.atomic_write_text_async(target, "NEW CONTENT"))

    assert target.read_text(encoding="utf-8") == "ORIGINAL"
    assert _tmp_leftovers(tmp_path) == []


# ---------------------------------------------------------------------------
# End-to-end: WriteFile / EditFile use the atomic path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_tool_atomic_failure_keeps_original_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "existing.txt"
    target.write_text("ORIGINAL CONTENT", encoding="utf-8")
    monkeypatch.setattr(os, "replace", _failing_replace)

    tool = _write_tool(tmp_path)
    result = await tool(
        WriteParams(path=str(target), content="NEW CONTENT", connect=False)
    )

    assert result.is_error
    assert target.read_text(encoding="utf-8") == "ORIGINAL CONTENT"
    assert _tmp_leftovers(tmp_path) == []


@pytest.mark.asyncio
async def test_write_tool_success_publishes_atomically(tmp_path: Path) -> None:
    target = tmp_path / "success.txt"
    tool = _write_tool(tmp_path)
    result = await tool(
        WriteParams(path=str(target), content="hello atomic", connect=False)
    )
    assert not result.is_error
    assert target.read_text(encoding="utf-8") == "hello atomic"
    assert _tmp_leftovers(tmp_path) == []


@pytest.mark.asyncio
async def test_write_tool_replace_failure_during_edit_keeps_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "edit_me.txt"
    target.write_text("hello\nworld\n", encoding="utf-8")
    monkeypatch.setattr(os, "replace", _failing_replace)

    tool = _edit_tool(tmp_path)
    result = await tool(
        EditParams(
            path=str(target),
            old_string="hello",
            new_string="goodbye",
            connect=False,
        )
    )

    assert result.is_error
    assert target.read_text(encoding="utf-8") == "hello\nworld\n"
    assert _tmp_leftovers(tmp_path) == []


@pytest.mark.asyncio
async def test_edit_tool_success_publishes_atomically(tmp_path: Path) -> None:
    target = tmp_path / "edit_ok.txt"
    target.write_text("alpha\nbeta\n", encoding="utf-8")
    tool = _edit_tool(tmp_path)
    result = await tool(
        EditParams(
            path=str(target),
            old_string="alpha",
            new_string="gamma",
            connect=False,
        )
    )
    assert not result.is_error
    assert target.read_text(encoding="utf-8") == "gamma\nbeta\n"
    assert _tmp_leftovers(tmp_path) == []
