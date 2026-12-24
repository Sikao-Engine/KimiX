"""Conflict-marker guard defection tests (RST underline false positives)."""

from __future__ import annotations

from pathlib import Path

import pytest
from kaos.path import KaosPath

from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval
from kimi_cli.tools.file import EditFile
from kimi_cli.tools.file.apply_patch import ApplyPatch
from kimi_cli.tools.file.apply_patch import Params as ApplyPatchParams
from kimi_cli.tools.file.edit.params import EditParams, ReplaceEditItem
from kimi_cli.utils.diff import format_unified_diff
from tests.conftest import tool_call_context

RST_SOURCE = (
    "Iterables\n"
    "=========\n"
    "\n"
    "Section\n"
    "-------\n"
    "\n"
    "x = 1\n"
)


@pytest.fixture
def edit_tool(edit_file_tool: EditFile) -> EditFile:
    return edit_file_tool


@pytest.mark.asyncio
async def test_edit_replace_allows_rst_underlines(edit_tool, temp_work_dir) -> None:
    file_path = Path(str(temp_work_dir)) / "iterables.py"
    file_path.write_text(RST_SOURCE, encoding="utf-8")
    result = await edit_tool(
        EditParams(
            path=str(file_path),
            mode="replace",
            edits=[ReplaceEditItem(old="x = 1", new="x = 2")],
        )
    )
    assert not result.is_error, result.message
    assert "x = 2" in file_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_edit_sloppy_allows_rst_underlines(edit_tool, temp_work_dir) -> None:
    file_path = Path(str(temp_work_dir)) / "iterables2.py"
    file_path.write_text(RST_SOURCE, encoding="utf-8")
    input_text = f"§{file_path}\nx = ⟪1│2⟫\n"
    result = await edit_tool(EditParams(input=input_text))
    assert not result.is_error, result.message
    assert "x = 2" in file_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_edit_refuses_real_conflict_block(edit_tool, temp_work_dir) -> None:
    file_path = Path(str(temp_work_dir)) / "conflict.py"
    original = "before\n<<<<<<< HEAD\nours\n=======\ntheirs\n>>>>>>> branch\nafter\n"
    file_path.write_text(original, encoding="utf-8")
    result = await edit_tool(
        EditParams(
            path=str(file_path),
            mode="replace",
            edits=[ReplaceEditItem(old="before", new="start")],
        )
    )
    assert result.is_error
    assert "Conflict markers detected" in result.message
    assert file_path.read_text(encoding="utf-8") == original


@pytest.mark.asyncio
async def test_edit_refuses_diff3_conflict_block(edit_tool, temp_work_dir) -> None:
    file_path = Path(str(temp_work_dir)) / "diff3.py"
    original = (
        "before\n"
        "<<<<<<< HEAD\n"
        "ours\n"
        "||||||| base\n"
        "base\n"
        "=======\n"
        "theirs\n"
        ">>>>>>> branch\n"
        "after\n"
    )
    file_path.write_text(original, encoding="utf-8")
    result = await edit_tool(
        EditParams(
            path=str(file_path),
            mode="replace",
            edits=[ReplaceEditItem(old="before", new="start")],
        )
    )
    assert result.is_error
    assert "Conflict markers detected" in result.message


@pytest.mark.asyncio
async def test_apply_patch_allows_rst_underlines(
    runtime: Runtime, approval: Approval, session: Session, temp_work_dir: KaosPath
) -> None:
    root = Path(str(temp_work_dir))
    target = root / "rst_file.py"
    target.write_text(RST_SOURCE, encoding="utf-8")
    patch = format_unified_diff(RST_SOURCE, RST_SOURCE.replace("x = 1", "x = 3"), "rst_file.py")
    tool = ApplyPatch(runtime, approval, session)
    with tool_call_context("apply_patch"):
        result = await tool(ApplyPatchParams(patch=patch))
    assert not result.is_error, result.message
    assert "x = 3" in target.read_text(encoding="utf-8")
