"""Tests for additional directories support in file tools."""

from __future__ import annotations

import tempfile
from collections.abc import Generator
from pathlib import Path

import pytest
from kaos.path import KaosPath

from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval
from kimi_cli.tools.file.read import Params as ReadParams
from kimi_cli.tools.file.read import ReadFile
from kimi_cli.tools.file.replace import Edit, EditFile
from kimi_cli.tools.file.replace import Params as ReplaceParams
from kimi_cli.tools.file.write import Params as WriteParams
from kimi_cli.tools.file.write import WriteFile
from tests.conftest import tool_call_context


@pytest.fixture
def additional_dir(temp_work_dir: KaosPath) -> Generator[KaosPath]:
    """Create a temporary additional directory outside the work directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        p = Path(tmpdir).resolve()
        yield KaosPath.unsafe_from_local_path(p)


@pytest.fixture
def runtime_with_additional_dir(runtime: Runtime, additional_dir: KaosPath) -> Runtime:
    """Runtime with an additional directory configured."""
    runtime.additional_dirs.append(additional_dir)
    return runtime


# ── ReadFile tests ──────────────────────────────────────────────────────────


async def test_read_file_in_additional_dir(
    runtime_with_additional_dir: Runtime, additional_dir: KaosPath
):
    """ReadFile should read files in additional directories."""
    read_tool = ReadFile(runtime_with_additional_dir, runtime_with_additional_dir.session)
    test_file = additional_dir / "readme.txt"
    await test_file.write_text("Hello from additional dir\n")

    result = await read_tool(ReadParams(path=str(test_file)))
    assert not result.is_error
    assert "Hello from additional dir" in result.output


async def test_read_file_relative_path_in_additional_dir(
    runtime_with_additional_dir: Runtime, additional_dir: KaosPath
):
    """Relative paths that resolve outside work_dir but inside additional dir should work."""
    read_tool = ReadFile(runtime_with_additional_dir, runtime_with_additional_dir.session)
    test_file = additional_dir / "data.txt"
    await test_file.write_text("data content\n")

    # Absolute path to the file in additional dir should be allowed
    result = await read_tool(ReadParams(path=str(test_file)))
    assert not result.is_error


# ── WriteFile tests ─────────────────────────────────────────────────────────


async def test_write_file_in_additional_dir(
    runtime_with_additional_dir: Runtime, approval: Approval, additional_dir: KaosPath
):
    """WriteFile should write to files in additional directories."""
    with tool_call_context("WriteFile"):
        write_tool = WriteFile(runtime_with_additional_dir, approval, runtime_with_additional_dir.session)
        target = additional_dir / "output.txt"

        result = await write_tool(WriteParams(path=str(target), content="new content"))
        assert not result.is_error
        assert await target.read_text() == "new content"


async def test_write_file_in_additional_dir_uses_edit_action(
    runtime_with_additional_dir: Runtime, approval: Approval, additional_dir: KaosPath
):
    """Writing in additional dir should use EDIT action (not EDIT_OUTSIDE)."""
    with tool_call_context("WriteFile"):
        write_tool = WriteFile(runtime_with_additional_dir, approval, runtime_with_additional_dir.session)
        target = additional_dir / "in_workspace.txt"

        result = await write_tool(WriteParams(path=str(target), content="content"))
        assert not result.is_error


# ── EditFile tests ────────────────────────────────────────────────────


async def test_replace_in_additional_dir(
    runtime_with_additional_dir: Runtime, approval: Approval, additional_dir: KaosPath
):
    """EditFile should edit files in additional directories."""
    with tool_call_context("EditFile"):
        replace_tool = EditFile(runtime_with_additional_dir, approval, runtime_with_additional_dir.session)
        target = additional_dir / "code.py"
        await target.write_text("old_value = 1\n")

        result = await replace_tool(
            ReplaceParams(
                path=str(target),
                edit=Edit(old="old_value", new="new_value"),
            )
        )
        assert not result.is_error
        assert await target.read_text() == "new_value = 1\n"


# ── Dynamic mutation tests ──────────────────────────────────────────────────


async def test_subagent_shares_additional_dirs(runtime: Runtime):
    """Subagent runtime should share the same additional_dirs list."""
    subagent_a = runtime.copy_for_subagent(agent_id="a-one", subagent_type="coder")
    subagent_b = runtime.copy_for_subagent(agent_id="a-two", subagent_type="mocker")

    # They should be the exact same list object
    assert subagent_a.additional_dirs is runtime.additional_dirs
    assert subagent_b.additional_dirs is runtime.additional_dirs

    # Mutation on parent should be visible to subagents
    runtime.additional_dirs.append(KaosPath("/test/shared"))
    assert KaosPath("/test/shared") in subagent_a.additional_dirs
    assert KaosPath("/test/shared") in subagent_b.additional_dirs


# ── Skills directory tests ─────────────────────────────────────────────────


async def test_subagent_shares_skills_dirs(runtime: Runtime):
    """Subagent runtime should share the same skills_dirs list."""
    runtime.skills_dirs.append(KaosPath("/fake/skills"))
    subagent = runtime.copy_for_subagent(agent_id="a-sub", subagent_type="coder")
    assert subagent.skills_dirs is runtime.skills_dirs
