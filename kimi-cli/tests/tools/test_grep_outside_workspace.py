"""Grep must never reject a search target with ``Path outside workspace``.

The workspace gate was removed from ``kimi_cli/tools/file/grep_local.py``:
grep is read-only, so a target that resolves outside the session work
directory (a relative ``../`` escape or an absolute path) is searched as
given.  ``glob`` dropped the same restriction earlier, and the read/write
family only requires *absolute* paths outside the work dir.

These tests pin the removal on every entry point of the tool:

* the ripgrep pipeline (plain single path),
* the rich pipeline (line-range selector -> ``_resolve_selector_specs``),
* the pure-Python ``backup_grep`` fallback,
* absolute paths outside the work dir (already allowed, pinned here),
* the *nonexistent* outside path (must fail as "does not exist", not as
  "outside the workspace").
"""

from __future__ import annotations

import inspect
import os
import tempfile
from pathlib import Path

import pytest

import kimi_cli.tools.file.grep_local as grep_local
from kimi_cli.tools.file.grep_local import Grep, Params


@pytest.fixture
def outside_dir():
    """A directory outside the session work dir, with matchable content."""
    with tempfile.TemporaryDirectory(prefix="kimi-grep-outside-") as tmpdir:
        root = Path(tmpdir).resolve()
        (root / "outside.py").write_text("alpha\nbeta NEEDLE_TOK\ngamma\n")
        (root / "sub").mkdir()
        (root / "sub" / "nested.py").write_text("NEEDLE_TOK nested\n")
        yield root


def _relative_to_work_dir(target: Path, work_dir) -> str:
    """Return *target* as a POSIX-style path relative to the work dir."""
    rel = os.path.relpath(str(target), str(work_dir))
    return Path(rel).as_posix()


def _force_backup_engine(tool: Grep) -> None:
    """Disable ripgrep so the call exercises ``backup_grep``."""
    tool._rg_path = None
    tool._rg_path_task = None


# ---------------------------------------------------------------------------
# source-level guard: the gate must stay gone
# ---------------------------------------------------------------------------


def test_no_workspace_gate_in_source():
    """``is_within_workspace`` must not be imported/called by grep_local."""
    source = inspect.getsource(grep_local)
    assert "is_within_workspace" not in source
    assert "kaos_path_from_user_input" not in source
    # The removed rejection message/brief must not come back.
    assert "is outside the workspace" not in source
    assert "Path outside workspace |" not in source


# ---------------------------------------------------------------------------
# ripgrep pipeline
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_relative_parent_dir_search_allowed(
    grep_tool: Grep, temp_work_dir, outside_dir
):
    """A ``../`` relative path outside the work dir is searched, not rejected."""
    rel = _relative_to_work_dir(outside_dir, temp_work_dir)
    result = await grep_tool(
        Params(pattern="NEEDLE_TOK", path=rel, output_mode="files_with_matches")
    )

    assert not result.is_error, result.message
    assert "outside the workspace" not in result.message.lower()
    assert "outside.py" in result.output
    assert "nested.py" in result.output


@pytest.mark.asyncio
async def test_relative_parent_file_content_allowed(
    grep_tool: Grep, temp_work_dir, outside_dir
):
    """A single outside file searched by relative path returns its match line."""
    rel = _relative_to_work_dir(outside_dir / "outside.py", temp_work_dir)
    result = await grep_tool(
        Params(pattern="NEEDLE_TOK", path=rel, output_mode="content")
    )

    assert not result.is_error, result.message
    assert "outside the workspace" not in result.message.lower()
    assert "NEEDLE_TOK" in result.output


@pytest.mark.asyncio
async def test_absolute_path_outside_work_dir_allowed(
    grep_tool: Grep, outside_dir
):
    """Absolute outside paths were allowed before and stay allowed."""
    result = await grep_tool(
        Params(
            pattern="NEEDLE_TOK",
            path=str(outside_dir),
            output_mode="files_with_matches",
        )
    )

    assert not result.is_error, result.message
    assert "outside.py" in result.output


# ---------------------------------------------------------------------------
# rich pipeline (line-range selector -> _resolve_selector_specs)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_relative_selector_outside_work_dir_allowed(
    grep_tool: Grep, temp_work_dir, outside_dir
):
    """``../outside.py:1-2`` goes through the selector resolver and is accepted."""
    rel = _relative_to_work_dir(outside_dir / "outside.py", temp_work_dir)
    result = await grep_tool(
        Params(pattern="NEEDLE_TOK", path=f"{rel}:1-2", output_mode="content")
    )

    assert not result.is_error, result.message
    assert "outside the workspace" not in result.message.lower()
    assert "NEEDLE_TOK" in result.output


@pytest.mark.asyncio
async def test_multi_entry_outside_work_dir_allowed(
    grep_tool: Grep, temp_work_dir, outside_dir
):
    """Multiple entries (rich pipeline) may all live outside the work dir."""
    first = _relative_to_work_dir(outside_dir / "outside.py", temp_work_dir)
    second = _relative_to_work_dir(outside_dir / "sub" / "nested.py", temp_work_dir)
    result = await grep_tool(
        Params(
            pattern="NEEDLE_TOK",
            path=[first, second],
            output_mode="files_with_matches",
        )
    )

    assert not result.is_error, result.message
    assert "outside the workspace" not in result.message.lower()
    assert "outside.py" in result.output
    assert "nested.py" in result.output


# ---------------------------------------------------------------------------
# backup (pure-Python) pipeline
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_backup_relative_path_outside_workspace_allowed(
    grep_tool: Grep, temp_work_dir, outside_dir
):
    """``backup_grep`` accepts relative paths that escape the work dir."""
    _force_backup_engine(grep_tool)
    rel = _relative_to_work_dir(outside_dir, temp_work_dir)
    result = await grep_tool(
        Params(pattern="NEEDLE_TOK", path=rel, output_mode="files_with_matches")
    )

    assert not result.is_error, result.message
    assert "outside the workspace" not in result.message.lower()
    assert "outside.py" in result.output


@pytest.mark.asyncio
async def test_backup_selector_path_outside_workspace_allowed(
    grep_tool: Grep, temp_work_dir, outside_dir
):
    """``backup_grep`` accepts an outside selector path (resolver path)."""
    _force_backup_engine(grep_tool)
    rel = _relative_to_work_dir(outside_dir / "outside.py", temp_work_dir)
    result = await grep_tool(
        Params(pattern="NEEDLE_TOK", path=f"{rel}:1-2", output_mode="content")
    )

    assert not result.is_error, result.message
    assert "outside the workspace" not in result.message.lower()
    assert "NEEDLE_TOK" in result.output


# ---------------------------------------------------------------------------
# failure mode: missing outside paths read as "does not exist"
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_missing_relative_outside_path_is_not_a_workspace_error(
    grep_tool: Grep, temp_work_dir
):
    """A missing outside path fails as a missing path, never via the old gate."""
    missing = _relative_to_work_dir(
        Path(str(temp_work_dir)).parent / "kimi-grep-no-such-dir-xyz", temp_work_dir
    )
    result = await grep_tool(
        Params(pattern="NEEDLE_TOK", path=missing, output_mode="files_with_matches")
    )

    assert result.is_error
    assert "outside the workspace" not in result.message.lower()


@pytest.mark.asyncio
async def test_missing_relative_outside_path_backup_says_does_not_exist(
    grep_tool: Grep, temp_work_dir
):
    """``backup_grep`` reports the missing outside path as "does not exist"."""
    _force_backup_engine(grep_tool)
    missing = _relative_to_work_dir(
        Path(str(temp_work_dir)).parent / "kimi-grep-no-such-dir-xyz", temp_work_dir
    )
    result = await grep_tool(
        Params(pattern="NEEDLE_TOK", path=missing, output_mode="files_with_matches")
    )

    assert result.is_error
    assert "outside the workspace" not in result.message.lower()
    assert "does not exist" in result.message.lower()