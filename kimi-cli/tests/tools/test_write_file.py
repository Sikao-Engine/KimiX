"""Tests for the write_file tool."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from kaos.path import KaosPath

from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval, ApprovalResult
from kimi_cli.tools.file.read import Params as ReadParams
from kimi_cli.tools.file.read import ReadFile
from kimi_cli.tools.file.write import Params, WriteFile
from tests.conftest import tool_call_context


async def test_write_new_file(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """New file reports Created file successfully: <rel_path> in output."""
    file_path = temp_work_dir / "new_file.txt"
    result = await write_file_tool(Params(path=str(file_path), content="hello world"))
    assert not result.is_error
    assert result.output == "Created file successfully: new_file.txt"
    assert result.message == ""
    assert "Current size" not in result.output and "Verified:" not in result.output
    assert await file_path.read_text() == "hello world"


async def test_overwrite_existing_file(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Existing file reports Wrote file successfully: <rel_path> in output."""
    file_path = temp_work_dir / "existing.txt"
    await file_path.write_text("old content")
    result = await write_file_tool(Params(path=str(file_path), content="new content"))
    assert not result.is_error
    assert result.output == "Wrote file successfully: existing.txt"
    assert result.message == ""
    assert await file_path.read_text() == "new content"


async def test_append_to_file(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Append mode reports Appended to file: <rel_path>."""
    file_path = temp_work_dir / "append.txt"
    await file_path.write_text("line 1\n")
    result = await write_file_tool(
        Params(path=str(file_path), content="line 2\n", mode="append")
    )
    assert not result.is_error
    assert result.output == "Appended to file: append.txt"
    assert result.message == ""
    assert await file_path.read_text() == "line 1\nline 2\n"


async def test_write_unicode_content(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Test writing unicode content."""
    file_path = temp_work_dir / "unicode.txt"
    content = "Hello 世界 🌍\nUnicode: café, naïve, résumé"

    result = await write_file_tool(Params(path=str(file_path), content=content))

    assert not result.is_error
    assert await file_path.exists()
    assert await file_path.read_text(encoding="utf-8") == content


async def test_write_empty_content(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Test writing empty content."""
    file_path = temp_work_dir / "empty.txt"
    content = ""

    result = await write_file_tool(Params(path=str(file_path), content=content))

    assert not result.is_error
    assert await file_path.exists()
    assert await file_path.read_text() == content


async def test_write_multiline_content(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Test writing multiline content."""
    file_path = temp_work_dir / "multiline.txt"
    content = "Line 1\nLine 2\nLine 3\n"

    result = await write_file_tool(Params(path=str(file_path), content=content))

    assert not result.is_error
    assert await file_path.read_text() == content


async def test_write_with_relative_path(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Test writing with a relative path inside the work directory."""
    relative_dir = temp_work_dir / "relative" / "path"
    await relative_dir.mkdir(parents=True, exist_ok=True)

    result = await write_file_tool(Params(path="relative/path/file.txt", content="content"))

    assert not result.is_error
    assert await (temp_work_dir / "relative" / "path" / "file.txt").read_text() == "content"


async def test_write_outside_work_directory(write_file_tool: WriteFile, outside_file: Path):
    """Test writing outside the working directory with an absolute path."""
    result = await write_file_tool(Params(path=str(outside_file), content="content"))

    assert not result.is_error
    assert outside_file.read_text() == "content"


async def test_write_outside_work_directory_with_prefix(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """Paths sharing the same prefix as work dir should still be writable with absolute paths."""
    base = Path(str(temp_work_dir))
    sneaky_dir = base.parent / f"{base.name}-sneaky"
    sneaky_dir.mkdir(parents=True, exist_ok=True)
    sneaky_file = sneaky_dir / "file.txt"

    result = await write_file_tool(Params(path=str(sneaky_file), content="content"))

    assert not result.is_error
    assert sneaky_file.read_text() == "content"


async def test_write_to_nonexistent_directory(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Test writing to a non-existent directory auto-creates parents."""
    file_path = temp_work_dir / "nonexistent" / "file.txt"

    result = await write_file_tool(Params(path=str(file_path), content="content"))

    assert not result.is_error
    assert await file_path.exists()
    assert await file_path.read_text() == "content"


async def test_append_to_nonexistent_file(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Append to missing file creates it and reports Appended to file:."""
    file_path = temp_work_dir / "new_append.txt"
    result = await write_file_tool(
        Params(path=str(file_path), content="first line\n", mode="append")
    )
    assert not result.is_error
    assert result.output == "Appended to file: new_append.txt"
    assert await file_path.read_text() == "first line\n"


async def test_write_large_content(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Test writing large content."""
    file_path = temp_work_dir / "large.txt"
    content = "Large content line\n" * 1000

    result = await write_file_tool(Params(path=str(file_path), content=content))

    assert not result.is_error
    assert await file_path.exists()
    assert await file_path.read_text() == content


# --- Comprehensive edge-case tests ---


async def test_write_empty_path(write_file_tool: WriteFile):
    """Test writing with an empty path."""
    result = await write_file_tool(Params(path="", content="content"))
    assert result.is_error
    assert "File path cannot be empty" in result.message


async def test_write_relative_path_outside_workspace(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """Test writing with a relative path that resolves outside the workspace."""
    result = await write_file_tool(Params(path="../outside.txt", content="content"))
    assert result.is_error
    assert "absolute path" in result.message.lower()


async def test_write_to_directory(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Test writing to an existing directory path."""
    dir_path = temp_work_dir / "subdir"
    await dir_path.mkdir()

    result = await write_file_tool(Params(path=str(dir_path), content="content"))
    assert result.is_error
    assert "is a directory" in result.message


async def test_write_valid_json(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Test writing valid JSON content succeeds."""
    file_path = temp_work_dir / "test.json"
    content = '{"key": "value", "num": 42}'

    result = await write_file_tool(Params(path=str(file_path), content=content))
    assert not result.is_error
    assert await file_path.read_text() == content


async def test_write_invalid_json(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """auto_fix_json=False default writes new malformed JSON verbatim (no auto-repair)."""
    file_path = temp_work_dir / "test.json"
    content = '{"key": broken}'
    result = await write_file_tool(Params(path=str(file_path), content=content))
    assert not result.is_error
    assert result.message == ""
    assert result.output.startswith("Created file successfully: test.json\n")
    assert "Warning: format check reported an issue (file was written):" in result.output
    assert "JSON decode error" in result.output
    assert "JSON auto-repair" not in result.output
    assert Path(str(file_path)).read_bytes() == content.encode("utf-8")


async def test_write_valid_xml(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Test writing valid XML content succeeds."""
    file_path = temp_work_dir / "test.xml"
    content = "<root><item>value</item></root>"

    result = await write_file_tool(Params(path=str(file_path), content=content))
    assert not result.is_error
    assert await file_path.read_text() == content


async def test_write_invalid_xml(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Invalid new XML is written verbatim and warned about (no false ERROR state)."""
    file_path = temp_work_dir / "test.xml"
    content = "<root><unclosed></root>"
    result = await write_file_tool(Params(path=str(file_path), content=content))
    assert not result.is_error
    assert result.message == ""
    assert "Warning: format check reported an issue (file was written):" in result.output
    assert "XML parse error" in result.output
    assert Path(str(file_path)).read_bytes() == content.encode("utf-8")


async def test_write_invalid_new_python_reverts_not_created(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """New .py with syntax error is rolled back (not created) with clean template."""
    file_path = temp_work_dir / "bad_new.py"
    result = await write_file_tool(Params(path=str(file_path), content="def broken(:\n"))
    assert result.is_error
    assert result.message == (
        "Write not applied to bad_new.py: content would not parse; "
        "the file was left unchanged (not created)."
    )
    assert result.output
    assert len(result.output.splitlines()) <= 20
    assert not await file_path.exists()


async def test_write_invalid_overwrite_python_reverts_restored(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Overwrite breaking existing valid .py restores previous content."""
    file_path = temp_work_dir / "existing_bad.py"
    await file_path.write_text("x = 1\n", encoding="utf-8")
    result = await write_file_tool(Params(path=str(file_path), content="x =\n"))
    assert result.is_error
    assert result.message == (
        "Write not applied to existing_bad.py: content would not parse; "
        "the file was left unchanged (restored previous content)."
    )
    assert result.output
    assert await file_path.read_text() == "x = 1\n"


async def test_write_approval_rejected(runtime: Runtime, session, temp_work_dir: KaosPath):
    """Test that a rejected approval returns a ToolRejectedError."""
    file_path = temp_work_dir / "test.txt"

    approval = Approval(yolo=False)
    request_mock = AsyncMock(return_value=ApprovalResult(approved=False))
    approval.request = cast(Any, request_mock)

    with tool_call_context("WriteFile"):
        tool = WriteFile(runtime, approval, session)
        result = await tool(Params(path=str(file_path), content="content"))

    assert result.is_error
    assert "rejected" in result.message.lower()
    request_mock.assert_awaited_once()


async def test_write_exception_during_write(runtime: Runtime, session, temp_work_dir: KaosPath):
    """Test that an exception during write is handled gracefully."""
    file_path = temp_work_dir / "test.txt"
    with tool_call_context("WriteFile"):
        tool = WriteFile(runtime, Approval(yolo=True), session)
        # Local writes go through the atomic helper (temp sibling + replace).
        with patch(
            "kimi_cli.utils.io.atomic_write_text", side_effect=OSError("disk full")
        ):
            result = await tool(Params(path=str(file_path), content="content"))
    assert result.is_error
    assert "Failed to write" in result.message
    assert "disk full" in result.message
    assert "Failed to write" in result.message
    assert "disk full" in result.message


# --- [out of work-dir] warning tests ---


async def test_write_outside_work_dir_has_warning(write_file_tool: WriteFile, outside_file: Path):
    """Writing outside work-dir reports absolute forward-slash path in output."""
    result = await write_file_tool(Params(path=str(outside_file), content="content"))
    assert not result.is_error
    assert result.message == ""
    assert result.output.startswith("Created file successfully: ") or result.output.startswith("Wrote file successfully: ")
    assert "\\" not in result.output


async def test_write_inside_work_dir_no_warning(write_file_tool: WriteFile, temp_work_dir: KaosPath):
    """Writing inside work-dir should NOT include [out of work-dir] in message."""
    file_path = temp_work_dir / "inside.txt"
    result = await write_file_tool(Params(path=str(file_path), content="content"))
    assert not result.is_error
    assert "[out of work-dir]" not in result.message


async def test_write_outside_work_dir_error_has_warning(
    write_file_tool: WriteFile, outside_file: Path
):
    """Directory outside work-dir error reports path clearly."""
    outside_dir = outside_file.parent / "outside_dir"
    outside_dir.mkdir(parents=True, exist_ok=True)
    result = await write_file_tool(Params(path=str(outside_dir), content="content"))
    assert result.is_error
    assert result.message.startswith("Path is a directory, not a file: ")


async def test_write_outside_relative_path_error_has_warning(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """Relative path outside workspace error should include [out of work-dir]."""
    result = await write_file_tool(Params(path="../outside.txt", content="content"))
    assert result.is_error
    assert "[out of work-dir]" in result.message


# --- FileMTime guard removed tests ---


async def test_write_after_file_changed_succeeds(
    write_file_tool: WriteFile, temp_work_dir: KaosPath, session
):
    """Write to tracked file succeeds with clean Wrote template."""
    file_path = temp_work_dir / "changed.txt"
    await file_path.write_text("original content")
    from kimi_cli.utils.path import kaos_path_from_user_input
    key = str(kaos_path_from_user_input(str(file_path)).canonical())
    st = await file_path.stat()
    session.file_mtime._times[key] = st.st_mtime

    result = await write_file_tool(Params(path=str(file_path), content="new content"))
    assert not result.is_error
    assert result.output.startswith("Wrote file successfully: changed.txt")
    assert await file_path.read_text() == "new content"


async def test_write_new_file_not_in_dict_succeeds(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """Writing a new file (not in tracker dict) reports Created."""
    file_path = temp_work_dir / "new_untracked.txt"
    result = await write_file_tool(Params(path=str(file_path), content="new content"))
    assert not result.is_error
    assert result.output == "Created file successfully: new_untracked.txt"
    assert await file_path.read_text() == "new content"


def _bump_mtime(path: KaosPath, delta: float = 2.0) -> None:
    """Deterministically move *path*'s mtime forward by *delta* seconds."""
    st = os.stat(str(path))
    os.utime(str(path), (st.st_atime, st.st_mtime + delta))


async def test_write_after_external_modification_succeeds(
    read_file_tool: ReadFile,
    write_file_tool: WriteFile,
    temp_work_dir: KaosPath,
):
    """Read via ReadFile, external modification, then WriteFile still succeeds."""
    file_path = temp_work_dir / "ext_mod.txt"
    await file_path.write_text("original content")
    r = await read_file_tool(ReadParams(path=str(file_path)))
    assert not r.is_error
    _bump_mtime(file_path)

    result = await write_file_tool(Params(path=str(file_path), content="clobbered"))
    assert not result.is_error
    assert result.output.startswith("Wrote file successfully: ext_mod.txt")
    assert await file_path.read_text() == "clobbered"


async def test_write_after_write_without_read_succeeds(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """Two consecutive writes with no read in between both succeed."""
    file_path = temp_work_dir / "double_write.txt"
    result1 = await write_file_tool(Params(path=str(file_path), content="first"))
    assert not result1.is_error
    result2 = await write_file_tool(Params(path=str(file_path), content="second"))
    assert not result2.is_error
    assert result2.output.startswith("Wrote file successfully: double_write.txt")
    assert await file_path.read_text() == "second"


async def test_write_succeeds_after_read(
    read_file_tool: ReadFile,
    write_file_tool: WriteFile,
    temp_work_dir: KaosPath,
):
    """Reading a file via ReadFile legitimizes a subsequent WriteFile."""
    file_path = temp_work_dir / "read_then_write.txt"
    await file_path.write_text("original content")
    r = await read_file_tool(ReadParams(path=str(file_path)))
    assert not r.is_error

    result = await write_file_tool(Params(path=str(file_path), content="new content"))
    assert not result.is_error
    assert result.output.startswith("Wrote file successfully: read_then_write.txt")
    assert await file_path.read_text() == "new content"


async def test_write_message_includes_verification(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """Success output omits old size/verification boilerplate and puts text in output."""
    file_path = temp_work_dir / "verified.txt"
    result = await write_file_tool(Params(path=str(file_path), content="hello world"))
    assert not result.is_error
    assert result.output == "Created file successfully: verified.txt"
    assert result.message == ""
    assert "Verified: size matches." not in result.output
    assert "Current size:" not in result.output


async def test_write_verification_size_mismatch(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """A post-write stat size mismatch reports a verification error."""
    file_path = temp_work_dir / "mismatch.txt"

    class FakeStat:
        st_mode = 0o100644  # regular-file mode so is_dir()/exists() keep working
        st_size = 999999  # wrong size on purpose

    async def fake_stat(self, follow_symlinks: bool = True) -> FakeStat:
        return FakeStat()

    # The real write happens; only the post-write stat reports a wrong size.
    with patch("kaos.path.KaosPath.stat", fake_stat):
        result = await write_file_tool(Params(path=str(file_path), content="hello"))

    assert result.is_error
    assert "verification failed" in result.message.lower()
    assert "Verification failed" in result.brief


# ============================================================================
# Fuzzy mode matching tests
# ============================================================================


class TestWriteFileFuzzyMode:
    """Test fuzzy matching for the mode field."""

    # ── overwrite synonyms ──

    @pytest.mark.parametrize("synonym", [
        "replace", "write", "create", "new", "truncate", "rewrite", "set", "put",
        "over-write", "over_write",
    ])
    async def test_fuzzy_overwrite_synonyms(
        self, write_file_tool: WriteFile, temp_work_dir: KaosPath, synonym: str
    ):
        """All overwrite synonyms should be accepted and canonicalized to 'overwrite'."""
        file_path = temp_work_dir / f"fuzzy_overwrite_{synonym}.txt"
        result = await write_file_tool(Params(path=str(file_path), content="hello", mode=synonym))  # type: ignore[reportArgumentType]
        assert not result.is_error
        assert result.output.startswith("Created file successfully:")
        assert await file_path.read_text() == "hello"

    # ── append synonyms ──

    @pytest.mark.parametrize("synonym", [
        "add", "concat", "concatenate", "extend", "attach", "insert", "prepend", "after",
    ])
    async def test_fuzzy_append_synonyms(
        self, write_file_tool: WriteFile, temp_work_dir: KaosPath, synonym: str
    ):
        """All append synonyms should be accepted and canonicalized to 'append'."""
        file_path = temp_work_dir / f"fuzzy_append_{synonym}.txt"
        result = await write_file_tool(Params(path=str(file_path), content="hello", mode=synonym))  # type: ignore[reportArgumentType]
        assert not result.is_error
        assert result.output.startswith("Appended to file:")

    async def test_fuzzy_mode_case_insensitive(
        self, write_file_tool: WriteFile, temp_work_dir: KaosPath
    ):
        """Mode should be case-insensitive."""
        file_path = temp_work_dir / "case_test.txt"
        result = await write_file_tool(Params(path=str(file_path), content="x", mode="OVERWRITE"))  # type: ignore[reportArgumentType]
        assert not result.is_error
        assert result.message == "" and "file successfully:" in result.output.lower()

    async def test_fuzzy_mode_strips_whitespace(
        self, write_file_tool: WriteFile, temp_work_dir: KaosPath
    ):
        """Mode should be stripped of surrounding whitespace."""
        file_path = temp_work_dir / "strip_test.txt"
        result = await write_file_tool(Params(path=str(file_path), content="x", mode="  append  "))  # type: ignore[reportArgumentType]
        assert not result.is_error
        assert result.message == "" and result.output.startswith("Appended to file:")

    # ── invalid modes ──


# ── New params tests ─────────────────────────────────────────────────────────


async def test_auto_fix_json_enabled_repairs_broken_json(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """Explicit auto_fix_json=True repairs broken JSON (opt-in only)."""
    file_path = temp_work_dir / "config.json"
    broken_json = '{"key": "value"'
    result = await write_file_tool(
        Params(path=str(file_path), content=broken_json, auto_fix_json=True)
    )
    assert not result.is_error
    written = await file_path.read_text()
    assert '"key": "value"' in written
    assert written.strip().endswith("}")


async def test_auto_fix_json_default_false_writes_verbatim(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """Default auto_fix_json=False never silently rewrites content."""
    assert Params(file_path="x.json", content="{}").auto_fix_json is False
    file_path = temp_work_dir / "verbatim.json"
    broken_json = '{"key": "value"'
    result = await write_file_tool(Params(path=str(file_path), content=broken_json))
    assert not result.is_error
    assert Path(str(file_path)).read_bytes() == broken_json.encode("utf-8")


async def test_auto_fix_json_disabled_reports_error(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """auto_fix_json=False writes verbatim and reports advisory format warning."""
    file_path = temp_work_dir / "broken.json"
    broken_json = '{"key": "value"'
    result = await write_file_tool(
        Params(path=str(file_path), content=broken_json, auto_fix_json=False)
    )
    assert not result.is_error
    assert "format check reported an issue" in result.output
    assert "JSON decode error" in result.output
    assert Path(str(file_path)).read_bytes() == broken_json.encode("utf-8")


async def test_mkdir_true_creates_parents(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """mkdir=True (default) creates parent directories."""
    file_path = temp_work_dir / "newdir" / "subdir" / "test.txt"
    result = await write_file_tool(
        Params(path=str(file_path), content="hello", mkdir=True)
    )
    assert not result.is_error
    assert await file_path.exists()
    assert await file_path.read_text() == "hello"


async def test_mkdir_false_fails_on_missing_parent(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """mkdir=False fails when parent directory does not exist."""
    file_path = temp_work_dir / "nonexistent_parent" / "test.txt"
    result = await write_file_tool(
        Params(path=str(file_path), content="hello", mkdir=False)
    )
    assert result.is_error
    assert "Parent directory does not exist" in result.message


async def test_show_diff_includes_diff_in_output(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """show_diff=True includes a diff in the tool output."""
    file_path = temp_work_dir / "diff_test.txt"
    content = "Hello, World!"
    result = await write_file_tool(
        Params(path=str(file_path), content=content, show_diff=True)
    )
    assert not result.is_error
    # Output should be non-empty (diff was included)
    assert len(result.output) > 0
    assert "Diff:" in result.output or "diff" in result.output.lower()


async def test_show_diff_returns_unified_diff_not_dataclass_repr(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """show_diff=True returns a readable unified diff, not a raw dataclass repr.

    Regression: the output used to contain the literal repr of the internal
    DiffDisplayBlock pydantic model (``type='diff' path='...' old_text=...``).
    """
    file_path = temp_work_dir / "diff_repr_test.txt"
    await file_path.write_text("FIRST\nSECOND\nTHIRD\n")

    result = await write_file_tool(
        Params(
            path=str(file_path),
            content="FIRST\nchanged content\nTHIRD\n",
            show_diff=True,
        )
    )

    assert not result.is_error
    output = result.output
    # Standard unified diff markers.
    assert "--- " in output
    assert "+++ " in output
    assert "@@" in output
    # The changed line appears with its +/- prefix.
    assert "-SECOND" in output
    assert "+changed content" in output
    # Must not be a raw dataclass/pydantic model repr.
    assert "type='diff'" not in output
    assert "old_text=" not in output
    assert "new_text=" not in output


# ── JSON auto-repair diff tests ─────────────────────────────────────────────


async def test_json_auto_repair_reported_in_message(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """When explicit auto_fix_json repairs broken JSON, output notes the repair."""
    file_path = temp_work_dir / "repair_test.json"
    broken_json = '{"key": "value"'
    result = await write_file_tool(
        Params(path=str(file_path), content=broken_json, auto_fix_json=True)
    )
    assert not result.is_error
    assert "JSON was auto-repaired" in result.output
    written = await file_path.read_text()
    assert written.strip().endswith("}")


async def test_json_auto_repair_diff_in_output(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """When explicit auto_fix_json repairs broken JSON, the repair diff appears in output."""
    file_path = temp_work_dir / "repair_diff_test.json"
    broken_json = '{"key": "value"'
    result = await write_file_tool(
        Params(path=str(file_path), content=broken_json, auto_fix_json=True)
    )
    assert not result.is_error
    assert "JSON auto-repair diff" in result.output


async def test_json_auto_repair_disabled_no_diff(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
):
    """When auto_fix_json=False, no repair diff appears and bytes are verbatim."""
    file_path = temp_work_dir / "no_repair.json"
    broken_json = '{"key": "value"'
    result = await write_file_tool(
        Params(path=str(file_path), content=broken_json, auto_fix_json=False)
    )
    assert not result.is_error
    assert "JSON auto-repair diff" not in result.output
    assert Path(str(file_path)).read_bytes() == broken_json.encode("utf-8")
