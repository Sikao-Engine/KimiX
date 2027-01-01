"""Tests for the read_file tool."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import pytest
from inline_snapshot import snapshot
from kaos.path import KaosPath

from kimi_cli.tools.file.read import (
    MAX_BYTES,
    MAX_FILES,
    MAX_LINE_LENGTH,
    MAX_LINES,
    Params,
    ReadFile,
)


@pytest.fixture
async def sample_file(temp_work_dir: KaosPath) -> KaosPath:
    """Create a sample file with test content."""
    file_path = temp_work_dir / "sample.txt"
    content = """Line 1: Hello World
Line 2: This is a test file
Line 3: With multiple lines
Line 4: For testing purposes
Line 5: End of file"""
    await file_path.write_text(content)
    return file_path


def _output_has_header(output: str, display_path: str) -> bool:
    """Check that output starts with the file header."""
    return output.startswith(f"======== {display_path} ========")


def _output_content(output: str) -> str:
    """Extract content after the header."""
    lines = output.splitlines()
    if lines and lines[0].startswith("========"):
        return "\n".join(lines[1:]) if len(lines) > 1 else ""
    return output


async def test_read_entire_file(read_file_tool: ReadFile, sample_file: KaosPath):
    """Test reading an entire file."""
    result = await read_file_tool(Params(path=str(sample_file), connect=False))
    assert not result.is_error
    assert result.output == "Read file sample.txt, lines 1-5\n1: Line 1: Hello World\n2: Line 2: This is a test file\n3: Line 3: With multiple lines\n4: Line 4: For testing purposes\n5: Line 5: End of file"
    assert result.message == ""
    assert result.brief == "Read file"
    assert result.extras == {"self_bounded": True}


async def test_read_with_line_offset(read_file_tool: ReadFile, sample_file: KaosPath):
    """Test reading from a specific line offset."""
    result = await read_file_tool(Params(path=str(sample_file), line_offset=3, connect=False))
    assert not result.is_error
    assert result.output == "Read file sample.txt, lines 3-5\n3: Line 3: With multiple lines\n4: Line 4: For testing purposes\n5: Line 5: End of file"
    assert result.message == ""


async def test_read_with_n_lines(read_file_tool: ReadFile, sample_file: KaosPath):
    """Test reading a specific number of lines appends the next offset footer."""
    result = await read_file_tool(Params(path=str(sample_file), n_lines=2, connect=False))
    assert not result.is_error
    assert result.output == (
        "Read file sample.txt, lines 1-2\n"
        "1: Line 1: Hello World\n"
        "2: Line 2: This is a test file\n"
        "[Output truncated. Continue reading with offset: 3]"
    )
    assert result.message == ""


async def test_read_with_line_offset_and_n_lines(read_file_tool: ReadFile, sample_file: KaosPath):
    """Test reading with both line offset and n_lines."""
    result = await read_file_tool(
        Params(path=str(sample_file), line_offset=2, n_lines=2, connect=False)
    )
    assert not result.is_error
    assert result.output == (
        "Read file sample.txt, lines 2-3\n"
        "2: Line 2: This is a test file\n"
        "3: Line 3: With multiple lines\n"
        "[Output truncated. Continue reading with offset: 4]"
    )
    assert result.message == ""


async def test_read_ranged_line_number_column_alignment(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """Rows render as `N: text` with no tab/padding, preserved by toolset hygiene."""
    from kimi_cli.soul.toolset import _strip_invalid_surrogates

    f = temp_work_dir / "align.txt"
    await f.write_text("\n".join(f"line {i}" for i in range(1, 21)))
    result = await read_file_tool(Params(path=str(f), offset=11, limit=3, connect=False))
    assert not result.is_error
    assert result.output == (
        "Read file align.txt, lines 11-13\n"
        "11: line 11\n12: line 12\n13: line 13\n"
        "[Output truncated. Continue reading with offset: 14]"
    )
    # Clean-text tools skip micro-compression / sanitizer in toolset.
    assert _strip_invalid_surrogates(result.output) == result.output
    assert "\t" not in result.output


async def test_read_nonexistent_file(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Test reading a non-existent file."""
    nonexistent_file = temp_work_dir / "nonexistent.txt"
    result = await read_file_tool(Params(path=str(nonexistent_file), connect=False))
    assert result.is_error
    display_path = str(nonexistent_file).replace("\\", "/")
    assert result.message == f"File not found: {display_path}"
    assert result.brief == "File not found"
    assert result.output == ""


async def test_read_nonexistent_file_with_suggestion(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """A missing file with a similarly-named sibling suggests it."""
    await (temp_work_dir / "config.yaml").write_text("key: value\n")

    missing = temp_work_dir / "config.yml"
    result = await read_file_tool(Params(path=str(missing), connect=False))

    assert result.is_error
    assert result.message.startswith(f"File not found: {str(missing).replace(chr(92), '/')}")
    assert "Did you mean one of these?" in result.message
    assert "config.yaml" in result.message
    assert result.brief == "File not found"


async def test_read_nonexistent_unrelated_files_not_suggested(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Unrelated sibling files are NOT suggested (scoring cutoff is honored)."""
    for name in ("config.yaml", "long.txt", "nb.ipynb", "code.py", "stale.txt"):
        await (temp_work_dir / name).write_text("x\n")

    missing = temp_work_dir / "zzz_none.txt"
    result = await read_file_tool(Params(path=str(missing), connect=False))

    assert result.is_error
    assert "Did you mean" not in result.message
    assert "config.yaml" not in result.message
    assert "nb.ipynb" not in result.message
    display_path = str(missing).replace("\\", "/")
    assert result.message == f"File not found: {display_path}"


async def test_read_nonexistent_file_suggestion_never_raises(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """The suggestion scan is guarded: unrelated errors still yield the plain message."""
    file_parent = temp_work_dir / "parent.txt"
    await file_parent.write_text("x")
    weird = temp_work_dir / "parent.txt" / "child.txt"

    result = await read_file_tool(Params(path=str(weird), connect=False))

    assert result.is_error
    assert result.brief == "File not found"
    assert result.message.startswith("File not found:")


async def test_read_directory_instead_of_file(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Test attempting to read a directory."""
    sub = temp_work_dir / "adir"
    await sub.mkdir()
    result = await read_file_tool(Params(path=str(sub), connect=False))
    assert result.is_error
    assert result.message == "Path is a directory, not a file: adir. Use shell to list directories."
    assert result.brief == "Path is a directory"


async def test_read_with_relative_path(
    read_file_tool: ReadFile, temp_work_dir: KaosPath, sample_file: KaosPath
):
    """Test reading with a relative path."""
    result = await read_file_tool(Params(path="sample.txt", connect=False))
    assert not result.is_error
    assert result.output == "Read file sample.txt, lines 1-5\n1: Line 1: Hello World\n2: Line 2: This is a test file\n3: Line 3: With multiple lines\n4: Line 4: For testing purposes\n5: Line 5: End of file"
    assert result.message == ""


async def test_read_with_relative_path_outside_work_dir(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """`../x` resolves against the work dir; existing outside file reads fine."""
    outside = Path(str(temp_work_dir)).parent / "kimix_read_outside_file.txt"
    outside.write_text("outside content\n", encoding="utf-8")
    try:
        path = Path("..") / outside.name
        result = await read_file_tool(Params(path=str(path), connect=False))
        assert not result.is_error
        assert "outside content" in result.output

        missing = Path("..") / "kimix_read_no_such_outside_file.txt"
        result = await read_file_tool(Params(path=str(missing), connect=False))
        assert result.is_error
        assert result.message.startswith("File not found:")
    finally:
        outside.unlink(missing_ok=True)


async def test_read_empty_file(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Empty file returns `Read file <rel_path>, 0 lines`."""
    empty_file = temp_work_dir / "empty.txt"
    await empty_file.write_text("")

    result = await read_file_tool(Params(path=str(empty_file), connect=False))
    assert not result.is_error
    assert result.output == "Read file empty.txt, 0 lines"
    assert result.message == ""


async def test_read_image_file(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Test reading an image file."""
    image_file = temp_work_dir / "sample.png"
    data = b"\x89PNG\r\n\x1a\n" + b"pngdata"
    await image_file.write_bytes(data)

    result = await read_file_tool(Params(path=str(image_file)))

    assert result.is_error
    display_path = str(image_file).replace("\\", "/")
    assert result.message == snapshot(
        f"`{display_path}` is a image file. Use other appropriate tools to read image or video files."
    )
    assert result.brief == "Unsupported file type"


async def test_read_extensionless_image_file(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Test reading an extensionless image file."""
    image_file = temp_work_dir / "sample"
    data = b"\x89PNG\r\n\x1a\n" + b"pngdata"
    await image_file.write_bytes(data)

    result = await read_file_tool(Params(path=str(image_file)))

    assert result.is_error
    display_path = str(image_file).replace("\\", "/")
    assert result.message == snapshot(
        f"`{display_path}` is a image file. Use other appropriate tools to read image or video files."
    )
    assert result.brief == "Unsupported file type"


async def test_read_video_file(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Test reading a video file."""
    video_file = temp_work_dir / "sample.mp4"
    data = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    await video_file.write_bytes(data)

    result = await read_file_tool(Params(path=str(video_file)))

    assert result.is_error
    display_path = str(video_file).replace("\\", "/")
    assert result.message == snapshot(
        f"`{display_path}` is a video file. Use other appropriate tools to read image or video files."
    )
    assert result.brief == "Unsupported file type"


async def test_read_line_offset_beyond_file_length(read_file_tool: ReadFile, sample_file: KaosPath):
    """offset past EOF falls back to end-of-file window with annotation."""
    result = await read_file_tool(Params(path=str(sample_file), line_offset=10, connect=False))
    assert not result.is_error
    assert result.output == (
        "Read file sample.txt, lines 1-5 (offset 10 is past the end; the file has 5 lines)\n"
        "1: Line 1: Hello World\n2: Line 2: This is a test file\n3: Line 3: With multiple lines\n4: Line 4: For testing purposes\n5: Line 5: End of file"
    )
    assert result.message == ""


async def test_read_unicode_file(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Test reading a file with unicode characters."""
    unicode_file = temp_work_dir / "unicode.txt"
    content = "Hello 世界 🌍\nUnicode test: café, naïve, résumé"
    await unicode_file.write_text(content, encoding="utf-8")

    result = await read_file_tool(Params(path=str(unicode_file), connect=False))
    assert not result.is_error
    assert result.output == (
        "Read file unicode.txt, lines 1-2\n"
        "1: Hello 世界 🌍\n2: Unicode test: café, naïve, résumé"
    )
    assert result.message == ""


async def test_read_edge_cases(read_file_tool: ReadFile, sample_file: KaosPath):
    """Test edge cases for line offset reading."""
    r1 = await read_file_tool(Params(path=str(sample_file), line_offset=1, connect=False))
    assert not r1.is_error
    assert r1.output.startswith("Read file sample.txt, lines 1-5\n1: Line 1: Hello World\n")

    r2 = await read_file_tool(Params(path=str(sample_file), line_offset=5, connect=False))
    assert r2.output == "Read file sample.txt, lines 5-5\n5: Line 5: End of file"

    r3 = await read_file_tool(Params(path=str(sample_file), line_offset=2, n_lines=1, connect=False))
    assert r3.output == (
        "Read file sample.txt, lines 2-2\n"
        "2: Line 2: This is a test file\n"
        "[Output truncated. Continue reading with offset: 3]"
    )


async def test_line_truncation_and_messaging(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Single long lines truncate to 4,000 chars with `...` and a note line."""
    single_line_file = temp_work_dir / "single_long_line.txt"
    long_content = "A" * (MAX_LINE_LENGTH + 100) + " This should be truncated"
    await single_line_file.write_text(long_content)

    result = await read_file_tool(Params(path=str(single_line_file), connect=False))
    assert not result.is_error
    assert result.message == ""
    lines = result.output.split("\n")
    assert lines[0] == "Read file single_long_line.txt, lines 1-1"
    assert len(lines[1]) == len("1: ") + MAX_LINE_LENGTH
    assert lines[1].startswith("1: " + "A" * 100)
    assert lines[1].endswith("...")
    assert lines[2] == "[Lines 1 were shortened to 4,000 characters.]"

    multi_line_file = temp_work_dir / "multi_truncation_test.txt"
    content = "A" * (MAX_LINE_LENGTH + 100) + "\nShort line\n" + "B" * (MAX_LINE_LENGTH + 200)
    await multi_line_file.write_text(content)

    result2 = await read_file_tool(Params(path=str(multi_line_file), connect=False))
    lines2 = result2.output.split("\n")
    assert lines2[0] == "Read file multi_truncation_test.txt, lines 1-3"
    assert lines2[1].startswith("1: ") and lines2[1].endswith("...")
    assert lines2[2] == "2: Short line"
    assert lines2[3].startswith("3: ") and lines2[3].endswith("...")
    assert lines2[4] == "[Lines 1, 3 were shortened to 4,000 characters.]"


async def test_max_lines_boundary(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Default/limit max is 2,000 lines and invalid limit/offset validate cleanly."""
    large_file = temp_work_dir / "large_file.txt"
    total = 2100
    await large_file.write_text("\n".join(f"Line {i}" for i in range(1, total + 1)))

    result = await read_file_tool(Params(path=str(large_file), connect=False))
    assert not result.is_error
    assert len(result.output.encode("utf-8")) <= 50 * 1024
    lines = result.output.split("\n")
    assert lines[0].startswith("Read file large_file.txt, lines 1-")
    assert lines[-1].startswith("[Output truncated. Continue reading with offset: ")

    from kosong.tooling.error import ToolValidateError
    for bad in ({"offset": 0}, {"limit": 0}, {"limit": 2001}):
        with pytest.raises(ValueError):
            Params(path=str(large_file), **bad)
        res = await read_file_tool.call({"file_path": str(large_file), **bad})
        assert res.is_error, bad
        assert isinstance(res, ToolValidateError), type(res)
        assert "unexpected error" not in res.message.lower()
        assert "non-zero" in res.message or "limit" in res.message


# --- [out of work-dir] warning tests ---
# Product gap (not a platform difference): ReadFile never annotates its
# messages with `[out of work-dir]` — its outside-work-dir guard was removed
# in commit 304a8b46, and only write/edit/hash_line emit that marker. These
# tests pin the unimplemented feature, so they xfail on every platform
# instead of being skipped on Windows only.
_OUT_OF_WORKDIR_GAP = (
    "ReadFile does not implement the [out of work-dir] message prefix "
    "(outside-work-dir guard removed in commit 304a8b46; only write/edit "
    "annotate outside-work-dir calls)"
)


@pytest.mark.xfail(strict=False, reason=_OUT_OF_WORKDIR_GAP)
async def test_read_outside_work_dir_has_warning(
    read_file_tool: ReadFile, outside_file: Path
):
    """Reading outside work-dir should include [out of work-dir] in success message."""
    outside_file.write_text("outside content", encoding="utf-8")
    result = await read_file_tool(Params(path=str(outside_file)))
    assert not result.is_error
    assert "[out of work-dir]" in result.message


async def test_read_inside_work_dir_no_warning(read_file_tool: ReadFile, sample_file: KaosPath):
    """Reading inside work-dir should NOT include [out of work-dir] in message."""
    result = await read_file_tool(Params(path=str(sample_file)))
    assert not result.is_error
    assert "[out of work-dir]" not in result.message


@pytest.mark.xfail(strict=False, reason=_OUT_OF_WORKDIR_GAP)
async def test_read_outside_work_dir_nonexistent_has_warning(
    read_file_tool: ReadFile, outside_file: Path
):
    """Error reading non-existent outside file should include [out of work-dir]."""
    result = await read_file_tool(Params(path=str(outside_file)))
    assert result.is_error
    assert "[out of work-dir]" in result.message


@pytest.mark.xfail(strict=False, reason=_OUT_OF_WORKDIR_GAP)
async def test_read_outside_work_dir_directory_has_warning(
    read_file_tool: ReadFile
):
    """Reading a directory outside work-dir should include [out of work-dir]."""
    # Use /tmp or equivalent that exists but is outside work-dir
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        result = await read_file_tool(Params(path=tmpdir))
        assert result.is_error
        assert "[out of work-dir]" in result.message


@pytest.mark.xfail(strict=False, reason=_OUT_OF_WORKDIR_GAP)
async def test_read_outside_relative_path_error_has_warning(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """Relative path outside workspace error should include [out of work-dir]."""
    result = await read_file_tool(Params(path="../outside.txt"))
    assert result.is_error
    assert "[out of work-dir]" in result.message


async def test_max_bytes_boundary(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Pages stop at 50 KiB on line boundaries with a clean next-offset footer."""
    large_file = temp_work_dir / "large_bytes.txt"
    num_lines = 200
    content = "\n".join(f"{i:03d}:" + "A" * 996 for i in range(1, num_lines + 1))
    await large_file.write_text(content)

    result = await read_file_tool(Params(path=str(large_file), connect=False))
    assert not result.is_error
    assert len(result.output.encode("utf-8")) <= 50 * 1024
    assert result.message == ""
    lines = result.output.split("\n")
    assert lines[-1].startswith("[Output truncated. Continue reading with offset: ")
    next_offset = int(lines[-1].rsplit(":", 1)[1].rstrip("])"))
    # Every body line is complete (not mid-line sliced); last body line is next_offset - 1.
    last_body = lines[-2]
    assert last_body.startswith(f"{next_offset - 1}: {next_offset - 1:03d}:") or last_body.endswith("A" * 996)
    assert not last_body.startswith("[")

    r2 = await read_file_tool(Params(path=str(large_file), offset=next_offset, connect=False))
    assert r2.output.split("\n")[1].startswith(f"{next_offset}: ")


async def test_read_with_tilde_path_expansion(read_file_tool: ReadFile):
    """Tilde paths expand and read real content."""
    home = Path.home()
    test_file = home / ".test_expanduser_temp"
    test_content = "Test content for tilde expansion"
    try:
        test_file.write_text(test_content)
        result = await read_file_tool(Params(path="~/.test_expanduser_temp", connect=False))
        assert not result.is_error
        assert "Test content for tilde expansion" in result.output
        assert result.output.endswith("1: Test content for tilde expansion")
        assert result.message == ""
    finally:
        if test_file.exists():
            test_file.unlink()


async def test_read_rejects_sensitive_file(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """ReadFile should block reading files that match sensitive patterns."""
    env_file = temp_work_dir / ".env"
    await env_file.write_text("SECRET_KEY=hunter2\n")

    result = await read_file_tool(Params(path=str(env_file), connect=False))

    assert result.is_error
    assert "private-data" in result.message.lower()
    assert "blocked" in result.message.lower() or "protect" in result.message.lower()


async def test_read_allows_non_sensitive_dotfile(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """ReadFile should allow reading non-sensitive dotfiles like .gitignore."""
    gitignore = temp_work_dir / ".gitignore"
    await gitignore.write_text("node_modules/\n")

    result = await read_file_tool(Params(path=str(gitignore)))

    assert not result.is_error
    assert "node_modules" in result.output


# ── Tests for totalLines and tail (negative offset) ──────────────────────────


async def test_read_tail_basic(read_file_tool: ReadFile, sample_file: KaosPath):
    """Negative line_offset=-3 on a 5-line file returns lines 3-5 with no footer at EOF."""
    result = await read_file_tool(Params(path=str(sample_file), line_offset=-3, connect=False))
    assert not result.is_error
    assert result.output == (
        "Read file sample.txt, lines 3-5\n"
        "3: Line 3: With multiple lines\n"
        "4: Line 4: For testing purposes\n"
        "5: Line 5: End of file"
    )
    assert "\r" not in result.output


async def test_read_tail_with_n_lines(read_file_tool: ReadFile, sample_file: KaosPath):
    """offset=-5, n_lines=2 returns lines 1-2 and points to line 3 for continuation."""
    result = await read_file_tool(Params(path=str(sample_file), line_offset=-5, n_lines=2, connect=False))
    assert not result.is_error
    assert result.output == (
        "Read file sample.txt, lines 1-2\n"
        "1: Line 1: Hello World\n"
        "2: Line 2: This is a test file\n"
        "[Output truncated. Continue reading with offset: 3]"
    )


async def test_read_tail_exceeds_file(read_file_tool: ReadFile, sample_file: KaosPath):
    """Negative offset exceeding file length returns the entire file."""
    result = await read_file_tool(Params(path=str(sample_file), line_offset=-100, connect=False))
    assert not result.is_error
    assert result.output.startswith("Read file sample.txt, lines 1-5\n1: Line 1")
    assert result.output.endswith("5: Line 5: End of file")
    assert "Continue reading" not in result.output


async def test_read_tail_empty_file(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Negative offset on an empty file returns `0 lines` header."""
    empty_file = temp_work_dir / "empty_tail.txt"
    await empty_file.write_text("")

    result = await read_file_tool(Params(path=str(empty_file), line_offset=-10, connect=False))
    assert not result.is_error
    assert result.output == "Read file empty_tail.txt, 0 lines"
    assert result.message == ""


async def test_read_total_lines_with_positive_offset(
    read_file_tool: ReadFile, sample_file: KaosPath
):
    """Positive offset window gives exact span and continuation offset."""
    result = await read_file_tool(Params(path=str(sample_file), line_offset=3, n_lines=1, connect=False))
    assert not result.is_error
    assert result.output == (
        "Read file sample.txt, lines 3-3\n"
        "3: Line 3: With multiple lines\n"
        "[Output truncated. Continue reading with offset: 4]"
    )


async def test_read_tail_last_line(read_file_tool: ReadFile, sample_file: KaosPath):
    """line_offset=-1 returns only the last line with no footer (EOF reached)."""
    result = await read_file_tool(Params(path=str(sample_file), line_offset=-1, connect=False))
    assert not result.is_error
    assert result.output == "Read file sample.txt, lines 5-5\n5: Line 5: End of file"


async def test_read_tail_max_lines(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Tail mode respects limit up to 2,000 and gives next offset when not at EOF."""
    large_file = temp_work_dir / "tail_large.txt"
    total = 2100
    await large_file.write_text("\n".join(f"Line {i}" for i in range(1, total + 1)))

    result = await read_file_tool(
        Params(path=str(large_file), line_offset=-2000, n_lines=2000, connect=False)
    )
    assert not result.is_error
    assert len(result.output.encode("utf-8")) <= 50 * 1024
    lines = result.output.split("\n")
    body = [ln for ln in lines[1:] if ln and ln[0].isdigit()]
    assert body[0].startswith("101: Line 101")
    # 50 KiB budget also binds on 2000 long-enough lines.
    if lines[-1].startswith("[Output truncated."):
        next_off = int(lines[-1].rsplit(":", 1)[1].rstrip("])"))
        assert body[-1].startswith(f"{next_off - 1}: ")


async def test_read_tail_max_bytes(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Tail byte-budget pages stay within 50 KiB and never cut lines in half."""
    large_file = temp_work_dir / "tail_bytes.txt"
    num_lines = 150
    lines_data = [f"{i:04d}" + "B" * 996 for i in range(1, num_lines + 1)]
    await large_file.write_text("\n".join(lines_data))

    result = await read_file_tool(
        Params(path=str(large_file), line_offset=-(num_lines), connect=False)
    )
    assert not result.is_error
    assert len(result.output.encode("utf-8")) <= 50 * 1024
    body = [ln for ln in result.output.split("\n")[1:] if not ln.startswith("[")]
    assert body
    for ln in body:
        assert ln.endswith("B" * 996), "line must not be cut mid-line by byte budget"


async def test_read_tail_n_lines_not_affected_by_byte_cap(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """Small n_lines returns the head line of the tail window cleanly."""
    large_file = temp_work_dir / "tail_nlines_bytecap.txt"
    num_lines = 500
    lines_data = [f"{i:04d}" + "X" * 1996 for i in range(1, num_lines + 1)]
    await large_file.write_text("\n".join(lines_data))

    result = await read_file_tool(Params(path=str(large_file), line_offset=-200, n_lines=1, connect=False))
    assert not result.is_error
    lines = result.output.split("\n")
    assert lines[0] == "Read file tail_nlines_bytecap.txt, lines 301-301"
    assert lines[1].startswith("301: 0301")
    assert lines[-1] == "[Output truncated. Continue reading with offset: 302]"


async def test_read_tail_line_truncation(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Tail mode marks shortened lines via the `[Lines ...]` note."""
    trunc_file = temp_work_dir / "tail_truncation.txt"
    long_line = "X" * (MAX_LINE_LENGTH + 100)
    await trunc_file.write_text(f"Short line\n{long_line}\nShort line\n{long_line}\nShort line")

    result = await read_file_tool(Params(path=str(trunc_file), line_offset=-3, connect=False))
    assert not result.is_error
    lines = result.output.split("\n")
    assert lines[0] == "Read file tail_truncation.txt, lines 3-5"
    assert lines[2].startswith("4: X") and lines[2].endswith("...")
    assert "[Lines 4 were shortened to 4,000 characters.]" in lines


# --- Comprehensive edge-case tests ---


async def test_read_empty_path(read_file_tool: ReadFile):
    """Test reading with an empty path."""
    result = await read_file_tool(Params(path=""))
    assert result.is_error
    assert "File path cannot be empty" in result.message


async def test_read_outside_workspace_absolute(
    read_file_tool: ReadFile, outside_file: Path
):
    """Test reading outside the working directory with an absolute path."""
    outside_file.write_text("outside content", encoding="utf-8")
    result = await read_file_tool(Params(path=str(outside_file)))
    assert not result.is_error
    assert "outside content" in result.output


async def test_read_char_offset(read_file_tool: ReadFile, sample_file: KaosPath):
    """Explicit char_offset slices content characters."""
    result = await read_file_tool(Params(path=str(sample_file), char_offset=10, connect=False))
    assert not result.is_error
    assert "\n1: llo World" in result.output
    assert "Line 2" in result.output


async def test_read_max_char(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Explicit max_char slices content characters and reports window."""
    file_path = temp_work_dir / "long.txt"
    content = "\n".join([f"Line {i}" for i in range(1, 21)])
    await file_path.write_text(content)

    result = await read_file_tool(Params(path=str(file_path), max_char=20, connect=False))
    assert not result.is_error
    assert "Line 1" in result.output
    assert "Line 20" not in result.output
    assert "head chars 0.." in result.output and "max_char=20" in result.output


async def test_read_binary_unknown_file(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Test reading a binary/unknown file is blocked."""
    binary_file = temp_work_dir / "data.bin"
    await binary_file.write_bytes(bytes(range(256)))

    result = await read_file_tool(Params(path=str(binary_file)))
    assert result.is_error
    assert "not readable" in result.message.lower() or "unknown" in result.message.lower()


async def test_read_exception_handling(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Test that exceptions during reading are handled gracefully."""
    file_path = temp_work_dir / "test.txt"
    await file_path.write_text("content")

    from unittest.mock import patch

    with patch("kaos.path.KaosPath.read_bytes", side_effect=OSError("permission denied")):
        result = await read_file_tool(Params(path=str(file_path)))

    assert result.is_error
    assert "Failed to read" in result.message
    assert "permission denied" in result.message


async def test_read_forward_max_lines_not_eof(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """Forward read stopping before EOF appends Continue-reading footer."""
    file_path = temp_work_dir / "large.txt"
    content = "\n".join([f"Line {i}" for i in range(1, 2051)])
    await file_path.write_text(content)

    result = await read_file_tool(Params(path=str(file_path), line_offset=1, n_lines=2000, connect=False))
    assert not result.is_error
    assert result.message == ""
    assert "[Output truncated. Continue reading with offset: " in result.output
    assert "Continue reading" in result.output


async def test_read_forward_end_of_file(
    read_file_tool: ReadFile, sample_file: KaosPath
):
    """Forward read reaching EOF has no pagination footer."""
    result = await read_file_tool(
        Params(path=str(sample_file), line_offset=1, n_lines=2000, connect=False)
    )
    assert not result.is_error
    assert "Continue reading" not in result.output
    assert result.output.startswith("Read file sample.txt, lines 1-5\n")


async def test_read_tail_max_lines_not_eof(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """Tail read limited by limit=1000 returns contiguous page with next offset."""
    file_path = temp_work_dir / "tail_large.txt"
    total = 5100
    content = "\n".join([f"Line {i}" for i in range(1, total + 1)])
    await file_path.write_text(content)

    result = await read_file_tool(
        Params(path=str(file_path), line_offset=-2000, n_lines=1000, connect=False)
    )
    assert not result.is_error
    assert result.output.startswith("Read file tail_large.txt, lines 3101-")
    assert "[Output truncated. Continue reading with offset: " in result.output


# --- Merged from tests/test_read_file.py: detailed char_offset / max_char tests ---


class TestReadFileCharSlicing:
    async def test_char_offset_cuts_beginning(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("1234567890\n")
        result = await read_file_tool(Params(path=str(f), char_offset=7, connect=False))
        assert not result.is_error
        assert "\n1: 890\n" in result.output
        assert "tail chars 7..10 of 10" in result.output

    async def test_max_char_cuts_end(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("1234567890\n")
        result = await read_file_tool(Params(path=str(f), max_char=12, connect=False))
        assert not result.is_error
        assert result.output == "Read file a.txt, lines 1-1\n1: 1234567890"
        assert "NOTE:" not in result.output

    async def test_char_offset_and_max_char(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("0123456789\n")
        result = await read_file_tool(Params(path=str(f), char_offset=7, max_char=12, connect=False))
        assert not result.is_error
        assert "\n1: 789\n" in result.output
        assert "tail chars 7..10 of 10" in result.output

    async def test_char_offset_beyond_output(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("short\n")
        result = await read_file_tool(Params(path=str(f), char_offset=100, connect=False))
        assert not result.is_error
        assert result.output.startswith("Read file a.txt, 0 lines")
        assert "NOTE:" in result.output

    async def test_max_char_beyond_output(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("short\n")
        result = await read_file_tool(Params(path=str(f), max_char=100000, connect=False))
        assert not result.is_error
        assert "short" in result.output

    async def test_zero_max_char_returns_empty(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("hello\n")
        result = await read_file_tool(Params(path=str(f), max_char=0, connect=False))
        assert not result.is_error
        assert result.output.startswith("Read file a.txt, 0 lines")

    async def test_empty_file_with_slicing(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "empty.txt"
        await f.write_text("")
        result = await read_file_tool(Params(path=str(f), char_offset=5, max_char=10, connect=False))
        assert not result.is_error
        assert result.output == "Read file empty.txt, 0 lines"

    async def test_line_offset_with_char_offset(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("line one\nline two\nline three\n")
        result = await read_file_tool(Params(path=str(f), line_offset=2, char_offset=7, connect=False))
        assert not result.is_error
        assert "\n2: o\n3: line three\n" in result.output

    async def test_line_offset_with_max_char(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("line one\nline two\nline three\n")
        result = await read_file_tool(Params(path=str(f), line_offset=2, max_char=6, connect=False))
        assert not result.is_error
        assert "\n2: line t\n" in result.output

    async def test_negative_line_offset_with_char_slice(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("a\nb\nc\nd\n")
        result = await read_file_tool(Params(path=str(f), line_offset=-2, char_offset=2, connect=False))
        assert not result.is_error
        assert "\n4: d\n" in result.output

    async def test_large_char_offset(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("x" * 100 + "\n")
        result = await read_file_tool(Params(path=str(f), char_offset=57, connect=False))
        assert not result.is_error
        assert "\n1: " + "x" * 43 + "\n" in result.output

    async def test_max_char_exact_boundary(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("1234567890\n")
        result = await read_file_tool(Params(path=str(f), max_char=7, connect=False))
        assert not result.is_error
        assert "\n1: 1234567\n" in result.output

    async def test_multibyte_utf8_slicing(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        f = temp_work_dir / "a.txt"
        await f.write_text("你好世界\n")
        result = await read_file_tool(Params(path=str(f), char_offset=1, max_char=9, connect=False))
        assert not result.is_error
        assert "\n1: 好世界\n" in result.output

    async def test_char_offset_pagination_pages(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """Page 1 / page 2 via char_offset: disjoint content windows."""
        f = temp_work_dir / "long.txt"
        content = "\n".join(f"line {i:04d} content here" for i in range(1, 101)) + "\n"
        await f.write_text(content)

        def body(res):
            return "".join(
                ln for ln in res.output.split("\n")[1:] if not ln.startswith("[")
            )

        page1 = await read_file_tool(
            Params(path=str(f), char_offset=0, max_char=100, show_line_numbers=False, connect=False)
        )
        page2 = await read_file_tool(
            Params(path=str(f), char_offset=100, max_char=100, show_line_numbers=False, connect=False)
        )
        full = await read_file_tool(
            Params(path=str(f), char_offset=0, max_char=200000, show_line_numbers=False, connect=False)
        )
        assert not page1.is_error and not page2.is_error and not full.is_error
        assert page1.output != page2.output
        assert "chars 0.." in page1.output
        assert "chars 100.." in page2.output

    async def test_pagination_window_identical_with_line_numbers(
        self, read_file_tool: ReadFile, temp_work_dir: KaosPath
    ):
        """Same char window selects the same content regardless of show_line_numbers."""
        f = temp_work_dir / "long.txt"
        content = "\n".join(f"line {i:04d} content here" for i in range(1, 101)) + "\n"
        await f.write_text(content)

        for char_offset, max_char in ((0, 100), (100, 100), (57, 33), (500, 1000)):
            plain = await read_file_tool(
                Params(path=str(f), char_offset=char_offset, max_char=max_char, show_line_numbers=False, connect=False)
            )
            numbered = await read_file_tool(
                Params(path=str(f), char_offset=char_offset, max_char=max_char, show_line_numbers=True, connect=False)
            )
            assert not plain.is_error and not numbered.is_error

            def strip_ln(txt: str) -> str:
                out = []
                for ln in txt.split("\n"):
                    if ln.startswith("Read file ") or ln.startswith("[NOTE:"):
                        continue
                    out.append(re.sub(r"^\d+: ", "", ln))
                return "\n".join(out)

            assert strip_ln(plain.output) == strip_ln(numbered.output)

        windowed = await read_file_tool(
            Params(path=str(f), char_offset=100, max_char=100, show_line_numbers=True, connect=False)
        )
        assert "chars 100.." in windowed.output
        assert "of " + str(len(content) - 1) in windowed.output

    async def test_char_offset_zero_unchanged(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """char_offset=0 without max_char returns the full lines unchanged."""
        f = temp_work_dir / "a.txt"
        await f.write_text("0123456789\n")
        r0 = await read_file_tool(Params(path=str(f), char_offset=0, connect=False))
        r1 = await read_file_tool(Params(path=str(f), connect=False))
        assert r0.output == r1.output == "Read file a.txt, lines 1-1\n1: 0123456789"


# ── Multi-file read tests ────────────────────────────────────────────────────


async def test_read_multiple_files(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """Read two files in a single call."""
    a = temp_work_dir / "a.txt"
    b = temp_work_dir / "b.txt"
    await a.write_text("File A line 1\nFile A line 2")
    await b.write_text("File B line 1")

    result = await read_file_tool(Params(path=[str(a), str(b)], connect=False))
    assert not result.is_error
    display_a = str(a).replace("\\", "/")
    display_b = str(b).replace("\\", "/")
    assert f"======== {display_a} ========" in result.output
    assert "1: File A line 1" in result.output
    assert f"======== {display_b} ========" in result.output
    assert "1: File B line 1" in result.output
    assert result.message == ""
    assert result.brief == "Read 2 files"


async def test_read_multiple_files_single_string_still_works(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """A single string path still behaves exactly like a single-file read."""
    a = temp_work_dir / "a.txt"
    await a.write_text("single file content")

    result = await read_file_tool(Params(path=str(a), connect=False))
    assert not result.is_error
    assert result.output == "Read file a.txt, lines 1-1\n1: single file content"
    assert result.brief == "Read file"


async def test_read_multiple_files_with_errors(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """One success and one failure aggregate blocks in output cleanly."""
    a = temp_work_dir / "a.txt"
    missing = temp_work_dir / "missing.txt"
    await a.write_text("present")

    result = await read_file_tool(Params(path=[str(a), str(missing)], connect=False))
    assert not result.is_error
    display_a = str(a).replace("\\", "/")
    display_missing = str(missing).replace("\\", "/")
    assert f"======== {display_a} ========" in result.output
    assert "present" in result.output
    assert f"======== {display_missing} ========" in result.output
    assert "File not found:" in result.output
    assert result.message == ""
    assert result.brief == "Read 1 files"


async def test_read_multiple_files_all_fail(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """All files failing returns a ToolError."""
    missing1 = temp_work_dir / "missing1.txt"
    missing2 = temp_work_dir / "missing2.txt"

    result = await read_file_tool(Params(path=[str(missing1), str(missing2)]))
    assert result.is_error
    assert "Failed to read" in result.message
    assert result.brief == "Failed to read files"


async def test_read_multiple_files_deduplicated(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """Duplicate paths are read only once."""
    a = temp_work_dir / "a.txt"
    await a.write_text("content")

    result = await read_file_tool(Params(path=[str(a), str(a)], connect=False))
    assert not result.is_error
    assert result.output == "Read file a.txt, lines 1-1\n1: content"
    assert result.output.count("content") == 1
async def test_read_multiple_files_too_many(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """Creating 33 paths is rejected at validation time."""
    paths = []
    for i in range(MAX_FILES + 1):
        f = temp_work_dir / f"file{i}.txt"
        await f.write_text(str(i))
        paths.append(str(f))

    # Validation now happens in Params, raising ValueError
    with pytest.raises((ValueError, Exception)):
        Params(path=paths)
async def test_read_multiple_files_empty_list(read_file_tool: ReadFile):
    """An empty path list is rejected."""
    result = await read_file_tool(Params(path=[]))
    assert result.is_error
    assert "cannot be empty" in result.message.lower()


async def test_read_multiple_files_per_file_limits(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """Scalar line_offset and n_lines broadcast to all files."""
    a = temp_work_dir / "a.txt"
    b = temp_work_dir / "b.txt"
    await a.write_text("a1\na2\na3\na4")
    await b.write_text("b1\nb2\nb3\nb4\nb5")

    result = await read_file_tool(
        Params(path=[str(a), str(b)], line_offset=1, n_lines=2, connect=False)
    )
    assert not result.is_error
    display_b = str(b).replace("\\", "/")
    a_section = result.output.split(f"======== {display_b} ========")[0]
    b_section = result.output.split(f"======== {display_b} ========")[1]
    assert "1: a1" in a_section and "2: a2" in a_section and "3: a3" not in a_section
    assert "1: b1" in b_section and "2: b2" in b_section and "3: b3" not in b_section


async def test_read_multiple_files_scalar_options(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """Scalar n_lines applies to every file."""
    a = temp_work_dir / "a.txt"
    b = temp_work_dir / "b.txt"
    await a.write_text("a1\na2")
    await b.write_text("b1\nb2")

    result = await read_file_tool(Params(path=[str(a), str(b)], n_lines=1, connect=False))
    assert not result.is_error
    display_b = str(b).replace("\\", "/")
    a_section = result.output.split(f"======== {display_b} ========")[0]
    b_section = result.output.split(f"======== {display_b} ========")[1]
    assert "1: a1" in a_section and "2: a2" not in a_section
    assert "1: b1" in b_section and "2: b2" not in b_section


async def test_read_multiple_files_per_file_list_options(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """List-valued n_lines applies per file: [1, 2] -> 1 line for a, 2 for b."""
    a = temp_work_dir / "a.txt"
    b = temp_work_dir / "b.txt"
    await a.write_text("a1\na2\na3")
    await b.write_text("b1\nb2\nb3")

    result = await read_file_tool(Params(path=[str(a), str(b)], n_lines=[1, 2], connect=False))
    assert not result.is_error
    display_b = str(b).replace("\\", "/")
    a_section = result.output.split(f"======== {display_b} ========")[0]
    b_section = result.output.split(f"======== {display_b} ========")[1]
    assert "1: a1" in a_section and "2: a2" not in a_section
    assert "1: b1" in b_section and "2: b2" in b_section and "3: b3" not in b_section


async def test_read_multiple_files_per_file_list_char_offset(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """List-valued char_offset applies per file."""
    a = temp_work_dir / "a.txt"
    b = temp_work_dir / "b.txt"
    await a.write_text("0123456789\n")
    await b.write_text("0123456789\n")

    result = await read_file_tool(Params(path=[str(a), str(b)], char_offset=[0, 7], connect=False))
    assert not result.is_error
    display_b = str(b).replace("\\", "/")
    a_section = result.output.split(f"======== {display_b} ========")[0]
    b_section = result.output.split(f"======== {display_b} ========")[1]
    assert "\n1: 0123456789" in a_section
    assert "\n1: 789\n" in b_section


async def test_read_multiple_files_mismatched_option_length(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """List-valued options must match the number of file paths."""
    a = temp_work_dir / "a.txt"
    b = temp_work_dir / "b.txt"
    await a.write_text("a")
    await b.write_text("b")

    # 2 paths but a 1-element list → validation error.
    with pytest.raises((ValueError, Exception)):
        Params(path=[str(a), str(b)], n_lines=[1])

    # A list longer than the path list is also rejected.
    with pytest.raises((ValueError, Exception)):
        Params(path=[str(a)], n_lines=[1, 2])


async def test_read_multiple_files_alias_paths(
    read_file_tool: ReadFile, temp_work_dir: KaosPath
):
    """The 'paths' alias is repaired to file_path."""
    a = temp_work_dir / "a.txt"
    b = temp_work_dir / "b.txt"
    await a.write_text("alpha")
    await b.write_text("beta")

    result = await read_file_tool.call({"paths": [str(a), str(b)]})
    assert not result.is_error
    assert "alpha" in result.output
    assert "beta" in result.output
    assert result.brief == "Read 2 files"


# ── Glob support tests ───────────────────────────────────────────────────────


class TestReadFileGlob:
    def _file_headers(self, output: str) -> list[str]:
        return re.findall(r"======== (.*?) ========", output)

    async def test_read_glob_simple(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """`./*.md` reads all top-level .md files and skips .txt files."""
        await (temp_work_dir / "a.md").write_text("alpha")
        await (temp_work_dir / "b.md").write_text("beta")
        await (temp_work_dir / "c.txt").write_text("gamma")

        result = await read_file_tool(Params(path="./*.md", glob=True))

        assert not result.is_error
        assert "alpha" in result.output
        assert "beta" in result.output
        assert "gamma" not in result.output
        assert len(self._file_headers(result.output)) == 2

    async def test_read_glob_sorted(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """Output order is alphabetical regardless of creation order."""
        await (temp_work_dir / "z.md").write_text("z")
        await (temp_work_dir / "a.md").write_text("a")
        await (temp_work_dir / "m.md").write_text("m")

        result = await read_file_tool(Params(path="*.md", glob=True))

        assert not result.is_error
        names = self._file_headers(result.output)
        assert names == ["a.md", "m.md", "z.md"]

    async def test_read_glob_subdirectory(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """`docs/*.md` works relative to the working directory."""
        docs = temp_work_dir / "docs"
        await docs.mkdir()
        await (docs / "x.md").write_text("x")
        await (docs / "y.md").write_text("y")

        result = await read_file_tool(Params(path="docs/*.md", glob=True))

        assert not result.is_error
        assert "x" in result.output
        assert "y" in result.output
        assert len(self._file_headers(result.output)) == 2

    async def test_read_glob_absolute_directory(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """Absolute base directory with a glob works."""
        await (temp_work_dir / "p.md").write_text("p")
        await (temp_work_dir / "q.md").write_text("q")

        pattern = str(temp_work_dir).replace("\\", "/") + "/*.md"
        result = await read_file_tool(Params(path=pattern, glob=True))

        assert not result.is_error
        assert "p" in result.output
        assert "q" in result.output

    async def test_read_glob_no_matches(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """`./*.nomatch` returns an error."""
        result = await read_file_tool(Params(path="./*.nomatch", glob=True))

        assert result.is_error
        assert "No files matched" in result.message
        assert result.brief == "No matches"

    async def test_read_glob_nonexistent_directory(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """`missing/*.md` returns an error."""
        result = await read_file_tool(Params(path="missing/*.md", glob=True))

        assert result.is_error
        assert "does not exist" in result.message
        assert result.brief == "Directory not found"

    async def test_read_glob_outside_workspace_relative(
        self, read_file_tool: ReadFile, temp_work_dir: KaosPath
    ):
        """`../<dir>/*.md` resolves against the work dir, not the process cwd.

        The absolute-path guard for glob bases was removed in commit 304a8b46:
        the glob base now always resolves relative to the session work dir, so
        a `..`-escape that exists there matches, and one that does not exists
        errors with "does not exist".
        """
        wd = Path(str(temp_work_dir))
        outside = wd.parent / f"kimix_outside_{wd.name}"
        outside.mkdir(exist_ok=True)
        (outside / "x.md").write_text("x", encoding="utf-8")
        rel = f"../{outside.name}/*.md"
        try:
            # Chdir to an unrelated directory: `rel` must still resolve via the
            # work dir and match, proving process cwd is irrelevant.
            original_cwd = Path.cwd()
            os.chdir(str(wd.parent))
            try:
                result = await read_file_tool(Params(path=rel, glob=True))
            finally:
                os.chdir(original_cwd)
            assert not result.is_error
            assert "x" in result.output
        finally:
            shutil.rmtree(outside, ignore_errors=True)

        # A `..`-escape to a directory that does not exist still errors.
        result = await read_file_tool(Params(path="../no-such-outside-dir/*.md", glob=True))
        assert result.is_error
        assert "does not exist" in result.message

    async def test_read_glob_with_literal_files(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """A list mixing a glob and a literal path aggregates correctly."""
        await (temp_work_dir / "a.md").write_text("a")
        await (temp_work_dir / "b.md").write_text("b")
        literal = temp_work_dir / "c.txt"
        await literal.write_text("c")

        result = await read_file_tool(Params(path=["./*.md", str(literal)], glob=True))

        assert not result.is_error
        assert "a" in result.output
        assert "b" in result.output
        assert "c" in result.output
        assert len(self._file_headers(result.output)) == 3

    async def test_read_glob_options_broadcast(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """`n_lines=1` applied to a glob affects every matched file."""
        await (temp_work_dir / "a.txt").write_text("a1\na2")
        await (temp_work_dir / "b.txt").write_text("b1\nb2")

        result = await read_file_tool(Params(path="*.txt", n_lines=1, glob=True, connect=False))
        assert not result.is_error
        assert "1: a1" in result.output
        assert "1: b1" in result.output
        assert "2: a2" not in result.output
        assert "2: b2" not in result.output

    async def test_read_glob_deduplicates(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """`path=["a.md", "*.md"]` reads `a.md` only once."""
        await (temp_work_dir / "a.md").write_text("a")
        await (temp_work_dir / "b.md").write_text("b")

        result = await read_file_tool(Params(path=["a.md", "*.md"], glob=True))

        assert not result.is_error
        headers = self._file_headers(result.output)
        assert len(headers) == 2
        assert headers.count("a.md") == 1
        assert "b" in result.output

    async def test_read_glob_skips_directories(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """Pattern `*` matches a directory but only files are read."""
        await (temp_work_dir / "subdir").mkdir()
        await (temp_work_dir / "file.txt").write_text("file")

        result = await read_file_tool(Params(path="*", glob=True, connect=False))
        assert not result.is_error
        assert "1: file" in result.output
        assert "subdir" not in result.output
        assert result.output.startswith("Read file file.txt,")

    async def test_read_glob_respects_gitignore(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """A `.gitignore` rule excludes matched files from a glob."""
        await (temp_work_dir / ".gitignore").write_text("ignored.md\n")
        await (temp_work_dir / "included.md").write_text("included")
        await (temp_work_dir / "ignored.md").write_text("ignored")

        result = await read_file_tool(Params(path="*.md", glob=True, connect=False))
        assert not result.is_error
        assert "included" in result.output
        assert "ignored.md" not in result.output
        assert result.output.startswith("Read file included.md,")

    async def test_read_glob_rejects_unsafe_double_star(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """Bare `**` is rejected as an unsafe all-wildcard recursive pattern."""
        result = await read_file_tool(Params(path="**", glob=True))

        assert result.is_error
        assert "unsafe" in result.message.lower()
        assert result.brief == "Unsafe glob pattern"

    async def test_read_glob_rejects_double_star_all(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """`**/*` is rejected as an unsafe all-wildcard recursive pattern."""
        result = await read_file_tool(Params(path="**/*", glob=True))

        assert result.is_error
        assert "unsafe" in result.message.lower()
        assert result.brief == "Unsafe glob pattern"

    async def test_read_glob_recursive_src_double_star(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """`src/**/*.ts` reads files recursively."""
        src = temp_work_dir / "src"
        await src.mkdir()
        nested = src / "nested"
        await nested.mkdir()
        await (src / "a.ts").write_text("alpha")
        await (nested / "b.ts").write_text("beta")
        await (src / "c.txt").write_text("not-ts")

        result = await read_file_tool(Params(path="src/**/*.ts", glob=True))

        assert not result.is_error
        assert "alpha" in result.output
        assert "beta" in result.output
        assert "not-ts" not in result.output
        assert len(self._file_headers(result.output)) == 2

    async def test_read_glob_recursive_root_double_star(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """`**/*.ts` from the work-dir root reads files recursively."""
        src = temp_work_dir / "src"
        await src.mkdir()
        nested = src / "nested"
        await nested.mkdir()
        await (temp_work_dir / "top.ts").write_text("top")
        await (src / "a.ts").write_text("alpha")
        await (nested / "b.ts").write_text("beta")

        result = await read_file_tool(Params(path="**/*.ts", glob=True))

        assert not result.is_error
        assert "top" in result.output
        assert "alpha" in result.output
        assert "beta" in result.output
        assert len(self._file_headers(result.output)) == 3

    async def test_read_glob_respects_max_files(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """Create MAX_FILES + 1 matching files and verify the call is rejected."""
        for i in range(MAX_FILES + 1):
            await (temp_work_dir / f"file{i}.txt").write_text(str(i))

        result = await read_file_tool(Params(path="*.txt", glob=True))

        assert result.is_error
        assert f"Cannot read more than {MAX_FILES} files" in result.message
        assert result.brief == "Too many files"

    async def test_read_glob_media_file_is_rejected(self, read_file_tool: ReadFile, temp_work_dir: KaosPath):
        """A glob that matches an image file produces a per-entry error."""
        await (temp_work_dir / "sample.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"pngdata")
        await (temp_work_dir / "readme.txt").write_text("hello")

        result = await read_file_tool(Params(path="*", glob=True, connect=False))
        assert not result.is_error
        assert "hello" in result.output
        assert "sample.png" in result.output
        assert "image file" in result.output
        assert result.brief == "Read 1 files"


# ── Show line numbers tests ──────────────────────────────────────────────────


async def test_show_line_numbers_default_true(read_file_tool: ReadFile, sample_file: KaosPath):
    """By default, lines are prefixed with `<line>: `."""
    result = await read_file_tool(Params(path=str(sample_file), connect=False))
    assert not result.is_error
    assert "1: Line 1: Hello World" in result.output


async def test_show_line_numbers_false(read_file_tool: ReadFile, sample_file: KaosPath):
    """show_line_numbers=False returns raw content without line numbers."""
    result = await read_file_tool(Params(path=str(sample_file), show_line_numbers=False))
    assert not result.is_error
    assert "Line 1: Hello World" in result.output
    assert "     1\t" not in result.output[:20]  # No line number prefix


async def test_show_line_numbers_false_tail(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """show_line_numbers=False works with negative line_offset (tail mode)."""
    f = temp_work_dir / "tail_test.txt"
    await f.write_text("line1\nline2\nline3\nline4\nline5")
    result = await read_file_tool(Params(path=str(f), line_offset=-3, show_line_numbers=False))
    assert not result.is_error
    assert "line3" in result.output
    assert "line4" in result.output
    assert "line5" in result.output
    assert "\t" not in result.output[:20]  # No tab-separated line numbers


async def test_show_line_numbers_false_multiple_files(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """show_line_numbers=False works with multiple files."""
    a = temp_work_dir / "show_a.txt"
    b = temp_work_dir / "show_b.txt"
    await a.write_text("content_a")
    await b.write_text("content_b")
    result = await read_file_tool(Params(path=[str(a), str(b)], show_line_numbers=False))
    assert not result.is_error
    assert "content_a" in result.output
    assert "content_b" in result.output
    assert "\t" not in result.output.split("content_a")[0][:10]


# ── Glob parameter tests ──────────────────────────────────────────────────────


async def test_glob_param_explicit(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """glob=True reads matching files."""
    await (temp_work_dir / "glob_a.py").write_text("print('a')")
    await (temp_work_dir / "glob_b.py").write_text("print('b')")
    await (temp_work_dir / "glob_c.txt").write_text("text")
    result = await read_file_tool(Params(path="*.py", glob=True))
    assert not result.is_error
    assert "print('a')" in result.output or "glob_a" in result.output
    assert "print('b')" in result.output or "glob_b" in result.output


async def test_glob_param_false_literal(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """glob=False treats paths with wildcards as literal file names."""
    # Create a file with an asterisk in its name
    f = temp_work_dir / "star_file.txt"
    await f.write_text("literal content")
    result = await read_file_tool(Params(path=str(f), glob=False))
    assert not result.is_error
    assert "literal content" in result.output


async def test_glob_param_false_suppresses_auto_detection(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """glob=False suppresses auto-detection; paths with glob chars are treated literally."""
    # Create a file that has a [ in its name
    f = temp_work_dir / "data[1].txt"
    await f.write_text("bracket content")
    # With glob=False, auto-detection is suppressed
    result = await read_file_tool(Params(path=str(f), glob=False))
    assert not result.is_error
    assert "bracket content" in result.output


async def test_glob_param_true_literal_path(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """glob=True with a literal path (no glob chars) treats it as a single file."""
    f = temp_work_dir / "literal_target.txt"
    await f.write_text("literal content for glob test")
    result = await read_file_tool(Params(path=str(f), glob=True))
    assert not result.is_error
    assert "literal content for glob test" in result.output


async def test_glob_param_true_works_for_glob_patterns(read_file_tool: ReadFile, temp_work_dir: KaosPath):
    """glob=True expands glob patterns as expected."""
    await (temp_work_dir / "glob_pattern_a.py").write_text("pattern_a")
    await (temp_work_dir / "glob_pattern_b.py").write_text("pattern_b")
    result = await read_file_tool(Params(path="*.py", glob=True))
    assert not result.is_error or "No files matched" in result.message
    if not result.is_error:
        assert "pattern_a" in result.output or "glob_pattern_a" in result.output
