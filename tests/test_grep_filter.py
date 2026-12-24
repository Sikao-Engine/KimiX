"""Tests for OUTPUT_LIMIT (16384) and original file saving."""


from kimi_cli.tools.common import (
    OUTPUT_LIMIT,
    _build_session_output_block,
    _maybe_export_output_async,
)

# ---------------------------------------------------------------------------
# OUTPUT_LIMIT
# ---------------------------------------------------------------------------


async def test_output_under_limit_not_exported() -> None:
    """Output <= OUTPUT_LIMIT should NOT be exported to file."""
    output = "a" * OUTPUT_LIMIT
    result = await _maybe_export_output_async(output)
    # Result should be the same string (not a file export message)
    assert result == output


async def test_output_over_limit_is_exported() -> None:
    """Output > OUTPUT_LIMIT is exported and replaced by header + bounded preview."""
    output = "HEAD-" + "a" * (OUTPUT_LIMIT + 1) + "-TAIL"
    result = await _maybe_export_output_async(output)
    header, _, preview = result.partition("\n")
    assert "exported to file" in header.lower()
    assert header.endswith("]")
    # The content is represented by a bounded head+tail preview with marker,
    # not the full oversized payload.
    assert preview.startswith("HEAD-")
    assert preview.endswith("-TAIL")
    assert "chars /" in preview and "lines omitted" in preview
    assert len(result) <= OUTPUT_LIMIT + 500
    assert result.count("a") < len(output)


# ---------------------------------------------------------------------------
# _build_session_output_block with original_path
# ---------------------------------------------------------------------------

def test_build_block_includes_original_path_when_set() -> None:
    block = _build_session_output_block(
        task_id="test_task",
        status="completed",
        output="hello",
        original_path="/tmp/original.txt",
    )
    assert "original_path: /tmp/original.txt" in block


def test_build_block_original_path_null_when_none() -> None:
    block = _build_session_output_block(
        task_id="test_task",
        status="completed",
        output="hello",
    )
    assert "original_path: null" not in block


# ---------------------------------------------------------------------------
# _build_session_output_block with exit_code_meaning / failure_hint (WP3)
# ---------------------------------------------------------------------------


def test_build_block_emits_exit_code_meaning_and_failure_hint() -> None:
    block = _build_session_output_block(
        task_id="test_task",
        status="completed",
        output="hello",
        exit_code=1,
        exit_code_meaning="No matches found (not an error)",
        failure_hint="The command was not found.",
    )
    assert "exit_code: 1" in block
    assert "exit_code_meaning: No matches found (not an error)" in block
    assert "failure_hint: The command was not found." in block


def test_build_block_null_meaning_and_hint_when_unset() -> None:
    block = _build_session_output_block(
        task_id="test_task",
        status="completed",
        output="hello",
    )
    assert "exit_code_meaning: null" not in block
    assert "failure_hint: null" not in block
    assert "task_id:" not in block
