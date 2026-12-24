"""Phase 5 defection tests: structural output protection + compact shell envelope."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from kimi_agent_sdk import ToolOk
from kimi_cli.session import Session
from kimi_cli.soul.message import tool_result_to_message
from kimi_cli.soul.verification_classifier import extract_exit_code
from kimi_cli.tools.common import (
    _build_session_output_block,
    _dedup_output,
    _token_filter_output,
)
from kimi_cli.tools.file.bash.bash_tool import Bash, BashParams


def _bash(mock_session: MagicMock) -> Bash:
    with patch(
        "kimi_cli.tools.file.bash.bash_tool.find_bash",
        return_value=r"C:\Git\bin\bash.exe",
    ), patch(
        "kimi_cli.tools.file.bash.bash_tool._should_enable_bash", return_value=True
    ):
        return Bash(session=mock_session)


def _completed_process_task(output: str, exit_code: int = 0) -> MagicMock:
    process_task = MagicMock()
    process_task.start = AsyncMock(return_value="bash-id")
    process_task.wait_with_monitor = AsyncMock(return_value=(False, 0.0, False))
    process_task.thread_is_alive = AsyncMock(return_value=False)
    process_task.stream = MagicMock()
    process_task.stream.pop_output = AsyncMock(return_value=output)
    process_task.stream.success = AsyncMock(return_value=exit_code == 0)
    process_task.stream.exit_code = exit_code
    process_task.stream.process_elapsed = None
    return process_task


@pytest.fixture
def mock_session() -> MagicMock:
    session = MagicMock(spec=Session)
    session.custom_data = {}
    session.custom_config.get.return_value = {}
    return session


NESTED_JSON_OUTPUT = "\n".join(
    [
        "        {",
        '          "root": {',
        '            "items": [',
        *['              {"id": %d},' % i for i in range(5)],
        "            ]",
        "          }",
        "        }",
    ]
    + ["}"] * 20
)


@pytest.mark.asyncio
async def test_token_filter_skips_structured_output_even_when_enabled() -> None:
    out, original_path, truncated = await _token_filter_output(
        NESTED_JSON_OUTPUT, token_kill=True
    )
    assert out == NESTED_JSON_OUTPUT
    assert original_path is None
    assert truncated is False
    assert "(20 repeats)" not in out
    assert "[common-indent" not in out


def test_dedup_never_collapses_brace_only_lines() -> None:
    text = "\n".join(["{"] * 10)
    assert _dedup_output(text) == text


@pytest.mark.asyncio
async def test_bash_preserves_json_ast_braces_no_dedup(
    mock_session: MagicMock,
) -> None:
    bash = _bash(mock_session)
    # Even when an operator opts into dedup, structured output is protected.
    bash._dedup_output_enabled = True
    process_task = _completed_process_task(NESTED_JSON_OUTPUT)
    with patch(
        "kimi_cli.tools.file.bash.bash_tool.ProcessTask", return_value=process_task
    ):
        result = await bash(BashParams(cmd="python dump_json.py"))
    assert isinstance(result, ToolOk)
    assert "(20 repeats)" not in result.output
    assert "[common-indent" not in result.output
    assert "[original saved to" not in result.output
    # Closing braces survive verbatim (20 bare brace lines).
    brace_lines = [ln.strip() for ln in result.output.splitlines() if ln.strip() == "}"]
    assert len(brace_lines) >= 20


@pytest.mark.asyncio
async def test_bash_sync_success_compact_envelope(mock_session: MagicMock) -> None:
    bash = _bash(mock_session)
    process_task = _completed_process_task("all good")
    with patch(
        "kimi_cli.tools.file.bash.bash_tool.ProcessTask", return_value=process_task
    ):
        result = await bash(BashParams(cmd="echo hi"))
    assert isinstance(result, ToolOk)
    output = result.output
    assert "exit_code: 0" in output
    for null_field in (
        "exit_code_meaning: null",
        "failure_hint: null",
        "wait_matched: null",
        "output_path: null",
        "original_path: null",
        "output_truncated: false",
        "task_id:",
        "status:",
        "elapsed_seconds:",
    ):
        assert null_field not in output, f"unexpected {null_field!r} in compact block"
    # Clean success emits NO <system> tag.
    assert result.message == ""
    from types import SimpleNamespace

    msg = tool_result_to_message(
        SimpleNamespace(return_value=result, tool_call_id="call-1")
    )
    rendered = msg.extract_text("\n")
    assert "<system>" not in rendered


def test_background_block_keeps_task_id_and_status() -> None:
    block = _build_session_output_block(
        task_id="bg-1",
        status="running",
        output="working...",
        elapsed_seconds=1.5,
    )
    assert "task_id: bg-1" in block
    assert "status: running" in block
    assert "elapsed_seconds: 1.50" in block
    assert "failure_hint: null" not in block
    assert "wait_matched: null" not in block


def test_completed_block_omits_session_fields_but_can_keep_extras() -> None:
    block = _build_session_output_block(
        task_id="t",
        status="completed",
        output="x",
        exit_code=3,
        failure_hint="hint",
        output_truncated=True,
        output_path="out.txt",
        original_path="orig.txt",
    )
    assert "task_id:" not in block
    assert "status:" not in block
    assert "exit_code: 3" in block
    assert "failure_hint: hint" in block
    assert "output_truncated: true" in block
    assert "output_path: out.txt" in block
    assert "original_path: orig.txt" in block
    assert "elapsed_seconds:" not in block


@pytest.mark.parametrize("code", [0, 1, 127])
def test_extract_exit_code_reads_compact_envelope(code: int) -> None:
    block = _build_session_output_block(
        task_id="t1", status="completed", output="out", exit_code=code
    )
    assert extract_exit_code(block) == code
