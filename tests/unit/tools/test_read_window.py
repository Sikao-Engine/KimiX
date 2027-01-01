"""Tests for ReadFile explicit char-window truncation notices.

The ``char_offset``/``max_char`` window is applied only when explicitly passed,
and an explicit notice line inside ``output`` lets the agent see head / tail /
middle slices and the next ``char_offset`` to continue.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from kaos.path import KaosPath
from kosong.tooling import ToolOk

from kimi_cli.tools.file.read import ReadFile, Params as ReadFileParams


@pytest.fixture
def read_tool(tmp_path: Path) -> ReadFile:
    runtime = MagicMock()
    runtime.builtin_args.KIMI_WORK_DIR = KaosPath(str(tmp_path))
    runtime.additional_dirs = []
    session = MagicMock()
    session.id = "test"
    session.custom_data = {}
    session.custom_config = {"config_json": {}}
    return ReadFile(runtime, session)


class TestReadCharWindowNotice:
    async def test_head_window_reports_truncation(
        self, read_tool: ReadFile, tmp_path: Path
    ) -> None:
        f = tmp_path / "big.txt"
        f.write_text("x" * 1000, encoding="utf-8")
        result = await read_tool(ReadFileParams(path=str(f), max_char=100))
        assert isinstance(result, ToolOk)
        assert result.message == ""
        assert result.output.startswith("Read file big.txt, lines 1-1\n1: " + "x" * 100 + "\n")
        assert "head chars 0..100" in result.output
        assert "content after is hidden" in result.output
        assert "continue with char_offset=100" in result.output

    async def test_full_read_has_no_notice(
        self, read_tool: ReadFile, tmp_path: Path
    ) -> None:
        f = tmp_path / "small.txt"
        f.write_text("hello\n", encoding="utf-8")
        result = await read_tool(ReadFileParams(path=str(f), max_char=16000))
        assert isinstance(result, ToolOk)
        assert result.output == "Read file small.txt, lines 1-1\n1: hello"
        assert "NOTE:" not in result.output
        assert "Continue reading" not in result.output
        assert result.message == ""

    async def test_char_offset_tail_reports_hidden_prefix(
        self, read_tool: ReadFile, tmp_path: Path
    ) -> None:
        f = tmp_path / "big2.txt"
        f.write_text("".join(f"line {i}\n" for i in range(50)), encoding="utf-8")
        result = await read_tool(ReadFileParams(path=str(f), char_offset=200, max_char=16000))
        assert isinstance(result, ToolOk)
        assert "tail chars 200.." in result.output
        assert "content before is hidden" in result.output

    async def test_middle_window_reports_both_hidden(
        self, read_tool: ReadFile, tmp_path: Path
    ) -> None:
        f = tmp_path / "big3.txt"
        f.write_text("x" * 1000, encoding="utf-8")
        result = await read_tool(ReadFileParams(path=str(f), char_offset=100, max_char=100))
        assert isinstance(result, ToolOk)
        assert "middle chars 100..200" in result.output
        assert "content before and after is hidden" in result.output
