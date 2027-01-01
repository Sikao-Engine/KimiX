"""Phase 2 (PR-B) core file tools & hidden-summarizer/pruning contracts.

Covers `read`/`edit`/`write`/`grep` exact description and schema budgets, field
shapes, aliases without `<system-warning>`, clean ToolOk/ToolError return
templates, CRLF/LF/BOM fidelity on Python and native write paths, atomic batch
edit, 50 KiB self-bounded pagination budgets, G1 grep rendering without rtk
collapse, auto_fix_json=False default, disabled hidden LLM summarization, and
pruning elision dump files readable by first-class `read`.
"""

from __future__ import annotations

import asyncio
import codecs
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import orjson
import pytest
import regex as re
from kaos.path import KaosPath
from pydantic import ValidationError

from kosong.message import Message
from kosong.tooling import ToolError, ToolOk, _parameters_schema
from kosong.tooling.error import ToolValidateError

from kimi_cli.soul.context_pruning import ContextPruner, is_pruned_stub
from kimi_cli.soul.message import tool_result_to_message
from kimi_cli.soul.toolset import KimiToolset, _unsupported_argument_keys
from kimi_cli.soul.verification_classifier import is_result_error
from kimi_cli.tools.common import (
    _summarize_long_output_async,
    summarize_long_output_enabled,
)
from kimi_cli.tools.file.edit import EditFile
from kimi_cli.tools.file.edit.params import EditParams, ReplaceEditItem
from kimi_cli.tools.file.grep_local import Grep
from kimi_cli.tools.file.grep_local import Params as GrepParams
from kimi_cli.tools.file.read import MAX_LINE_LENGTH, ReadFile
from kimi_cli.tools.file.read import Params as ReadParams
from kimi_cli.tools.file.write import Params as WriteParams
from kimi_cli.tools.file.write import WriteFile, _BASE_DESCRIPTION as WRITE_DESC
from kimi_cli.utils.path import kaos_path_from_tool_input
from kimi_cli.wire.types import TextPart, ToolCall, ToolResult


READ_DESC = (
    "Read a text file and return each line as <line>: <content> (1-based line number; "
    "the prefix is not part of the file, so omit it when copying into edit). Use offset "
    "(1-based, negative = end) and limit to page large files. Pages stop at limit or "
    "50 KiB and append the next offset when more lines remain. Files only; use grep to "
    "find text in large files."
)
EDIT_DESC = (
    "Edit an existing text file by replacing exact text. When copying from read output, "
    "omit the '<line>: ' prefix and preserve exact indentation. old_string must match "
    "exactly once unless replace_all is true: multiple matches fail with their line "
    "numbers, and a miss fails with the closest matching lines instead of guessing. "
    "old_string must be non-empty and differ from new_string. LF and CRLF in "
    "old_string/new_string are matched against the file, and the file's prevailing "
    "line-ending style is preserved. Concurrent edits to the same file are serialized."
)
WRITE_DESC_EXPECTED = (
    "Writes a file to the local filesystem, overwriting if one exists.\n\n"
    "Missing parent directories are created automatically.\n\n"
    "Use this tool to create new files or overwrite existing files. "
    "For partial changes, use the edit tool instead."
)
GREP_DESC = (
    "Search file contents with a ripgrep regular expression. By default returns "
    "matching lines with line numbers grouped by file; 'No matches found' is a "
    "normal empty result, not an error. Narrow with path or include (a filename "
    "glob like '*.py'). Escape metacharacters for literal text; patterns containing "
    "\\n match across lines (CRLF included)."
)


def _compact_len(schema: dict[str, Any]) -> int:
    return len(orjson.dumps(schema))


def _assert_no_stdlib_ge_le_keys(obj: Any) -> None:
    if isinstance(obj, dict):
        assert "ge" not in obj and "le" not in obj, f"non-standard ge/le keys: {obj}"
        for v in obj.values():
            _assert_no_stdlib_ge_le_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_stdlib_ge_le_keys(item)


async def _toolset_call(ts: KimiToolset, name: str, args: dict[str, Any]):
    tc = ToolCall(
        id=f"tc-prb-{name}-{os.urandom(3).hex()}",
        function=ToolCall.FunctionBody(
            name=name, arguments=orjson.dumps(args).decode("utf-8")
        ),
    )
    res = ts.handle(tc)
    if isinstance(res, asyncio.Task):
        return await res
    return res


def _wire_text(tool_result) -> str:
    rv = getattr(tool_result, "return_value", tool_result)
    msg = tool_result_to_message(
        tool_result if hasattr(tool_result, "return_value") else ToolResult(tool_call_id="tc-wire", return_value=rv)
    )
    assert len(msg.content) == 1, f"expected single TextPart, got {msg.content!r}"
    part = msg.content[0]
    assert isinstance(part, TextPart)
    assert "<system>" not in part.text and "</system>" not in part.text
    return part.text


# ---------------------------------------------------------------------------
# 1. Descriptions, schema character budgets, properties, required, constraints
# ---------------------------------------------------------------------------


def test_exact_descriptions_and_base_snapshot(
    read_file_tool, edit_file_tool, write_file_tool, grep_tool
):
    assert len(READ_DESC) == 351
    assert len(EDIT_DESC) == 553
    assert len(WRITE_DESC_EXPECTED) == 232
    assert len(GREP_DESC) == 341

    assert read_file_tool.description == READ_DESC
    assert edit_file_tool.description == EDIT_DESC
    assert write_file_tool.description == WRITE_DESC_EXPECTED == WRITE_DESC
    assert grep_tool.description == GREP_DESC

    for tool in (read_file_tool, edit_file_tool, write_file_tool, grep_tool):
        assert tool.base.description == tool.description
        assert tool.base.description == tool.base.description.strip()

    assert "allow_auto_generated" not in edit_file_tool.description
    assert (Path(__file__).resolve().parents[2] / "src" / "kimi_cli" / "tools" / "file" / "read.md").read_text(encoding="utf-8").strip() == READ_DESC
    assert (Path(__file__).resolve().parents[2] / "src" / "kimi_cli" / "tools" / "file" / "write.md").read_text(encoding="utf-8").strip() == WRITE_DESC_EXPECTED


def test_exact_schema_properties_required_and_compact_sizes(
    read_file_tool, edit_file_tool, write_file_tool, grep_tool
):
    r_schema = read_file_tool.base.parameters
    assert list(r_schema["properties"]) == ["file_path", "offset", "limit"]
    assert r_schema["required"] == ["file_path"]
    assert _compact_len(_parameters_schema(ReadParams)) == 604
    limit_schema = r_schema["properties"]["limit"]
    branch_items = [limit_schema["anyOf"][0], limit_schema["anyOf"][1]["items"]]
    for item in branch_items:
        assert item["minimum"] == 1 and item["maximum"] == 2000
        assert item["type"] == "integer"
    _assert_no_stdlib_ge_le_keys(r_schema)

    e_schema = edit_file_tool.base.parameters
    assert set(e_schema["properties"]) == {
        "file_path", "old_string", "new_string", "replace_all",
    }
    assert e_schema["required"] == ["file_path", "old_string", "new_string"]
    assert _compact_len(_parameters_schema(EditParams)) == 661
    assert "description" in EditParams.model_fields or "edit" in EditParams.model_fields

    w_schema = write_file_tool.base.parameters
    assert set(w_schema["properties"]) == {"file_path", "content"}
    assert w_schema["required"] == ["file_path", "content"]
    assert _compact_len(_parameters_schema(WriteParams)) == 228

    g_schema = grep_tool.base.parameters
    assert list(g_schema["properties"]) == [
        "pattern", "path", "include", "output_mode", "context", "ignore_case", "head_limit",
    ]
    assert g_schema["required"] == ["pattern"]
    assert _compact_len(_parameters_schema(GrepParams)) == 1013
    assert g_schema["properties"]["pattern"]["minLength"] == 1
    assert g_schema["properties"]["output_mode"]["default"] == "content"
    assert g_schema["properties"]["head_limit"]["default"] == 500
    for hidden in ("-C", "-i", "-n", "line_number", "type", "deduplicate_output", "record"):
        assert hidden not in g_schema["properties"]
    _assert_no_stdlib_ge_le_keys(g_schema)


def test_hidden_legacy_aliases_accepted_without_unsupported_warnings():
    # read aliases
    rp = ReadParams.model_validate({"path": "a.py", "line_offset": 3, "n_lines": 5})
    assert (rp.file_path, rp.offset, rp.limit) == ("a.py", 3, 5)
    assert _unsupported_argument_keys(
        ReadParams, {"path": "a.py", "line_offset": 3, "n_lines": 5}
    ) == []

    # edit aliases and hidden mode/edits/input/justification
    ep = EditParams.model_validate(
        {
            "path": "a.py",
            "edits": [{"old_string": "x", "new_string": "y"}],
            "mode": "replace",
            "justification": "because",
        }
    )
    assert ep.file_path == "a.py" and ep.edit is not None
    assert ReplaceEditItem(old="x", new="y").match_mode == "exact"
    assert ReplaceEditItem(old="x", new="y", match_mode="fuzzy").match_mode == "fuzzy"
    assert _unsupported_argument_keys(
        EditParams,
        {
            "path": "a.py",
            "edits": [{"old_string": "x", "new_string": "y"}],
            "mode": "replace",
            "justification": "j",
        },
    ) == []
    # Sloppy legacy call still validates and resolves mode without warning.
    s_ep = EditParams.model_validate({"mode": "sloppy", "input": "§a.py\n⟪x│y⟫\n"})
    assert s_ep.resolved_mode == "sloppy"
    assert _unsupported_argument_keys(
        EditParams, {"mode": "sloppy", "input": "§a.py\n⟪x│y⟫\n", "justification": "j"}
    ) == []

    # write aliases / hidden mode & justification & auto_fix_json
    wp = WriteParams.model_validate(
        {"path": "a.txt", "text": "hello", "mode": "append", "justification": "j", "auto_fix_json": True}
    )
    assert (wp.file_path, wp.content, wp.mode, wp.auto_fix_json) == (
        "a.txt", "hello", "append", True,
    )
    assert WriteParams.model_validate({"file_path": "a", "content": "b"}).auto_fix_json is False
    assert _unsupported_argument_keys(
        WriteParams,
        {"path": "a.txt", "text": "hello", "mode": "append", "justification": "j"},
    ) == []

    # grep aliases
    gp = GrepParams.model_validate(
        {"pattern": "x", "glob": "*.py", "-C": 2, "-i": True, "-n": True, "type": "py", "fold": 50}
    )
    assert gp.include == "*.py" and gp.context == 2 and gp.ignore_case is True
    assert gp.line_number is True and gp.type == "py"
    assert _unsupported_argument_keys(
        GrepParams,
        {"pattern": "x", "glob": "*.py", "-C": 2, "-i": True, "-n": True, "type": "py"},
    ) == []
    assert GrepParams.model_validate({"pattern": "x"}).deduplicate_output is False
    assert GrepParams.model_validate({"pattern": "x"}).record is False


@pytest.mark.asyncio
async def test_legacy_calls_via_toolset_produce_no_system_warning(
    edit_file_tool, write_file_tool, grep_tool, temp_work_dir
):
    f = Path(str(temp_work_dir)) / "legacy.txt"
    f.write_text("old line\n", encoding="utf-8")

    ts = KimiToolset()
    ts.add(edit_file_tool)
    ts.add(write_file_tool)
    ts.add(grep_tool)

    r_edit = await _toolset_call(
        ts,
        "edit",
        {"path": str(f), "edits": [{"old": "old", "new": "new"}], "mode": "replace"},
    )
    assert not r_edit.return_value.is_error
    t_edit = _wire_text(r_edit)
    assert t_edit.startswith("Edited legacy.txt (1 replacement)")
    assert "<system-warning>" not in t_edit and "Ignored unsupported" not in t_edit

    r_write = await _toolset_call(
        ts, "write", {"path": str(f), "text": "appended\n", "mode": "append"}
    )
    assert not r_write.return_value.is_error
    t_write = _wire_text(r_write)
    assert t_write.startswith("Appended to file: legacy.txt")
    assert "<system-warning>" not in t_write

    r_grep = await _toolset_call(
        ts, "grep", {"pattern": "appended", "path": str(f), "glob": "*", "-C": 0, "-i": True}
    )
    assert not r_grep.return_value.is_error
    t_grep = _wire_text(r_grep)
    assert "Line 2: appended" in t_grep and "<system-warning>" not in t_grep


# ---------------------------------------------------------------------------
# 2. read contracts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_line_format_crlf_pagination_and_eof(read_file_tool, temp_work_dir):
    p = Path(str(temp_work_dir)) / "crlf.txt"
    p.write_bytes(b"one\r\ntwo\r\nthree\r\nfour\r\nfive\r\n")

    r = await read_file_tool(ReadParams(file_path="crlf.txt", offset=2, limit=2, connect=False))
    assert isinstance(r, ToolOk)
    assert r.output == (
        "Read file crlf.txt, lines 2-3\n"
        "2: two\n3: three\n"
        "[Output truncated. Continue reading with offset: 4]"
    )
    assert r.message == "" and r.brief == "Read file"
    assert r.extras == {"self_bounded": True}
    assert "\r" not in r.output

    # Continuing with next_offset reaches EOF without footer and no overlap.
    r2 = await read_file_tool(ReadParams(file_path="crlf.txt", offset=4, limit=2, connect=False))
    assert r2.output == "Read file crlf.txt, lines 4-5\n4: four\n5: five"

    # Negative offset tail and past-EOF fallback.
    r_tail = await read_file_tool(ReadParams(file_path="crlf.txt", offset=-1, connect=False))
    assert r_tail.output == "Read file crlf.txt, lines 5-5\n5: five"
    r_past = await read_file_tool(ReadParams(file_path="crlf.txt", offset=50, limit=3, connect=False))
    assert r_past.output.startswith(
        "Read file crlf.txt, lines 3-5 (offset 50 is past the end; the file has 5 lines)\n"
    )
    assert r_past.output.endswith("5: five")
    assert "Continue reading" not in r_past.output

    (Path(str(temp_work_dir)) / "empty.txt").write_bytes(b"")
    r_empty = await read_file_tool(ReadParams(file_path="empty.txt", connect=False))
    assert r_empty.output == "Read file empty.txt, 0 lines"


@pytest.mark.asyncio
async def test_read_line_shortening_and_50kib_hard_budget(
    read_file_tool, runtime, session, temp_work_dir
):
    p = Path(str(temp_work_dir)) / "longline.txt"
    p.write_text("X" * 4500 + "\nshort\n", encoding="utf-8")
    r = await read_file_tool(ReadParams(file_path="longline.txt", connect=False))
    lines = r.output.split("\n")
    assert lines[1] == "1: " + "X" * (MAX_LINE_LENGTH - 3) + "..."
    assert "[Lines 1 were shortened to 4,000 characters.]" in lines

    # Fixed 50 KiB even at 1M context window.
    runtime.llm.max_context_size = 1_000_000
    big_tool = ReadFile(runtime, session)
    assert big_tool._max_bytes == 50 * 1024

    bp = Path(str(temp_work_dir)) / "big.txt"
    raw_lines = [f"L{i:05d}-" + "a" * 140 for i in range(1, 5001)]
    bp.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    rb = await big_tool(ReadParams(file_path="big.txt", connect=False))
    assert len(rb.output.encode("utf-8")) <= 50 * 1024
    assert rb.output.encode("utf-8").__len__() > 40 * 1024
    out_lines = rb.output.split("\n")
    assert out_lines[-1].startswith("[Output truncated. Continue reading with offset: ")
    next_off = int(out_lines[-1].split("offset: ")[1].rstrip("])"))
    assert out_lines[0] == f"Read file big.txt, lines 1-{next_off - 1}"
    body_lines = out_lines[1:-1]
    # Whole-line boundaries only: every body line is a full raw line prefixed by `N: `.
    for idx, ln in enumerate(body_lines, start=1):
        assert ln == f"{idx}: {raw_lines[idx - 1]}"
    assert len(body_lines) < 2000  # byte budget cut before default 2000 line limit

    # KimiToolset must NOT double-truncate self_bounded output even with a tiny ceiling.
    ts = KimiToolset()
    ts._get_max_output_bytes = lambda: 4096  # type: ignore[method-assign]
    ts.add(big_tool)
    tr = await _toolset_call(ts, "read", {"file_path": str(bp), "connect": False})
    assert tr.return_value.output == rb.output


@pytest.mark.asyncio
async def test_read_unicode_whitespace_and_no_default_cache_pointer(
    read_file_tool, runtime, session, temp_work_dir
):
    special = "=" * 120 + "\n" + "\u00a0\u3000keep\u200d\n" + "\n\n\n" + "中文保留\n"
    p = Path(str(temp_work_dir)) / "ws.txt"
    p.write_text(special, encoding="utf-8")
    runtime.soul = SimpleNamespace(
        _current_turn_id="turn-prb", _context=SimpleNamespace(history=[object()])
    )
    r1 = await read_file_tool(ReadParams(file_path="ws.txt", connect=False))
    r2 = await read_file_tool(ReadParams(file_path="ws.txt", connect=False))
    assert r1.output == r2.output
    assert "[unchanged" not in r2.output and "force_reread" not in r2.output
    assert "\u00a0\u3000keep\u200d" in r1.output and "中文保留" in r1.output
    assert "\n3: \n4: \n5: \n" in r1.output  # all 3 blank lines preserved unmerged
    assert "=" * 120 in r1.output  # repeat runs not collapsed to 100


@pytest.mark.asyncio
async def test_read_error_templates_and_clean_wire_errors(read_file_tool, temp_work_dir):
    (Path(str(temp_work_dir)) / "config.yaml").write_text("a: 1\n")
    r_missing = await read_file_tool(
        ReadParams(file_path="config.yml", connect=False)
    )
    assert isinstance(r_missing, ToolError) and r_missing.is_error
    assert r_missing.message.startswith("File not found: config.yml")
    assert "Did you mean one of these?" in r_missing.message and "config.yaml" in r_missing.message
    assert not r_missing.message.startswith("ERROR:")
    w_text = _wire_text(r_missing)
    assert w_text.startswith("ERROR: File not found: config.yml")

    # Missing file without candidates.
    r_none = await read_file_tool(ReadParams(file_path="zzz_none_999.txt", connect=False))
    assert r_none.message == "File not found: zzz_none_999.txt"

    sub = Path(str(temp_work_dir)) / "adir"
    sub.mkdir()
    r_dir = await read_file_tool(ReadParams(file_path="adir", connect=False))
    assert r_dir.message == "Path is a directory, not a file: adir. Use shell to list directories."
    assert _wire_text(r_dir) == "ERROR: Path is a directory, not a file: adir. Use shell to list directories."


@pytest.mark.asyncio
async def test_read_invalid_offset_limit_clean_tool_validate_error(read_file_tool):
    for args in (
        {"file_path": "x.txt", "offset": 0},
        {"file_path": "x.txt", "limit": 0},
        {"file_path": "x.txt", "limit": 2001},
    ):
        r = await read_file_tool.call(args)
        assert r.is_error
        assert isinstance(r, ToolValidateError)
        assert "unexpected error" not in r.message.lower()


# ---------------------------------------------------------------------------
# 3. edit contracts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("native_active", [True, False])
async def test_edit_preserves_crlf_lf_bom_and_no_trailing_newline(
    edit_file_tool, monkeypatch, temp_work_dir, native_active
):
    import kimi_cli.utils.io as uio

    monkeypatch.setattr(uio, "_fs_native_active", lambda: native_active)
    cases = [
        ("f_crlf.txt", b"a\r\nb\r\nc\r\n", b"a\r\nB\r\nc\r\n"),
        ("f_lf.txt", b"a\nb\nc\n", b"a\nB\nc\n"),
        ("f_nt_crlf.txt", b"hello\r\nworld", b"hello\r\nearth"),
        ("f_nt_lf.txt", b"hello\nworld", b"hello\nearth"),
        ("f_bom_crlf.txt", codecs.BOM_UTF8 + b"a\r\nb\r\n", codecs.BOM_UTF8 + b"a\r\nB\r\n"),
        ("f_bom_lf.txt", codecs.BOM_UTF8 + b"a\nb\n", codecs.BOM_UTF8 + b"a\nB\n"),
    ]
    for fname, raw_before, _ in cases:
        Path(str(temp_work_dir), fname).write_bytes(raw_before)

    edits = [
        ("f_crlf.txt", "b", "B", b"a\r\nB\r\nc\r\n"),
        ("f_lf.txt", "b", "B", b"a\nB\nc\n"),
        ("f_nt_crlf.txt", "world", "earth", b"hello\r\nearth"),
        ("f_nt_lf.txt", "world", "earth", b"hello\nearth"),
        ("f_bom_crlf.txt", "b", "B", codecs.BOM_UTF8 + b"a\r\nB\r\n"),
        ("f_bom_lf.txt", "b", "B", codecs.BOM_UTF8 + b"a\nB\n"),
    ]
    for fname, old, new, expected in edits:
        # Also pass CRLF old_string to verify LF/CRLF normalization against file.
        old_arg = old.replace("\n", "\r\n")
        res = await edit_file_tool(
            EditParams(file_path=fname, old_string=old_arg, new_string=new, connect=False)
        )
        assert not res.is_error, (native_active, fname, res.message)
        assert res.message == ""
        assert res.output == f"Edited {fname} (1 replacement)"
        assert Path(str(temp_work_dir), fname).read_bytes() == expected


@pytest.mark.asyncio
async def test_edit_multiline_new_text_preserves_crlf(edit_file_tool, temp_work_dir):
    p = Path(str(temp_work_dir)) / "ml.py"
    p.write_bytes(b"def f():\r\n    return 1\r\n\r\n")
    res = await edit_file_tool(
        EditParams(file_path="ml.py", old_string="    return 1", new_string="    x = 2\n    return x", connect=False)
    )
    assert not res.is_error
    assert p.read_bytes() == b"def f():\r\n    x = 2\r\n    return x\r\n\r\n"


@pytest.mark.asyncio
async def test_edit_distinct_precondition_and_path_errors(edit_file_tool, temp_work_dir):
    p = Path(str(temp_work_dir)) / "e.txt"
    p.write_text("hello world\n", encoding="utf-8")

    r_empty = await edit_file_tool(
        EditParams(file_path="e.txt", old_string="", new_string="x", connect=False)
    )
    assert r_empty.is_error
    assert r_empty.message == (
        "old_string must not be empty in e.txt. Use write to create or overwrite a file."
    )
    assert "not found" not in r_empty.message.lower()

    r_same = await edit_file_tool(
        EditParams(file_path="e.txt", old_string="world", new_string="world", connect=False)
    )
    assert r_same.is_error
    assert r_same.message == (
        "No changes to apply to e.txt: old_string and new_string are identical."
    )
    assert _wire_text(r_same) == "ERROR: " + r_same.message

    r_nf = await edit_file_tool(
        EditParams(file_path="nope_missing.txt", old_string="a", new_string="b", connect=False)
    )
    assert r_nf.is_error and r_nf.message == "File not found: nope_missing.txt"

    sub = Path(str(temp_work_dir)) / "edir"
    sub.mkdir()
    r_dir = await edit_file_tool(
        EditParams(file_path="edir", old_string="a", new_string="b", connect=False)
    )
    assert r_dir.is_error and r_dir.message == "Path is a directory, not a file: edir"


@pytest.mark.asyncio
async def test_edit_ambiguous_matches_line_numbers_and_truncation(edit_file_tool, temp_work_dir):
    p = Path(str(temp_work_dir)) / "amb.txt"
    lines = [f"ctx {i}" for i in range(1, 30)]
    # 7 occurrences at known 1-based lines: 2, 4, 6, 8, 10, 12, 14 (snippets trimmed, <=120 chars).
    for i, lno in enumerate((2, 4, 6, 8, 10, 12, 14)):
        lines[lno - 1] = "    foo " + "z" * 150 + f" tail{i}"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    before = p.read_bytes()

    res = await edit_file_tool(
        EditParams(file_path="amb.txt", old_string="foo " + "z" * 150, new_string="bar", connect=False)
    )
    assert res.is_error
    assert res.brief == "Ambiguous match"
    assert res.message == (
        "Found 7 matches for old_string in amb.txt, but expected exactly one. "
        "Add more surrounding context to make old_string unique, or set replace_all "
        "to true to replace every occurrence."
    )
    assert res.output.startswith("Matches:\n")
    out_lines = res.output.split("\n")
    assert out_lines[0] == "Matches:"
    numbered = [ln for ln in out_lines[1:] if ln[:1].isdigit()]
    assert len(numbered) == 5
    assert numbered[0] == "2: foo " + "z" * 116
    for ln in numbered:
        text_part = ln.split(": ", 1)[1]
        assert len(text_part) <= 120 and not text_part.startswith(" ")
    assert out_lines[-1] == "... and 2 more lines"
    assert p.read_bytes() == before
    assert _wire_text(res) == f"ERROR: {res.message}\n\n{res.output}"

    # Singular `... and 1 more line` when 6 occurrences.
    p6 = Path(str(temp_work_dir)) / "six.txt"
    p6.write_text("dup\n" * 6, encoding="utf-8")
    r6 = await edit_file_tool(
        EditParams(file_path="six.txt", old_string="dup", new_string="d2", connect=False)
    )
    assert r6.output.splitlines()[-1] == "... and 1 more line"


@pytest.mark.asyncio
async def test_edit_miss_closest_window_threshold_and_already_applied(edit_file_tool, temp_work_dir):
    p = Path(str(temp_work_dir)) / "code.py"
    code = (
        "def compute_total(items):\n"
        "    result = 0\n"
        "    for item in items:\n"
        "        result += item.price\n"
        "    return result\n"
    )
    p.write_text(code, encoding="utf-8")

    r_miss = await edit_file_tool(
        EditParams(
            file_path="code.py",
            old_string="    for itm in items:\n        result += item.price",
            new_string="    for itm in items:\n        result += item.discount",
            connect=False,
        )
    )
    assert r_miss.is_error
    assert r_miss.message == (
        "Could not find old_string in code.py. "
        "It must match exactly, including whitespace and indentation."
    )
    assert r_miss.output.startswith("The closest lines in the file:\n")
    win_lines = r_miss.output.split("\n")[1:]
    assert 1 <= len(win_lines) <= 12
    for ln in win_lines:
        assert re.match(r"^\d+: ", ln) and len(ln.split(": ", 1)[1]) <= 200

    # Completely unrelated miss -> no low-confidence window attached.
    r_far = await edit_file_tool(
        EditParams(
            file_path="code.py",
            old_string="zzzzqqqqxxxxjjjj",
            new_string="short",
            connect=False,
        )
    )
    assert r_far.is_error
    assert r_far.output == ""

    # Already-applied hint when new_string (>=20 chars stripped) already in file.
    new_present = "    for item in items:\n        result += item.price"
    r_applied = await edit_file_tool(
        EditParams(
            file_path="code.py",
            old_string="    for item in items:\n        result += missing_price",
            new_string=new_present,
            connect=False,
        )
    )
    assert r_applied.is_error
    assert "Note: new_string is already in the file, so this edit may already be applied." in r_applied.output
    assert "The closest lines in the file:" not in r_applied.output
    assert len(new_present.strip()) >= 20


@pytest.mark.asyncio
async def test_edit_atomic_batch_no_partial_write(edit_file_tool, temp_work_dir):
    p = Path(str(temp_work_dir)) / "batch.txt"
    original = b"alpha\nbeta\ngamma\n"
    p.write_bytes(original)

    # Item #2 misses after item #1 matched: entire batch aborted, file unchanged.
    r = await edit_file_tool(
        EditParams(
            file_path="batch.txt",
            edits=[
                {"old_string": "alpha", "new_string": "ALPHA"},
                {"old_string": "missing_beta", "new_string": "BETA"},
                {"old_string": "gamma", "new_string": "GAMMA"},
            ],
            connect=False,
        )
    )
    assert r.is_error
    assert r.message == (
        "No replacements were made in batch.txt: edit #2 could not find old_string. "
        "0 of 3 edits applied; file unchanged."
    )
    assert p.read_bytes() == original

    # Item #2 empty old_string / identical also abort atomically.
    r_empty = await edit_file_tool(
        EditParams(
            file_path="batch.txt",
            edits=[
                {"old_string": "alpha", "new_string": "ALPHA"},
                {"old_string": "", "new_string": "x"},
            ],
            connect=False,
        )
    )
    assert r_empty.is_error
    assert "edit #2 has an empty old_string. 0 of 2 edits applied; file unchanged." in r_empty.message
    assert p.read_bytes() == original

    # All-success batch -> single clean plural template.
    ok = await edit_file_tool(
        EditParams(
            file_path="batch.txt",
            edits=[
                {"old_string": "alpha", "new_string": "ALPHA"},
                {"old_string": "gamma", "new_string": "GAMMA"},
            ],
            connect=False,
        )
    )
    assert not ok.is_error and ok.message == ""
    assert ok.output == "Edited batch.txt (2 replacements)"
    assert p.read_bytes() == b"ALPHA\nbeta\nGAMMA\n"


@pytest.mark.asyncio
async def test_edit_format_issue_after_write_is_tool_ok_advisory(edit_file_tool, temp_work_dir):
    p = Path(str(temp_work_dir)) / "bad.json"
    p.write_text('{"key": "value"}', encoding="utf-8")

    with patch("json_repair.repair_json", return_value=""):
        res = await edit_file_tool(
            EditParams(file_path="bad.json", old_string='"value"', new_string="broken", connect=False)
        )
    assert isinstance(res, ToolOk)
    assert res.is_error is False
    assert res.message == ""
    assert res.output.startswith("Edited bad.json (1 replacement)\n")
    assert "\nWarning: format check reported an issue (file was written): JSON decode error" in res.output
    assert p.read_text(encoding="utf-8") == '{"key": broken}'

    wire_msg = tool_result_to_message(ToolResult(tool_call_id="tc-w", return_value=res))
    assert not is_result_error(wire_msg)
    assert wire_msg.extract_text().startswith("Edited bad.json")


# ---------------------------------------------------------------------------
# 4. write contracts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_write_templates_auto_fix_json_false_and_guards(write_file_tool, temp_work_dir):
    d = Path(str(temp_work_dir))

    r_new = await write_file_tool(WriteParams(file_path="sub/new.txt", content="hello\n", connect=False))
    assert isinstance(r_new, ToolOk) and not r_new.is_error
    assert r_new.output == "Created file successfully: sub/new.txt"
    assert r_new.message == ""
    assert "Current size" not in r_new.output and "Verified:" not in r_new.output
    assert _wire_text(r_new) == "Created file successfully: sub/new.txt"

    r_over = await write_file_tool(WriteParams(file_path="sub/new.txt", content="second\n", connect=False))
    assert r_over.output.startswith("Wrote file successfully: sub/new.txt")
    assert r_over.message == ""

    r_app = await write_file_tool(
        WriteParams(file_path="sub/new.txt", content="third\n", mode="append", connect=False)
    )
    assert r_app.output.startswith("Appended to file: sub/new.txt")
    assert (d / "sub" / "new.txt").read_text(encoding="utf-8") == "second\nthird\n"

    # Default auto_fix_json=False writes exact bytes without auto-repair.
    bad_json = '{"a": 1, "b": }'
    rj = await write_file_tool(WriteParams(file_path="raw.json", content=bad_json, connect=False))
    assert not rj.is_error
    assert (d / "raw.json").read_bytes() == bad_json.encode("utf-8")

    # Syntax guard revert_on_failure=True for new invalid .py -> not created.
    rp_new = await write_file_tool(WriteParams(file_path="broken_new.py", content="def f(:\n", connect=False))
    assert rp_new.is_error and rp_new.brief == "Write reverted (syntax error)"
    assert rp_new.message == (
        "Write not applied to broken_new.py: content would not parse; "
        "the file was left unchanged (not created)."
    )
    assert rp_new.output and len(rp_new.output.splitlines()) <= 20
    assert not (d / "broken_new.py").exists()

    # Overwrite existing valid .py with invalid -> restored previous content.
    ok_py = d / "existing.py"
    ok_py.write_bytes(b"x = 1\n")
    rp_over = await write_file_tool(WriteParams(file_path="existing.py", content="x =\n", connect=False))
    assert rp_over.is_error
    assert rp_over.message == (
        "Write not applied to existing.py: content would not parse; "
        "the file was left unchanged (restored previous content)."
    )
    assert len(rp_over.output.splitlines()) <= 20
    assert ok_py.read_text(encoding="utf-8") == "x = 1\n"

    # Auto-generated guard clean template.
    ag = d / "zz_generated.schema.py"
    ag.write_text("x = 1\n", encoding="utf-8")
    r_ag = await write_file_tool(
        WriteParams(file_path="zz_generated.schema.py", content="x = 2\n", connect=False)
    )
    assert r_ag.is_error
    assert r_ag.message == (
        'Refused to write auto-generated file zz_generated.schema.py (marker: "zz_generated.schema.py"). '
        "Edit its source/template and regenerate, or pass allow_auto_generated=true to override."
    )
    assert _wire_text(r_ag) == "ERROR: " + r_ag.message
    r_ag_ok = await write_file_tool(
        WriteParams(file_path="zz_generated.schema.py", content="x = 2\n", allow_auto_generated=True, connect=False)
    )
    assert not r_ag_ok.is_error


# ---------------------------------------------------------------------------
# 5. grep contracts (G1, no rtk collapse, budget, errors, clean wire)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_grep_g1_grouped_default_no_rtk_collapse_and_empty(
    grep_tool, temp_work_dir, monkeypatch
):
    monkeypatch.delenv("KIMI_GREP_RTK", raising=False)
    d = Path(str(temp_work_dir))
    sub = d / "src"
    sub.mkdir()
    (sub / "a.py").write_bytes(
        ("\r\n".join(f"needle a {i}" for i in range(40)) + "\r\n").encode("utf-8")
    )
    (sub / "b.py").write_text(
        "\n".join(f"needle b {i}" for i in range(40)) + "\n", encoding="utf-8"
    )

    # Simulate an rtk binary present and rtk path configured on instance:
    # grep must STILL spawn rg directly by default (never rtk's 25-line collapse).
    rtk_marker = str(d / "fake_rtk_binary.exe")
    grep_tool._rtk_path = rtk_marker
    grep_tool._rtk_path_task = None

    seen_args: list[list[str]] = []
    orig_run = grep_tool._run_rg_subprocess

    async def spy_run(args, timeout):
        seen_args.append(list(args))
        return await orig_run(args, timeout)

    monkeypatch.setattr(grep_tool, "_run_rg_subprocess", spy_run)

    r = await grep_tool(GrepParams(pattern="needle", path="src"))
    assert not r.is_error
    assert seen_args, "rg subprocess should be spawned"
    for argv in seen_args:
        assert Path(argv[0]).name.lower() in ("rg", "rg.exe")
        assert rtk_marker not in argv

    assert isinstance(r, ToolOk) and r.message == ""
    assert r.extras == {"self_bounded": True}
    assert r.output.startswith("Found 80 matches\n\n")
    assert "\r" not in r.output
    assert "[prefix:" not in r.output and "Recorded" not in r.output

    # Group headers and per-file line counts (all 40 per file, no 25-line rtk fold).
    blocks = r.output.split("\n\n")
    assert blocks[0] == "Found 80 matches"
    file_blocks = blocks[1:]
    assert len(file_blocks) == 2
    headers = [b.split("\n")[0] for b in file_blocks]
    assert sorted(headers) == ["src/a.py:", "src/b.py:"]
    for b in file_blocks:
        b_lines = b.split("\n")
        assert len(b_lines) == 41, f"expected 40 match lines under header, got {len(b_lines)-1}"
        assert b_lines[1].startswith("  Line 1: needle ")
        assert all(ln.startswith("  Line ") for ln in b_lines[1:])

    # Single-file search still carries <rel_path>: header and Line numbers.
    r_single = await grep_tool(GrepParams(pattern="needle b", path="src/b.py"))
    assert r_single.output.startswith("Found 40 matches\n\nsrc/b.py:\n  Line 1: ")

    # Default output_mode='content' when omitted; deduplicate_output=True also stays on rg.
    r_dd = await grep_tool(GrepParams(pattern="needle", path="src", deduplicate_output=True))
    assert seen_args[-1][0].lower().endswith("rg") or seen_args[-1][0].lower().endswith("rg.exe")
    assert "  Line " in r_dd.output

    # Empty result exact 16-char string, non-error, single TextPart on wire.
    r_empty = await grep_tool(GrepParams(pattern="no_such_token_zzz", path="src"))
    assert r_empty.output == "No matches found"
    assert r_empty.message == "" and r_empty.brief == "No matches found"
    assert r_empty.is_error is False and r_empty.extras == {"self_bounded": True}
    assert _wire_text(r_empty) == "No matches found"


@pytest.mark.asyncio
async def test_grep_head_limit_and_50kib_budget_whole_lines(grep_tool, temp_work_dir):
    d = Path(str(temp_work_dir))
    f = d / "many.txt"
    lines = [f"row_{i:04d}_" + "m" * 200 for i in range(1000)]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")

    r_hl = await grep_tool(GrepParams(pattern="row_", path="many.txt", head_limit=5))
    assert r_hl.message == "" and r_hl.extras == {"self_bounded": True}
    footer = "\n\n(Results are truncated: showing first 5 results. Consider using a more specific path or pattern.)"
    assert r_hl.output.endswith(footer)
    body = r_hl.output[: -len(footer)]
    body_lines = body.split("\n")
    assert body_lines[0] == "Found 5 matches" and body_lines[1] == ""
    assert len(body_lines) == 8
    for idx, ln in enumerate(body_lines[3:], start=1):
        assert ln == f"  Line {idx}: {lines[idx - 1]}"
    assert "offset" not in r_hl.output and "max_output_lines" not in r_hl.output

    # 50 KiB byte budget (head_limit=0 unlimited by count).
    r_b = await grep_tool(GrepParams(pattern="row_", path="many.txt", head_limit=0))
    assert len(r_b.output.encode("utf-8")) <= 50 * 1024
    assert "(Results are truncated: showing first " in r_b.output
    footer_line = r_b.output.splitlines()[-1]
    shown = int(footer_line.split("showing first ")[1].split(" results")[0])
    match_lines = [ln for ln in r_b.output.split("\n") if ln.startswith("  Line ")]
    assert len(match_lines) == shown
    for idx, ln in enumerate(match_lines, start=1):
        assert ln == f"  Line {idx}: {lines[idx - 1]}"  # never cut mid-line


@pytest.mark.asyncio
async def test_grep_error_classification_and_other_modes(grep_tool, temp_work_dir):
    r_re = await grep_tool(GrepParams(pattern="["))
    assert r_re.is_error and isinstance(r_re, ToolError)
    assert r_re.message.startswith("Invalid regex pattern: ")
    assert not r_re.message.startswith("ERROR:")
    assert _wire_text(r_re).startswith("ERROR: Invalid regex pattern: ")

    r_glob = await grep_tool(GrepParams(pattern="x", include="["))
    assert r_glob.is_error
    assert r_glob.message.startswith("Invalid glob in include [")

    r_path = await grep_tool(GrepParams(pattern="x", path="definitely_missing_dir_zzz_42"))
    assert r_path.is_error
    assert r_path.message.startswith("Unable to search definitely_missing_dir_zzz_42:")

    d = Path(str(temp_work_dir))
    (d / "m1.txt").write_text("hit\nhit\n", encoding="utf-8")
    r_fm = await grep_tool(GrepParams(pattern="hit", path="m1.txt", output_mode="files_with_matches"))
    assert not r_fm.is_error and r_fm.message == ""
    assert r_fm.output == "m1.txt" and r_fm.extras == {"self_bounded": True}

    r_cnt = await grep_tool(GrepParams(pattern="hit", path="m1.txt", output_mode="count_matches"))
    assert not r_cnt.is_error and r_cnt.message == ""
    assert r_cnt.output == "m1.txt:2"


# ---------------------------------------------------------------------------
# 6. Hidden LLM summarization disabled & pruning elision dump pointer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_summarize_long_output_disabled_by_default_everywhere(
    session, runtime, monkeypatch
):
    monkeypatch.delenv("KIMI_SUMMARIZE_LONG_OUTPUT", raising=False)
    assert summarize_long_output_enabled(session) is False

    async def _no_session(**kwargs):
        raise AssertionError("anonymous LLM session must never be created by default")

    with patch("kimix.utils._create_session_async", _no_session):
        res = await _summarize_long_output_async(session, "echo hi", "x" * 200_000)
        assert res is None

    long_output = "\n".join(f"line {i} unique output content {i * 37}" for i in range(8000))
    assert len(long_output) > 200_000

    from kimi_cli.tools.file.bash import bash_tool as bt
    from kimi_cli.tools.file.bash import pwsh_tool as pt
    from kimi_cli.tools.file import run as run_mod
    from kimi_cli.tools import py as py_mod

    patches = [
        patch.object(bt, "_summarize_long_output_async", new=AsyncMock(side_effect=AssertionError("bash called LLM summarizer"))),
        patch.object(pt, "_summarize_long_output_async", new=AsyncMock(side_effect=AssertionError("pwsh called LLM summarizer"))),
        patch.object(run_mod, "_summarize_long_output_async", new=AsyncMock(side_effect=AssertionError("run called LLM summarizer"))),
        patch.object(py_mod, "_summarize_long_output_async", new=AsyncMock(side_effect=AssertionError("py called LLM summarizer"))),
    ]
    for p in patches:
        p.start()
    try:
        with patch.object(bt, "find_bash", return_value="/bin/bash"), patch.object(
            bt, "_should_enable_bash", return_value=True
        ):
            bash_obj = bt.Bash(session, runtime)
            b_out, b_path, b_trunc, _ = await bash_obj._process_output(
                bt.BashParams(command="echo hi"), long_output
            )
            assert b_out and b_out != "SUMMARY"

        with patch.object(pt, "find_pwsh", return_value="/usr/bin/pwsh"):
            pwsh_obj = pt.Powershell(session)
            p_out, _, _, _ = await pwsh_obj._process_output(
                "echo hi", pt.PowershellParams(command="echo hi"), long_output
            )
            assert p_out and p_out != "SUMMARY"

        py_obj = py_mod.python(session, runtime=runtime)
        py_out, _, _, _ = await py_obj._process_output(
            py_mod.Params(code="print(1)"), long_output
        )
        assert py_out and py_out != "SUMMARY"

        run_obj = object.__new__(run_mod.Run)
        run_obj._session = session
        run_obj._runtime = None
        run_obj._dedup_output_enabled = False
        run_obj._redact_secrets = False
        run_out, _, _, _ = await run_obj._process_output(
            run_mod.RunParams.model_validate({"command": "echo hi"}), long_output
        )
        assert run_out and run_out != "SUMMARY"
    finally:
        for p in reversed(patches):
            p.stop()

    # Opt-in gate works via env or config.
    monkeypatch.setenv("KIMI_SUMMARIZE_LONG_OUTPUT", "1")
    assert summarize_long_output_enabled(session) is True
    monkeypatch.delenv("KIMI_SUMMARIZE_LONG_OUTPUT", raising=False)
    session.custom_config = {"config_json": {"shell": {"summarize_long_output": True}}}
    assert summarize_long_output_enabled(session) is True


@pytest.mark.asyncio
async def test_pruning_elision_dump_pointer_and_read_recovery(
    read_file_tool, temp_work_dir
):
    wd = Path(str(temp_work_dir))
    sess_dir = wd / ".kimix_cache" / "sess_prb_test"
    sess_dir.mkdir(parents=True, exist_ok=True)
    ctx_file = sess_dir / "context.jsonl"
    ctx_file.write_text('{"sentinel": "do not touch"}\n', encoding="utf-8")

    session_like = SimpleNamespace(dir=sess_dir, work_dir=KaosPath(str(wd)), id="sess_prb_test")

    def _make_pruner() -> ContextPruner:
        return ContextPruner(
            trigger_ratio=0.0,
            target_ratio=0.1,
            stable_prefix_messages=0,
            recent_messages_protected=0,
            min_free_tokens=0,
            cooldown_steps=0,
            ephemeral_enabled=False,
            tool_output_min_tokens=20,
            session=session_like,
        )

    big_text = "traceback assertion error needle content line " * 600
    history = [
        Message(role="user", content=[TextPart(text="first user message")]),
        Message(role="tool", tool_call_id="tc-prb-1", content=[TextPart(text=big_text)]),
        Message(role="user", content=[TextPart(text="recent tail user message")]),
    ]

    # Dry run must NOT write any dump files and must predict exact token count.
    dry_pruner = _make_pruner()
    estimated_tokens = dry_pruner.estimate_after_prune(
        history, context_usage=0.8, max_context_size=12_000
    )
    assert not (sess_dir / "tool_output").exists(), "dry run must not write dump files"

    pruner = _make_pruner()
    result = pruner.prune(
        history, context_usage=0.8, max_context_size=12_000
    )
    assert result.earliest_removed_index is not None
    from kimi_cli.utils.tokens import count_message_tokens
    assert count_message_tokens(result.messages) == estimated_tokens

    stub_texts = [
        part.text
        for m in result.messages
        for part in m.content
        if isinstance(part, TextPart) and "[context-elided:" in part.text
    ]
    assert stub_texts
    for m in result.messages:
        if any(isinstance(p, TextPart) and "[context-elided:" in p.text for p in m.content):
            assert is_pruned_stub(m)

    s = stub_texts[0]
    assert "use read on that file if needed" in s
    assert "prune_ref=" in s and "ref=prune_" in s
    assert "context.jsonl" not in s
    assert result.elided and result.elided[0].original_text == big_text

    m_match = re.search(r"Full text saved to ([^\s]+) — use read on that file if needed", s)
    assert m_match is not None
    rel_dump = m_match.group(1)
    assert rel_dump.startswith(".kimix_cache/sess_prb_test/tool_output/elided_")
    assert rel_dump.endswith(".txt") and "\\" not in rel_dump and not Path(rel_dump).is_absolute()

    dump_file = wd / rel_dump
    assert dump_file.is_file()
    assert dump_file.read_text(encoding="utf-8") == big_text

    # Model can recover full text with first-class `read` without unlocking `recall`.
    r_recover = await read_file_tool(ReadParams(file_path=rel_dump, connect=False))
    assert not r_recover.is_error
    assert r_recover.output.startswith(f"Read file {rel_dump}, lines ")
    assert "traceback assertion error needle content line" in r_recover.output

    # context.jsonl untouched by elision (never the recovery target).
    assert ctx_file.read_text(encoding="utf-8") == '{"sentinel": "do not touch"}\n'

    # prune_with_policy also propagates dump configuration.
    r_manual = pruner.prune_with_policy(
        history, max_context_size=12_000, keep_recent_turns=0, target_token_count=500
    )
    assert r_manual.earliest_removed_index is not None
    manual_stubs = [
        part.text
        for m in r_manual.messages
        for part in m.content
        if isinstance(part, TextPart) and "[context-elided:" in part.text
    ]
    if manual_stubs:
        assert "use read on that file if needed" in manual_stubs[0]

