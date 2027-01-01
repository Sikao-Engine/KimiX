"""Phase 3 Part A progressive disclosure + cross-turn read cache + scope policy tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from kaos.path import KaosPath

from kimi_cli.repo.metrics import (
    finalize_retrieval_turn,
    read_retrieval_metrics,
    summarize_retrieval_metrics,
)
from kimi_cli.tools.file.read import Params as ReadParams
from kimi_cli.tools.file.read_cache import clear_read_cache
from kimi_cli.tools.file.write import Params as WriteParams
from kimi_cli.utils.tokens import count_tokens


def _make_python_file(path: Path) -> tuple[int, int]:
    """Write a ~300-line Python file with a class Foo; return (bar_line, baz_line)."""
    lines: list[str] = ['"""Synthetic module for outline tests."""', "import os", "import sys", ""]
    for i in range(8):
        lines.append(f"def helper_{i}(value: int) -> int:")
        lines.append(f'    """Helper {i}."""')
        lines.append("    total = 0")
        for j in range(4):
            lines.append(f"    total += value + {i} * {j}")
        lines.append("    return total")
        lines.append("")
    lines.append("class Foo:")
    lines.append('    """A class used for progressive disclosure tests."""')
    lines.append("")
    lines.append("    def bar(self, x: int) -> int:")
    bar_line = len(lines) + 1
    lines.append("        # bar body")
    lines.append("        y = x * 2")
    lines.append("        z = y + 1")
    lines.append("        return z")
    for _ in range(6):
        lines.append("")
    lines.append("    def baz(self, y: int) -> int:")
    baz_line = len(lines) + 1
    lines.append("        # baz body")
    lines.append("        return y - 1")
    lines.append("")
    lines.append("    def qux(self) -> str:")
    lines.append('        return "qux"')
    lines.append("")
    # Pad to ~300 lines with top-level functions.
    i = 0
    while len(lines) < 300:
        lines.append(f"def extra_{i}(a: int, b: int = 1) -> int:")
        lines.append("    acc = a")
        for j in range(5):
            lines.append(f"    acc += b + {j}")
        lines.append("    return acc")
        lines.append("")
        i += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return bar_line, baz_line


async def test_read_outline_reduces_tokens_by_70_percent(
    read_file_tool, temp_work_dir: KaosPath
) -> None:
    f = Path(str(temp_work_dir)) / "big_module.py"
    _make_python_file(f)
    full = await read_file_tool(ReadParams(path=str(f), limit=2000, max_char=20000))
    assert not full.is_error, full.message
    outline = await read_file_tool(ReadParams(path=str(f), outline=True))
    assert not outline.is_error, outline.message
    full_tokens = count_tokens(full.output)
    outline_tokens = count_tokens(outline.output)
    assert full_tokens > 300
    assert outline_tokens <= 0.30 * full_tokens, (
        f"outline did not reduce tokens >=70%: {outline_tokens} vs {full_tokens}"
    )
    assert "class Foo" in outline.output
    assert "def bar" in outline.output
    # Line ranges like L12-L48 are present.
    assert "L" in outline.output and "-L" in outline.output
    assert "Imports:" in outline.output
    assert "Read outline" in outline.brief or "Outline" in outline.brief


async def test_read_symbol_exact_lines_and_fallbacks(
    read_file_tool, temp_work_dir: KaosPath
) -> None:
    f = Path(str(temp_work_dir)) / "symbols_mod.py"
    bar_line, baz_line = _make_python_file(f)
    result = await read_file_tool(ReadParams(path=str(f), symbol="Foo.bar"))
    assert not result.is_error, result.message
    assert "def bar(self, x: int) -> int:" in result.output
    assert "return z" in result.output
    assert "def baz" not in result.output
    # Line-numbered output starts at or before the bar line (2 lines context).
    assert f"{bar_line}: " in result.output
    assert f"{baz_line:6d}\t" not in result.output
    assert "symbol `Foo.bar`" in result.message

    missing = await read_file_tool(ReadParams(path=str(f), symbol="Foo.nope"))
    assert missing.is_error
    assert "not found" in missing.message.lower() or "Symbol" in missing.brief

    # Non-code file: clean fallback message, not a crash.
    txt = Path(str(temp_work_dir)) / "notes.txt"
    txt.write_text("just plain text\nsecond line\n", encoding="utf-8")
    fallback = await read_file_tool(ReadParams(path=str(txt), outline=True))
    assert not fallback.is_error
    assert "unavailable" in fallback.output.lower() or "unavailable" in fallback.message.lower()


async def test_read_cache_records_but_never_replaces_content_by_default(
    read_file_tool, write_file_tool, runtime, session, temp_work_dir: KaosPath
) -> None:
    """Default read always returns real file lines while still recording ReadCache entries."""
    from kimi_cli.tools.file.read_cache import get_read_cache

    runtime.soul = SimpleNamespace(
        _current_turn_id="turn-1",
        _context=SimpleNamespace(history=[object()]),
    )
    f = Path(str(temp_work_dir)) / "dedup.txt"
    base_content = "alpha line\nbeta line\ngamma line\n" + "".join(
        f"padding content line {i}\n" for i in range(60)
    )
    f.write_text(base_content, encoding="utf-8")

    first = await read_file_tool(ReadParams(path=str(f), connect=False))
    assert not first.is_error
    assert "alpha line" in first.output
    assert first.output.startswith("Read file dedup.txt, lines 1-")
    assert first.message == ""

    second = await read_file_tool(ReadParams(path=str(f), connect=False))
    assert not second.is_error
    assert second.output == first.output
    assert "[unchanged" not in second.output
    cache = get_read_cache(session)
    assert cache is not None and len(cache.entries) > 0, "ReadCache.record must still run"

    written = await write_file_tool(
        WriteParams(
            file_path=str(f),
            content="alpha line\nbeta CHANGED\ngamma line\ndelta line\n"
            + "".join(f"padding content line {i}\n" for i in range(60)),
        )
    )
    assert not written.is_error, written.message
    after_edit = await read_file_tool(ReadParams(path=str(f), connect=False))
    assert not after_edit.is_error
    assert "beta CHANGED" in after_edit.output
    assert "delta line" in after_edit.output


async def test_read_cache_pointer_opt_in_still_works(
    read_file_tool, runtime, session, temp_work_dir: KaosPath, monkeypatch
) -> None:
    """Explicit opt-in via config_json read.dedup_pointer enables pointer hits."""
    session.custom_config = {"config_json": {"read": {"dedup_pointer": True}}}
    runtime.soul = SimpleNamespace(
        _current_turn_id="turn-1",
        _context=SimpleNamespace(history=[object()]),
    )
    f = Path(str(temp_work_dir)) / "dedup_optin.txt"
    base_content = "alpha line\nbeta line\ngamma line\n" + "".join(
        f"padding content line {i}\n" for i in range(60)
    )
    f.write_text(base_content, encoding="utf-8")

    first = await read_file_tool(ReadParams(path=str(f), connect=False))
    assert not first.is_error
    assert "alpha line" in first.output

    second = await read_file_tool(ReadParams(path=str(f), connect=False))
    assert not second.is_error
    assert second.output.startswith("[unchanged since turn ")
    assert "force_reread=true" in second.output
    assert count_tokens(second.output) < count_tokens(first.output)

    forced = await read_file_tool(ReadParams(path=str(f), force_reread=True, connect=False))
    assert not forced.is_error
    assert forced.output == first.output

    calls = [r for r in read_retrieval_metrics(session) if r.get("type") == "retrieval_call"]
    read_calls = [r for r in calls if r["tool"] == "read"]
    assert any(r["duplicate_read_saved_tokens"] > 0 for r in read_calls)

    clear_read_cache(session)
    after_clear = await read_file_tool(ReadParams(path=str(f), connect=False))
    assert not after_clear.output.startswith("[unchanged")


async def test_read_cache_subrange_covering_pointer(
    read_file_tool, runtime, temp_work_dir: KaosPath, monkeypatch
) -> None:
    from kimi_cli.tools.file import read as read_mod

    monkeypatch.setattr(read_mod, "_READ_POINTER_DEDUP_ENABLED", True)
    runtime.soul = SimpleNamespace(
        _current_turn_id="turn-1",
        _context=SimpleNamespace(history=[object()]),
    )
    f = Path(str(temp_work_dir)) / "range.txt"
    f.write_text("".join(f"line {i} content\n" for i in range(1, 301)), encoding="utf-8")
    first = await read_file_tool(ReadParams(path=str(f), offset=1, limit=300, connect=False))
    assert not first.is_error
    assert "line 100 content" in first.output
    # With pointer opt-in, sub-range of an already-cached read returns cached pointer.
    second = await read_file_tool(ReadParams(path=str(f), offset=100, limit=100, connect=False))
    assert not second.is_error
    assert second.output.startswith("[unchanged since turn ")
    # force_reread bypasses covering lookups.
    forced = await read_file_tool(
        ReadParams(path=str(f), offset=100, limit=100, force_reread=True, connect=False)
    )
    assert not forced.is_error
    assert "line 100 content" in forced.output


async def test_read_cache_telemetry_turn_summary(
    read_file_tool, write_file_tool, session, temp_work_dir: KaosPath
) -> None:
    f = Path(str(temp_work_dir)) / "metric.txt"
    f.write_text("one\ntwo\nthree\n", encoding="utf-8")
    await read_file_tool(ReadParams(path=str(f)))
    await write_file_tool(WriteParams(file_path=str(f), content="one\ntwo\nthree\nfour\n"))
    finalize_retrieval_turn(session, "turn-metrics")
    summary = summarize_retrieval_metrics(read_retrieval_metrics(session))
    assert "metric.txt" in summary["files_subsequently_edited"]


# ═══════════════════════════════════════════════════════════════════════════
# A1 — outside-workspace read policy (allow / warn / block)
# ═══════════════════════════════════════════════════════════════════════════


async def test_read_outside_workspace_policy_allow_warn_block(
    read_file_tool, session, temp_work_dir: KaosPath, tmp_path: Path
) -> None:
    outside = tmp_path / "outside_read.txt"
    outside.write_text("outside data\n", encoding="utf-8")

    # Default allow: current behavior, no warning marker.
    allow = await read_file_tool(ReadParams(path=str(outside)))
    assert not allow.is_error
    assert "outside data" in allow.output
    assert "[out of work-dir]" not in allow.message

    # warn: prepend [out of work-dir] notice.
    session.custom_config = {"config_json": {"scope": {"outside_workspace_read": "warn"}}}
    warn = await read_file_tool(ReadParams(path=str(outside), force_reread=True))
    assert not warn.is_error
    assert "outside data" in warn.output
    assert warn.message.startswith("[out of work-dir]")

    # block: ToolError without reading.
    session.custom_config = {"config_json": {"scope": {"outside_workspace_read": "block"}}}
    blocked = await read_file_tool(ReadParams(path=str(outside)))
    assert blocked.is_error
    assert "outside_workspace_read" in blocked.message
    assert "blocked" in blocked.message.lower()

    # Repo .kimix/config.json works too (session config_json empty).
    session.custom_config = {}
    cfg_dir = Path(str(temp_work_dir)) / ".kimix"
    cfg_dir.mkdir(exist_ok=True)
    (cfg_dir / "config.json").write_text(
        '{"scope": {"outside_workspace_read": "warn"}}', encoding="utf-8"
    )
    from kimi_cli.utils import retrieval_ignore

    retrieval_ignore._clear_caches_for_tests()
    repo_warn = await read_file_tool(ReadParams(path=str(outside), force_reread=True))
    assert not repo_warn.is_error
    assert repo_warn.message.startswith("[out of work-dir]")
    # Inside work_dir is unaffected by the outside policy.
    inside = Path(str(temp_work_dir)) / "inside.txt"
    inside.write_text("inside data\n", encoding="utf-8")
    inside_result = await read_file_tool(ReadParams(path=str(inside)))
    assert not inside_result.is_error
    assert "[out of work-dir]" not in inside_result.message


async def test_grep_outside_workspace_policy_allow_warn_block(
    grep_tool, session, temp_work_dir: KaosPath, tmp_path: Path
) -> None:
    from kimi_cli.tools.file.grep_local import Params as GrepParams

    outside_dir = tmp_path / "outside_grep"
    outside_dir.mkdir()
    (outside_dir / "needle.txt").write_text("OUTSIDE_NEEDLE\n", encoding="utf-8")

    allow = await grep_tool(
        GrepParams(pattern="OUTSIDE_NEEDLE", path=str(outside_dir), output_mode="files_with_matches")
    )
    assert not allow.is_error, allow.message
    assert "needle.txt" in allow.output
    assert "[out of work-dir]" not in allow.message

    session.custom_config = {"config_json": {"scope": {"outside_workspace_read": "warn"}}}
    warn = await grep_tool(
        GrepParams(pattern="OUTSIDE_NEEDLE", path=str(outside_dir), output_mode="files_with_matches")
    )
    assert not warn.is_error, warn.message
    assert "needle.txt" in warn.output
    assert warn.message.startswith("[out of work-dir]")

    session.custom_config = {"config_json": {"scope": {"outside_workspace_read": "block"}}}
    blocked = await grep_tool(
        GrepParams(pattern="OUTSIDE_NEEDLE", path=str(outside_dir), output_mode="files_with_matches")
    )
    assert blocked.is_error
    assert "outside_workspace_read" in blocked.message

    # Search inside the work dir stays allowed.
    inside = Path(str(temp_work_dir)) / "inside_grep.txt"
    inside.write_text("OUTSIDE_NEEDLE\n", encoding="utf-8")
    inside_result = await grep_tool(
        GrepParams(pattern="OUTSIDE_NEEDLE", path=str(temp_work_dir), output_mode="files_with_matches")
    )
    assert not inside_result.is_error
    assert "inside_grep.txt" in inside_result.output
