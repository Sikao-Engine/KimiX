"""Tool output limits adapt to model context size without hard fixed ceilings."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
from kaos.path import KaosPath

from kimi_cli.soul.agent import Runtime
from kimi_cli.tools.common import _maybe_export_output, resolve_shell_output_limit
from kimi_cli.tools.file.glob import Glob
from kimi_cli.tools.file.grep_local import Grep
from kimi_cli.tools.file.hash_line import HashRead
from kimi_cli.tools.file.output_utils import (
    context_limit_factor,
    resolve_max_context_size,
    scaled_output_limit,
)
from kimi_cli.tools.file.read import ReadFile, Params as ReadParams
from kimi_cli.tools.utils import DEFAULT_MAX_CHARS, ToolResultBuilder
from kimi_cli.tools.web.content import DEFAULT_EXTRACT_CHAR_LIMIT, get_extract_char_limit


def test_context_limit_factor_bounds_and_fallbacks():
    assert context_limit_factor(None) == 1.0
    assert context_limit_factor(0) == 1.0
    assert context_limit_factor(-100) == 1.0
    assert context_limit_factor(True) == 1.0  # type: ignore[arg-type]
    assert context_limit_factor(100_000) == 1.0
    assert context_limit_factor(1_000_000, max_factor=10.0) == 10.0
    assert context_limit_factor(1_000_000, max_factor=4.0) == 4.0
    assert context_limit_factor(8_000, min_factor=0.5) == 0.5
    assert scaled_output_limit(1000, 1_000_000, max_factor=10.0) == 10_000
    assert scaled_output_limit(1000, None) == 1000


def test_resolve_max_context_size_sources():
    assert resolve_max_context_size(None) is None
    assert resolve_max_context_size(250_000) == 250_000
    assert resolve_max_context_size(SimpleNamespace(llm=SimpleNamespace(max_context_size=300_000))) == 300_000
    assert resolve_max_context_size(SimpleNamespace(llm=None, max_context_size=0)) is None
    session_like = SimpleNamespace(
        custom_config={"provider_dict": {"max_context_size": 400_000}}
    )
    assert resolve_max_context_size(session_like) == 400_000


def test_builder_max_chars_adapts_to_context():
    payload = "".join(f"row-{i}-{chr(65 + i % 26)}\n" for i in range(9000)) * 6
    assert len(payload) > DEFAULT_MAX_CHARS * 4

    default_result = ToolResultBuilder()
    default_result.write(payload)
    # Builder may overshoot max_chars slightly by its trailing marker.
    assert default_result.n_chars <= DEFAULT_MAX_CHARS + 16

    large = ToolResultBuilder(max_context_size=1_000_000)
    large.write(payload)
    assert large.n_chars > DEFAULT_MAX_CHARS * 2
    assert large.n_chars > default_result.n_chars * 2


async def test_read_default_window_scales_with_context(
    runtime: Runtime, session, temp_work_dir: KaosPath, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("KIMI_IMAGE_READ_BYTE_BUDGET", raising=False)
    assert runtime.llm is not None

    rng = random.Random(7)
    lines = [f"line {i}: {rng.randbytes(24).hex()}" for i in range(4000)]
    content = "\n".join(lines)
    p = temp_work_dir / "big.txt"
    await p.write_bytes(content.encode("utf-8"))

    runtime.llm.max_context_size = 32_000
    small_tool = ReadFile(runtime, session)
    small_res = await small_tool(ReadParams(file_path=str(p), connect=False))
    assert not small_res.is_error

    runtime.llm.max_context_size = 1_000_000
    large_tool = ReadFile(runtime, session)
    large_res = await large_tool(ReadParams(file_path=str(p), connect=False))
    assert not large_res.is_error

    assert large_tool._max_bytes > small_tool._max_bytes
    assert large_tool._default_max_char > small_tool._default_max_char
    assert len(large_res.output) > len(small_res.output) * 5

    # Explicit caller max_char still wins on a large-context model.
    explicit = await large_tool(
        ReadParams(file_path=str(p), max_char=1000, connect=False)
    )
    assert not explicit.is_error
    assert len(explicit.output) < 3000


async def test_hash_limits_scale_with_context(runtime: Runtime, session):
    assert runtime.llm is not None
    runtime.llm.max_context_size = 32_000
    small_hash = HashRead(runtime, session)

    runtime.llm.max_context_size = 1_000_000
    large_hash = HashRead(runtime, session)

    assert small_hash._max_bytes < large_hash._max_bytes
    assert small_hash._max_chars < large_hash._max_chars


def test_grep_and_glob_keep_fixed_limits():
    """Grep/Glob keep their fixed inline caps to avoid flooding context."""
    from kimi_cli.tools.file.glob import MAX_BYTES as GLOB_MAX_BYTES
    from kimi_cli.tools.file.grep_local import MAX_BYTES as GREP_MAX_BYTES

    assert GREP_MAX_BYTES == 100 << 10
    assert GLOB_MAX_BYTES == 100 << 10
    assert not hasattr(Glob, "_max_bytes")


async def test_grep_saves_folded_results_to_temp_file(
    grep_tool: Grep,
    runtime: Runtime,
    temp_work_dir: KaosPath,
):
    """Huge grep results stay bounded inline and full results go to a temp file."""
    from pathlib import Path

    from kimi_cli.tools.file.grep_local import Params as GrepParams

    assert runtime.llm is not None
    runtime.llm.max_context_size = 1_000_000  # even huge context keeps grep bounded

    for i in range(120):
        await (temp_work_dir / f"file_{i:03d}.txt").write_text(
            f"needle item {i:03d}\n", encoding="utf-8"
        )

    result = await grep_tool(
        GrepParams(
            pattern="needle item",
            path=str(temp_work_dir),
            output_mode="content",
            max_output_lines=20,
        )
    )
    assert not result.is_error
    assert "Results folded to" in result.message
    assert "Full results saved to `" in result.message

    saved_path = result.message.split("Full results saved to `", 1)[1].split("`", 1)[0]
    saved_file = Path(saved_path)
    try:
        assert saved_file.is_file()
        saved_lines = saved_file.read_text(encoding="utf-8").splitlines()
        assert len(saved_lines) >= 120
        assert any("needle item 000" in ln for ln in saved_lines)
        assert any("needle item 119" in ln for ln in saved_lines)
        # Inline output stays folded (small), not the full 120+ matches.
        assert result.output.count("needle item") < 120
    finally:
        saved_file.unlink(missing_ok=True)


async def test_glob_saves_folded_results_to_temp_file(
    glob_tool: Glob,
    runtime: Runtime,
    temp_work_dir: KaosPath,
):
    """Huge glob results stay folded inline and the full file list is saved."""
    from pathlib import Path

    from kimi_cli.tools.file.glob import Params as GlobParams

    assert runtime.llm is not None
    runtime.llm.max_context_size = 1_000_000

    for i in range(80):
        await (temp_work_dir / f"mod_{i:03d}.py").write_text("pass\n", encoding="utf-8")

    result = await glob_tool(
        GlobParams(pattern="*.py", directory=str(temp_work_dir), max_results=10)
    )
    assert not result.is_error
    assert "Showing 10 of 80 (head+tail fold)" in result.message
    assert "Full results saved to `" in result.message

    saved_path = result.message.split("Full results saved to `", 1)[1].split("`", 1)[0]
    saved_file = Path(saved_path)
    try:
        assert saved_file.is_file()
        saved_text = saved_file.read_text(encoding="utf-8")
        saved_lines = saved_text.splitlines()
        assert len(saved_lines) == 80
        for i in range(80):
            assert f"mod_{i:03d}.py" in saved_text
        # Inline output is still folded (far fewer than 80 paths).
        assert result.output.count(".py") < 30
    finally:
        saved_file.unlink(missing_ok=True)


def test_shell_export_threshold_scales_with_context():
    assert resolve_shell_output_limit(OUTPUT := 16384, max_context_size=100_000) == OUTPUT
    assert resolve_shell_output_limit(OUTPUT, max_context_size=1_000_000) > OUTPUT
    assert resolve_shell_output_limit(OUTPUT, max_context_size=32_000) < OUTPUT

    # 30 KB output is exported to a file on a small window, but returned inline
    # on a 1M-token window whose scaled export budget is much larger.
    text = "".join(f"item-{i:05d}-{i * 7}\n" for i in range(2000))
    assert len(text) > OUTPUT and len(text) < 200_000
    small_out = _maybe_export_output(text, max_context_size=32_000)
    large_out = _maybe_export_output(text, max_context_size=1_000_000)
    assert small_out != text and "file" in small_out
    assert large_out == text


def test_web_extract_default_limit_scales_and_config_wins():
    default_at_base = get_extract_char_limit(None, max_context_size=100_000)
    # config=None loads user config; if unset it matches baseline
    scaled_large = get_extract_char_limit(None, max_context_size=1_000_000)
    assert scaled_large >= default_at_base
    assert DEFAULT_EXTRACT_CHAR_LIMIT > 0

    cfg = SimpleNamespace(web=SimpleNamespace(extract_char_limit=12_345))
    assert get_extract_char_limit(cfg, max_context_size=1_000_000) == 12_345  # type: ignore[arg-type]
