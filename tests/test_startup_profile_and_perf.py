"""Tests for startup profiling instrumentation and startup-performance lazy imports."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from kimi_cli.utils import startup_profile
from kimi_cli.utils.startup_profile import StartupProfiler


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )


# ── StartupProfiler unit tests ──────────────────────────────────────────────


def test_profiler_disabled_is_noop(capsys: pytest.CaptureFixture[str]) -> None:
    prof = StartupProfiler(enabled=False)
    prof.mark("start")
    with prof.span("phase_a"):
        with prof.span("phase_b"):
            pass
    prof.print_report()

    assert prof.entries == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_profiler_records_nested_spans_and_formats_report() -> None:
    prof = StartupProfiler(enabled=True)
    prof.mark("cli_entry")
    with prof.span("outer"):
        with prof.span("inner"):
            pass
    prof.mark("ready_for_input")

    names_and_depths = [(e.name, e.depth) for e in prof.entries]
    assert names_and_depths == [
        ("cli_entry", 0),
        ("outer", 0),
        ("inner", 1),
        ("ready_for_input", 0),
    ]
    for entry in prof.entries:
        assert entry.duration_ms >= 0.0
        assert entry.start_ms >= 0.0

    report = prof.format_report(min_ms=0.0)
    assert "[startup-profile] total=" in report
    assert "outer" in report
    assert "  inner" in report
    assert "ready_for_input" in report


def test_profiler_print_report_once_semantics(capsys: pytest.CaptureFixture[str]) -> None:
    prof = StartupProfiler(enabled=True)
    with prof.span("init"):
        pass

    prof.print_report(min_ms=0.0, once=True)
    first = capsys.readouterr().err
    assert "[startup-profile]" in first

    prof.print_report(min_ms=0.0, once=True)
    second = capsys.readouterr().err
    assert second == ""


def test_profiler_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIMIX_STARTUP_PROFILE", "1")
    assert StartupProfiler().enabled is True

    monkeypatch.setenv("KIMIX_STARTUP_PROFILE", "0")
    assert StartupProfiler().enabled is False


def test_global_profiler_reset_and_toggle() -> None:
    was_enabled = startup_profile.is_enabled()
    try:
        startup_profile.reset(enabled=True)
        assert startup_profile.is_enabled() is True
        with startup_profile.span("sample"):
            pass
        assert any(e.name == "sample" for e in startup_profile.get_profiler().entries)

        startup_profile.disable()
        assert startup_profile.is_enabled() is False
    finally:
        startup_profile.reset(enabled=was_enabled)


# ── Lazy-import regression guards (fresh interpreter processes) ─────────────


def test_anthropic_provider_init_defers_sdk_and_openai_imports() -> None:
    code = """
import asyncio, sys
from kosong.contrib.chat_provider.anthropic import Anthropic

p = Anthropic(
    model="claude-sonnet-4-6",
    api_key="test-key",
    base_url="https://api.anthropic.com",
    default_max_tokens=4096,
).with_thinking("high").with_generation_kwargs(temperature=0.5)

assert "anthropic" not in sys.modules, "anthropic SDK imported eagerly!"
assert "openai" not in sys.modules, "openai SDK imported eagerly!"
assert "httpx2" not in sys.modules, "httpx2 imported eagerly!"
assert p.model_name == "claude-sonnet-4-6"
assert p.thinking_effort == "high"
asyncio.run(p.aclose())
assert "anthropic" not in sys.modules, "aclose() should not materialize unused client!"
"""
    res = _run_python(code)
    assert res.returncode == 0, res.stderr


def test_openai_providers_init_defer_openai_sdk_import() -> None:
    code = """
import asyncio, sys
from kosong.chat_provider.kimi import Kimi
from kosong.contrib.chat_provider.openai_legacy import OpenAILegacy
from kosong.contrib.chat_provider.openai_responses import OpenAIResponses

k = Kimi(model="kimi-for-coding", api_key="test-key").with_thinking("high")
ol = OpenAILegacy(model="gpt-5", api_key="test-key").with_thinking("medium")
or_ = OpenAIResponses(model="gpt-5-codex", api_key="test-key").with_thinking("high")

assert "openai" not in sys.modules, "openai SDK imported eagerly!"
assert k.model_name == "kimi-for-coding"
assert ol.thinking_effort == "medium"
assert or_.thinking_effort == "high"
for prov in (k, ol, or_):
    asyncio.run(prov.aclose())
assert "openai" not in sys.modules, "aclose() should not materialize unused client!"
"""
    res = _run_python(code)
    assert res.returncode == 0, res.stderr


def test_google_genai_provider_init_defers_sdk_and_openai_imports() -> None:
    code = """
import sys
from kosong.contrib.chat_provider.google_genai import GoogleGenAI

g = GoogleGenAI(model="gemini-2.5-pro", api_key="test-key")
assert "google.genai" not in sys.modules, "google.genai imported eagerly!"
assert "openai" not in sys.modules, "openai SDK imported eagerly!"
assert g.model_name == "gemini-2.5-pro"
"""
    res = _run_python(code)
    assert res.returncode == 0, res.stderr


def test_tools_defer_heavy_third_party_imports() -> None:
    code = """
import sys
import kimi_cli.tools.web.kimix_fetch
import kimi_cli.tools.browser_use
import kimi_cli.tools.computer_use
import kimi_cli.tools.file as file_mod
from kimi_cli.tools import resolve_tool_class

read_cls = resolve_tool_class(file_mod, "read")
assert read_cls is not None and read_cls.name == "read"

for forbidden in (
    "trafilatura",
    "playwright",
    "playwright.async_api",
    "PIL",
    "kimi_cli.tools.file.hash_line",
    "kimi_cli.tools.file.read_pdf_pages",
    "kimi_cli.tools.file.read_archive",
):
    assert forbidden not in sys.modules, f"{forbidden} was imported eagerly!"
"""
    res = _run_python(code)
    assert res.returncode == 0, res.stderr


def test_kimix_utils_config_defers_sdk_imports() -> None:
    code = """
import sys
import kimix.utils.config

for forbidden in ("kimi_agent_sdk", "kimi_cli.app", "openai", "anthropic", "playwright"):
    assert forbidden not in sys.modules, f"{forbidden} was imported eagerly by kimix.utils.config!"
"""
    res = _run_python(code)
    assert res.returncode == 0, res.stderr


def test_cli_profile_startup_flag_emits_report(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.json"
    cfg.write_text(
        '{"type":"anthropic","model":"test-model","max_context_size":128000,'
        '"url":"https://example.com","api_key":"sk-test"}',
        encoding="utf-8",
    )
    res = subprocess.run(
        [sys.executable, "-m", "kimix.cli", "--profile-startup", f"--config={cfg}"],
        input="",
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "[startup-profile] total=" in res.stderr
    assert "create_llm(anthropic)" in res.stderr
    assert "ready_for_input" in res.stderr
