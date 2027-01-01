"""Tests for long-output summarization (D3): agent_summarizer.json + fallback.

The compression tests use a real child session created by
``_summarize_long_output_async`` with a fake ``ChatProvider`` (the function
itself is NOT mocked), so the manifest loading, session creation, prompt path
and collection are exercised end-to-end.
"""

from __future__ import annotations

import importlib
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest
from kaos.path import KaosPath
from kimi_cli.agentspec import load_agent_spec
from kimi_cli.tools import resolve_tool_class
from kimi_cli.tools.common import (
    OUTPUT_LIMIT,
    _fold_summarizer_failure,
    _summarize_long_output_async,
)
from kosong.chat_provider import StreamedMessagePart, ThinkingEffort, TokenUsage
from kosong.message import Message, TextPart
from kosong.tooling import Tool

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "src" / "kimix" / "agent_summarizer.json"

PROVIDER = {
    "type": "openai_legacy",
    "model": "summarizer-test-model",
    "url": "http://summarizer.invalid",
    "api_key": "summarizer-test-key",
    "max_context_size": 128000,
}


class _Stream:
    def __init__(self, parts: list[StreamedMessagePart]) -> None:
        self._iter = self._to_stream(parts)

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> StreamedMessagePart:
        return await self._iter.__anext__()

    async def _to_stream(
        self, parts: list[StreamedMessagePart]
    ) -> AsyncIterator[StreamedMessagePart]:
        for part in parts:
            yield part

    @property
    def id(self) -> str | None:
        return "summarizer-test"

    @property
    def usage(self) -> TokenUsage | None:
        return None


class _SummaryProvider:
    """Fake ChatProvider returning a fixed concise summary."""

    name = "summary-provider"

    def __init__(
        self,
        summary: str = "SUMMARY: 1 test failed in test_parser; fix parse() and rerun pytest.",
        *,
        error: Exception | None = None,
    ) -> None:
        self._summary = summary
        self._error = error
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return "summary-model"

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> _Stream:
        self.calls.append({"system_prompt": system_prompt, "tools": list(tools), "history": list(history)})
        if self._error is not None:
            raise self._error
        return _Stream([TextPart(text=self._summary)])

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self


def _parent_session(tmp_path: Path, provider: _SummaryProvider) -> Any:
    """Minimal parent-session double consumed by ``_summarize_long_output_async``."""
    return SimpleNamespace(
        custom_config={
            "chat_provider": provider,
            "provider_dict": dict(PROVIDER),
            # Explicit opt-in: summarization is disabled by default (PR-B).
            "config_json": {"summarize_long_output": True},
        },
        work_dir=KaosPath(str(tmp_path)),
    )


# ---------------------------------------------------------------------------
# Manifest checks
# ---------------------------------------------------------------------------


def test_agent_summarizer_manifest_exists_and_is_read_only() -> None:
    assert MANIFEST.is_file(), "src/kimix/agent_summarizer.json is missing"
    spec = load_agent_spec(MANIFEST)
    assert spec.tools, "summarizer manifest has no tools"
    tool_names: set[str] = set()
    for entry in spec.tools:
        assert ":" in entry, f"invalid tool entry: {entry}"
        module_name, _, attr = entry.partition(":")
        module = importlib.import_module(module_name)
        tool_cls = resolve_tool_class(module, attr)
        assert tool_cls is not None, f"entry {entry} does not resolve"
        tool_names.add(getattr(tool_cls, "name", attr))
    # Only read-only inspection tools: no shell, write/edit, python or subagents.
    assert tool_names == {"read", "grep"}
    forbidden_substrings = (
        "write",
        "edit",
        "bash",
        "pwsh",
        "python",
        "run:",
        "subagent",
        "swarm",
        "workflow",
        "hash_edit",
    )
    for entry in spec.tools:
        lowered = entry.lower()
        for forbidden in forbidden_substrings:
            assert forbidden not in lowered, f"{entry} looks like a non-read-only tool"


# ---------------------------------------------------------------------------
# Real summarization through a fake ChatProvider (function NOT mocked)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_summarize_compresses_70kb_payload(tmp_path: Path) -> None:
    provider = _SummaryProvider()
    session = _parent_session(tmp_path, provider)
    payload = ("line of failing test output " * 3000)[:70_000]
    assert len(payload) == 70_000

    result = await _summarize_long_output_async(session, "pytest tests/ -q", payload)

    assert result.startswith("SUMMARY:")
    assert len(result) < len(payload)
    # The real call went through the fake provider with the summarizer tools.
    assert len(provider.calls) == 1
    tool_names = {getattr(tool, "name", "") for tool in provider.calls[0]["tools"]}
    assert "read" in tool_names
    assert not (tool_names & {"write", "edit", "bash", "pwsh", "python"})


@pytest.mark.asyncio
async def test_summarize_compresses_120kb_payload(tmp_path: Path) -> None:
    provider = _SummaryProvider()
    session = _parent_session(tmp_path, provider)
    payload = "".join(f"{i:06d} unique output line with details\n" for i in range(4000))
    assert len(payload) > 120_000

    result = await _summarize_long_output_async(session, "pytest tests/ -q", payload)

    assert result.startswith("SUMMARY:")
    assert len(result) < 1000
    assert len(provider.calls) == 1


# ---------------------------------------------------------------------------
# Failure fallback: deterministic, bounded, never the raw payload
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_summarize_failure_folds_payload_within_output_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate the provider/session infrastructure failing at startup: the
    # summarizer function itself still runs its real exception path.
    async def _boom(**kwargs: Any) -> Any:
        raise RuntimeError("provider offline")

    monkeypatch.setattr("kimix.utils._create_session_async", _boom)
    provider = _SummaryProvider()
    session = _parent_session(tmp_path, provider)
    head = "HEAD_MARKER " + "h" * 5000
    middle = "m" * 20_000 + "MIDDLE_UNIQUE_MARKER" + "m" * 20_000
    errors = "\n".join(
        f"ERROR line {i}: AssertionError in test_{i}.py" for i in range(10)
    )
    tail = "t" * 5000 + " TAIL_MARKER"
    payload = f"{head}\n{middle}\n{errors}\n{tail}"
    assert len(payload) > 50_000

    result = await _summarize_long_output_async(
        session, "pytest", payload, max_context_size=100_000
    )

    assert len(result) <= OUTPUT_LIMIT
    assert "[Summarization failed" in result
    assert "provider offline" in result
    assert "HEAD_MARKER" in result
    assert "TAIL_MARKER" in result
    assert "ERROR line 0: AssertionError" in result
    # The huge middle must not be echoed verbatim.
    assert "MIDDLE_UNIQUE_MARKER" not in result
    assert len(result) < len(payload)
    # The full raw output is preserved in a temp artifact referenced by the fold.
    assert "Full output saved to" in result


def test_fold_summarizer_failure_is_deterministic_and_bounded() -> None:
    payload = ("x" * 100_000) + "\nValueError: boom\n" + ("y" * 100_000)
    first = _fold_summarizer_failure(RuntimeError("offline"), payload, None)
    second = _fold_summarizer_failure(RuntimeError("offline"), payload, None)
    assert first == second
    assert len(first) <= OUTPUT_LIMIT
    assert len(second) <= OUTPUT_LIMIT
    assert "ValueError: boom" in first
    assert "x" * 100_000 not in first


@pytest.mark.asyncio
async def test_summarize_disabled_by_default_never_creates_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default returns None without creating any anonymous sub-session or LLM call."""
    calls: list = []

    async def _spy_create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        raise AssertionError("must not create summarizer session by default")

    monkeypatch.setattr("kimix.utils._create_session_async", _spy_create)
    monkeypatch.delenv("KIMI_SUMMARIZE_LONG_OUTPUT", raising=False)
    provider = _SummaryProvider()
    session = SimpleNamespace(
        custom_config={"chat_provider": provider, "provider_dict": dict(PROVIDER)},
        work_dir=KaosPath(str(tmp_path)),
    )
    payload = ("long output line\n" * 10_000)
    result = await _summarize_long_output_async(session, "pytest", payload)
    assert result is None
    assert calls == []
    assert provider.calls == []
