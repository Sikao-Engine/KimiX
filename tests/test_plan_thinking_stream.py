"""Plan mode must honour ``show_thinking_stream`` like a regular prompt turn.

``prompt_plan_async`` used to hand every planner wire message straight to
``print_agent_json``, so plan mode printed the planner's raw reasoning even when
``show_thinking_stream`` was off — the collapsed ``thinking...`` indicator of
``_run_prompt_attempts`` was never involved.  A planner session is created fresh
for every run (``build_planner_provider_dict`` carries provider settings only),
so its own ``Config`` answers with the schema default and cannot know the user's
preference; the setting is resolved from the session that spawned the planner,
exactly like the ``subagent`` tool forwards its parent's setting.

These tests cover:
- collapsed planning when the owner session streams nothing (default),
- raw reasoning when the owner session streams reasoning,
- an explicit ``show_thinking_stream`` argument winning over the owner session,
- the revision turn honouring the same setting,
- the planner's own config as the fallback when there is no owner session,
- the indicator being closed (token summary) when the planner stream dies,
- signature parity with ``prompt``/``prompt_async`` plus forwarding from the
  synchronous :func:`prompt_plan`.
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from kimi_cli.utils.tokens import count_tokens
from kosong.message import TextPart, ThinkPart

import kimix.base as base
import kimix.ui.printing as printing_mod
import kimix.ui.stream as stream_mod
import kimix.utils.prompting as prompt_mod

REQUIREMENT = "Add --max-distance and --ao-gamma to the AO baker."


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


@dataclass
class FakeStatus:
    context_usage: float = 0.0
    context_tokens: int = 0


class _FakePlannerSession:
    """Scripted planner session replaying ``parts`` for every prompt turn."""

    def __init__(
        self,
        parts: list[Any],
        *,
        plan_file: Path | None = None,
        write_plan_on_turn: int = 1,
        raise_after_parts: bool = False,
        show_thinking_stream: bool | None = None,
    ) -> None:
        self.status = FakeStatus()
        self.cancelled = False
        self._cancel_event = None
        self._tmp_data: dict[str, Any] = {}
        self.prompts: list[str] = []
        self._parts = parts
        self._plan_file = plan_file
        self._write_plan_on_turn = write_plan_on_turn
        self._raise_after_parts = raise_after_parts
        self._turns = 0
        # ``_cli = None`` disables the read-only runtime lock branch.
        self._cli = None
        if show_thinking_stream is not None:
            # Mirrors the live path ``_resolve_show_thinking_stream`` reads:
            # session._cli.soul.agent.runtime.config
            self._cli = SimpleNamespace(
                soul=SimpleNamespace(
                    agent=SimpleNamespace(
                        runtime=SimpleNamespace(
                            config=SimpleNamespace(show_thinking_stream=show_thinking_stream)
                        )
                    )
                )
            )

    def get_custom_data(self) -> dict[str, Any]:
        return {}

    def cancel(self) -> None:
        self.cancelled = True

    async def prompt(self, text: str, **_kwargs: Any):
        self._turns += 1
        self.prompts.append(text)
        if self._plan_file is not None and self._turns == self._write_plan_on_turn:
            self._plan_file.write_text("# Plan\n\nstep one\n", encoding="utf-8")
        for part in self._parts:
            yield part
        if self._raise_after_parts:
            raise RuntimeError("provider died mid-stream")


class _OwnerSession:
    """Stand-in for the main session that owns the terminal."""

    def __init__(
        self,
        show_thinking_stream: bool | None = None,
        *,
        custom_config: dict[str, Any] | None = None,
    ) -> None:
        self.work_dir = None
        if show_thinking_stream is not None:
            self._cli = SimpleNamespace(
                soul=SimpleNamespace(
                    agent=SimpleNamespace(
                        runtime=SimpleNamespace(
                            config=SimpleNamespace(show_thinking_stream=show_thinking_stream)
                        )
                    )
                )
            )
        if custom_config is not None:
            self.get_custom_config = lambda: custom_config  # type: ignore[method-assign]


def _capture_stream(monkeypatch: Any) -> list[str]:
    """Redirect the shared PrintStream into a list of raw (ANSI-carrying) chunks."""
    chunks: list[str] = []

    def print_func(*values: object, sep: str = " ", end: str = "\n", **_kwargs: Any) -> None:
        chunks.append(sep.join(str(value) for value in values) + end)

    new_stream = base.PrintStream(print_func=print_func)
    monkeypatch.setattr(base, "_stream", new_stream)
    monkeypatch.setattr(stream_mod, "_stream", new_stream)
    monkeypatch.setattr(stream_mod._text_buffer_tls, "buf", None)
    monkeypatch.setattr(base, "_quiet", False)
    monkeypatch.setattr(base, "_colorful_print", True)
    monkeypatch.setattr(prompt_mod, "_print_usage", lambda *args, **kwargs: None)
    return chunks


def _plain(chunks: list[str]) -> str:
    return printing_mod._strip_ansi("".join(chunks))


def _patch_plan_flow(
    monkeypatch: Any,
    planner: _FakePlannerSession,
    *,
    owner: Any = None,
    answers: tuple[str, ...] = ("y",),
) -> SimpleNamespace:
    """Patch every non-planner collaborator of ``prompt_plan_async``."""
    from kimix.utils import _globals as session_globals

    monkeypatch.setattr(session_globals, "_default_session", owner, raising=False)
    monkeypatch.setattr(base, "get_default_sub_provider", lambda role: None)
    monkeypatch.setattr(base, "_default_provider", {"type": "test"})
    # ``_open_plan_file`` must never touch the real system.
    import os as _os

    monkeypatch.setattr(_os, "startfile", lambda *a: None, raising=False)
    monkeypatch.setattr(prompt_mod.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(prompt_mod, "close_session_async", AsyncMock())
    monkeypatch.setattr(prompt_mod, "_create_session_async", AsyncMock(return_value=planner))
    # The implementation phase must not create real sessions or prompt agents.
    prompt_async_mock = AsyncMock()
    monkeypatch.setattr(
        prompt_mod, "_create_default_session_async", AsyncMock(return_value=MagicMock())
    )
    monkeypatch.setattr(prompt_mod, "prompt_async", prompt_async_mock)
    ask_mock = AsyncMock(side_effect=list(answers))
    monkeypatch.setattr(prompt_mod, "_ask_user", ask_mock)
    return SimpleNamespace(prompt_async=prompt_async_mock, ask=ask_mock)


def _plan_parts(reasoning: str) -> list[Any]:
    """One reasoning block (split over two chunks, as providers stream it)."""
    return [
        ThinkPart(think=reasoning[:120]),
        ThinkPart(think=reasoning[120:]),
        TextPart(text="Plan saved to plan.md."),
    ]


async def _run_plan(plan_file: Path, **kwargs: Any) -> None:
    await prompt_mod.prompt_plan_async(REQUIREMENT, plan_file, **kwargs)
    # Let a cancelled heartbeat task settle before the test loop closes.
    await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Generation turn
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plan_mode_collapses_reasoning_when_stream_disabled(
    monkeypatch: Any, tmp_path: Path
) -> None:
    chunks = _capture_stream(monkeypatch)
    reasoning = "secret chain of thought " * 20
    plan_file = tmp_path / "plan.md"
    planner = _FakePlannerSession(_plan_parts(reasoning), plan_file=plan_file)
    _patch_plan_flow(
        monkeypatch, planner, owner=_OwnerSession(show_thinking_stream=False)
    )

    await _run_plan(plan_file)

    plain = _plain(chunks)
    # The reasoning body never reaches the terminal...
    assert "secret chain of thought" not in plain
    # ...it collapses to the same indicator a regular prompt prints.
    assert plain.count("thinking...") == 1
    assert f" {count_tokens(reasoning):,} tokens, " in plain
    assert " tps\n" in plain
    # The visible output is untouched: header, prose and the summary line.
    assert "Generating plan..." in plain
    assert "Plan saved to plan.md." in plain
    assert plain.index("Generating plan...") < plain.index("thinking...")
    assert plain.index(" tps\n") < plain.index("Plan saved to plan.md.")


@pytest.mark.asyncio
async def test_plan_mode_streams_reasoning_when_enabled(
    monkeypatch: Any, tmp_path: Path
) -> None:
    chunks = _capture_stream(monkeypatch)
    reasoning = "raw chain of thought " * 10
    plan_file = tmp_path / "plan.md"
    planner = _FakePlannerSession(_plan_parts(reasoning), plan_file=plan_file)
    _patch_plan_flow(
        monkeypatch, planner, owner=_OwnerSession(show_thinking_stream=True)
    )

    await _run_plan(plan_file)

    plain = _plain(chunks)
    assert reasoning in plain
    assert "thinking..." not in plain
    assert " tps" not in plain
    assert "Plan saved to plan.md." in plain


@pytest.mark.asyncio
async def test_plan_mode_resolves_the_owner_custom_config(
    monkeypatch: Any, tmp_path: Path
) -> None:
    """A workspace ``show_thinking_stream`` override is honoured too."""
    chunks = _capture_stream(monkeypatch)
    reasoning = "config-driven reasoning " * 5
    plan_file = tmp_path / "plan.md"
    planner = _FakePlannerSession(_plan_parts(reasoning), plan_file=plan_file)
    _patch_plan_flow(
        monkeypatch,
        planner,
        owner=_OwnerSession(custom_config={"show_thinking_stream": True}),
    )

    await _run_plan(plan_file)

    assert reasoning in _plain(chunks)


# ---------------------------------------------------------------------------
# Explicit argument (prompt-API parity)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plan_mode_argument_wins_over_the_owner_session(
    monkeypatch: Any, tmp_path: Path
) -> None:
    reasoning = "overridden " * 12

    chunks = _capture_stream(monkeypatch)
    plan_file = tmp_path / "plan.md"
    planner = _FakePlannerSession(_plan_parts(reasoning), plan_file=plan_file)
    _patch_plan_flow(
        monkeypatch, planner, owner=_OwnerSession(show_thinking_stream=True)
    )
    await _run_plan(plan_file, show_thinking_stream=False)
    plain = _plain(chunks)
    assert reasoning not in plain
    assert "thinking..." in plain

    chunks = _capture_stream(monkeypatch)
    plan_file = tmp_path / "plan2.md"
    planner = _FakePlannerSession(_plan_parts(reasoning), plan_file=plan_file)
    _patch_plan_flow(
        monkeypatch, planner, owner=_OwnerSession(show_thinking_stream=False)
    )
    await _run_plan(plan_file, show_thinking_stream=True)
    plain = _plain(chunks)
    assert reasoning in plain
    assert "thinking..." not in plain


@pytest.mark.asyncio
async def test_plan_mode_falls_back_to_the_planner_config_without_an_owner(
    monkeypatch: Any, tmp_path: Path
) -> None:
    """Embedded use (no default session) resolves from the planner's own config."""
    chunks = _capture_stream(monkeypatch)
    reasoning = "embedded reasoning " * 5
    plan_file = tmp_path / "plan.md"
    planner = _FakePlannerSession(
        _plan_parts(reasoning), plan_file=plan_file, show_thinking_stream=True
    )
    _patch_plan_flow(monkeypatch, planner, owner=None)

    await _run_plan(plan_file)

    assert reasoning in _plain(chunks)


# ---------------------------------------------------------------------------
# Revision turn and failure paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plan_revision_turn_honours_the_setting(
    monkeypatch: Any, tmp_path: Path
) -> None:
    chunks = _capture_stream(monkeypatch)
    reasoning = "revision reasoning " * 8
    plan_file = tmp_path / "plan.md"
    planner = _FakePlannerSession(_plan_parts(reasoning), plan_file=plan_file)
    handles = _patch_plan_flow(
        monkeypatch,
        planner,
        owner=_OwnerSession(show_thinking_stream=False),
        answers=("n", "add a rollback step", "y"),
    )

    await _run_plan(plan_file)

    plain = _plain(chunks)
    assert len(planner.prompts) == 2
    assert "add a rollback step" in planner.prompts[1]
    # Both the generation and the revision turn collapse their reasoning.
    assert plain.count("thinking...") == 2
    assert reasoning not in plain
    assert handles.prompt_async.await_count == 1


@pytest.mark.asyncio
async def test_plan_turn_closes_the_indicator_when_the_stream_dies(
    monkeypatch: Any, tmp_path: Path
) -> None:
    chunks = _capture_stream(monkeypatch)
    reasoning = "doomed reasoning " * 6
    plan_file = tmp_path / "plan.md"
    planner = _FakePlannerSession(
        _plan_parts(reasoning), plan_file=plan_file, raise_after_parts=True
    )
    _patch_plan_flow(
        monkeypatch, planner, owner=_OwnerSession(show_thinking_stream=False)
    )

    await _run_plan(plan_file)

    plain = _plain(chunks)
    # The block is closed (token summary) instead of being left open, and the
    # plan written before the failure is salvaged.
    assert "thinking..." in plain
    assert f" {count_tokens(reasoning):,} tokens, " in plain
    assert " tps\n" in plain
    assert "Plan generation failed" not in plain
    assert planner.cancelled is True


# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------


def test_plan_api_exposes_show_thinking_stream() -> None:
    for fn in (prompt_mod.prompt_plan, prompt_mod.prompt_plan_async):
        parameter = inspect.signature(fn).parameters["show_thinking_stream"]
        assert parameter.default is None
    # The turn helper keeps the same default so callers cannot forget it.
    parameter = inspect.signature(prompt_mod._run_planner_turn).parameters[
        "show_thinking_stream"
    ]
    assert parameter.default is None


def test_prompt_plan_forwards_show_thinking_stream(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def fake_prompt_plan_async(*args: Any, **kwargs: Any) -> Any:
        captured["args"] = args
        captured.update(kwargs)

        async def _noop() -> None:
            return None

        return _noop()

    monkeypatch.setattr(prompt_mod, "prompt_plan_async", fake_prompt_plan_async)
    monkeypatch.setattr(prompt_mod, "run_on_event_loop", lambda coro: coro.close())

    prompt_mod.prompt_plan(REQUIREMENT, "plan.md", show_thinking_stream=True)

    assert captured["show_thinking_stream"] is True


def test_planner_turns_do_not_bypass_the_reasoning_indicator() -> None:
    """Drift guard: both planner turns go through ``_run_planner_turn``."""
    source = inspect.getsource(prompt_mod.prompt_plan_async)
    assert "async for message in planner_session.prompt" not in source
    assert source.count("_run_planner_turn(") == 2
