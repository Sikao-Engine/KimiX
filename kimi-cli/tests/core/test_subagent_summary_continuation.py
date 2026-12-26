"""D12.6: subagent summary continuation is driven by structural emptiness.

A concise, complete summary must be returned without an extra LLM
round-trip; only an empty/whitespace-only final response in goal mode or a
response shorter than ``LoopControl.subagent_min_summary_chars`` triggers the
continuation turn.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from kosong.message import Message, TextPart

from kimi_cli.subagents import runner


def _make_soul(text: str, min_chars: int | None = None) -> SimpleNamespace:
    if min_chars is None:
        loop_control = SimpleNamespace()
    else:
        loop_control = SimpleNamespace(subagent_min_summary_chars=min_chars)
    runtime = SimpleNamespace(config=SimpleNamespace(loop_control=loop_control))
    context = SimpleNamespace(
        history=[Message(role="assistant", content=[TextPart(text=text)])]
    )
    return SimpleNamespace(context=context, runtime=runtime)


def test_loop_control_subagent_min_summary_chars_default() -> None:
    from kimi_cli.config import LoopControl

    assert LoopControl().subagent_min_summary_chars == 0


@pytest.mark.asyncio
async def test_concise_summary_does_not_trigger_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    concise = "Fixed bug in foo.py:42; pytest tests/test_foo.py passed (12/12)."
    soul = _make_soul(concise)
    prompts: list[str] = []

    async def fake_run_soul_checked(soul_, prompt, ui_loop_fn, wire_path, phase):
        prompts.append(prompt)
        return None

    monkeypatch.setattr(runner, "run_soul_checked", fake_run_soul_checked)

    final_response, failure = await runner.run_with_summary_continuation(
        soul, "do the task", lambda wire: None, Path("wire.jsonl")
    )

    assert failure is None
    assert final_response == concise
    assert prompts == ["do the task"]


@pytest.mark.asyncio
async def test_empty_summary_does_not_trigger_an_extra_turn_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    soul = _make_soul("")
    prompts = []

    async def fake_run_soul_checked(soul_, prompt, ui_loop_fn, wire_path, phase):
        prompts.append(prompt)

    monkeypatch.setattr(runner, "run_soul_checked", fake_run_soul_checked)
    response, failure = await runner.run_with_summary_continuation(
        soul, "inspect", lambda wire: None, Path("wire.jsonl")
    )
    assert (response, failure) == ("", None)
    assert prompts == ["inspect"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("goal_mode")
async def test_empty_summary_triggers_one_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    soul = _make_soul("   \n  ")
    prompts: list[str] = []

    async def fake_run_soul_checked(soul_, prompt, ui_loop_fn, wire_path, phase):
        prompts.append(prompt)
        if len(prompts) == 2:
            soul_.context.history.append(
                Message(role="assistant", content=[TextPart(text="Concise result.")])
            )
        return None

    monkeypatch.setattr(runner, "run_soul_checked", fake_run_soul_checked)

    final_response, failure = await runner.run_with_summary_continuation(
        soul, "do the task", lambda wire: None, Path("wire.jsonl")
    )

    assert failure is None
    assert final_response == "Concise result."
    assert len(prompts) == 2
    assert prompts[1] == runner.SUMMARY_CONTINUATION_PROMPT


@pytest.mark.asyncio
async def test_configured_min_summary_chars_restores_length_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    soul = _make_soul("short", min_chars=200)
    prompts: list[str] = []

    async def fake_run_soul_checked(soul_, prompt, ui_loop_fn, wire_path, phase):
        prompts.append(prompt)
        if len(prompts) == 2:
            soul_.context.history.append(
                Message(role="assistant", content=[TextPart(text="x" * 250)])
            )
        return None

    monkeypatch.setattr(runner, "run_soul_checked", fake_run_soul_checked)

    final_response, failure = await runner.run_with_summary_continuation(
        soul, "do the task", lambda wire: None, Path("wire.jsonl")
    )

    assert failure is None
    assert final_response == "x" * 250
    assert len(prompts) == 2
