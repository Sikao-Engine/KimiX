"""Iteration behavior for ``/goal`` and ``/goal:strict`` in ``commands.py``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import pytest

from kimi_cli.config import LoopControl

from kimix.cli_impl import commands


def _make_session(
    *,
    max_iterations: int | None = None,
    cancel_event: Any = None,
) -> Any:
    session: Any = SimpleNamespace()
    if cancel_event is not None:
        session._cancel_event = cancel_event
    if max_iterations is not None:
        session._cli = SimpleNamespace(
            soul=SimpleNamespace(
                runtime=SimpleNamespace(
                    config=SimpleNamespace(
                        loop_control=LoopControl(goal_max_iterations=max_iterations)
                    )
                )
            )
        )
    return session


@pytest.fixture
def goal_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    prompt_mock = Mock()
    session = _make_session()
    monkeypatch.setattr(commands, "prompt", prompt_mock)
    monkeypatch.setattr(commands, "get_default_session", lambda: session)
    monkeypatch.setattr(commands, "print_info", lambda *a, **k: None)
    monkeypatch.setattr(commands, "print_warning", lambda *a, **k: None)
    monkeypatch.setattr(commands, "print_error", lambda *a, **k: None)
    return SimpleNamespace(prompt=prompt_mock, session=session)


def test_goal_max_iterations_config_default_is_three() -> None:
    assert LoopControl().goal_max_iterations == 3
    assert LoopControl().max_goal_iterations == 3
    assert LoopControl(goal_max_iterations=5).goal_max_iterations == 5
    assert LoopControl(max_goal_iterations=4).goal_max_iterations == 4
    assert (
        LoopControl.model_validate({"max_goal_iterations": 6}).goal_max_iterations
        == 6
    )
    with pytest.raises(ValueError):
        LoopControl(goal_max_iterations=0)


@pytest.mark.parametrize(
    ("command", "strict_kwargs"),
    [
        ("goal", {}),
        ("goal:strict", {"goal_strict": True}),
    ],
)
def test_goal_iteration_retries_unverified_until_verified(
    goal_env: Any,
    command: str,
    strict_kwargs: dict[str, Any],
) -> None:
    reports = [
        {
            "status": "UNVERIFIED",
            "unfinished_todos": ["[pending] run tests"],
            "unverified_risks": ["code edits without passing verification after the last edit"],
        },
        {"status": "VERIFIED", "verified_success": True},
    ]

    def fake_prompt(*, prompt_str: str, session: Any, **kwargs: Any) -> None:
        session._last_goal_report = reports.pop(0)

    goal_env.prompt.side_effect = fake_prompt
    task_split = commands._split_command_input(f"/{command}")
    assert commands._cmd_goal(task_split, ["Fix the bug", "/end"]) == (None, False)

    assert goal_env.prompt.call_count == 2
    first, second = [item.kwargs for item in goal_env.prompt.call_args_list]
    assert first == {
        "prompt_str": "Fix the bug",
        "session": goal_env.session,
        "format_output": True,
        "goal": True,
        **strict_kwargs,
    }
    assert second["session"] is goal_env.session
    assert second["format_output"] is True
    assert second["goal"] is True
    assert second.get("goal_strict", False) == strict_kwargs.get("goal_strict", False)
    follow_up = second["prompt_str"]
    assert "The last goal is not done" in follow_up
    assert "continue" in follow_up.lower()
    assert "Fix the bug" in follow_up
    assert "UNVERIFIED" in follow_up
    assert "2/3" in follow_up
    assert "[pending] run tests" in follow_up
    assert "code edits without passing verification" in follow_up


def test_goal_iteration_stops_at_default_max_iterations(goal_env: Any) -> None:
    goal_env.prompt.side_effect = lambda *, session, **kwargs: setattr(
        session, "_last_goal_report", {"status": "FAILED"}
    )

    assert commands._cmd_goal(["goal"], ["Fix everything", "/end"]) == (None, False)

    assert goal_env.prompt.call_count == 3
    prompts = [item.kwargs["prompt_str"] for item in goal_env.prompt.call_args_list]
    assert prompts[0] == "Fix everything"
    assert "2/3" in prompts[1]
    assert "3/3" in prompts[2]
    assert all("The last goal is not done" in text for text in prompts[1:])


def test_goal_iteration_respects_configured_max_iterations(
    monkeypatch: pytest.MonkeyPatch,
    goal_env: Any,
) -> None:
    session = _make_session(max_iterations=2)
    monkeypatch.setattr(commands, "get_default_session", lambda: session)
    goal_env.prompt.side_effect = lambda *, session, **kwargs: setattr(
        session, "_last_goal_report", {"status": "UNVERIFIED"}
    )

    assert commands._cmd_goal(["goal"], ["Do work", "/end"]) == (None, False)

    assert goal_env.prompt.call_count == 2
    prompts = [item.kwargs["prompt_str"] for item in goal_env.prompt.call_args_list]
    assert "2/2" in prompts[1]


def test_goal_iteration_with_max_one_runs_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    prompt_mock = Mock()
    session = _make_session(max_iterations=1)
    session._last_goal_report = {"status": "UNVERIFIED"}
    monkeypatch.setattr(commands, "prompt", prompt_mock)
    monkeypatch.setattr(commands, "get_default_session", lambda: session)
    monkeypatch.setattr(commands, "print_warning", lambda *a, **k: None)

    assert commands._cmd_goal(["goal"], ["Only once", "/end"]) == (None, False)
    assert prompt_mock.call_count == 1


def test_goal_verified_report_stops_after_first_attempt(goal_env: Any) -> None:
    goal_env.session._last_goal_report = {"status": "VERIFIED", "verified_success": True}

    assert commands._cmd_goal(["goal"], ["Already done", "/end"]) == (None, False)
    assert goal_env.prompt.call_count == 1


def test_goal_without_report_does_not_iterate(goal_env: Any) -> None:
    assert commands._cmd_goal(["goal"], ["Plain answer", "/end"]) == (None, False)
    assert goal_env.prompt.call_count == 1


def test_goal_iteration_stops_when_session_cancelled(goal_env: Any) -> None:
    class _SetEvent:
        def is_set(self) -> bool:
            return True

    goal_env.session._cancel_event = _SetEvent()
    goal_env.prompt.side_effect = lambda *, session, **kwargs: setattr(
        session, "_last_goal_report", {"status": "FAILED"}
    )

    assert commands._cmd_goal(["goal"], ["Work", "/end"]) == (None, False)
    assert goal_env.prompt.call_count == 1


def test_goal_iteration_ignores_synthesized_unevaluated_report(goal_env: Any) -> None:
    goal_env.session._last_goal_report = {"status": "UNVERIFIED"}
    goal_env.session._last_goal_report_evaluated = False

    assert commands._cmd_goal(["goal"], ["Answer", "/end"]) == (None, False)
    assert goal_env.prompt.call_count == 1


def test_strict_goal_continuation_includes_verifier_gaps(goal_env: Any) -> None:
    reports = [
        {
            "status": "UNVERIFIED",
            "verifier_result": {
                "verdict": "NEEDS_FIX",
                "summary": "Missing null check",
                "gaps": [
                    {
                        "issue": "Add null guard",
                        "path": "src/a.py",
                        "line": 12,
                    }
                ],
            },
            "unverified_risks": ["verifier verdict: NEEDS_FIX"],
        },
        {"status": "VERIFIED", "verified_success": True},
    ]

    def fake_prompt(*, prompt_str: str, session: Any, **kwargs: Any) -> None:
        session._last_goal_report = reports.pop(0)

    goal_env.prompt.side_effect = fake_prompt
    assert commands._cmd_goal(["goal", "strict"], ["Fix null handling", "/end"]) == (
        None,
        False,
    )

    assert goal_env.prompt.call_count == 2
    calls = goal_env.prompt.call_args_list
    assert calls == [
        call(
            prompt_str="Fix null handling",
            session=goal_env.session,
            format_output=True,
            goal=True,
            goal_strict=True,
        ),
        call(
            prompt_str=calls[1].kwargs["prompt_str"],
            session=goal_env.session,
            format_output=True,
            goal=True,
            goal_strict=True,
        ),
    ]
    follow_up = calls[1].kwargs["prompt_str"]
    assert "NEEDS_FIX" in follow_up
    assert "Add null guard" in follow_up
    assert "src/a.py:12" in follow_up
    assert "/goal:strict (strict)" in follow_up


def test_goal_prompt_exception_retries_until_max(goal_env: Any) -> None:
    goal_env.prompt.side_effect = RuntimeError("provider unavailable")
    assert commands._cmd_goal(["goal"], ["Do work", "/end"]) == (None, False)
    assert goal_env.prompt.call_count == 3
    prompts = [item.kwargs["prompt_str"] for item in goal_env.prompt.call_args_list]
    assert prompts[0] == "Do work"
    assert all("not done" in text for text in prompts[1:])


def test_goal_budget_exceeded_does_not_iterate(goal_env: Any) -> None:
    from kimi_cli.soul.budget_guard import BudgetExceededError

    goal_env.prompt.side_effect = BudgetExceededError("budget exhausted")
    assert commands._cmd_goal(["goal"], ["Do work", "/end"]) == (None, False)
    assert goal_env.prompt.call_count == 1


def test_goal_closed_session_does_not_iterate(goal_env: Any) -> None:
    goal_env.session._closed = True
    goal_env.prompt.side_effect = RuntimeError("Session is closed")
    assert commands._cmd_goal(["goal"], ["Do work", "/end"]) == (None, False)
    assert goal_env.prompt.call_count == 1
