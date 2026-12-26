"""Phase 4 Part B tests: failure localization/classification and the
evidence-gated adaptive retry policy (plus KimiSoul injection wiring)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import ToolError, ToolResult
from kosong.tooling.empty import EmptyToolset

from kimi_cli.repo.env_recon import EnvRecon
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.context import Context
from kimi_cli.soul.failure_analysis import (
    analyze_failure,
    normalize_changed_files,
    parse_traceback_frames,
    parse_unified_diff_hunks,
)
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.retry_policy import RetryPolicy


# ---------------------------------------------------------------------------
# failure_analysis: taxonomy
# ---------------------------------------------------------------------------


class TestFailureClassification:
    def test_implementation_bug_localizes_to_edited_file(self) -> None:
        text = (
            "============================= test session starts =============================\n"
            "FAILED tests/test_calc.py::test_add - AssertionError: assert 1 == 3\n"
            "________________________________ test_add ________________________________\n"
            "tests/test_calc.py:5: AssertionError\n"
            "Traceback (most recent call last):\n"
            '  File "pkg/calc.py", line 2, in add\n'
            "    return a - b\n"
            "AssertionError: assert 1 == 3\n"
        )
        analysis = analyze_failure(
            text,
            changed_files=["pkg/calc.py"],
            env_recon=None,
            command_history=None,
        )
        assert analysis.failure_class == "implementation_bug"
        assert analysis.culprit_role in ("culprit_edited_hunk", "edited_file")
        assert analysis.culprit is not None
        assert analysis.culprit["path"] == "pkg/calc.py"
        assert analysis.culprit["line"] == 2
        assert any("test_add" in name for name in analysis.test_names)
        assert analysis.signature

    def test_pre_existing_matches_env_recon_baseline(self) -> None:
        env = EnvRecon(
            baseline_status="pre_existing_failures",
            pre_existing_failures=["tests/test_legacy.py::test_broken"],
        )
        text = (
            "FAILED tests/test_legacy.py::test_broken - AssertionError: old bug\n"
            "tests/test_legacy.py:12: AssertionError\n"
        )
        analysis = analyze_failure(
            text,
            changed_files=["pkg/calc.py"],
            env_recon=env,
            command_history=None,
        )
        assert analysis.failure_class == "pre_existing"
        assert analysis.pre_existing_matches
        assert "tests/test_legacy.py::test_broken" in analysis.pre_existing_matches
        assert analysis.is_environment_blocker is False

    def test_environment_missing_binary(self) -> None:
        analysis = analyze_failure(
            "bash: line 1: pytest: command not found\n",
            changed_files=["pkg/calc.py"],
            env_recon=None,
            command_history=None,
        )
        assert analysis.failure_class == "environment"
        assert analysis.is_environment_blocker is True
        assert any("command_not_found" in s for s in analysis.environment_signals)

    def test_environment_missing_third_party_module(self) -> None:
        analysis = analyze_failure(
            "ModuleNotFoundError: No module named 'requests'\n",
            changed_files=["pkg/calc.py"],
            env_recon=None,
            command_history=None,
        )
        assert analysis.failure_class == "environment"
        assert analysis.is_environment_blocker is True
        assert any("missing_module:requests" in s for s in analysis.environment_signals)

    def test_missing_local_module_is_implementation_bug(self) -> None:
        analysis = analyze_failure(
            "ModuleNotFoundError: No module named 'calc'\n",
            changed_files=["pkg/calc.py"],
            env_recon=None,
            command_history=None,
        )
        assert analysis.failure_class == "implementation_bug"

    def test_flaky_same_command_same_repo_hash(self) -> None:
        history = [
            {"command": "pytest tests/test_a.py -q", "passed": True, "repo_hash": "hash1"},
            {"command": "pytest tests/test_a.py -q", "passed": False, "repo_hash": "hash1"},
        ]
        analysis = analyze_failure(
            "FAILED tests/test_a.py::test_x - AssertionError\n",
            changed_files=["pkg/a.py"],
            env_recon=None,
            command_history=history,
            command="pytest tests/test_a.py -q",
            repo_hash="hash1",
        )
        assert analysis.failure_class == "flaky"
        assert analysis.flaky_evidence is not None
        assert analysis.flaky_evidence["repo_hash"] == "hash1"
        assert analysis.is_environment_blocker is False

    def test_flaky_requires_identical_repo_state(self) -> None:
        # Same command passed on a *different* state hash -> not flaky.
        history = [
            {"command": "pytest tests/test_a.py -q", "passed": True, "repo_hash": "old_state"},
            {"command": "pytest tests/test_a.py -q", "passed": False, "repo_hash": "new_state"},
        ]
        analysis = analyze_failure(
            "FAILED tests/test_a.py::test_x - AssertionError\n",
            changed_files=["pkg/a.py"],
            env_recon=None,
            command_history=history,
            command="pytest tests/test_a.py -q",
            repo_hash="new_state",
        )
        assert analysis.failure_class != "flaky"

    def test_test_harness_fixture_setup_failure(self) -> None:
        text = (
            "ERROR at setup of test_db\n"
            "fixture 'db' not found\n"
            "available fixtures: tmp_path, monkeypatch\n"
        )
        analysis = analyze_failure(
            text,
            changed_files=["pkg/calc.py"],
            env_recon=None,
            command_history=None,
        )
        assert analysis.failure_class == "test_harness"

    def test_loop_or_budget_failure(self) -> None:
        analysis = analyze_failure(
            "[budget-exhausted] Task budget exhausted (1000 tokens); stopping",
            changed_files=[],
            env_recon=None,
            command_history=None,
        )
        assert analysis.failure_class == "loop_or_budget"
        assert analysis.is_environment_blocker is True

    def test_never_raises_on_garbage(self) -> None:
        analysis = analyze_failure(None, changed_files=None, env_recon=None, command_history=None)  # type: ignore[arg-type]
        assert analysis.failure_class == "implementation_bug"
        analysis2 = analyze_failure(
            "\x00\x01 broken", changed_files=[object()], env_recon=object(), command_history=[object()]
        )
        assert analysis2.signature


# ---------------------------------------------------------------------------
# failure_analysis: localization culprit hunk vs upstream caller
# ---------------------------------------------------------------------------


class TestFailureLocalization:
    def test_diff_hunk_parsing_and_culprit_hunk(self) -> None:
        hunks = parse_unified_diff_hunks(
            "--- a/pkg/calc.py\n+++ b/pkg/calc.py\n@@ -10,4 +10,5 @@ def add():\n"
        )
        assert hunks == [(10, 14)]
        text = (
            "Traceback (most recent call last):\n"
            '  File "pkg/calc.py", line 12, in add\n'
            "    return a / b\n"
            "ZeroDivisionError: division by zero\n"
        )
        analysis = analyze_failure(
            text,
            changed_files=["pkg/calc.py"],
            changed_hunks={"pkg/calc.py": [(10, 14)]},
            env_recon=None,
            command_history=None,
        )
        assert analysis.culprit_role == "culprit_edited_hunk"
        assert analysis.culprit is not None
        assert analysis.culprit["in_changed_hunk"] is True
        assert analysis.culprit["path"] == "pkg/calc.py"
        assert analysis.culprit["line"] == 12
        assert analysis.localized_culprit_hunk is not None

    def test_unified_diff_artifact_defines_hunks(self) -> None:
        changed = [
            {
                "path": "pkg/calc.py",
                "unified_diff": "@@ -10,4 +10,6 @@\n-old\n+new\n",
            }
        ]
        normalized = normalize_changed_files(changed)
        assert normalized["pkg/calc.py"] == [(10, 15)]
        text = (
            "Traceback (most recent call last):\n"
            '  File "pkg/calc.py", line 11, in add\n'
            "ValueError: bad\n"
        )
        analysis = analyze_failure(
            text,
            changed_files=changed,
            env_recon=None,
            command_history=None,
        )
        assert analysis.culprit_role == "culprit_edited_hunk"

    def test_upstream_caller_identified_when_deepest_frame_untouched(self) -> None:
        text = (
            "Traceback (most recent call last):\n"
            '  File "pkg/calc.py", line 20, in compute\n'
            "    return helper.value(x)\n"
            '  File "lib/util.py", line 5, in value\n'
            "    raise RuntimeError('boom')\n"
            "RuntimeError: boom\n"
        )
        frames = parse_traceback_frames(text)
        assert frames == [("pkg/calc.py", 20), ("lib/util.py", 5)]
        analysis = analyze_failure(
            text,
            changed_files=["pkg/calc.py"],
            changed_hunks={"pkg/calc.py": [(10, 30)]},
            env_recon=None,
            command_history=None,
        )
        assert analysis.culprit_role == "upstream_caller"
        assert analysis.culprit is not None
        assert analysis.culprit["path"] == "pkg/calc.py"
        assert analysis.culprit["line"] == 20
        # The deepest frame itself is still recorded as untouched.
        deepest = analysis.localized[-1]
        assert deepest["path"] == "lib/util.py"
        assert deepest["role"] == "untouched"

    def test_diagnostic_outside_edited_hunk_is_edited_file_not_culprit_hunk(self) -> None:
        text = "tests/test_x.py:12: error: bad type\n"
        analysis = analyze_failure(
            text,
            changed_files=["tests/test_x.py"],
            changed_hunks={"tests/test_x.py": [(40, 45)]},
            env_recon=None,
            command_history=None,
        )
        assert analysis.culprit_role == "edited_file"
        assert analysis.culprit is not None
        assert analysis.culprit["in_changed_hunk"] is False
        assert analysis.culprit["changed_file"] is True


# ---------------------------------------------------------------------------
# retry_policy
# ---------------------------------------------------------------------------


def _bug_analysis(signature: str = "sig-1") -> Any:
    return analyze_failure(
        f"FAILED tests/test_calc.py::test_add - AssertionError: {signature}\n"
        "Traceback (most recent call last):\n"
        '  File "pkg/calc.py", line 2, in add\n'
        "AssertionError\n",
        changed_files=["pkg/calc.py"],
        env_recon=None,
        command_history=None,
    )


class TestRetryPolicy:
    def test_recovery_directive_on_repeated_unchanged_strategy(self) -> None:
        analysis = _bug_analysis("same")
        policy = RetryPolicy(max_strategies=3, enabled=True)
        policy.begin_turn("t1", max_strategies=3)

        first = policy.record_failure(
            analysis, command="pytest tests/test_calc.py -q", repo_hash="h1"
        )
        assert first.action == "none"
        assert first.repeated is False

        second = policy.record_failure(
            analysis, command="pytest tests/test_calc.py -q", repo_hash="h1"
        )
        assert second.action == "recovery_directive"
        assert second.repeated is True
        assert second.directive is not None
        lowered = second.directive.lower()
        assert "new hypothesis" in lowered
        assert "narrow" in lowered
        assert "pkg/calc.py" in second.directive

    def test_escalates_blocker_after_max_distinct_strategies(self) -> None:
        policy = RetryPolicy(max_strategies=3, enabled=True)
        policy.begin_turn("t1", max_strategies=3)
        decisions = []
        for idx in range(3):
            analysis = _bug_analysis(f"sig-{idx}")
            decision = policy.record_failure(
                analysis,
                command=f"pytest tests/test_{idx}.py -q",
                repo_hash="h1",
            )
            decisions.append(decision)
        assert decisions[0].action == "none"
        assert decisions[1].action == "none"
        third = decisions[2]
        assert third.action == "escalate_blocker"
        report = third.blocker_report
        assert report is not None
        assert report.blocker_type
        assert len(report.attempted_strategies) >= 3
        assert report.recommended_user_action
        payload = report.to_dict()
        assert {"blocker_type", "attempted_strategies", "evidence_refs", "recommended_user_action"} <= set(payload)
        rendered = report.render()
        assert "[blocker-report]" in rendered
        assert "Attempted strategies" in rendered
        assert "Recommended user action" in rendered
        assert policy.blocker_report is report

    def test_intervening_edit_resets_retry_state(self) -> None:
        analysis = _bug_analysis("same")
        policy = RetryPolicy(max_strategies=2, enabled=True)
        policy.begin_turn("t1", max_strategies=2)

        policy.record_failure(analysis, command="pytest -q", repo_hash="h1")
        second = policy.record_failure(analysis, command="pytest -q", repo_hash="h1")
        assert second.action == "recovery_directive"

        # An intervening edit advances the generation and clears the streak.
        assert policy.note_edit(edit_fingerprint="h2") is True
        after_edit = policy.record_failure(analysis, command="pytest -q", repo_hash="h2")
        assert after_edit.repeated is False
        assert after_edit.action == "none"
        assert after_edit.distinct_strategies == 1

        # A second distinct post-edit failure escalates (max_strategies=2) —
        # proof the pre-edit streak did not carry over.
        other = _bug_analysis("other")
        escalated = policy.record_failure(other, command="pytest other.py -q", repo_hash="h2")
        assert escalated.distinct_strategies == 2
        assert escalated.action == "escalate_blocker"

    def test_environment_failure_escalates_immediately(self) -> None:
        analysis = analyze_failure(
            "bash: pytest: command not found\n",
            changed_files=["pkg/calc.py"],
            env_recon=None,
            command_history=None,
        )
        policy = RetryPolicy(max_strategies=3, enabled=True)
        policy.begin_turn("t1")
        decision = policy.record_failure(
            analysis, command="pytest -q", repo_hash="h1"
        )
        assert decision.action == "escalate_blocker"
        assert decision.blocker_report is not None
        assert decision.blocker_report.blocker_type == "environment"
        assert "environment" in decision.blocker_report.recommended_user_action.lower() or (
            "install" in decision.blocker_report.recommended_user_action.lower()
        )
        assert decision.blocker_report.evidence_refs

    def test_disabled_policy_never_escalates(self) -> None:
        analysis = _bug_analysis("same")
        policy = RetryPolicy(max_strategies=1, enabled=False)
        policy.begin_turn("t1")
        for _ in range(4):
            decision = policy.record_failure(analysis, command="pytest -q", repo_hash="h1")
            assert decision.action == "none"
            assert decision.blocker_report is None

    def test_new_turn_resets_state(self) -> None:
        analysis = _bug_analysis("same")
        policy = RetryPolicy(max_strategies=2, enabled=True)
        policy.begin_turn("t1")
        policy.record_failure(analysis, command="pytest -q", repo_hash="h1")
        policy.record_failure(analysis, command="pytest -q", repo_hash="h1")
        assert policy.distinct_strategies == 1
        policy.begin_turn("t2")
        assert policy.attempts == []
        assert policy.distinct_strategies == 0
        decision = policy.record_failure(analysis, command="pytest -q", repo_hash="h1")
        assert decision.action == "none"


# ---------------------------------------------------------------------------
# KimiSoul wiring: observe failing tool results and inject recovery/blocker
# ---------------------------------------------------------------------------


def _make_soul(runtime: Runtime, tmp_path: Path) -> KimiSoul:
    runtime.config.loop_control.adaptive_retry_enabled = True
    agent = Agent(
        name="Retry Test Agent",
        system_prompt="Test system prompt.",
        toolset=EmptyToolset(),
        runtime=runtime,
    )
    soul = KimiSoul(agent, context=Context(file_backend=tmp_path / "history.jsonl"))
    return soul


def _bash_call_message(command: str, call_id: str = "c1") -> Message:
    return Message(
        role="assistant",
        content=[],
        tool_calls=[
            ToolCall(
                id=call_id,
                function=ToolCall.FunctionBody(
                    name="bash",
                    arguments='{"command": "' + command + '"}',
                ),
            )
        ],
    )


def _failing_result(output: str, call_id: str = "c1") -> ToolResult:
    return ToolResult(
        tool_call_id=call_id,
        return_value=ToolError(
            output=output,
            message="command failed",
            brief="failed",
        ),
    )


@pytest.mark.asyncio
async def test_kimisoul_injects_recovery_directive_on_repeated_failure(
    runtime: Runtime, tmp_path: Path
) -> None:
    soul = _make_soul(runtime, tmp_path)
    assistant = _bash_call_message("pytest tests/test_calc.py -q")
    result = _failing_result(
        "FAILED tests/test_calc.py::test_add - AssertionError\n"
        "exit_code: 1\n"
    )
    # Simulate the paired assistant tool-call + tool result already in context.
    await soul.context.append_message(assistant)
    await soul.context.append_message(
        Message(
            role="tool",
            content=[TextPart(text="<system>ERROR: command failed</system>")],
            tool_call_id="c1",
        )
    )
    soul._observe_step_failures([result], assistant)
    assert soul._pending_failure_recovery is None  # first attempt: recorded only
    soul._observe_step_failures([result], assistant)
    assert soul._pending_failure_recovery is not None  # repeated unchanged strategy
    injected = await soul._maybe_inject_failure_recovery()
    assert injected is True
    last = soul.context.history[-1]
    assert last.role == "user"
    text = last.extract_text(" ")
    assert "[retry-policy]" in text
    assert "new hypothesis" in text.lower()
    # Tool pairing preserved: assistant(tool_calls) -> tool -> user directive.
    history = soul.context.history
    assert history[-2].role == "tool"
    assert history[-3].role == "assistant" and history[-3].tool_calls


@pytest.mark.asyncio
async def test_kimisoul_injects_blocker_report_for_environment_failure(
    runtime: Runtime, tmp_path: Path
) -> None:
    soul = _make_soul(runtime, tmp_path)
    assistant = _bash_call_message("pytest -q")
    result = _failing_result("bash: line 1: pytest: command not found\n")
    soul._observe_step_failures([result], assistant)
    assert soul._pending_failure_recovery is not None
    injected = await soul._maybe_inject_failure_recovery()
    assert injected is True
    last = soul.context.history[-1]
    text = last.extract_text(" ")
    assert "[blocker-report]" in text
    assert "Blocker: environment" in text
    assert "Recommended user action" in text
    assert soul._last_blocker_report is not None
    assert soul._last_blocker_report["blocker_type"] == "environment"
