"""Regular-session regressions for the adaptive retry policy.

The retry policy used to fire an ``escalate_blocker`` decision — and print an
internal ``[Adaptive retry: escalate_blocker]`` token on the wire — during
ordinary sessions. Three defects caused it:

* Any substring match anywhere in a command's output ("timed out",
  "connection refused", "permission denied") was treated as an unresolvable
  environment blocker and escalated on the very first occurrence.
* Every non-zero exit of any shell command (``grep`` with no match,
  ``git diff --quiet``, ...) was counted as a failed "strategy".
* The internal decision token was sent to the wire, so it showed up in the
  user-visible transcript.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import ToolError, ToolResult
from kosong.tooling.empty import EmptyToolset

import kimi_cli.soul.kimisoul as kimisoul_module
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.context import Context
from kimi_cli.soul.failure_analysis import analyze_failure, is_hard_environment_signal
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.retry_policy import RetryPolicy


def _make_soul(runtime: Runtime, tmp_path: Path) -> KimiSoul:
    runtime.config.loop_control.adaptive_retry_enabled = True
    agent = Agent(
        name="Retry Session Agent",
        system_prompt="Test system prompt.",
        toolset=EmptyToolset(),
        runtime=runtime,
    )
    return KimiSoul(agent, context=Context(file_backend=tmp_path / "history.jsonl"))


def _call(command: str, call_id: str = "c1", tool: str = "bash") -> Message:
    return Message(
        role="assistant",
        content=[],
        tool_calls=[
            ToolCall(
                id=call_id,
                function=ToolCall.FunctionBody(
                    name=tool,
                    arguments='{"command": "' + command + '"}',
                ),
            )
        ],
    )


def _fail(output: str, call_id: str = "c1") -> ToolResult:
    return ToolResult(
        tool_call_id=call_id,
        return_value=ToolError(output=output, message="command failed", brief="failed"),
    )


# ---------------------------------------------------------------------------
# classification: soft environment signals are not immediate blockers
# ---------------------------------------------------------------------------


class TestSoftEnvironmentSignals:
    @pytest.mark.parametrize(
        "output",
        [
            "E   assert 'timed out' == 'timeout'\nFAILED tests/test_http.py::test_x\n",
            "E   ConnectionRefusedError: [Errno 111] Connection refused\n"
            "FAILED tests/test_net.py::test_retry\n",
            "E   assert PermissionError('access is denied') == 'denied'\n"
            "FAILED tests/test_security.py::test_permission_denied_message\n",
        ],
    )
    def test_soft_signal_is_environment_but_not_a_blocker(self, output: str) -> None:
        analysis = analyze_failure(
            output,
            changed_files=["pkg/calc.py"],
            env_recon=None,
            command_history=None,
        )
        assert analysis.failure_class == "environment"
        assert analysis.environment_signals
        assert all(
            not is_hard_environment_signal(sig)
            for sig in analysis.environment_signals
        )
        assert analysis.is_environment_blocker is False

    @pytest.mark.parametrize(
        "output",
        [
            "bash: line 1: pytest: command not found\n",
            "ModuleNotFoundError: No module named 'requests'\n",
        ],
    )
    def test_hard_signal_remains_an_immediate_blocker(self, output: str) -> None:
        analysis = analyze_failure(
            output,
            changed_files=["pkg/calc.py"],
            env_recon=None,
            command_history=None,
        )
        assert analysis.is_environment_blocker is True

    def test_soft_signal_does_not_escalate_on_first_attempt(self) -> None:
        analysis = analyze_failure(
            "E   ConnectionRefusedError: [Errno 111] Connection refused\n"
            "FAILED tests/test_net.py::test_retry\n",
            changed_files=["pkg/calc.py"],
            env_recon=None,
            command_history=None,
        )
        policy = RetryPolicy(max_strategies=3, enabled=True)
        policy.begin_turn("t1", max_strategies=3)
        first = policy.record_failure(
            analysis, command="pytest tests/test_net.py -q", repo_hash="h1"
        )
        assert first.action == "none"
        assert policy.blocker_report is None
        # Repeating the same failing strategy yields a recovery directive, not
        # a blocker; only persistent distinct strategies escalate.
        second = policy.record_failure(
            analysis, command="pytest tests/test_net.py -q", repo_hash="h1"
        )
        assert second.action == "recovery_directive"


# ---------------------------------------------------------------------------
# KimiSoul wiring: no internal banner, no non-verification evidence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_internal_retry_banner_on_the_wire(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[Any] = []
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda msg: sent.append(msg))
    soul = _make_soul(runtime, tmp_path)
    assistant = _call("pytest -q")
    result = _fail("bash: line 1: pytest: command not found\n")
    soul._observe_step_failures([result], assistant)
    assert soul._pending_failure_recovery is not None
    injected = await soul._maybe_inject_failure_recovery()
    assert injected is True
    # The blocker report still reaches the model's context ...
    last = soul.context.history[-1]
    assert last.role == "user"
    assert "[blocker-report]" in last.extract_text(" ")
    # ... but nothing internal is emitted to the user-visible wire.
    wire_text = " ".join(
        getattr(msg, "text", "") or "" for msg in sent
    )
    assert "Adaptive retry" not in wire_text
    assert "escalate_blocker" not in wire_text


def test_non_verification_shell_failures_do_not_feed_retry_policy(
    runtime: Runtime, tmp_path: Path
) -> None:
    soul = _make_soul(runtime, tmp_path)
    # Three unrelated shell commands exiting non-zero — normal control flow.
    for idx, command in enumerate(
        ("grep -rn needle src", "git diff --quiet", "test -f missing.txt")
    ):
        soul._observe_step_failures(
            [_fail(f"exit_code: 1\n", call_id=f"c{idx}")],
            _call(command, call_id=f"c{idx}"),
        )
    assert soul._retry_policy.attempts == []
    assert soul._pending_failure_recovery is None


def test_verification_failures_still_feed_retry_policy(
    runtime: Runtime, tmp_path: Path
) -> None:
    soul = _make_soul(runtime, tmp_path)
    soul._observe_step_failures(
        [_fail("FAILED tests/test_calc.py::test_add - AssertionError\nexit_code: 1\n")],
        _call("pytest tests/test_calc.py -q"),
    )
    assert len(soul._retry_policy.attempts) == 1
