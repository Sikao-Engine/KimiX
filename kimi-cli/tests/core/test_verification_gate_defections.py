"""Regression tests for the verification-gate / failure-analysis defection fixes."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from kosong.message import Message, TextPart, ToolCall

from kimi_cli.soul.failure_analysis import analyze_failure
from kimi_cli.soul.tool_taxonomy import is_code_edit_path
from kimi_cli.soul.verification_classifier import (
    analyze_turn_verification,
    is_shell_verification_command,
)
from kimi_cli.soul.verification_gate import VerificationGate


def _user(text: str) -> Message:
    return Message(role="user", content=[TextPart(text=text)])


def _assistant_call(tool_name: str, args: dict[str, Any], *, call_id: str = "c1") -> Message:
    import orjson

    return Message(
        role="assistant",
        content=[],
        tool_calls=[
            ToolCall(
                id=call_id,
                function=ToolCall.FunctionBody(
                    name=tool_name, arguments=orjson.dumps(args).decode()
                ),
            )
        ],
    )


def _tool_result(call_id: str, block: str = "", *, is_error: bool = False) -> Message:
    marker = "ERROR: tool failed" if is_error else "success"
    return Message(
        role="tool",
        content=[TextPart(text=f"<system>{marker}</system>"), TextPart(text=block)],
        tool_call_id=call_id,
    )


def _exit_block(exit_code: int, output: str = "test output") -> str:
    return (
        "task_id: t1\n"
        "status: completed\n"
        f"exit_code: {exit_code}\n"
        "output: |\n"
        f"  {output}\n"
    )


def _make_soul(*, turn_id: str = "t1", history: list[Message] | None = None) -> Any:
    soul = MagicMock()
    soul._current_turn_id = turn_id
    soul._load_todo_states_for_reminder = MagicMock(return_value=[])
    soul.context.history = history or []
    soul.agent.toolset.find = MagicMock(side_effect=Exception("no toolset"))
    return soul


class TestVerificationClassifierDefections:
    @pytest.mark.parametrize(
        "command",
        [
            r"& 'C:\be\venv_sympy\Scripts\python.exe' bin/test -C --verbose sympy/utilities/tests/test_iterables.py",  # T04
            r"& 'C:\be\venv_sympy\Scripts\python.exe' bin/doctest sympy/utilities/iterables.py",  # T04
            'python -c "from foo import bar; assert bar() == 1"',
            "python -c @'\nfrom foo import bar\nassert bar() == 1\n'@",
            "node --check src/a.js && node node_modules/jest/bin/jest.js --ci tests/a.spec.js",
            "node - <<'EOF'\nconst assert = require('assert');\nassert.strictEqual(1, 1);\nEOF",
            'PY=/c/be/venv_pytest/Scripts/python.exe\n"$PY" -m pytest -q testing/python/integration.py',  # T09
            "mvn -f pom.xml -Dtest=FooTest test | tail -n 50",  # T21-T24
            "mvn -pl submod -am test",
            "python -c \"import sys; sys.exit(1)\"",
            "uv run --no-sync pytest -q tests/a.py",
            "uv --no-sync run pytest tests/a.py",
        ],
    )
    def test_is_shell_verification_command_true(self, command: str) -> None:
        assert is_shell_verification_command(command) is True

    @pytest.mark.parametrize(
        "command",
        [
            "echo pytest",
            "ls -la",
            "git status",
            "echo 'assert 1'",
            "node app.js",
            "python -c 'print(1)'",
            "set -e",
        ],
    )
    def test_is_shell_verification_command_false(self, command: str) -> None:
        assert is_shell_verification_command(command) is False

    def test_scratch_paths_are_not_code_edits(self) -> None:
        assert is_code_edit_path(".bench-tmp/repro.js") is False
        assert is_code_edit_path(".kimix_cache/tmp_1/0.py") is False
        assert is_code_edit_path("__pycache__/x.pyc") is False
        assert is_code_edit_path("/tmp/repro.py") is False
        assert is_code_edit_path("src/pkg/calc.py") is True

    def test_scratch_edit_does_not_trigger_code_edit(self) -> None:
        history = [
            _user("debug"),
            _assistant_call("write", {"path": ".bench-tmp/dummy.py", "content": "x"}, call_id="w1"),
            _tool_result("w1"),
        ]
        analysis = analyze_turn_verification(history)
        assert analysis.has_code_edits is False


class TestStickyFailureClearing:
    @pytest.mark.asyncio
    async def test_passing_verification_supersedes_early_failure(self) -> None:
        history = [
            _user("fix iterables"),
            _assistant_call(
                "write",
                {"path": ".bench-tmp/dummy.py", "content": "x"},
                call_id="w0",
            ),
            _tool_result("w0"),
            _assistant_call("bash", {"command": "python .bench-tmp/dummy.py"}, call_id="b0"),
            _tool_result("b0", _exit_block(1), is_error=True),
            _assistant_call(
                "edit", {"path": "sympy/utilities/iterables.py", "old_string": "a", "new_string": "b"},
                call_id="e1",
            ),
            _tool_result("e1"),
            _assistant_call(
                "bash",
                {
                    "command": 'PY=/c/be/venv_pytest/Scripts/python.exe\n"$PY" -m pytest -q testing/python/integration.py'
                },
                call_id="b1",
            ),
            _tool_result("b1", _exit_block(0, "1 passed")),
        ]
        analysis = analyze_turn_verification(history)
        assert analysis.has_code_edits is True
        assert analysis.has_verification_after_last_edit is True
        gate = VerificationGate(max_nudges=2)
        soul = _make_soul(history=history)
        assert await gate.check(soul) is None

    def test_pre_edit_failure_not_cited_after_edit(self) -> None:
        history = [
            _user("fix iterables"),
            _assistant_call("bash", {"command": "pytest old_test.py"}, call_id="b0"),
            _tool_result("b0", _exit_block(1), is_error=True),
            _assistant_call(
                "edit", {"path": "src/a.py", "old_string": "a", "new_string": "b"}, call_id="e1"
            ),
            _tool_result("e1"),
        ]
        analysis = analyze_turn_verification(history)
        assert analysis.has_verification_after_last_edit is False
        gate = VerificationGate(max_nudges=2)
        nudge = gate._build_edit_nudge(analysis, None)
        assert "no verification" in nudge
        assert "pytest old_test.py" not in nudge


class TestNudgeBudgetAndExclusion:
    @pytest.mark.asyncio
    async def test_nudge_budget_anchored_to_real_user_message(self) -> None:
        gate = VerificationGate(max_nudges=2)
        history = [_user("do work")]
        soul = _make_soul(turn_id="t1", history=history)
        soul._load_todo_states_for_reminder = MagicMock(
            return_value=[SimpleNamespace(title="task A", status="pending", notes=None)]
        )
        first = await gate.check(soul)
        assert first is not None and "nudge 1/2" in first
        # Rotating the internal turn id must NOT grant a fresh nudge budget.
        soul._current_turn_id = "t2"
        second = await gate.check(soul)
        assert second is not None and "nudge 2/2" in second
        soul._current_turn_id = "t3"
        assert await gate.check(soul) is None

    @pytest.mark.asyncio
    async def test_blocker_report_mutual_exclusion(self) -> None:
        gate = VerificationGate(max_nudges=2)
        soul = _make_soul()
        soul._load_todo_states_for_reminder = MagicMock(
            return_value=[SimpleNamespace(title="task A", status="pending", notes=None)]
        )
        soul._blocker_report_injected = True
        assert await gate.check(soul) is None


class TestFailureAnalysisDefections:
    def test_distinct_signatures_for_distinct_command_not_found(self) -> None:
        a = analyze_failure(
            "bash: mvn: command not found\n", command="mvn test", changed_files=["pkg/A.java"]
        )
        b = analyze_failure(
            "bash: python: command not found\n",
            command="python - <<'PY'\nprint('hi')\nPY",
            changed_files=["pkg/A.java"],
        )
        assert a.failure_class == "environment"
        assert a.signature != b.signature
        assert any(sig.startswith("command_not_found") for sig in a.environment_signals)
        assert "mvn" in " ".join(a.environment_signals)

    def test_signature_includes_command_head_when_env_signal(self) -> None:
        a = analyze_failure(
            "bash: pytest: command not found\n", command="pytest tests/a.py"
        )
        b = analyze_failure(
            "bash: pytest: command not found\n", command="pytest tests/b.py"
        )
        assert a.signature != b.signature

    def test_heredoc_source_text_not_mistaken_for_command_not_found(self) -> None:
        text = (
            "const assert = require('assert');\n"
            "console.log('command not found');\n"
            "throw new Error('command not found');\n"
        )
        analysis = analyze_failure(text, command="node - <<'EOF'\n" + text + "EOF")
        assert not any(
            sig.startswith("command_not_found") for sig in analysis.environment_signals
        )

    def test_first_error_line_skips_shell_envelope(self) -> None:
        from kimi_cli.soul.failure_analysis import _first_error_line

        text = (
            "task_id: bash_1\n"
            "status: completed\n"
            "exit_code: 1\n"
            "exit_code_meaning: null\n"
            "output: |\n"
            "  AssertionError: boom\n"
        )
        assert _first_error_line(text) == "AssertionError: boom"


class TestNonInteractiveSuppression:
    def test_loop_control_non_interactive_default_false(self) -> None:
        from kimi_cli.config import LoopControl

        assert LoopControl().non_interactive is False

    def test_cli_closing_reminder_rounds_zero_when_non_interactive(self) -> None:
        from kimix.utils.prompting import _get_cli_closing_reminder_rounds

        lc = SimpleNamespace(cli_closing_reminder_rounds=2, non_interactive=True)
        soul = SimpleNamespace(_loop_control=lc)
        session = SimpleNamespace(_cli=SimpleNamespace(soul=soul))
        assert _get_cli_closing_reminder_rounds(session) == 0

    def test_blocker_report_not_injected_when_non_interactive(self) -> None:
        from kimi_cli.soul.kimisoul import KimiSoul

        class _Report:
            def to_dict(self) -> dict[str, Any]:
                return {"action": "escalate_blocker"}

            def render(self) -> str:
                return "blocker report body"

        decision = SimpleNamespace(
            action="escalate_blocker", blocker_report=_Report(), directive=None
        )
        fake = SimpleNamespace(
            _pending_failure_recovery=(decision, None),
            _pending_escalation_message=None,
            _loop_control=SimpleNamespace(
                non_interactive=True, failure_retry_max_strategies=3
            ),
            _blocker_report_injected=False,
            _failure_recovery_messages_used=0,
            _last_blocker_report=None,
            _context=SimpleNamespace(append_message=AsyncMock()),
        )
        injected = asyncio.run(KimiSoul._maybe_inject_failure_recovery(fake))
        assert injected is False
        fake._context.append_message.assert_not_awaited()
        assert fake._last_blocker_report == {"action": "escalate_blocker"}
