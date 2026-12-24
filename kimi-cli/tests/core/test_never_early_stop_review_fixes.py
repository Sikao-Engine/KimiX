"""Review fixes for the RSI round-1/2/3 commits (250fa9a8, a0663041).

Two themes:

1. The agent must never end a normal session on its own while the remote
   provider is answering — only the model's own text-only response ends a
   turn.  The worker defaults therefore no longer pin a task token budget
   (a budget hard stop truncated runs mid-repair), and the convergence gate
   stays advisory only.
2. Corner cases in the new code: nudges that were stripped before the model
   could read them, a cross-turn convergence state leak, plan-doc edits
   arming the "you edited code" state, bogus redundant-verification
   directives, `pip install` counted as a shell source edit, Windows MSYS
   paths rejected by the bash pre-flight, CRLF offsets in the sloppy fuzzy
   matcher, partial re-reads pruned as "superseded", and `-c` arguments that
   do not belong to the python interpreter.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import ToolError, ToolOk, ToolResult

from kimi_cli.soul.convergence_gate import (
    EXPLORATION_DIRECTIVE,
    REDUNDANT_VERIFICATION_DIRECTIVE,
    VERIFY_NUDGE_DIRECTIVE,
    ConvergenceGate,
    exploration_directive,
    is_shell_source_write,
    verification_nudge_directive,
)


# ── helpers ──────────────────────────────────────────────────────────────────


def _call(call_id: str, name: str, args: dict[str, Any]) -> ToolCall:
    return ToolCall(
        id=call_id,
        function=ToolCall.FunctionBody(name=name, arguments=orjson.dumps(args).decode()),
    )


def _assistant(*calls: ToolCall) -> Message:
    return Message(role="assistant", content=[TextPart(text="")], tool_calls=list(calls))


def _result(call_id: str, output: str, *, error: bool = False) -> ToolResult:
    return_value = (
        ToolError(output=output, message="failed", brief="failed")
        if error
        else ToolOk(output=output, message="ok")
    )
    return ToolResult(tool_call_id=call_id, return_value=return_value)


def _output_text(result: ToolResult) -> str:
    output = result.return_value.output
    if isinstance(output, str):
        return output
    return "\n".join(str(getattr(part, "text", "")) for part in output)


# ── 1. never early stop ──────────────────────────────────────────────────────


def test_worker_cost_defaults_do_not_pin_a_task_budget() -> None:
    """A non-interactive (worker) run must not be hard-stopped by default."""
    from kimix.utils.config import _WORKER_COST_DEFAULTS, _apply_worker_cost_defaults

    from kimi_cli.config import LoopControl

    assert "task_token_budget" not in _WORKER_COST_DEFAULTS
    lc = LoopControl(non_interactive=True)
    _apply_worker_cost_defaults(lc, {})
    assert lc.task_token_budget is None

    # An operator who explicitly pins a budget keeps full control of it.
    pinned = LoopControl(non_interactive=True, task_token_budget=123_000)
    _apply_worker_cost_defaults(pinned, {"task_token_budget": 123_000})
    assert pinned.task_token_budget == 123_000


def test_budget_guard_has_no_stop_without_a_budget(tmp_path: Path) -> None:
    from kosong.chat_provider import TokenUsage

    from kimi_cli.config import LoopControl
    from kimi_cli.soul.budget_guard import BudgetGuard
    from kimi_cli.soul.token_ledger import TaskTokenLedger

    ledger = TaskTokenLedger.restore(tmp_path / "ledger.jsonl", root_session_id="r")
    guard = BudgetGuard(ledger, LoopControl(non_interactive=True))
    guard.begin_turn("t1")
    for _ in range(5):
        ledger.record_usage(
            TokenUsage(
                input_other=5_000_000,
                output=0,
                input_cache_read=0,
                input_cache_creation=0,
            ),
            call_kind="main",
            model="m",
            turn_id="t1",
        )
        assert guard.check("t1").kind == "ok"


# ── 2. corner cases ──────────────────────────────────────────────────────────


def test_convergence_nudges_are_visible_to_the_model() -> None:
    """A `<system-reminder>`-only user message is stripped before the LLM sees it."""
    from kimi_cli.soul.message import is_system_reminder_message, strip_system_reminders

    for text in (exploration_directive(8, 8), verification_nudge_directive()):
        message = Message(role="user", content=[TextPart(text=text)])
        assert is_system_reminder_message(message) is False
        history = [message]
        assert strip_system_reminders(history) == 0
        assert history
    assert EXPLORATION_DIRECTIVE in exploration_directive(8, 8)
    assert VERIFY_NUDGE_DIRECTIVE in verification_nudge_directive()


async def test_injected_convergence_nudge_survives_the_step_filter() -> None:
    from kimi_cli.soul.kimisoul import KimiSoul
    from kimi_cli.soul.message import is_system_reminder_message, strip_system_reminders

    class _FakeContext:
        def __init__(self) -> None:
            self.messages: list[Message] = []

        async def append_message(self, message: Message) -> None:
            self.messages.append(message)

    soul = object.__new__(KimiSoul)
    soul._last_convergence_outcome = SimpleNamespace(
        exploration_streak=8, needs_verification=False, edited_here=False
    )
    soul._loop_control = SimpleNamespace(exploration_nudge_steps=8)
    soul._context = _FakeContext()
    soul._exploration_nudge_fired = False
    soul._verify_nudged_for_edit = False

    assert await soul._maybe_inject_convergence_nudges() is True
    injected = soul._context.messages[0]
    assert is_system_reminder_message(injected) is False
    for_llm = list(soul._context.messages)
    strip_system_reminders(for_llm)
    assert for_llm == soul._context.messages
    assert EXPLORATION_DIRECTIVE in injected.extract_text(" ")


def test_internal_directives_do_not_reset_the_verification_gate_budget() -> None:
    from kimi_cli.soul.verification_gate import VerificationGate

    def _soul(history: list[Message]) -> Any:
        return SimpleNamespace(
            context=SimpleNamespace(history=history), _current_turn_id="t1"
        )

    real_only = _soul([Message(role="user", content=[TextPart(text="fix it")])])
    with_internal = _soul(
        [
            Message(role="user", content=[TextPart(text="fix it")]),
            Message(
                role="user",
                content=[
                    TextPart(text=f"{EXPLORATION_DIRECTIVE} stop exploring"),
                ],
            ),
            Message(
                role="user",
                content=[TextPart(text=f"{VERIFY_NUDGE_DIRECTIVE} run the check")],
            ),
            Message(
                role="user",
                content=[TextPart(text="[budget-warning] 80% of the budget is used")],
            ),
            Message(
                role="user",
                content=[TextPart(text="[budget-wrap-up] wrap up now")],
            ),
        ]
    )
    assert VerificationGate._real_user_anchor(real_only) == VerificationGate._real_user_anchor(
        with_internal
    )


def _edit_step(gate: ConvergenceGate, step_no: int = 0) -> None:
    gate.observe_step(
        _assistant(
            _call(
                f"e{step_no}",
                "edit",
                {"file_path": "solution.py", "old_string": "a", "new_string": "b"},
            )
        ),
        [_result(f"e{step_no}", "edited")],
        step_no=step_no,
    )


def test_changed_files_from_an_earlier_turn_do_not_arm_the_gate() -> None:
    """The working-state store is session-scoped; the gate is turn-scoped.

    A pre-edit baseline run in a later turn must not be treated as
    convergence evidence just because an earlier turn edited the file.
    """
    gate = ConvergenceGate(enabled=True, max_redundant=2)
    results = [_result("c1", "exit_code: 0\n1 passed")]
    out = gate.observe_step(
        _assistant(_call("c1", "bash", {"cmd": "python -m pytest -q"})),
        results,
        step_no=1,
        changed_files=["solution.py"],
    )
    assert not gate.has_edited
    assert not gate.is_clean
    assert not out.needs_verification
    assert REDUNDANT_VERIFICATION_DIRECTIVE not in _output_text(results[0])


def test_python_verification_still_uses_edited_paths_after_an_edit() -> None:
    gate = ConvergenceGate(enabled=True, max_redundant=2)
    _edit_step(gate, 0)
    out = gate.observe_step(
        _assistant(_call("c1", "python", {"code": "import solution"})),
        [_result("c1", "ok")],
        step_no=1,
        changed_files=["solution.py"],
    )
    assert gate.is_clean and out.clean_command == "import solution"


def test_plan_document_edits_do_not_arm_the_gate() -> None:
    gate = ConvergenceGate(enabled=True, max_redundant=2)
    out = gate.observe_step(
        _assistant(
            _call("p1", "write_plan", {"file_path": "plan.md", "content": "- step"})
        ),
        [_result("p1", "plan written")],
        step_no=1,
    )
    assert not gate.has_edited
    assert not out.needs_verification


def test_no_redundant_directive_when_the_step_also_edited() -> None:
    """A verification followed by an edit in the same step is not redundant."""
    gate = ConvergenceGate(enabled=True, max_redundant=2)
    _edit_step(gate, 0)
    gate.observe_step(
        _assistant(_call("c1", "bash", {"cmd": "pytest -q"})),
        [_result("c1", "exit_code: 0")],
        step_no=1,
    )
    assert gate.is_clean
    results = [_result("c2", "exit_code: 0"), _result("e2", "edited")]
    out = gate.observe_step(
        _assistant(
            _call("c2", "bash", {"cmd": "pytest -q"}),
            _call(
                "e2",
                "edit",
                {"file_path": "solution.py", "old_string": "a", "new_string": "b"},
            ),
        ),
        results,
        step_no=2,
    )
    assert out.redundant is False
    assert out.force_stop is False
    assert out.redundant_calls == 0
    assert REDUNDANT_VERIFICATION_DIRECTIVE not in _output_text(results[0])


def test_dependency_installs_are_not_shell_source_writes() -> None:
    assert not is_shell_source_write("bash", "python -m pip install numpy")
    assert not is_shell_source_write("bash", "pip install -r requirements.txt")
    assert not is_shell_source_write("bash", "npm install --silent")
    assert not is_shell_source_write("bash", "cat a.txt | tee /dev/null")
    # Real source writes are still detected.
    assert is_shell_source_write("bash", "sed -i 's/a/b/' x.py")
    assert is_shell_source_write("bash", "cat > src/x.py <<'EOF'\nprint(1)\nEOF")
    assert is_shell_source_write("bash", "tee src/a.js < input")
    assert is_shell_source_write("bash", "cp a.py b.py")


def test_backslash_and_msys_paths_are_left_to_the_shell(tmp_path: Path) -> None:
    from kimi_cli.tools.file.bash.preflight import preflight_error

    # `~user/x` is expanded by the shell, never a literal directory.
    assert preflight_error("cat ~other/x", tmp_path) is None
    assert preflight_error("cd ~other/x", tmp_path) is None
    if os.name == "nt":
        # Git-Bash virtual paths must not be resolved as <drive>:/dev/null.
        assert preflight_error("cat /dev/null", tmp_path) is None
        assert preflight_error("cat /tmp/out.txt", tmp_path) is None
        assert preflight_error("cd /home/user/repo && ls", tmp_path) is None
    # A genuinely missing literal path is still rejected.
    assert preflight_error("cat no_such_file.py", tmp_path) is not None


def test_sloppy_fuzzy_block_offsets_on_crlf_content() -> None:
    from kimi_cli.tools.file.edit.modes.sloppy import (
        SloppyOp,
        _apply_block_op,
        _find_fuzzy_block,
    )

    content = "line one\r\nline two\r\nline three\r\n"
    found = _find_fuzzy_block(content, ["line one", "line twoo"])
    assert found is not None
    start, end = found
    assert content[start:end] == "line one\r\nline two"
    op = SloppyOp(
        path="x.py",
        match_lines=["line one", "line twoo"],
        rewrite_lines=["LINE 1", "LINE 2"],
    )
    assert _apply_block_op(content, op) == "LINE 1\nLINE 2\r\nline three\r\n"

    lf_content = "a\nb\nc\n"
    found_lf = _find_fuzzy_block(lf_content, ["b", "c"])
    assert found_lf is not None
    assert lf_content[found_lf[0] : found_lf[1]] == "b\nc"


def test_python_dash_c_belongs_to_the_interpreter_only() -> None:
    from kimi_cli.soul.verification_classifier import is_shell_verification_command

    # `-c` after `-m` / a script path is that program's own flag.
    assert is_shell_verification_command(
        "python -m pytest -c pyproject.toml -q tests/test_a.py"
    )
    assert is_shell_verification_command("python manage.py test -c settings.py")
    # Inline interpreter code is still decided by the marker rule.
    assert is_shell_verification_command("python -c 'print(1)'") is False
    assert is_shell_verification_command(
        "python -c 'import pytest; pytest.main()'"
    )
    assert is_shell_verification_command("python -u -c 'import pytest'")
