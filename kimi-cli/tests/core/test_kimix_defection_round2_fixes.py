"""Regression tests for the round-2 Kimix defection fixes (kimix_defection.md).

Covers the seven defects of the 2026-12-24 benchmark run:

* D1 — 600K task-budget hard stop truncated T30/T02 mid-repair: the worker
  budget is raised above the observed worst case, the 80% warning escalates to
  a wrap-up directive after N steps, and a non-interactive hard-limit crossing
  grants one wrap-up window before the run is stopped;
* D2 — fuzzy edit matches at 90-98% broke syntax (T02/T06/T30): the cutoff is
  95, multi-line matches must be an exact text match after dedenting, ties are
  refused, and a parse failure that cannot be auto-repaired is rolled back and
  reported as a failed edit;
* D3 — compaction cost: 50K soft threshold, 32 KiB inline tool-output ceiling
  from ``loop_control.tool_output_max_bytes``, no turn-end async compaction in
  worker runs, and a deterministic post-compaction shrink;
* D4 — adaptive reasoning effort capped at medium in workers, plus the
  exploration-budget nudge and the "edited, not verified yet" nudge;
* D5 — shell source writes (heredoc / sed -i / redirect) count as edits,
  carry a ``[shell-write]`` note, and require verification;
* D6 — child-process byte decoding falls back to the local code page (GBK JVM
  messages), worker prompt names ``mvn.cmd`` for Windows;
* D7 — recovery hints for classworlds / missing .git / jest failures.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import ToolError, ToolOk, ToolResult

from kimi_cli.soul.budget_guard import (
    BUDGET_EXHAUSTED_MARKER,
    BUDGET_WRAP_UP_MARKER,
    BudgetStatus,
    format_hard_stop_message,
)
from kimi_cli.soul.convergence_gate import (
    EXPLORATION_DIRECTIVE,
    VERIFY_NUDGE_DIRECTIVE,
    ConvergenceGate,
    exploration_directive,
    is_shell_source_write,
    verification_nudge_directive,
)
from kimi_cli.soul.reasoning_budget import compute_reasoning_effort

REPO_ROOT = Path(__file__).resolve().parents[3]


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


def _usage(tokens: int) -> Any:
    from kosong.chat_provider import TokenUsage

    return TokenUsage(
        input_other=tokens,
        output=0,
        input_cache_read=0,
        input_cache_creation=0,
    )


def _loop_control(**overrides: Any) -> Any:
    base: dict[str, Any] = {
        "task_token_budget": 1000,
        "budget_soft_warning_ratio": 0.8,
        "budget_hard_stop_enabled": True,
        "budget_wrap_up_grace_ratio": 0.25,
        "budget_soft_escalation_steps": 2,
        "budget_wrap_up_max_steps": 4,
        "non_interactive": True,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _guard(tmp_path: Path, loop_control: Any | None = None) -> tuple[Any, Any]:
    from kimi_cli.soul.budget_guard import BudgetGuard
    from kimi_cli.soul.token_ledger import TaskTokenLedger

    ledger = TaskTokenLedger.restore(tmp_path / "ledger.jsonl", root_session_id="r")
    guard = BudgetGuard(ledger, loop_control or _loop_control())
    guard.begin_turn("t1")
    return ledger, guard


# ── D1: task budget: escalation + non-interactive wrap-up grace ──────────────


def test_worker_task_budget_is_raised_above_the_observed_peak() -> None:
    from kimix.utils.config import (
        _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD,
        _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD,
        _WORKER_TASK_TOKEN_BUDGET,
        _WORKER_TOOL_OUTPUT_MAX_BYTES,
    )

    from kimi_cli.soul.context_budget import compaction_threshold

    # T30 hit 603,155 and T02 610,806 tokens under the old 600K hard stop.
    assert _WORKER_TASK_TOKEN_BUDGET > 610_806
    assert _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD == 8_000
    assert _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD == 120_000
    assert _WORKER_TOOL_OUTPUT_MAX_BYTES == 32_768
    # On a 1M window the soft compaction ceiling still binds well below the
    # 800K window-ratio threshold (which never fired in the real2 benchmark).
    ratio_only = compaction_threshold(
        1_000_000,
        trigger_ratio=0.80,
        reserved_context_size=75_000,
        soft_token_threshold=0,
    )
    assert ratio_only == 800_000
    bounded = compaction_threshold(
        1_000_000,
        trigger_ratio=0.80,
        reserved_context_size=75_000,
        soft_token_threshold=_WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD,
    )
    assert bounded == 120_000
    assert bounded < ratio_only


def test_worker_cost_defaults_disable_turn_end_compaction(tmp_path: Path) -> None:
    from kimi_cli.config import LoopControl
    from kimix.utils.config import _apply_worker_cost_defaults

    lc = LoopControl(non_interactive=True)
    _apply_worker_cost_defaults(lc, {})
    assert lc.async_compaction_enabled is False
    assert lc.tool_output_max_bytes == 32_768
    assert lc.prune_soft_token_threshold == 8_000
    assert lc.compaction_soft_token_threshold == 120_000
    assert lc.deferred_catalog_extensions_only is True
    assert lc.skill_catalog_include_builtin is False
    assert lc.convergence_gate_enabled is True
    assert lc.task_token_budget is None
    assert not lc.adaptive_reasoning_enabled
    assert lc.adaptive_reasoning_max_effort == "high"
    assert lc.exploration_nudge_steps == 0


def test_soft_warning_escalates_to_wrap_up_after_two_steps(tmp_path: Path) -> None:
    ledger, guard = _guard(tmp_path)
    ledger.record_usage(_usage(800), call_kind="main", model="m", turn_id="t1")
    first = guard.check("t1")
    assert first.kind == "soft"
    # One step without wrapping up: still ok (grace step).
    ledger.record_usage(_usage(20), call_kind="main", model="m", turn_id="t1")
    assert guard.check("t1").kind == "ok"
    # second step after the warning: wrap-up directive (does not stop the turn).
    ledger.record_usage(_usage(20), call_kind="main", model="m", turn_id="t1")
    wrap = guard.check("t1")
    assert wrap.kind == "wrap_up"
    assert BUDGET_WRAP_UP_MARKER in wrap.message
    assert "Stop all read-only exploration" in wrap.message


def test_non_interactive_hard_limit_grants_one_wrap_up_window(tmp_path: Path) -> None:
    ledger, guard = _guard(tmp_path)
    ledger.record_usage(_usage(1000), call_kind="main", model="m", turn_id="t1")
    grace = guard.check("t1")
    assert grace.kind == "wrap_up"
    assert BUDGET_WRAP_UP_MARKER in grace.message
    assert "wrap-up window" in grace.message.lower() or "wrap-up" in grace.message

    # Inside the grace window the run continues.
    ledger.record_usage(_usage(100), call_kind="main", model="m", turn_id="t1")
    assert guard.check("t1").kind == "ok"

    # Beyond 1 + 25% the run hard-stops for real.
    ledger.record_usage(_usage(300), call_kind="main", model="m", turn_id="t1")
    hard = guard.check("t1")
    assert hard.kind == "hard"
    assert BUDGET_EXHAUSTED_MARKER in hard.message


def test_grace_window_is_step_limited(tmp_path: Path) -> None:
    ledger, guard = _guard(tmp_path, _loop_control(budget_wrap_up_max_steps=2))
    ledger.record_usage(_usage(1000), call_kind="main", model="m", turn_id="t1")
    assert guard.check("t1").kind == "wrap_up"  # grace granted
    assert guard.check("t1").kind == "ok"  # step 1 in grace
    assert guard.check("t1").kind == "ok"  # step 2 in grace
    assert guard.check("t1").kind == "hard"  # step budget exhausted


def test_interactive_hard_stop_still_has_no_grace(tmp_path: Path) -> None:
    ledger, guard = _guard(tmp_path, _loop_control(non_interactive=False))
    ledger.record_usage(_usage(1100), call_kind="main", model="m", turn_id="t1")
    hard = guard.check("t1")
    assert hard.kind == "hard"
    assert "Resume with a higher budget" in hard.message


def test_non_interactive_hard_stop_message_omits_resume_hint() -> None:
    status = BudgetStatus(tokens_used=1100, token_budget=1000, ratio=1.1, token_ratio=1.1)
    message = format_hard_stop_message(status, non_interactive=True)
    assert message.startswith(BUDGET_EXHAUSTED_MARKER)
    assert "non-interactive" in message
    assert "/budget" not in message


# ── D2: fuzzy edit threshold / dedent rule / rollback ────────────────────────


def _replace_tool() -> Any:
    from kimi_cli.tools.file.edit import EditFile

    return object.__new__(EditFile)


def test_fuzzy_multiline_rejects_misaligned_indentation() -> None:
    """T02/T06 shape: same text, but the block's inner indentation differs."""
    tool = _replace_tool()
    content = (
        "def f(x):\n"
        "            elif re.is_number:\n"
        "                  re = re._to_mpmath(prec)\n"
        "              reprec = prec\n"
        "              if im == 0:\n"
        "                  im = None\n"
    )
    from kimi_cli.tools.file.replace import Edit

    old = (
        "              elif re.is_number:\n"
        "                  re = re._to_mpmath(prec)\n"
        "              reprec = prec\n"
        "              if im == 0:\n"
        "                  im = None"
    )
    assert tool._find_best_fuzzy_match(old, content) is None
    edited, count, _suggestion = tool._apply_edit(content, Edit(old=old, new="x"))
    assert count == 0
    assert edited == content


def test_fuzzy_multiline_uniform_indent_drift_is_still_accepted() -> None:
    tool = _replace_tool()
    content = "start\n  line A\n  line B\nend"
    from kimi_cli.tools.file.replace import Edit

    edited, count, suggestion = tool._apply_edit(
        content, Edit(old="line A\nline B", new="line X\nline Y", match_mode="fuzzy")
    )
    assert count == 1
    assert suggestion is not None and "fuzzy-matched" in suggestion
    assert edited == "start\nline X\nline Y\nend"


def test_fuzzy_single_line_threshold_raised_to_95() -> None:
    tool = _replace_tool()
    from kimi_cli.tools.file.replace import Edit

    # "helo world" vs "hello world" = 95.2% → still accepted.
    edited, count, _ = tool._apply_edit(
        "helo world\nnext line",
        Edit(old="hello world", new="hi universe", match_mode="fuzzy"),
    )
    assert count == 1 and edited == "hi universe\nnext line"

    # 90% similarity (the T30 case) is below the new cutoff → refused.
    assert (
        tool._find_best_fuzzy_match("abcdefghiX", "abcdefghij", cutoff=95.0) is None
    )
    edited2, count2, _ = tool._apply_edit(
        "abcdefghij\n", Edit(old="abcdefghiX", new="x", match_mode="fuzzy")
    )
    assert count2 == 0
    assert edited2 == "abcdefghij\n"


def test_fuzzy_ambiguous_tie_is_refused() -> None:
    tool = _replace_tool()
    assert tool._find_best_fuzzy_match("hello world", "hello world\nhello world") is None


def test_fuzzy_exact_multiline_still_matches() -> None:
    tool = _replace_tool()
    content = "line1\nline2\nline3\nline4"
    assert tool._find_best_fuzzy_match("line2\nline3", content) == ("line2\nline3", 100.0)


# ── D3: tool-output ceiling ──────────────────────────────────────────────────


def test_tool_output_ceiling_from_loop_control() -> None:
    from kimi_cli.soul.toolset import KimiToolset

    class _LLM:
        max_context_size = 1_048_576

    class _Runtime:
        def __init__(self, ceiling: int) -> None:
            self.llm = _LLM()
            self.session = None
            self.config = SimpleNamespace(
                loop_control=SimpleNamespace(tool_output_max_bytes=ceiling)
            )

    uncapped = KimiToolset(runtime=_Runtime(0))
    assert uncapped._get_max_output_bytes() == 2_097_152
    capped = KimiToolset(runtime=_Runtime(32_768))
    assert capped._get_max_output_bytes() == 32_768
    assert capped.estimate_tool_output_token_budget(1_048_576, 0) == 8_192


# ── D4: adaptive reasoning cap + nudges ──────────────────────────────────────


def test_adaptive_reasoning_effort_is_capped_by_max_effort() -> None:
    high = compute_reasoning_effort(complexity="complex", default_effort="medium")
    assert high.selected_effort == "high"
    capped = compute_reasoning_effort(
        complexity="complex", default_effort="medium", max_effort="medium"
    )
    assert capped.selected_effort == "medium"
    assert "capped" in capped.reason


def test_nudge_directive_texts() -> None:
    text = exploration_directive(8, 8)
    assert EXPLORATION_DIRECTIVE in text
    assert "edit/write" in text
    verify = verification_nudge_directive()
    assert VERIFY_NUDGE_DIRECTIVE in verify
    assert "verification command" in verify


async def test_kimisoul_injects_exploration_nudge_once() -> None:
    from kimi_cli.soul.kimisoul import KimiSoul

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
    assert len(soul._context.messages) == 1
    first_text = soul._context.messages[0].extract_text(" ")
    assert EXPLORATION_DIRECTIVE in first_text
    # Same streak again: the nudge is one-shot.
    assert await soul._maybe_inject_convergence_nudges() is False
    assert len(soul._context.messages) == 1
    # A fresh edit resets the streak → the nudge re-arms for a later stretch.
    soul._last_convergence_outcome = SimpleNamespace(
        exploration_streak=0, needs_verification=False, edited_here=True
    )
    assert await soul._maybe_inject_convergence_nudges() is False
    assert soul._exploration_nudge_fired is False


async def test_kimisoul_injects_verify_nudge_once_per_edit() -> None:
    from kimi_cli.soul.kimisoul import KimiSoul

    class _FakeContext:
        def __init__(self) -> None:
            self.messages: list[Message] = []

        async def append_message(self, message: Message) -> None:
            self.messages.append(message)

    soul = object.__new__(KimiSoul)
    soul._loop_control = SimpleNamespace(exploration_nudge_steps=8)
    soul._context = _FakeContext()
    soul._exploration_nudge_fired = False
    soul._verify_nudged_for_edit = False
    soul._last_convergence_outcome = SimpleNamespace(
        exploration_streak=0, needs_verification=True, edited_here=True
    )
    assert await soul._maybe_inject_convergence_nudges() is True
    assert VERIFY_NUDGE_DIRECTIVE in soul._context.messages[0].extract_text(" ")
    # Still unverified on the next step: no repeat.
    soul._last_convergence_outcome = SimpleNamespace(
        exploration_streak=0, needs_verification=True, edited_here=False
    )
    assert await soul._maybe_inject_convergence_nudges() is False
    # Verification ran → re-armed; a later unverified edit nudges again.
    soul._last_convergence_outcome = SimpleNamespace(
        exploration_streak=0, needs_verification=False, edited_here=False
    )
    assert await soul._maybe_inject_convergence_nudges() is False
    soul._last_convergence_outcome = SimpleNamespace(
        exploration_streak=0, needs_verification=True, edited_here=True
    )
    assert await soul._maybe_inject_convergence_nudges() is True
    assert len(soul._context.messages) == 2


# ── D5: shell source writes count as edits ───────────────────────────────────


def test_is_shell_source_write_patterns() -> None:
    assert is_shell_source_write("bash", "sed -i 's/a/b/' x.py")
    assert is_shell_source_write("bash", "cat > src/x.py <<'EOF'\nprint(1)\nEOF")
    assert is_shell_source_write(
        "bash", "python - <<'PY'\nfrom pathlib import Path\nPath('a.py').write_text(s)\nPY"
    )
    assert is_shell_source_write("bash", "tee src/a.js < input")
    assert not is_shell_source_write("bash", "pytest -q")
    assert not is_shell_source_write("bash", "grep -n 'write_text' src/a.py")
    assert not is_shell_source_write("bash", "python -c 'import sys; print(sys.version)'")
    assert not is_shell_source_write("read", "sed -i 's/a/b/' x.py")


def test_convergence_gate_tracks_exploration_and_shell_writes() -> None:
    gate = ConvergenceGate(enabled=True, max_redundant=2)

    # Three read-only steps before any edit → streak 3, no edit state.
    for i in range(3):
        results = [_result(f"r{i}", "contents")]
        outcome = gate.observe_step(
            _assistant(_call(f"r{i}", "read", {"file_path": "a.py"})), results
        )
        assert outcome.exploration_streak == i + 1
        assert outcome.needs_verification is False

    # A heredoc write through bash counts as an edit and carries the note.
    cmd = "python - <<'PY'\nfrom pathlib import Path\nPath('a.py').write_text('x = 1\\n')\nPY"
    results = [_result("w1", "ok")]
    outcome = gate.observe_step(_assistant(_call("w1", "bash", {"command": cmd})), results)
    assert outcome.shell_write is True
    assert outcome.edited_here is True
    assert outcome.exploration_streak == 0
    assert outcome.needs_verification is True
    assert "[shell-write]" in _output_text(results[0])
    assert gate.has_edited is True

    # A verification command after the edit clears needs_verification.
    results = [_result("v1", "exit_code: 0\noutput: 3 passed")]
    outcome = gate.observe_step(
        _assistant(_call("v1", "bash", {"command": "python -m pytest -q testing/x.py"})), results
    )
    assert outcome.needs_verification is False
    assert gate.is_clean is True


def test_convergence_gate_shell_write_requires_success() -> None:
    gate = ConvergenceGate(enabled=True, max_redundant=2)
    cmd = "sed -i 's/a/b/' x.py"
    results = [_result("w1", "sed: cannot read x.py", error=True)]
    outcome = gate.observe_step(_assistant(_call("w1", "bash", {"command": cmd})), results)
    assert outcome.shell_write is False
    assert outcome.edited_here is False


# ── D6: stream decoding + Windows Maven guidance ─────────────────────────────


def test_smart_stream_decoder_falls_back_to_local_codepage() -> None:
    from kimi_cli.tools.common import SmartStreamDecoder

    decoder = SmartStreamDecoder()
    decoder._fallback = "cp936"
    raw = "错误: 找不到或无法加载主类 org.codehaus.plexus.classworlds.launcher.Launcher".encode(
        "cp936"
    ) + b"\n"
    # Feed the bytes split inside a multi-byte character.
    text = decoder.decode(raw[:3]) + decoder.decode(raw[3:])
    assert "找不到或无法加载主类" in text
    assert "\ufffd" not in text

    # Pure UTF-8 still decodes as UTF-8.
    utf8 = "错误: utf-8 输出\n".encode("utf-8")
    assert decoder.decode(utf8) == "错误: utf-8 输出\n"

    # The final flush emits the unterminated remainder.
    tail = decoder.decode("残留".encode("cp936"), final=True)
    assert tail == "残留"


def test_worker_prompt_points_windows_at_mvn_cmd() -> None:
    text = (REPO_ROOT / "src" / "kimix" / "utils" / "system_prompt.py").read_text(
        encoding="utf-8"
    )
    assert "mvn.cmd" in text
    assert "classworlds" in text
    assert "No `.git` here" in text


# ── D7: recovery hints ───────────────────────────────────────────────────────


def test_recovery_hint_covers_classworlds_git_and_jest() -> None:
    from kimi_cli.tools.file.bash.preflight import suggest_recovery_hint

    cw = (
        "错误: 找不到或无法加载主类 "
        "org.codehaus.plexus.classworlds.launcher.Launcher\n"
        "Caused by: java.lang.ClassNotFoundException: "
        "org.codehaus.plexus.classworlds.launcher.Launcher\n"
    )
    hint = suggest_recovery_hint(cw, "mvn -o -B test")
    assert hint is not None and "mvn.cmd" in hint

    git_hint = suggest_recovery_hint("fatal: not a git repository (or any of the parent directories): .git", "git log")
    assert git_hint is not None and "no `.git` metadata" in git_hint

    jest_hint = suggest_recovery_hint(
        "No tests found, exiting with code 1", "node node_modules/jest/bin/jest.js"
    )
    assert jest_hint is not None and "test file path" in jest_hint

    module_hint = suggest_recovery_hint(
        "Cannot find module './foo' from 'tests/a.test.js'",
        "node node_modules/jest/bin/jest.js tests/a.test.js",
    )
    assert module_hint is not None and "jest" in module_hint.lower()

    assert suggest_recovery_hint("3 passed in 0.10s", "pytest -q") is None
