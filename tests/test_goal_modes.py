"""Unit tests for /goal (Option A + E) and /goal:strict (Option A + E + D + F)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, call

import orjson
import pytest

from kimi_cli.config import (
    cli_goal_mode,
    cli_goal_tier,
    current_goal_tier,
    goal_strict_enabled,
    verification_enabled,
)
from kimi_cli.soul import goal_verifier, kimisoul, specialist_review
from kimi_cli.soul.context_inspector import render_completion_report
from kimi_cli.soul.goal_verifier import (
    MAX_VERIFIER_ROUNDS,
    VerifierGap,
    VerifierResult,
)
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.task_plan import CompletionReport, build_completion_report
from kimi_cli.soul.verification_classifier import analyze_turn_verification
from kimi_cli.soul.verification_gate import (
    GOAL_REPORT_FILENAME,
    VerificationGate,
    _INTERNAL_USER_MARKERS,
)
from kimix.cli_impl import commands
from kimix.utils import prompting
from kosong.message import Message, TextPart, ToolCall

_COMPLEX_GOAL = "Harden auth security and write database migrations for the session table"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def goal_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    prompt_mock = Mock()
    session = SimpleNamespace()
    monkeypatch.setattr(commands, "prompt", prompt_mock)
    monkeypatch.setattr(commands, "get_default_session", lambda: session)
    return SimpleNamespace(prompt=prompt_mock, session=session)


def _check(
    *, passed: bool = True, command: str = "pytest -q", exit_code: int = 0
) -> dict[str, Any]:
    return {
        "command": command,
        "tool": "bash",
        "passed": passed,
        "exit_code": exit_code,
    }


def _user(text: str) -> Message:
    return Message(role="user", content=[TextPart(text=text)])


def _assistant_text(text: str) -> Message:
    return Message(role="assistant", content=[TextPart(text=text)])


def _assistant_call(
    tool_name: str, args: dict[str, Any], *, call_id: str = "c1"
) -> Message:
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
    if is_error:
        content = [
            TextPart(text="<system>ERROR: tool failed</system>"),
            TextPart(text=block),
        ]
    else:
        content = [
            TextPart(text="<system>success</system>"),
            TextPart(text=block),
        ]
    return Message(role="tool", content=content, tool_call_id=call_id)


def _exit_block(exit_code: int, output: str = "test output") -> str:
    return (
        "task_id: t1\n"
        "status: completed\n"
        f"exit_code: {exit_code}\n"
        "exit_code_meaning: null\n"
        "failure_hint: null\n"
        "output: |\n"
        f"  {output}\n"
        "output_truncated: false\n"
    )


def _todo(title: str, status: str = "pending") -> Any:
    return SimpleNamespace(title=title, status=status, children=[])


def _make_gate_soul(
    *,
    history: list[Message] | None = None,
    todos: list[Any] | None = None,
    session_dir: Path | None = None,
    work_dir: str | None = None,
    turn_id: str = "t1",
) -> Any:
    soul = MagicMock()
    soul._current_turn_id = turn_id
    soul._load_todo_states_for_reminder = MagicMock(return_value=todos or [])
    soul.context.history = history or []
    soul._blocker_report_injected = False
    soul.runtime.read_only = False
    soul.runtime.session.dir = session_dir
    soul.runtime.session.custom_config = {}
    soul.runtime.session.custom_data = {}
    soul.runtime.session.work_dir = work_dir
    soul.runtime.builtin_args.KIMI_WORK_DIR = work_dir
    soul._acceptance_criteria_store = None
    soul.agent.toolset.find = MagicMock(side_effect=Exception("no toolset"))
    return soul


def _make_prompt_session(
    report: dict[str, Any], *, session_dir: Path | None
) -> Any:
    soul = SimpleNamespace(_last_completion_report=report)
    inner_session = SimpleNamespace(dir=session_dir)
    return SimpleNamespace(
        _cli=SimpleNamespace(soul=soul, session=inner_session, _runtime=None),
        loop_stopped=False,
    )


# ---------------------------------------------------------------------------
# 1. CLI parsing & /txt batching (Option F)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["goal", "g"])
def test_goal_light_dispatch_is_backward_compatible(
    goal_env: Any, command: str
) -> None:
    queue = ["Make a change", "/end"]
    assert commands._cmd_goal(commands._split_command_input(f"/{command}"), queue) == (
        None,
        False,
    )
    assert queue == []
    goal_env.prompt.assert_called_once_with(
        prompt_str="Make a change",
        session=goal_env.session,
        format_output=True,
        goal=True,
    )
    assert "goal_strict" not in goal_env.prompt.call_args.kwargs


@pytest.mark.parametrize("command", ["goal:strict", "g:strict"])
def test_goal_strict_dispatch_sets_goal_strict(
    goal_env: Any, command: str
) -> None:
    queue = ["Harden the module", "/end"]
    assert commands._cmd_goal(commands._split_command_input(f"/{command}"), queue) == (
        None,
        False,
    )
    assert queue == []
    goal_env.prompt.assert_called_once_with(
        prompt_str="Harden the module",
        session=goal_env.session,
        format_output=True,
        goal=True,
        goal_strict=True,
    )


@pytest.mark.parametrize("command", ["goal:unknown", "g:unknown"])
def test_goal_unknown_mode_prints_error_and_discards_queued_block(
    goal_env: Any,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    queue = ["queued body", "/end", "/help"]
    assert commands._cmd_goal(commands._split_command_input(f"/{command}"), queue) == (
        None,
        False,
    )
    assert queue == ["/help"]
    goal_env.prompt.assert_not_called()
    output = capsys.readouterr().out
    assert "Unknown /goal mode" in output
    assert "unknown" in output
    assert "/goal:strict" in output


def test_txt_queues_and_dispatches_mixed_goal_modes(
    monkeypatch: pytest.MonkeyPatch, goal_env: Any
) -> None:
    lines = [
        "/goal",
        "goal one",
        "/g:strict",
        "strict one",
        "/goal:strict",
        "strict two",
        "/g",
        "goal two",
        "/help",
        "/end",
    ]
    monkeypatch.setattr(commands, "_input", lambda *_: lines.pop(0))

    queue: list[str] = []
    commands._cmd_txt(["txt"], queue)
    assert queue == [
        "/goal",
        "goal one",
        "/end",
        "/g:strict",
        "strict one",
        "/end",
        "/goal:strict",
        "strict two",
        "/end",
        "/g",
        "goal two",
        "/end",
        "/help",
    ]

    dispatched: list[str] = []
    while queue:
        chunk = queue.pop(0)
        assert chunk.startswith("/")
        task_split = commands._split_command_input(chunk)
        handler = commands._command_map.get(task_split[0], commands._cmd_unknown)
        assert handler is not commands._cmd_unknown
        dispatched.append(task_split[0])
        assert handler(task_split, queue) == (None, False)

    assert dispatched == ["goal", "g", "goal", "g", "help"]
    assert queue == []
    assert goal_env.prompt.call_args_list == [
        call(
            prompt_str="goal one",
            session=goal_env.session,
            format_output=True,
            goal=True,
        ),
        call(
            prompt_str="strict one",
            session=goal_env.session,
            format_output=True,
            goal=True,
            goal_strict=True,
        ),
        call(
            prompt_str="strict two",
            session=goal_env.session,
            format_output=True,
            goal=True,
            goal_strict=True,
        ),
        call(
            prompt_str="goal two",
            session=goal_env.session,
            format_output=True,
            goal=True,
        ),
    ]


def test_goal_light_prints_task_profile_warning_for_complex_prompt(
    monkeypatch: pytest.MonkeyPatch, goal_env: Any
) -> None:
    warnings: list[str] = []
    infos: list[str] = []
    monkeypatch.setattr(
        commands, "print_warning", lambda text, *a, **k: warnings.append(text)
    )
    monkeypatch.setattr(
        commands, "print_info", lambda text, *a, **k: infos.append(text)
    )

    queue = [_COMPLEX_GOAL, "/end"]
    assert commands._cmd_goal(["goal"], queue) == (None, False)
    assert len(warnings) == 1
    assert "/goal:strict" in warnings[0]
    assert "/supervisor" in warnings[0]
    assert infos == []
    goal_env.prompt.assert_called_once()


def test_goal_strict_prints_task_profile_info_for_complex_prompt(
    monkeypatch: pytest.MonkeyPatch, goal_env: Any
) -> None:
    warnings: list[str] = []
    infos: list[str] = []
    monkeypatch.setattr(
        commands, "print_warning", lambda text, *a, **k: warnings.append(text)
    )
    monkeypatch.setattr(
        commands, "print_info", lambda text, *a, **k: infos.append(text)
    )

    queue = [_COMPLEX_GOAL, "/end"]
    assert commands._cmd_goal(["goal", "strict"], queue) == (None, False)
    assert warnings == []
    assert len(infos) == 1
    assert "/supervisor" in infos[0]
    assert "/goal:strict" not in infos[0]
    assert goal_env.prompt.call_args.kwargs["goal_strict"] is True


def test_goal_simple_prompt_prints_no_task_profile_advisory(
    monkeypatch: pytest.MonkeyPatch, goal_env: Any
) -> None:
    warnings: list[str] = []
    infos: list[str] = []
    monkeypatch.setattr(
        commands, "print_warning", lambda text, *a, **k: warnings.append(text)
    )
    monkeypatch.setattr(
        commands, "print_info", lambda text, *a, **k: infos.append(text)
    )

    queue = ["Fix typo in README", "/end"]
    assert commands._cmd_goal(["goal"], queue) == (None, False)
    assert warnings == []
    assert infos == []


# ---------------------------------------------------------------------------
# 2. ContextVar isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("goal", "goal_strict", "expected_mode", "expected_tier"),
    [
        (True, False, True, "light"),
        (True, True, True, "strict"),
        (False, False, False, None),
    ],
)
async def test_prompt_async_sets_and_resets_goal_contextvars(
    monkeypatch: pytest.MonkeyPatch,
    goal: bool,
    goal_strict: bool,
    expected_mode: bool,
    expected_tier: str | None,
) -> None:
    observed: dict[str, Any] = {}

    async def fake_run(session: Any, prompt_str: str, *args: Any, **kwargs: Any) -> bool:
        observed["state"] = (
            cli_goal_mode.get(),
            cli_goal_tier.get(),
            current_goal_tier(),
            goal_strict_enabled(),
            verification_enabled(True),
        )
        return True

    async def noop_clear(session: Any) -> None:
        return None

    monkeypatch.setattr(prompting, "_run_single_prompt", fake_run)
    monkeypatch.setattr(prompting, "_clear_session_todos", noop_clear)
    monkeypatch.setattr(prompting.base._stream, "print_word", lambda *a, **k: None)

    assert cli_goal_mode.get() is None
    assert cli_goal_tier.get() is None

    session = SimpleNamespace(_cli=None)
    await prompting.prompt_async(
        "prompt", session=session, goal=goal, goal_strict=goal_strict
    )

    assert observed["state"] == (
        expected_mode,
        expected_tier,
        expected_tier,
        expected_tier == "strict",
        expected_mode,
    )
    assert cli_goal_mode.get() is None
    assert cli_goal_tier.get() is None
    assert current_goal_tier() is None
    assert goal_strict_enabled() is False


@pytest.mark.asyncio
async def test_cancelled_strict_goal_does_not_leak_goal_contextvars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    finished = asyncio.Event()
    observed: dict[str, tuple[Any, ...]] = {}

    def snapshot(configured: bool) -> tuple[Any, ...]:
        return (
            cli_goal_mode.get(),
            cli_goal_tier.get(),
            goal_strict_enabled(),
            verification_enabled(configured),
        )

    async def fake_run(session: Any, prompt_str: str, *args: Any, **kwargs: Any) -> bool:
        if prompt_str == "strict-goal":
            observed["strict_start"] = snapshot(False)
            started.set()
            await finished.wait()
            observed["strict_cancelled"] = snapshot(False)
            raise asyncio.CancelledError
        await started.wait()
        observed["regular"] = snapshot(True)
        finished.set()
        return True

    monkeypatch.setattr(prompting, "_run_single_prompt", fake_run)
    monkeypatch.setattr(prompting.base._stream, "print_word", lambda *a, **k: None)

    async def run_goal() -> None:
        with pytest.raises(asyncio.CancelledError):
            await prompting.prompt_async(
                "strict-goal",
                session=SimpleNamespace(_cli=None),
                goal=True,
                goal_strict=True,
            )
        assert cli_goal_mode.get() is None
        assert cli_goal_tier.get() is None

    await asyncio.wait_for(
        asyncio.gather(
            run_goal(),
            prompting.prompt_async("regular", session=SimpleNamespace(_cli=None)),
        ),
        timeout=5,
    )

    expected_strict = (True, "strict", True, True)
    expected_regular = (False, None, False, False)
    assert observed["strict_start"] == expected_strict
    assert observed["strict_cancelled"] == expected_strict
    assert observed["regular"] == expected_regular
    assert cli_goal_mode.get() is None
    assert cli_goal_tier.get() is None


# ---------------------------------------------------------------------------
# 3. Option A honesty & todo preservation
# ---------------------------------------------------------------------------


def test_completion_report_verified_with_passing_check() -> None:
    report = CompletionReport(verification_commands=[_check()])
    assert report.resolved_status == "VERIFIED"
    assert report.verified_success is True


def test_completion_report_unverified_without_evidence() -> None:
    report = CompletionReport()
    assert report.resolved_status == "UNVERIFIED"
    assert report.verified_success is False


def test_completion_report_failed_on_blocker() -> None:
    report = CompletionReport(
        blocker_report={"blocker_type": "missing_dependency"},
        verification_commands=[_check()],
    )
    assert report.resolved_status == "FAILED"
    assert report.verified_success is False


def test_completion_report_failed_on_failed_criterion() -> None:
    report = CompletionReport(
        criteria=[{"id": "AC-1", "status": "failed", "text": "must pass"}],
        verification_commands=[_check()],
    )
    assert report.resolved_status == "FAILED"
    assert report.verified_success is False


def test_completion_report_high_guard_finding_is_unverified() -> None:
    high = CompletionReport(
        verification_commands=[_check()],
        guard_findings=[
            {
                "severity": "high",
                "kind": "unverified_pass_claim",
                "message": "claimed tests passed",
            }
        ],
    )
    assert high.resolved_status == "UNVERIFIED"
    assert high.verified_success is False

    medium = CompletionReport(
        verification_commands=[_check()],
        guard_findings=[
            {"severity": "medium", "kind": "missing_file_reference", "message": "x"}
        ],
    )
    assert medium.resolved_status == "VERIFIED"


def test_completion_report_gate_exhausted_is_unverified() -> None:
    report = CompletionReport(
        verification_commands=[_check()],
        gate_exhausted=True,
    )
    assert report.resolved_status == "UNVERIFIED"
    assert report.verified_success is False


def test_completion_report_verifier_pass_without_edits_is_verified() -> None:
    direct = CompletionReport(verifier_result={"verdict": "PASS", "summary": "ok"})
    assert direct.resolved_status == "VERIFIED"
    assert direct.verified_success is True

    built = build_completion_report(
        turn_id="t1", verifier_result={"verdict": "PASS", "summary": "ok"}
    )
    assert built.resolved_status == "VERIFIED"
    assert built.status == "VERIFIED"

    needs_fix = CompletionReport(
        verification_commands=[_check()],
        verifier_result={"verdict": "NEEDS_FIX", "summary": "gap"},
    )
    assert needs_fix.resolved_status == "UNVERIFIED"


def test_completion_report_explicit_status_override_wins() -> None:
    report = CompletionReport(
        status="FAILED", verification_commands=[_check()]
    )
    assert report.resolved_status == "FAILED"
    assert report.verified_success is False


def test_completion_report_superseded_failure_then_passing_rerun_is_verified() -> None:
    history = [
        _user("fix the test"),
        _assistant_call(
            "edit", {"path": "a.py", "old_string": "a", "new_string": "b"}, call_id="e1"
        ),
        _tool_result("e1"),
        _assistant_call(
            "bash", {"command": "pytest tests -q"}, call_id="p1"
        ),
        _tool_result("p1", _exit_block(1, "1 failed"), is_error=True),
        _assistant_call(
            "bash", {"command": "pytest tests -q"}, call_id="p2"
        ),
        _tool_result("p2", _exit_block(0, "1 passed")),
    ]
    analysis = analyze_turn_verification(history)
    assert analysis.failing_verifications
    assert analysis.active_failing_verifications == []

    report = build_completion_report(turn_id="t1", analysis=analysis)
    assert report.resolved_status == "VERIFIED"
    assert report.verified_success is True
    assert report.status == "VERIFIED"
    assert not any(
        risk.startswith("verification failed:") for risk in report.unverified_risks
    )
    assert any(check.get("passed") for check in report.verification_commands)


@pytest.mark.asyncio
async def test_prompt_async_goal_verified_clears_todos_and_prints_verified(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = CompletionReport(turn_id="t1", verification_commands=[_check()]).to_dict()
    assert report["status"] == "VERIFIED"
    session = _make_prompt_session(report, session_dir=tmp_path)

    cleared: list[Any] = []

    async def fake_clear(target: Any) -> None:
        cleared.append(target)

    async def fake_run(*args: Any, **kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(prompting, "_run_single_prompt", fake_run)
    monkeypatch.setattr(prompting, "_clear_session_todos", fake_clear)

    await prompting.prompt_async("finish the task", session=session, goal=True)

    output = capsys.readouterr().out
    assert "VERIFIED" in output
    assert "Goal completion report — VERIFIED" in output
    assert cleared == [session]
    stored = prompting.get_last_goal_report(session)
    assert stored is not None
    assert stored["status"] == "VERIFIED"
    persisted_path = tmp_path / GOAL_REPORT_FILENAME
    assert persisted_path.is_file()
    assert persisted_path.name == "last_goal_report.json"
    persisted = orjson.loads(persisted_path.read_bytes())
    assert persisted["status"] == "VERIFIED"


@pytest.mark.asyncio
async def test_prompt_async_goal_unverified_preserves_todos_and_persists_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = build_completion_report(
        turn_id="t1",
        gate_exhausted=True,
        unfinished_todos=["[in_progress] finish tests"],
    ).to_dict()
    assert report["status"] == "UNVERIFIED"
    session = _make_prompt_session(report, session_dir=tmp_path)

    cleared: list[Any] = []

    async def fake_clear(target: Any) -> None:
        cleared.append(target)

    async def fake_run(*args: Any, **kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(prompting, "_run_single_prompt", fake_run)
    monkeypatch.setattr(prompting, "_clear_session_todos", fake_clear)

    await prompting.prompt_async("goal that did not verify", session=session, goal=True)

    output = capsys.readouterr().out
    assert "未通过验收门禁" in output
    assert "unfinished todos were preserved" in output
    assert cleared == []

    stored = prompting.get_last_goal_report(session)
    assert stored is not None
    assert stored["status"] == "UNVERIFIED"
    assert stored["verified_success"] is False
    assert stored["gate_exhausted"] is True
    assert stored["unfinished_todos"] == ["[in_progress] finish tests"]

    persisted_path = tmp_path / GOAL_REPORT_FILENAME
    assert persisted_path.is_file()
    persisted = orjson.loads(persisted_path.read_bytes())
    assert persisted["status"] == "UNVERIFIED"
    assert persisted["gate_exhausted"] is True
    assert persisted["unfinished_todos"] == ["[in_progress] finish tests"]
    assert cleared == []


@pytest.mark.asyncio
async def test_prompt_async_goal_failed_run_marks_failed_and_preserves_todos(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = CompletionReport(turn_id="t1", verification_commands=[_check()]).to_dict()
    assert report["status"] == "VERIFIED"
    session = _make_prompt_session(report, session_dir=tmp_path)

    cleared: list[Any] = []

    async def fake_clear(target: Any) -> None:
        cleared.append(target)

    async def fake_run(*args: Any, **kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(prompting, "_run_single_prompt", fake_run)
    monkeypatch.setattr(prompting, "_clear_session_todos", fake_clear)

    await prompting.prompt_async("goal that fails", session=session, goal=True)

    output = capsys.readouterr().out
    assert "FAILED" in output
    assert cleared == []

    stored = prompting.get_last_goal_report(session)
    assert stored is not None
    assert stored["status"] == "FAILED"
    assert stored["verified_success"] is False
    assert "turn failed" in stored["unverified_risks"]

    persisted_path = tmp_path / GOAL_REPORT_FILENAME
    assert persisted_path.is_file()
    persisted = orjson.loads(persisted_path.read_bytes())
    assert persisted["status"] == "FAILED"
    assert "turn failed" in persisted["unverified_risks"]
    assert cleared == []


@pytest.mark.parametrize("status", ["VERIFIED", "UNVERIFIED", "FAILED"])
def test_render_completion_report_status_badge(status: str) -> None:
    text = render_completion_report({"status": status})
    assert f"Completion Report [{status}]" in text


def test_render_completion_report_renders_all_goal_sections() -> None:
    report = {
        "status": "UNVERIFIED",
        "goal_mode": "strict",
        "turn_id": "t1",
        "gate_exhausted": True,
        "unfinished_todos": ["[pending] write tests"],
        "guard_findings": [
            {
                "severity": "high",
                "kind": "unverified_pass_claim",
                "message": "claimed tests passed",
            }
        ],
        "verifier_result": {
            "verdict": "NEEDS_FIX",
            "summary": "gap found",
            "gaps": [
                {"issue": "missing null check", "path": "src/a.py", "line": 12}
            ],
            "unverified_citations": 2,
        },
        "recommended_mode": "supervisor",
        "criteria": [],
        "criteria_summary": {"total": 0},
        "changed_files": [],
        "verification_commands": [],
        "unverified_risks": ["verifier verdict: NEEDS_FIX"],
        "pre_existing_failures": [],
    }
    text = render_completion_report(report)
    assert "Completion Report [UNVERIFIED] (goal:strict)" in text
    assert "Verification gate exhausted" in text
    assert "### Unfinished todos" in text
    assert "- [pending] write tests" in text
    assert "### Anti-hallucination / diff guards" in text
    assert "[high] unverified_pass_claim: claimed tests passed" in text
    assert "### Independent verifier" in text
    assert "Verdict: **NEEDS_FIX**" in text
    assert "Summary: gap found" in text
    assert "missing null check (src/a.py:12)" in text
    assert "Unverified citations: 2" in text
    assert "Recommended mode: `/supervisor`" in text


# ---------------------------------------------------------------------------
# 4. Option A + E in VerificationGate.check()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gate_goal_mode_nudges_high_severity_unverified_pass_claim() -> None:
    gate = VerificationGate(max_nudges=2)
    soul = _make_gate_soul(
        history=[_user("do something"), _assistant_text("All tests pass!")]
    )
    with cli_goal_mode.set(True):
        msg = await gate.check(soul)

    assert msg is not None
    assert "unverified_pass_claim" in msg
    assert "All tests pass" in msg
    assert "nudge 1/2" in msg
    report = gate.last_completion_report
    assert report is not None
    assert any(
        finding.get("kind") == "unverified_pass_claim"
        for finding in report.guard_findings
    )
    assert report.resolved_status == "UNVERIFIED"


@pytest.mark.asyncio
async def test_gate_non_goal_mode_ignores_unverified_pass_claim() -> None:
    history = [_user("do something"), _assistant_text("All tests pass!")]
    with cli_goal_mode.set(False):
        gate = VerificationGate(max_nudges=2)
        soul = _make_gate_soul(history=list(history))
        assert await gate.check(soul) is None
        report = gate.last_completion_report
        assert report is not None
        assert report.guard_findings == []
        assert gate.exhausted is False

    # Outside any goal scope the ContextVar default is None, also non-goal.
    gate_default = VerificationGate(max_nudges=2)
    soul_default = _make_gate_soul(history=list(history))
    assert await gate_default.check(soul_default) is None
    assert gate_default.last_completion_report is not None
    assert gate_default.last_completion_report.guard_findings == []


@pytest.mark.asyncio
async def test_gate_exhaustion_sets_flags_updates_report_and_persists(
    tmp_path: Path,
) -> None:
    gate = VerificationGate(max_nudges=1)
    soul = _make_gate_soul(
        history=[_user("do the thing")],
        todos=[_todo("task A", "pending")],
        session_dir=tmp_path,
    )
    with cli_goal_mode.set(True):
        first = await gate.check(soul)
        assert first is not None
        assert "Unfinished todo items remain" in first
        assert gate.exhausted is False
        assert gate._nudges == 1

        second = await gate.check(soul)

    assert second is None
    assert gate.exhausted is True
    assert soul._verification_gate_exhausted is True

    report = gate.last_completion_report
    assert report is not None
    data = report.to_dict()
    assert data["gate_exhausted"] is True
    assert data["status"] == "UNVERIFIED"
    assert data["verified_success"] is False
    assert data["unfinished_todos"] == ["[pending] task A"]
    assert "unfinished todo: [pending] task A" in data["unverified_risks"]

    soul_report = soul._last_completion_report
    assert soul_report["gate_exhausted"] is True
    assert soul_report["status"] == "UNVERIFIED"

    persisted_path = tmp_path / GOAL_REPORT_FILENAME
    assert persisted_path.is_file()
    assert persisted_path.name == "last_goal_report.json"
    persisted = orjson.loads(persisted_path.read_bytes())
    assert persisted["gate_exhausted"] is True
    assert persisted["status"] == "UNVERIFIED"
    assert persisted["unfinished_todos"] == ["[pending] task A"]


@pytest.mark.asyncio
async def test_gate_exhaustion_with_active_failure_reports_failed(
    tmp_path: Path,
) -> None:
    history = [
        _user("fix the failing test"),
        _assistant_call(
            "edit", {"path": "a.py", "old_string": "a", "new_string": "b"}, call_id="e1"
        ),
        _tool_result("e1"),
        _assistant_call("bash", {"command": "pytest tests -q"}, call_id="p1"),
        _tool_result("p1", _exit_block(1, "1 failed"), is_error=True),
    ]
    gate = VerificationGate(max_nudges=1)
    soul = _make_gate_soul(history=history, session_dir=tmp_path)
    with cli_goal_mode.set(True):
        first = await gate.check(soul)
        assert first is not None
        assert "Verification failed" in first
        second = await gate.check(soul)

    assert second is None
    assert gate.exhausted is True
    assert soul._verification_gate_exhausted is True

    report = gate.last_completion_report
    assert report is not None
    data = report.to_dict()
    assert data["gate_exhausted"] is True
    assert data["status"] == "FAILED"
    assert data["verified_success"] is False
    assert any(
        risk.startswith("verification failed:") for risk in data["unverified_risks"]
    )

    persisted = orjson.loads((tmp_path / GOAL_REPORT_FILENAME).read_bytes())
    assert persisted["status"] == "FAILED"
    assert persisted["gate_exhausted"] is True


@pytest.mark.asyncio
async def test_goal_verifier_marker_is_internal_and_does_not_reset_nudge_budget(
    tmp_path: Path,
) -> None:
    assert "[goal-verifier]" in _INTERNAL_USER_MARKERS

    history = [_user("do the task")]
    gate = VerificationGate(max_nudges=1)
    soul = _make_gate_soul(
        history=history,
        todos=[_todo("task A", "pending")],
        session_dir=tmp_path,
    )
    with cli_goal_mode.set(True):
        first = await gate.check(soul)
        assert first is not None
        assert gate._nudges == 1

        history.append(
            _user(
                "[goal-verifier] Independent verification round 1/2 "
                "— verdict: NEEDS_FIX"
            )
        )
        second = await gate.check(soul)

    assert second is None
    assert gate._nudges == 1
    assert gate.exhausted is True
    assert soul._verification_gate_exhausted is True


# ---------------------------------------------------------------------------
# 5. Option D in KimiSoul._maybe_goal_verifier_gate()
# ---------------------------------------------------------------------------


def _base_report(**overrides: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
        "turn_id": "t1",
        "status": "UNVERIFIED",
        "goal_mode": "strict",
        "verification_commands": [_check()],
        "unverified_risks": [],
        "pre_existing_failures": [],
        "criteria": [],
        "criteria_summary": {"total": 0},
        "changed_files": [],
        "gate_exhausted": False,
        "unfinished_todos": [],
        "guard_findings": [],
        "recommended_mode": "",
    }
    report.update(overrides)
    return report


def _make_strict_soul(
    *,
    report: dict[str, Any] | None = None,
    history: list[Message] | None = None,
    work_dir: str | None = None,
    session_dir: Path | None = None,
    goal_text: str = "Fix the bug in a.py",
) -> Any:
    soul = object.__new__(KimiSoul)
    soul._runtime = SimpleNamespace(
        read_only=False,
        builtin_args=SimpleNamespace(KIMI_WORK_DIR=work_dir),
        session=SimpleNamespace(work_dir=work_dir, dir=session_dir),
    )
    soul._current_turn_user_text = goal_text
    soul._last_completion_report = dict(report) if report is not None else {}
    soul._last_goal_mode = "strict"
    soul._last_verifier_result = None
    soul._last_guard_findings = []
    soul._last_verification_evidence = {
        "has_code_edits": False,
        "verified": False,
        "edited_paths": [],
        "passing_checks": [],
        "failing_checks": [],
    }
    soul._verification_gate_exhausted = False
    soul._goal_verifier_rounds = 0
    soul._verification_gate = None
    soul._context = SimpleNamespace(history=history or [])
    return soul


@pytest.mark.asyncio
async def test_goal_verifier_gate_skips_when_strict_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []

    async def fake_verifier(*args: Any, **kwargs: Any) -> VerifierResult:
        calls.append(1)
        raise AssertionError("verifier must not run when strict mode is disabled")

    initial_report = _base_report()
    soul = _make_strict_soul(report=initial_report)
    monkeypatch.setattr(kimisoul, "goal_strict_enabled", lambda: False)
    monkeypatch.setattr(goal_verifier, "run_readonly_goal_verifier", fake_verifier)

    assert await soul._maybe_goal_verifier_gate() is None
    assert calls == []
    assert soul._goal_verifier_rounds == 0
    assert soul._last_verifier_result is None
    assert soul._last_completion_report == initial_report


@pytest.mark.asyncio
async def test_goal_verifier_gate_pass_marks_report_verified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_verifier(goal_text: str, **kwargs: Any) -> VerifierResult:
        calls.append((goal_text, kwargs))
        return VerifierResult(verdict="PASS", summary="goal satisfied")

    soul = _make_strict_soul(report=_base_report(), session_dir=tmp_path)
    monkeypatch.setattr(kimisoul, "goal_strict_enabled", lambda: True)
    monkeypatch.setattr(goal_verifier, "run_readonly_goal_verifier", fake_verifier)

    assert await soul._maybe_goal_verifier_gate() is None
    assert len(calls) == 1
    assert calls[0][0] == "Fix the bug in a.py"

    report = soul._last_completion_report
    assert report["status"] == "VERIFIED"
    assert report["verified_success"] is True
    assert report["goal_mode"] == "strict"
    assert report["verifier_result"]["verdict"] == "PASS"
    assert report["verifier_result"]["summary"] == "goal satisfied"

    persisted = orjson.loads((tmp_path / GOAL_REPORT_FILENAME).read_bytes())
    assert persisted["status"] == "VERIFIED"
    assert persisted["verifier_result"]["verdict"] == "PASS"


@pytest.mark.asyncio
async def test_goal_verifier_gate_pass_does_not_hide_existing_risk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_verifier(goal_text: str, **kwargs: Any) -> VerifierResult:
        return VerifierResult(verdict="PASS", summary="goal satisfied")

    soul = _make_strict_soul(
        report=_base_report(unverified_risks=["guard [missing_file_reference]: x"])
    )
    monkeypatch.setattr(kimisoul, "goal_strict_enabled", lambda: True)
    monkeypatch.setattr(goal_verifier, "run_readonly_goal_verifier", fake_verifier)

    assert await soul._maybe_goal_verifier_gate() is None
    report = soul._last_completion_report
    assert report["status"] == "UNVERIFIED"
    assert report["verified_success"] is False
    assert report["verifier_result"]["verdict"] == "PASS"


@pytest.mark.asyncio
async def test_goal_verifier_gate_needs_fix_rounds_and_honest_exhaustion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_verifier(goal_text: str, **kwargs: Any) -> VerifierResult:
        calls.append(kwargs)
        return VerifierResult(
            verdict="NEEDS_FIX",
            summary="Missing null check",
            gaps=[
                VerifierGap(
                    issue="Add null guard",
                    path="src/a.py",
                    line=12,
                    requirement="handle null input",
                    suggested_fix="Add an early guard",
                    citation_verified=True,
                )
            ],
        )

    soul = _make_strict_soul(report=_base_report(), session_dir=tmp_path)
    monkeypatch.setattr(kimisoul, "goal_strict_enabled", lambda: True)
    monkeypatch.setattr(goal_verifier, "run_readonly_goal_verifier", fake_verifier)

    first = await soul._maybe_goal_verifier_gate()
    assert first is not None
    assert first.startswith("[goal-verifier]")
    assert "round 1/2" in first
    assert "NEEDS_FIX" in first
    assert "src/a.py:12" in first
    assert "Add null guard" in first
    assert soul._goal_verifier_rounds == 1
    assert soul._last_verifier_result is not None
    assert soul._last_verifier_result["verdict"] == "NEEDS_FIX"
    assert soul._last_verifier_result["rounds_used"] == 1
    report1 = soul._last_completion_report
    assert report1["status"] == "UNVERIFIED"
    assert report1["verified_success"] is False
    assert "verifier verdict: NEEDS_FIX" in report1["unverified_risks"]
    assert report1["verifier_result"]["verdict"] == "NEEDS_FIX"

    second = await soul._maybe_goal_verifier_gate()
    assert second is None
    assert soul._goal_verifier_rounds == MAX_VERIFIER_ROUNDS == 2
    assert len(calls) == 2
    assert soul._last_verifier_result["rounds_used"] == 2
    report2 = soul._last_completion_report
    assert report2["status"] == "UNVERIFIED"
    assert report2["verified_success"] is False
    assert "verifier verdict: NEEDS_FIX" in report2["unverified_risks"]
    assert report2["verifier_result"]["verdict"] == "NEEDS_FIX"

    persisted = orjson.loads((tmp_path / GOAL_REPORT_FILENAME).read_bytes())
    assert persisted["status"] == "UNVERIFIED"

    # A third call is a no-op once the verifier budget is spent.
    assert await soul._maybe_goal_verifier_gate() is None
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_goal_verifier_gate_needs_fix_all_citations_unverified_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Any] = []

    async def fake_verifier(goal_text: str, **kwargs: Any) -> VerifierResult:
        calls.append(1)
        return VerifierResult(
            verdict="NEEDS_FIX",
            summary="Hallucinated issues",
            gaps=[
                VerifierGap(
                    issue="ghost one",
                    path="missing/one.py",
                    line=4,
                    citation_verified=False,
                    citation_note="file not found in workspace",
                ),
                VerifierGap(
                    issue="ghost two",
                    path="missing/two.py",
                    line=9,
                    citation_verified=False,
                    citation_note="file not found in workspace",
                ),
            ],
            unverified_citations=2,
        )

    soul = _make_strict_soul(report=_base_report())
    monkeypatch.setattr(kimisoul, "goal_strict_enabled", lambda: True)
    monkeypatch.setattr(goal_verifier, "run_readonly_goal_verifier", fake_verifier)

    assert await soul._maybe_goal_verifier_gate() is None
    assert len(calls) == 1
    assert soul._goal_verifier_rounds == 1
    assert soul._last_verifier_result is not None
    assert soul._last_verifier_result["verdict"] == "NEEDS_FIX"
    assert soul._last_verifier_result["unverified_citations"] == 2
    report = soul._last_completion_report
    assert report["status"] == "UNVERIFIED"
    assert report["verified_success"] is False
    assert report["verifier_result"]["verdict"] == "NEEDS_FIX"
    assert report["verifier_result"]["unverified_citations"] == 2


@pytest.mark.asyncio
async def test_goal_verifier_gate_non_code_turn_passes_final_answer_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_verifier(goal_text: str, **kwargs: Any) -> VerifierResult:
        calls.append(kwargs)
        return VerifierResult(verdict="PASS", summary="ok")

    history = [
        _user("Explain the architecture"),
        _assistant_text("The architecture uses a fiber scheduler."),
    ]
    soul = _make_strict_soul(
        report=_base_report(),
        history=history,
        goal_text="Explain the architecture",
    )
    monkeypatch.setattr(kimisoul, "goal_strict_enabled", lambda: True)
    monkeypatch.setattr(goal_verifier, "run_readonly_goal_verifier", fake_verifier)

    assert await soul._maybe_goal_verifier_gate() is None
    assert len(calls) == 1
    assert calls[0]["changed_files"] == []
    assert calls[0]["git_diff"] == ""
    assert calls[0]["work_dir"] is None
    assert calls[0]["final_answer_claims"] == "The architecture uses a fiber scheduler."


@pytest.mark.asyncio
async def test_goal_verifier_gate_code_turn_with_diff_omits_final_answer_claims(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    async def fake_verifier(goal_text: str, **kwargs: Any) -> VerifierResult:
        calls.append(kwargs)
        return VerifierResult(verdict="PASS", summary="ok")

    def fake_collect(work_dir: Any) -> tuple[list[str], dict[str, str]]:
        return ["src/a.py"], {"src/a.py": "@@ -1 +1 @@\n-old\n+new\n"}

    history = [
        _user("Fix the bug"),
        _assistant_text("I fixed it; all tests pass."),
    ]
    soul = _make_strict_soul(
        report=_base_report(),
        history=history,
        work_dir=str(tmp_path),
        goal_text="Fix the bug in src/a.py",
    )
    monkeypatch.setattr(kimisoul, "goal_strict_enabled", lambda: True)
    monkeypatch.setattr(goal_verifier, "run_readonly_goal_verifier", fake_verifier)
    monkeypatch.setattr(specialist_review, "collect_git_review_inputs", fake_collect)

    assert await soul._maybe_goal_verifier_gate() is None
    assert len(calls) == 1
    assert calls[0]["changed_files"] == ["src/a.py"]
    assert "### src/a.py" in calls[0]["git_diff"]
    assert "+new" in calls[0]["git_diff"]
    assert calls[0]["work_dir"] == str(tmp_path)
    assert calls[0]["final_answer_claims"] == ""
