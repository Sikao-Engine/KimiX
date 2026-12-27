"""Phase 4 Part B tests: task planning, acceptance criteria, todo linkage,
/plan resume and VerificationGate completion reports."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import orjson
import pytest
from kosong.chat_provider import TokenUsage
from kosong.message import Message, TextPart, ToolCall
from pydantic import ValidationError

from kimi_cli.session_state import (
    SessionState,
    TodoItemState,
    load_session_state,
    save_session_state,
)
from kimi_cli.soul.task_plan import (
    AcceptanceCriteriaStore,
    build_completion_report,
    classify_task_profile,
    clear_plan_resume_state,
    load_plan_resume_state,
    save_plan_resume_state,
)
from kimi_cli.soul.token_ledger import TaskTokenLedger
from kimi_cli.soul.verification_gate import VerificationGate
from kimi_cli.tools.todo import Params, Todo, TodoList


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _todo(title: str, status: str) -> Any:
    return SimpleNamespace(title=title, status=status, children=[])


def _make_soul(
    *,
    turn_id: str = "t1",
    todos: list[Any] | None = None,
    history: list[Message] | None = None,
    session_dir: Path | None = None,
    work_dir: Path | None = None,
    store: AcceptanceCriteriaStore | None = None,
    ledger: Any | None = None,
) -> Any:
    soul = MagicMock()
    soul._current_turn_id = turn_id
    soul._load_todo_states_for_reminder = MagicMock(return_value=todos or [])
    soul.context.history = history or []
    soul.runtime.read_only = False
    soul.runtime.session.custom_config = {}
    soul.runtime.session.dir = session_dir
    soul.runtime.session.work_dir = work_dir
    soul.runtime.builtin_args.KIMI_WORK_DIR = work_dir
    if store is not None:
        soul._acceptance_criteria_store = store
    if ledger is not None:
        soul._token_ledger = ledger
    soul._last_blocker_report = None
    return soul


def _user(text: str) -> Message:
    return Message(role="user", content=[TextPart(text=text)])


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
        "output: |\n"
        f"  {output}\n"
    )


def _make_work_dir(tmp_path: Path) -> Path:
    work_dir = tmp_path / "work"
    (work_dir / "pkg").mkdir(parents=True)
    (work_dir / "tests").mkdir(parents=True)
    (work_dir / ".kimix").mkdir(parents=True)
    (work_dir / "pkg" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8"
    )
    (work_dir / "tests" / "test_calc.py").write_text(
        "from pkg.calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    (work_dir / ".kimix" / "config.json").write_text(
        orjson.dumps(
            {"test_commands": ["uv run pytest tests/test_calc.py -q"]}
        ).decode(),
        encoding="utf-8",
    )
    return work_dir


# ---------------------------------------------------------------------------
# 1. Task profile classifier
# ---------------------------------------------------------------------------


class TestTaskProfileClassifier:
    def test_trivial_prompt_gets_direct_planning_zero_budget(self) -> None:
        profile = classify_task_profile("Fix a typo in README.md")
        assert profile.complexity == "trivial"
        assert profile.risk_level == "low"
        assert profile.recommended_planning_mode == "direct"
        assert profile.clarification_budget == 0
        assert "trivial_prompt" in profile.signals

    def test_standard_feature_gets_light_todo(self) -> None:
        profile = classify_task_profile(
            "Implement add() in pkg/calc.py and wire it into the CLI"
        )
        assert profile.complexity == "standard"
        assert profile.risk_level == "low"
        assert profile.recommended_planning_mode == "light_todo"
        assert profile.clarification_budget == 0

    @pytest.mark.parametrize(
        ("prompt", "signal"),
        [
            ("Add OAuth login authentication with JWT tokens", "security"),
            ("Add a schema migration for the users table", "db_schema_migration"),
            ("Fix the deadlock in the worker mutex lock", "concurrency"),
            ("Update the native C++ xmake build for runtime_py", "build_native_cpp"),
            ("Edit bin/kimix_native/fs.py safely", "protected_path"),
        ],
    )
    def test_high_risk_signals(self, prompt: str, signal: str) -> None:
        profile = classify_task_profile(prompt)
        assert profile.risk_level == "high"
        assert profile.complexity == "complex"
        assert profile.recommended_planning_mode == "structured_plan"
        assert signal in profile.signals
        assert profile.clarification_budget >= 1

    def test_ambiguous_high_risk_budget_is_capped_at_3(self) -> None:
        profile = classify_task_profile(
            "Should we maybe change the authentication schema migration?"
        )
        assert profile.risk_level == "high"
        assert 1 <= profile.clarification_budget <= 3
        assert "ambiguous" in profile.signals

    def test_high_fan_in_module_from_dep_graph(self) -> None:
        profile = classify_task_profile(
            "Update pkg/core.py",
            changed_files=["pkg/core.py"],
            dep_graph={"high_fan_in": ["pkg/core.py"]},
        )
        assert "high_fan_in_module" in profile.signals
        assert profile.risk_level == "high"
        assert profile.recommended_planning_mode == "structured_plan"

    def test_classifier_never_raises_on_empty(self) -> None:
        profile = classify_task_profile("")
        assert profile.complexity in ("trivial", "standard", "complex")
        assert profile.clarification_budget >= 0


# ---------------------------------------------------------------------------
# 2. AcceptanceCriteriaStore
# ---------------------------------------------------------------------------


class TestAcceptanceCriteriaStore:
    def test_add_persist_reload_across_restart(self, tmp_path: Path) -> None:
        session_dir = tmp_path / "session"
        store = AcceptanceCriteriaStore(session_dir)
        first = store.add_criterion("Implement add()", linked_todo_ids=["Implement"])
        second = store.add_criterion("Add unit tests", linked_files=["tests/test_calc.py"])
        assert first.id == "AC-1"
        assert second.id == "AC-2"
        criteria_file = session_dir / "acceptance_criteria.json"
        assert criteria_file.is_file()
        data = orjson.loads(criteria_file.read_bytes())
        assert data["version"] == 1
        assert [c["id"] for c in data["criteria"]] == ["AC-1", "AC-2"]

        # "Restart": a brand-new store loads the same criteria from disk.
        reloaded = AcceptanceCriteriaStore(session_dir)
        assert [c.id for c in reloaded.criteria] == ["AC-1", "AC-2"]
        assert reloaded.get("AC-1").linked_todo_ids == ["Implement"]
        assert reloaded.get("AC-2").linked_files == ["tests/test_calc.py"]

    def test_corrupt_file_is_tolerated(self, tmp_path: Path) -> None:
        session_dir = tmp_path / "session"
        session_dir.mkdir(parents=True)
        (session_dir / "acceptance_criteria.json").write_text("{not json", encoding="utf-8")
        store = AcceptanceCriteriaStore(session_dir)
        assert store.criteria == []
        # Still writable after corruption.
        assert store.add_criterion("Recovered").id == "AC-1"

    def test_evidence_waive_block_lifecycle(self, tmp_path: Path) -> None:
        store = AcceptanceCriteriaStore(tmp_path / "session")
        store.add_criteria(["Criterion one", "Criterion two", "Criterion three"])

        # Passing evidence -> verified with structured evidence.
        crit = store.record_evidence(
            "AC-1",
            command="pytest tests/test_a.py",
            exit_code=0,
            passed=True,
            path_refs=["pkg/calc.py:1"],
            tool="bash",
        )
        assert crit is not None
        assert crit.status == "verified"
        assert crit.is_satisfied()
        ev = crit.evidence[-1]
        assert ev.command == "pytest tests/test_a.py"
        assert ev.exit_code == 0
        assert ev.timestamp > 0
        assert ev.path_refs == ["pkg/calc.py:1"]

        # Failing evidence -> failed.
        crit2 = store.record_evidence(
            "AC-2", command="pytest tests/test_b.py", exit_code=1, passed=False
        )
        assert crit2.status == "failed"
        assert not crit2.is_satisfied()

        # Waive / block require justification.
        with pytest.raises(ValueError):
            store.waive("AC-2", "")
        with pytest.raises(ValueError):
            store.block("AC-3", "   ")
        waived = store.waive("AC-2", "Out of scope for this change")
        assert waived is not None and waived.status == "waived"
        assert waived.is_satisfied()
        blocked = store.block("AC-3", "Blocked by missing API credentials")
        assert blocked is not None and blocked.status == "blocked"
        assert blocked.is_satisfied()

        # Reload keeps statuses, evidence and justifications.
        reloaded = AcceptanceCriteriaStore(tmp_path / "session")
        assert reloaded.get("AC-1").status == "verified"
        assert reloaded.get("AC-1").latest_passing_evidence().command == "pytest tests/test_a.py"
        assert reloaded.get("AC-2").justification == "Out of scope for this change"
        assert reloaded.get("AC-3").status == "blocked"

        summary = reloaded.render_summary()
        assert "AC-1" in summary and "verified" in summary
        assert "AC-3" in summary and "Blocked by missing API credentials" in summary

    def test_supersede_audit_history(self, tmp_path: Path) -> None:
        store = AcceptanceCriteriaStore(tmp_path / "session")
        store.add_criterion("Original goal")
        replacement = store.supersede("AC-1", "Revised goal")
        assert replacement is not None
        assert replacement.id == "AC-2"
        assert replacement.supersedes == ["AC-1"]
        old = store.get("AC-1")
        assert old is not None and old.superseded_by == "AC-2"
        # Superseded criteria are no longer active but remain in history.
        assert [c.id for c in store.active_criteria()] == ["AC-2"]
        assert len(store.criteria) == 2
        assert any(
            entry.get("action") == "superseded" and entry.get("criterion_id") == "AC-1"
            for entry in store.audit
        )

        reloaded = AcceptanceCriteriaStore(tmp_path / "session")
        assert len(reloaded.criteria) == 2
        assert reloaded.get("AC-1").superseded_by == "AC-2"
        assert [c.id for c in reloaded.active_criteria()] == ["AC-2"]
        assert any(
            entry.get("action") == "superseded" for entry in reloaded.audit
        )
        assert any(
            h.get("action") == "superseded" for h in reloaded.get("AC-1").history
        )


# ---------------------------------------------------------------------------
# 3. todo_list item shape, legacy state compatibility + archiving
# ---------------------------------------------------------------------------


class TestTodoStateContract:
    @pytest.mark.parametrize("field", ["criteria_id", "evidence", "supersedes_reason", "notes"])
    def test_todo_rejects_removed_fields(self, field: str) -> None:
        with pytest.raises(ValidationError) as exc_info:
            Todo.model_validate({"title": "Task", field: "x"})
        assert any(err["type"] == "extra_forbidden" for err in exc_info.value.errors())

        # Nested inside Params.todos: rejected by Todo item validation.
        with pytest.raises(ValidationError) as params_exc:
            Params.model_validate({"todos": [{"title": "Task", field: "x"}]})
        assert field in str(params_exc.value)

        # Single top-level edit form: removed fields are not consumed into Todo.
        with pytest.raises(ValidationError) as top_exc:
            Params.model_validate({"title": "Task", "status": "done", field: "x"})
        assert any(
            err["type"] == "extra_forbidden" and err["loc"] == (field,)
            for err in top_exc.value.errors()
        )

    def test_todo_item_state_and_session_state_shapes(self) -> None:
        import kimi_cli.session_state as session_state_module

        assert set(TodoItemState.model_fields) == {"title", "status", "children"}
        assert TodoItemState(title="Step", status="pending").model_dump() == {
            "title": "Step",
            "status": "pending",
            "children": [],
        }
        assert "superseded_todos" not in SessionState.model_fields
        assert not hasattr(session_state_module, "SupersededTodoRecord")

    def test_session_state_ignores_legacy_removed_fields(self, tmp_path: Path) -> None:
        legacy = {
            "version": 1,
            "superseded_todos": [
                {"title": "Old plan", "reason": "revised", "notes": "legacy notes"}
            ],
            "todos": [
                {
                    "title": "Current step",
                    "status": "in_progress",
                    "notes": "legacy note",
                    "criteria_id": "AC-1",
                    "evidence": "pytest -q",
                    "supersedes_reason": "legacy reason",
                    "children": [
                        {"title": "Child step", "status": "pending", "notes": "child note"}
                    ],
                }
            ],
            "archived_todos": [
                {"title": "Finished step", "status": "done", "criteria_id": "AC-0"}
            ],
        }
        state = SessionState.model_validate(legacy)
        assert not hasattr(state, "superseded_todos")
        assert "superseded_todos" not in state.model_dump()
        assert state.todos[0].model_dump() == {
            "title": "Current step",
            "status": "in_progress",
            "children": [
                {"title": "Child step", "status": "pending", "children": []}
            ],
        }
        assert state.archived_todos[0].model_dump() == {
            "title": "Finished step",
            "status": "done",
            "children": [],
        }

        # The same legacy state.json on disk loads cleanly.
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        (session_dir / "state.json").write_bytes(orjson.dumps(legacy))
        loaded = load_session_state(session_dir)
        assert not hasattr(loaded, "superseded_todos")
        assert [t.title for t in loaded.todos] == ["Current step"]
        assert set(loaded.todos[0].model_dump()) == {"title", "status", "children"}

    async def test_basic_shape_unchanged_and_unknown_keys_rejected(self, runtime: Any) -> None:
        tool = TodoList(runtime)
        res = await tool(Params(todos=[Todo(title="Legacy task", status="pending")]))
        assert not res.is_error
        read = await tool(Params())
        assert "- [pending] Legacy task" in read.output
        assert "criteria:" not in read.output
        assert "Superseded" not in read.output
        disk = load_session_state(runtime.session.dir)
        assert disk.todos[0].model_dump() == {
            "title": "Legacy task",
            "status": "pending",
            "children": [],
        }
        # Unknown keys are still rejected.
        with pytest.raises(ValidationError):
            Params.model_validate({"todos": [{"title": "x", "bogus_key": 1}]})
        old_state = SessionState.model_validate(
            {"version": 1, "todos": [{"title": "Old", "status": "pending"}]}
        )
        assert old_state.plan_resume is None

    async def test_replace_archives_dropped_done_todos(self, runtime: Any) -> None:
        tool = TodoList(runtime)
        res = await tool(
            Params(
                todos=[
                    Todo(title="Done step", status="done"),
                    Todo(title="Kept", status="in_progress"),
                ]
            )
        )
        assert not res.is_error, res.output

        # Replace drops "Done step" (done -> archived); "Kept" stays active.
        res = await tool(
            Params(
                mode="replace",
                force=True,
                todos=[
                    Todo(title="Kept", status="in_progress"),
                    Todo(title="New step", status="pending"),
                ],
            )
        )
        assert not res.is_error, res.output
        disk = load_session_state(runtime.session.dir)
        assert [t.title for t in disk.todos] == ["Kept", "New step"]
        assert [t.title for t in disk.archived_todos] == ["Done step"]
        assert disk.archived_todos[0].model_dump() == {
            "title": "Done step",
            "status": "done",
            "children": [],
        }

        # Force-replacing away an unfinished item does not archive it.
        res = await tool(
            Params(
                mode="replace",
                force=True,
                todos=[Todo(title="Kept", status="done")],
            )
        )
        assert not res.is_error, res.output
        disk = load_session_state(runtime.session.dir)
        assert [t.title for t in disk.archived_todos] == ["Done step"]

        # Merge preserves the existing archive without dropping active items.
        res = await tool(Params(todos=[Todo(title="Merged step", status="pending")]))
        assert not res.is_error, res.output
        disk = load_session_state(runtime.session.dir)
        assert {t.title for t in disk.todos} == {"Kept", "Merged step"}
        assert [t.title for t in disk.archived_todos] == ["Done step"]


# ---------------------------------------------------------------------------
# 4. VerificationGate criteria + CompletionReport
# ---------------------------------------------------------------------------


class TestVerificationGateCriteria:
    async def test_gate_blocks_until_criteria_have_passing_evidence(
        self, tmp_path: Path
    ) -> None:
        work_dir = _make_work_dir(tmp_path)
        session_dir = tmp_path / "session"
        store = AcceptanceCriteriaStore(session_dir)
        store.add_criterion("Implement add()", linked_todo_ids=["Implement add"])
        todos = [_todo("Implement add", "done")]
        history = [
            _user("implement add"),
            _assistant_call(
                "write",
                {"path": "pkg/calc.py", "content": "def add(a, b):\n    return a + b\n"},
                call_id="w1",
            ),
            _tool_result("w1"),
        ]
        gate = VerificationGate(max_nudges=2)
        soul = _make_soul(
            todos=todos,
            history=history,
            session_dir=session_dir,
            work_dir=work_dir,
            store=store,
        )

        msg = await gate.check(soul)
        assert msg is not None
        assert "AC-1" in msg
        assert "Implement add()" in msg
        # Impact-based targeted test suggestion from select_impacted_tests.
        assert "Suggested targeted command" in msg or "Impacted tests" in msg
        assert "pytest" in msg or "tests/test_calc.py" in msg
        assert store.get("AC-1").status != "verified"
        # Blocked check still refreshed a structured report.
        assert gate.last_completion_report is not None
        report = gate.last_completion_report.to_dict()
        assert any("AC-1" in risk for risk in report["unverified_risks"])

    async def test_passing_verification_verifies_criterion_and_builds_report(
        self, tmp_path: Path
    ) -> None:
        work_dir = _make_work_dir(tmp_path)
        session_dir = tmp_path / "session"
        store = AcceptanceCriteriaStore(session_dir)
        store.add_criterion("Implement add()", linked_todo_ids=["Implement add"])
        todos = [_todo("Implement add", "done")]
        history = [
            _user("implement add"),
            _assistant_call(
                "write",
                {"path": "pkg/calc.py", "content": "def add(a, b):\n    return a + b\n"},
                call_id="w1",
            ),
            _tool_result("w1"),
            _assistant_call(
                "bash",
                {"command": "uv run pytest tests/test_calc.py -q"},
                call_id="p1",
            ),
            _tool_result("p1", _exit_block(0, "1 passed")),
        ]
        ledger = TaskTokenLedger.for_session(session_dir)
        ledger.record_usage(
            TokenUsage(input_other=100, output=20, input_cache_read=0, input_cache_creation=0),
            call_kind="main",
            model="kimi-k2",
            turn_id="t1",
        )
        gate = VerificationGate(max_nudges=2)
        soul = _make_soul(
            todos=todos,
            history=history,
            session_dir=session_dir,
            work_dir=work_dir,
            store=store,
            ledger=ledger,
        )

        msg = await gate.check(soul)
        assert msg is None

        criterion = store.get("AC-1")
        assert criterion is not None
        assert criterion.status == "verified"
        assert criterion.evidence
        assert criterion.evidence[-1].passed is True
        assert criterion.evidence[-1].exit_code == 0
        assert "pytest" in criterion.evidence[-1].command
        # Persisted across restart.
        assert AcceptanceCriteriaStore(session_dir).get("AC-1").status == "verified"

        report = gate.last_completion_report
        assert report is not None
        data = report.to_dict()
        assert data["verified_success"] is True
        assert data["criteria_summary"]["verified"] == 1
        assert any(c["id"] == "AC-1" and c["status"] == "verified" for c in data["criteria"])
        assert any(v["passed"] for v in data["verification_commands"])
        assert any("pkg/calc.py" in f["path"] for f in data["changed_files"])
        assert data["total_tokens"] == 120
        assert "Completion report" in report.render()

    async def test_criterion_linked_to_unfinished_todo_is_not_auto_verified(
        self, tmp_path: Path
    ) -> None:
        work_dir = _make_work_dir(tmp_path)
        session_dir = tmp_path / "session"
        store = AcceptanceCriteriaStore(session_dir)
        store.add_criterion("Implement add()", linked_todo_ids=["Implement add"])
        todos = [_todo("Implement add", "in_progress")]
        history = [
            _user("implement add"),
            _assistant_call(
                "write",
                {"path": "pkg/calc.py", "content": "def add(a, b):\n    return a + b\n"},
                call_id="w1",
            ),
            _tool_result("w1"),
            _assistant_call("bash", {"command": "pytest tests/test_calc.py -q"}, call_id="p1"),
            _tool_result("p1", _exit_block(0, "1 passed")),
        ]
        gate = VerificationGate(max_nudges=2)
        soul = _make_soul(
            todos=todos,
            history=history,
            session_dir=session_dir,
            work_dir=work_dir,
            store=store,
        )
        msg = await gate.check(soul)
        assert msg is not None
        assert "AC-1" in msg
        assert store.get("AC-1").status != "verified"

    async def test_waived_and_blocked_with_justification_pass_gate(
        self, tmp_path: Path
    ) -> None:
        session_dir = tmp_path / "session"
        store = AcceptanceCriteriaStore(session_dir)
        store.add_criterion("Criterion one")
        store.add_criterion("Criterion two")
        store.waive("AC-1", "Out of scope")
        store.block("AC-2", "Needs external credentials")
        gate = VerificationGate(max_nudges=2)
        soul = _make_soul(session_dir=session_dir, work_dir=tmp_path, store=store)
        assert await gate.check(soul) is None

    async def test_docs_only_and_trivial_turns_without_criteria_not_nudged(
        self, tmp_path: Path
    ) -> None:
        store = AcceptanceCriteriaStore(tmp_path / "session")  # empty store
        history = [
            _user("update the docs"),
            _assistant_call("write", {"path": "README.md", "content": "# Docs"}, call_id="w1"),
            _tool_result("w1"),
        ]
        gate = VerificationGate(max_nudges=2)
        soul = _make_soul(
            history=history,
            session_dir=tmp_path / "session",
            work_dir=tmp_path,
            store=store,
        )
        assert await gate.check(soul) is None

        # Trivial no-edit chat turn with no criteria also passes.
        gate2 = VerificationGate(max_nudges=2)
        soul2 = _make_soul(
            turn_id="t2",
            history=[_user("what is the capital of France?")],
            session_dir=tmp_path / "session",
            work_dir=tmp_path,
            store=store,
        )
        assert await gate2.check(soul2) is None
        report = gate2.last_completion_report
        assert report is not None
        assert report.to_dict()["criteria"] == []
        assert report.to_dict()["unverified_risks"] == []

    def test_build_completion_report_diff_stats(self) -> None:
        analysis = SimpleNamespace(
            code_edited_paths=("pkg/calc.py",),
            edited_paths=("pkg/calc.py",),
            passing_verifications=[],
            failing_verifications=[],
            has_code_edits=True,
            has_verification_after_last_edit=False,
        )
        artifacts = [
            {
                "path": "pkg/calc.py",
                "unified_diff": "@@ -1,2 +1,2 @@\n-old\n+new\n+extra\n",
            }
        ]
        report = build_completion_report(
            turn_id="t9",
            analysis=analysis,
            edit_artifacts=artifacts,
            token_totals={"total_tokens": 42},
        )
        data = report.to_dict()
        file_entry = next(f for f in data["changed_files"] if f["path"] == "pkg/calc.py")
        assert file_entry["additions"] == 2
        assert file_entry["deletions"] == 1
        assert file_entry["patches"] == 1
        assert data["total_tokens"] == 42
        assert data["unverified_risks"]


class TestCompletionReportOutcome:
    async def test_record_task_outcome_attaches_completion_report(
        self, runtime: Any, tmp_path: Path
    ) -> None:
        from kosong.tooling.empty import EmptyToolset

        from kimi_cli.soul.agent import Agent
        from kimi_cli.soul.context import Context
        from kimi_cli.soul.kimisoul import KimiSoul

        agent = Agent(
            name="Outcome Agent",
            system_prompt="Test system prompt.",
            toolset=EmptyToolset(),
            runtime=runtime,
        )
        soul = KimiSoul(agent, context=Context(file_backend=tmp_path / "history.jsonl"))
        soul._current_turn_id = "turn-outcome"
        soul._current_turn_user_text = "implement feature"
        gate = soul._verification_gate
        gate._gate_turn_id = "turn-outcome"
        report = build_completion_report(
            turn_id="turn-outcome",
            criteria_store=None,
            token_totals={"total_tokens": 7},
        )
        gate._last_completion_report = report
        soul._record_task_outcome(criteria_summary={"stop_reason": "no_tool_calls"})
        outcomes = soul._token_ledger.outcomes()
        assert outcomes, "record_task_outcome did not record an outcome"
        record = outcomes[-1]
        assert record["verified_success"] is False
        assert record["completion_report"]["verified_success"] is False
        assert record["completion_report"] is not None
        assert record["completion_report"]["total_tokens"] == 7
        assert record["criteria_summary"]["completion_report"]["total_tokens"] == 7


# ---------------------------------------------------------------------------
# 5. /plan resume state persistence
# ---------------------------------------------------------------------------


class _FakeKimiSession:
    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.state = SessionState()

    def save_state(self) -> None:
        save_session_state(self.state, self.dir)


class TestPlanResumeState:
    def test_save_load_update_clear_roundtrip(self, tmp_path: Path) -> None:
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        sess = _FakeKimiSession(session_dir)
        assert save_plan_resume_state(
            sess,
            plan_session_id="planner-1",
            plan_file=".kimix_cache/plan_abc.md",
            requirement="Build feature X",
            stage="planning",
        )
        state = load_plan_resume_state(sess)
        assert state is not None
        assert state.plan_session_id == "planner-1"
        assert state.plan_file == ".kimix_cache/plan_abc.md"
        assert state.requirement == "Build feature X"
        assert state.stage == "planning"

        # Partial update preserves earlier fields.
        assert save_plan_resume_state(sess, stage="review")
        state = load_plan_resume_state(sess)
        assert state.plan_session_id == "planner-1"
        assert state.stage == "review"

        # Persisted in state.json, so a fresh process sees it.
        disk = load_session_state(session_dir)
        assert disk.plan_resume is not None
        assert disk.plan_resume.plan_session_id == "planner-1"
        assert disk.plan_resume.plan_file == ".kimix_cache/plan_abc.md"
        assert load_plan_resume_state(session_dir).stage == "review"

        assert clear_plan_resume_state(sess)
        assert load_plan_resume_state(sess) is None
        assert load_session_state(session_dir).plan_resume is None

    def test_cmd_plan_resume_dispatches_saved_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        session_dir = tmp_path / "session"
        session_dir.mkdir()
        sess = _FakeKimiSession(session_dir)
        save_plan_resume_state(
            sess,
            plan_session_id="planner-9",
            plan_file="plan_saved.md",
            requirement="Refactor the parser",
            stage="review",
        )
        import kimix.cli_impl.commands as commands

        captured: dict[str, Any] = {}
        monkeypatch.setattr(commands, "get_default_session", lambda: sess)

        def _fake_prompt_plan(requirement: str, plan_file: str, **kwargs: Any) -> None:
            captured.update(
                {"requirement": requirement, "plan_file": plan_file, **kwargs}
            )

        monkeypatch.setattr(commands, "prompt_plan", _fake_prompt_plan)
        result = commands._cmd_plan(["plan", "resume"], [])
        assert result == (None, False)
        assert captured["plan_file"] == "plan_saved.md"
        assert captured["requirement"] == "Refactor the parser"
        assert captured["resume_session_id"] == "planner-9"

    def test_cmd_plan_resume_without_saved_state_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sess = _FakeKimiSession(tmp_path / "session")
        sess.dir.mkdir()
        import kimix.cli_impl.commands as commands

        monkeypatch.setattr(commands, "get_default_session", lambda: sess)
        monkeypatch.setattr(
            commands,
            "prompt_plan",
            lambda *a, **k: pytest.fail("prompt_plan should not be called"),
        )
        result = commands._cmd_plan(["plan", "resume"], [])
        assert result == (None, False)
