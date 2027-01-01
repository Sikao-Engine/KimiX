"""Tests for the soul-layer VerificationGate (P2, B-3)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import orjson

from kimi_cli.session_state import TodoItemState
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.context import Context
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.task_plan import AcceptanceCriteriaStore
from kimi_cli.soul.verification_classifier import analyze_turn_verification
from kimi_cli.soul.verification_gate import VerificationGate
from kimi_cli.tools import RETIRED_TODO_TOOL_NAMES
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling.empty import EmptyToolset


def _todo(title: str, status: str) -> Any:
    return SimpleNamespace(title=title, status=status, children=[])


def _make_soul(
    *,
    turn_id: str = "t1",
    todos: list[Any] | None = None,
    history: list[Message] | None = None,
    todo_tool: Any = None,
) -> Any:
    soul = MagicMock()
    soul._current_turn_id = turn_id
    soul._load_todo_states_for_reminder = MagicMock(return_value=todos or [])
    soul.context.history = history or []
    if todo_tool is not None:
        soul.agent.toolset.find = MagicMock(return_value=todo_tool)
    else:
        soul.agent.toolset.find = MagicMock(side_effect=Exception("no toolset"))
    return soul


def _user(text: str) -> Message:
    return Message(role="user", content=[TextPart(text=text)])


def _reminder(text: str) -> Message:
    return Message(
        role="user", content=[TextPart(text=f"<system-reminder>\n{text}\n</system-reminder>")]
    )


def _assistant_call(tool_name: str, args: dict[str, Any], *, call_id: str = "c1") -> Message:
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


# ---------------------------------------------------------------------------
# Condition 1: unfinished todos
# ---------------------------------------------------------------------------


async def test_unfinished_todos_block_turn() -> None:
    gate = VerificationGate(max_nudges=2)
    soul = _make_soul(todos=[_todo("task A", "pending"), _todo("task B", "done")])
    msg = await gate.check(soul)
    assert msg is not None
    assert "task A" in msg
    assert "task B" not in msg


async def test_all_todos_done_no_block() -> None:
    gate = VerificationGate(max_nudges=2)
    soul = _make_soul(todos=[_todo("task A", "done")])
    assert await gate.check(soul) is None


async def test_no_todos_no_edits_clean() -> None:
    gate = VerificationGate(max_nudges=2)
    soul = _make_soul()
    assert await gate.check(soul) is None


# ---------------------------------------------------------------------------
# Condition 2: edits without verification
# ---------------------------------------------------------------------------


async def test_edits_without_verification_block() -> None:
    gate = VerificationGate(max_nudges=2)
    history = [
        _user("implement the feature"),
        _assistant_call("write", {"path": "a.py", "content": "x"}),
        _reminder("some injected reminder"),
        _assistant_call("edit", {"path": "a.py", "old_string": "x", "new_string": "y"}),
    ]
    soul = _make_soul(history=history)
    msg = await gate.check(soul)
    assert msg is not None
    assert "no verification" in msg


async def test_apply_patch_code_edit_triggers_gate_and_tracks_paths() -> None:
    gate = VerificationGate(max_nudges=2)
    patch = (
        "--- a/src/mod.py\n"
        "+++ b/src/mod.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
    )
    history = [
        _user("patch mod.py"),
        _assistant_call("apply_patch", {"patch": patch}, call_id="ap1"),
        _tool_result("ap1", "Applied patch to 1 file(s)"),
    ]
    soul = _make_soul(history=history)
    msg = await gate.check(soul)
    assert msg is not None
    assert "no verification" in msg


async def test_apply_patch_docs_only_edit_no_nudge() -> None:
    gate = VerificationGate(max_nudges=2)
    patch = (
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n"
    )
    history = [
        _user("patch docs"),
        _assistant_call("apply_patch", {"patch": patch}, call_id="ap2"),
        _tool_result("ap2", "Applied patch to 1 file(s)"),
    ]
    soul = _make_soul(history=history)
    assert await gate.check(soul) is None


async def test_edits_with_test_run_no_block() -> None:
    gate = VerificationGate(max_nudges=2)
    history = [
        _user("implement the feature"),
        _assistant_call("write", {"path": "a.py", "content": "x"}, call_id="w1"),
        _tool_result("w1"),
        _assistant_call(
            "pwsh", {"command": "pytest tests/ -q"}, call_id="p1"
        ),
        _tool_result("p1", _exit_block(0, "1 passed")),
    ]
    soul = _make_soul(history=history)
    assert await gate.check(soul) is None


async def test_edits_with_todolist_done_alone_still_blocks() -> None:
    """todo_list(done) is not a substitute for running tests on edited code."""
    gate = VerificationGate(max_nudges=2)
    history = [
        _user("implement the feature"),
        _assistant_call("write", {"path": "a.py", "content": "x"}, call_id="w1"),
        _tool_result("w1"),
        _assistant_call(
            RETIRED_TODO_TOOL_NAMES[0],
            {"todos": [{"title": "impl", "status": "done"}]},
            call_id="t1",
        ),
        _tool_result("t1"),
    ]
    soul = _make_soul(history=history)
    msg = await gate.check(soul)
    assert msg is not None
    assert "no verification" in msg


async def test_todo_list_done_alone_after_code_edit_blocks() -> None:
    gate = VerificationGate(max_nudges=2)
    history = [
        _user("implement the feature"),
        _assistant_call("edit", {"path": "src/app.py", "old_string": "a", "new_string": "b"}, call_id="e1"),
        _tool_result("e1"),
        _assistant_call(
            "todo_list",
            {"todos": [{"title": "impl", "status": "done"}]},
            call_id="t1",
        ),
        _tool_result("t1"),
    ]
    soul = _make_soul(history=history)
    assert await gate.check(soul) is not None


async def test_previous_turn_edits_do_not_block_current_turn() -> None:
    gate = VerificationGate(max_nudges=2)
    history = [
        _user("old turn"),
        _assistant_call("write", {"path": "a.py", "content": "x"}),
        _user("new turn: just chat"),
        Message(role="assistant", content=[TextPart(text="sure, here is the answer")]),
    ]
    soul = _make_soul(history=history)
    assert await gate.check(soul) is None


# ---------------------------------------------------------------------------
# Nudge cap (deadlock prevention)
# ---------------------------------------------------------------------------


async def test_max_nudges_cap() -> None:
    gate = VerificationGate(max_nudges=2)
    soul = _make_soul(todos=[_todo("task A", "pending")])
    assert await gate.check(soul) is not None  # nudge 1
    assert await gate.check(soul) is not None  # nudge 2
    assert await gate.check(soul) is None  # released


async def test_nudges_reset_on_new_turn() -> None:
    gate = VerificationGate(max_nudges=1)
    soul = _make_soul(todos=[_todo("task A", "pending")], turn_id="t1")
    assert await gate.check(soul) is not None
    assert await gate.check(soul) is None
    soul._current_turn_id = "t2"
    assert await gate.check(soul) is not None  # fresh budget in the new turn


# ---------------------------------------------------------------------------
# Construction inside KimiSoul (config wiring)
# ---------------------------------------------------------------------------


def test_kimisoul_constructs_gate(runtime: Runtime, tmp_path) -> None:
    agent = Agent(
        name="Test Agent",
        system_prompt="Test system prompt.",
        toolset=EmptyToolset(),
        runtime=runtime,
    )
    soul = KimiSoul(agent, context=Context(file_backend=tmp_path / "history.jsonl"))
    assert soul._verification_gate._max_nudges == soul._loop_control.verification_gate_max_nudges


# ---------------------------------------------------------------------------
# Read-only (plan mode) and verification-incapable toolsets
# ---------------------------------------------------------------------------


async def test_read_only_runtime_never_nudges() -> None:
    """Plan-mode sessions have no verification duty.

    Their deliverable is a written plan and they cannot run tests, so a nudge
    would only buy an extra turn *after* the planner already answered (it used
    to end in a 400 from strict providers).
    """
    history = [
        _user("write a plan"),
        _assistant_call("write_plan", {"plan": "# plan"}),
        Message(role="assistant", content=[TextPart(text="plan saved")]),
    ]
    soul = _make_soul(history=history, todos=[_todo("task A", "pending")])
    soul.runtime.read_only = True
    gate = VerificationGate(max_nudges=2)
    assert await gate.check(soul) is None


async def test_toolset_without_verification_tool_skips_edit_nudge() -> None:
    """ "Run the tests" is unactionable without a shell/todo tool."""
    history = [
        _user("write a plan"),
        _assistant_call("write_plan", {"plan": "# plan"}),
        Message(role="assistant", content=[TextPart(text="plan saved")]),
    ]
    soul = _make_soul(history=history)
    soul.agent.toolset.tools = [
        SimpleNamespace(name="read"),
        SimpleNamespace(name="write_plan"),
    ]
    gate = VerificationGate(max_nudges=2)
    assert await gate.check(soul) is None


async def test_verification_capable_toolset_keeps_edit_nudge() -> None:
    history = [
        _user("implement the feature"),
        _assistant_call("write", {"path": "a.py", "content": "x"}),
        Message(role="assistant", content=[TextPart(text="done")]),
    ]
    soul = _make_soul(history=history)
    soul.agent.toolset.tools = [SimpleNamespace(name="read"), SimpleNamespace(name="bash")]
    gate = VerificationGate(max_nudges=2)
    msg = await gate.check(soul)
    assert msg is not None
    assert "no verification" in msg


async def test_empty_tool_table_skips_edit_nudge() -> None:
    """A toolset with no tools at all cannot verify either."""
    history = [
        _user("implement the feature"),
        _assistant_call("write", {"path": "a.py", "content": "x"}),
        Message(role="assistant", content=[TextPart(text="done")]),
    ]
    soul = _make_soul(history=history)
    soul.agent.toolset.tools = []
    gate = VerificationGate(max_nudges=2)
    assert await gate.check(soul) is None


async def test_unknown_tool_table_keeps_edit_nudge() -> None:
    """Never silently disable the gate when the tool table is unreadable."""
    history = [
        _user("implement the feature"),
        _assistant_call("write", {"path": "a.py", "content": "x"}),
        Message(role="assistant", content=[TextPart(text="done")]),
    ]
    soul = _make_soul(history=history)  # MagicMock toolset -> unknown tools
    gate = VerificationGate(max_nudges=2)
    assert await gate.check(soul) is not None


# ---------------------------------------------------------------------------
# Result-aware objective classification (D2)
# ---------------------------------------------------------------------------


def _edit_then(tool_name: str, args: dict[str, Any], result_block: str = "", *, is_error: bool = False) -> list[Message]:
    return [
        _user("implement the feature"),
        _assistant_call("write", {"path": "a.py", "content": "x"}, call_id="w1"),
        _tool_result("w1"),
        _assistant_call(tool_name, args, call_id="v1"),
        _tool_result("v1", result_block, is_error=is_error),
    ]


async def test_bash_echo_is_not_verification() -> None:
    gate = VerificationGate(max_nudges=2)
    history = _edit_then("bash", {"command": "echo hi"}, _exit_block(0, "hi"))
    soul = _make_soul(history=history)
    msg = await gate.check(soul)
    assert msg is not None
    assert "no verification" in msg


async def test_bash_ls_is_not_verification() -> None:
    gate = VerificationGate(max_nudges=2)
    history = _edit_then("bash", {"command": "ls -la"}, _exit_block(0, "a.py"))
    soul = _make_soul(history=history)
    assert await gate.check(soul) is not None


async def test_bash_pytest_exit_1_is_failing_verification() -> None:
    gate = VerificationGate(max_nudges=2)
    history = _edit_then(
        "bash",
        {"command": "pytest tests/ -q"},
        _exit_block(1, "FAILED tests/test_a.py::test_x"),
        is_error=True,
    )
    soul = _make_soul(history=history)
    msg = await gate.check(soul)
    assert msg is not None
    assert "pytest tests/ -q" in msg
    assert "1" in msg
    assert "no verification" not in msg


async def test_bash_pytest_is_error_marker_is_not_verification() -> None:
    gate = VerificationGate(max_nudges=2)
    history = _edit_then(
        "bash",
        {"command": "pytest tests/ -q"},
        _exit_block(0, "mislabelled"),
        is_error=True,
    )
    soul = _make_soul(history=history)
    assert await gate.check(soul) is not None


async def test_bash_pytest_exit_0_is_passing_verification() -> None:
    gate = VerificationGate(max_nudges=2)
    history = _edit_then(
        "bash",
        {"command": "pytest tests/ -q"},
        _exit_block(0, "3 passed"),
    )
    soul = _make_soul(history=history)
    assert await gate.check(soul) is None
    evidence = gate.last_evidence
    assert evidence is not None
    assert evidence["verified"] is True
    check = evidence["passing_checks"][-1]
    assert check["command"] == "pytest tests/ -q"
    assert check["exit_code"] == 0
    assert evidence["edited_paths"] == ["a.py"]
    assert check["files"] == []  # No report mapped tests/ to a.py.
    assert isinstance(check["timestamp"], (int, float))
    assert soul._last_verification_evidence["verified"] is True


async def test_python_assert_exit_0_is_passing_verification() -> None:
    gate = VerificationGate(max_nudges=2)
    history = _edit_then(
        "python",
        {"code": "assert 1 == 1"},
        _exit_block(0, ""),
    )
    soul = _make_soul(history=history)
    assert await gate.check(soul) is None
    assert gate.last_evidence is not None
    check = gate.last_evidence["passing_checks"][-1]
    assert check["tool"] == "python"
    assert check["exit_code"] == 0


async def test_python_trivial_print_is_not_verification() -> None:
    gate = VerificationGate(max_nudges=2)
    history = _edit_then("python", {"code": "print('hi')"}, _exit_block(0, "hi"))
    soul = _make_soul(history=history)
    assert await gate.check(soul) is not None


async def test_docs_only_edit_no_nudge() -> None:
    gate = VerificationGate(max_nudges=2)
    history = [
        _user("update the docs"),
        _assistant_call(
            "write",
            {"path": "README.md", "content": "# Docs"},
            call_id="w1",
        ),
        _tool_result("w1"),
    ]
    soul = _make_soul(history=history)
    assert await gate.check(soul) is None


async def test_verification_before_last_edit_does_not_count() -> None:
    gate = VerificationGate(max_nudges=2)
    history = [
        _user("implement the feature"),
        _assistant_call("write", {"path": "a.py", "content": "x"}, call_id="w1"),
        _tool_result("w1"),
        _assistant_call("bash", {"command": "pytest"}, call_id="p1"),
        _tool_result("p1", _exit_block(0, "passed")),
        _assistant_call("edit", {"path": "a.py", "old_string": "x", "new_string": "y"}, call_id="e1"),
        _tool_result("e1"),
    ]
    soul = _make_soul(history=history)
    msg = await gate.check(soul)
    assert msg is not None
    assert "no verification" in msg


# ---------------------------------------------------------------------------
# Acceptance criteria linkage by linked_todo_ids titles
# ---------------------------------------------------------------------------


def test_criteria_eligible_ids_use_linked_todo_titles(tmp_path: Path) -> None:
    store = AcceptanceCriteriaStore(tmp_path / "session")
    c_done = store.add_criterion("Done linked", linked_todo_ids=["task done"])
    c_open = store.add_criterion("Open linked", linked_todo_ids=["task open"])
    c_mixed = store.add_criterion(
        "Mixed linked", linked_todo_ids=["task done", "task nested"]
    )
    c_unlinked = store.add_criterion("No links")
    c_missing = store.add_criterion("Absent title", linked_todo_ids=["not in todo list"])
    c_waived = store.add_criterion("Waived", linked_todo_ids=[])
    store.waive(c_waived.id, "out of scope")

    todos: list[Any] = [
        TodoItemState(title="task done", status="done"),
        TodoItemState(title="task open", status="pending"),
        TodoItemState(
            title="parent",
            status="in_progress",
            children=[TodoItemState(title="task nested", status="in_progress")],
        ),
        # A legacy criteria_id attribute on an unrelated done todo must NOT
        # make c_open eligible while its linked-title todo is unfinished.
        SimpleNamespace(
            title="unrelated", status="done", criteria_id=c_open.id, children=[]
        ),
    ]

    eligible = VerificationGate._criteria_eligible_ids(store, todos)
    assert eligible == {c_done.id, c_unlinked.id, c_missing.id}
    assert c_open.id not in eligible
    assert c_mixed.id not in eligible  # nested child "task nested" is unfinished
    assert c_waived.id not in eligible


async def test_criteria_sync_ignores_todo_criteria_id_and_uses_title_link(
    tmp_path: Path,
) -> None:
    store = AcceptanceCriteriaStore(tmp_path / "session")
    store.add_criterion("Implement add()", linked_todo_ids=["Implement add"])
    history = _edit_then(
        "bash", {"command": "pytest tests/ -q"}, _exit_block(0, "1 passed")
    )
    analysis = analyze_turn_verification(history)
    gate = VerificationGate(max_nudges=2)

    # Linked todo unfinished -> not eligible for objective verification sync,
    # even if a legacy todo object carries criteria_id="AC-1".
    gate._gate_turn_id = "t1"
    gate._sync_criteria_with_turn(
        store,
        analysis,
        [
            SimpleNamespace(
                title="Implement add",
                status="in_progress",
                criteria_id="AC-1",
                children=[],
            )
        ],
    )
    assert store.get("AC-1").status != "verified"

    # Linked-title todo done (without criteria_id) -> eligible and verified.
    gate._sync_criteria_with_turn(
        store,
        analysis,
        [SimpleNamespace(title="Implement add", status="done", children=[])],
    )
    assert store.get("AC-1").status == "verified"


async def test_criteria_nudge_does_not_mention_criteria_id(tmp_path: Path) -> None:
    store = AcceptanceCriteriaStore(tmp_path / "session")
    store.add_criterion("Implement add()", linked_todo_ids=["Implement add"])
    gate = VerificationGate(max_nudges=2)
    soul = _make_soul()
    analysis = analyze_turn_verification([])

    nudge = await gate._build_criteria_nudge(soul, store, analysis)
    assert nudge is not None
    assert "AC-1" in nudge
    assert "criteria_id" not in nudge
    assert "todo_list" not in nudge
    assert nudge.splitlines()[-1] == (
        "Run targeted verification, record passing evidence, "
        "or waive/block the criterion with a justification."
    )


def test_kimisoul_load_todo_states_for_reminder_converts_slim_tree(runtime: Runtime) -> None:
    from kimi_cli.session_state import TodoItemState
    from kimi_cli.soul.kimisoul import KimiSoul

    runtime.session.state.todos = [
        TodoItemState(
            title="Parent",
            status="in_progress",
            children=[TodoItemState(title="Child", status="pending")],
        )
    ]
    runtime.session.save_state()

    soul = object.__new__(KimiSoul)
    soul._runtime = runtime  # type: ignore[attr-defined]
    loaded = soul._load_todo_states_for_reminder()
    assert [t.model_dump() for t in loaded] == [
        {
            "title": "Parent",
            "status": "in_progress",
            "children": [{"title": "Child", "status": "pending", "children": []}],
        }
    ]



# ── extract_exit_code / is_result_error plain-text Exit code rules (PR-A) ────


def test_extract_exit_code_trailing_line_beats_mid_body_mentions() -> None:
    from kimi_cli.soul.verification_classifier import extract_exit_code

    assert extract_exit_code("exit code 0\nsome output\nExit code: 1") == 1
    assert extract_exit_code("Exit code: 0\nmiddle\nExit code: 42\n\n") == 42
    assert extract_exit_code("body Exit code: 5 is mentioned\nExit code: -2") == -2
    # Fallbacks still work when there is no trailing Exit code line.
    assert extract_exit_code("exit_code: 7\noutput: hi") == 7
    assert extract_exit_code("plain output without codes") is None


def test_is_result_error_plain_text_and_trailing_exit_code() -> None:
    from kimi_cli.soul.verification_classifier import is_result_error

    err_plain = Message(role="tool", content=[TextPart(text="ERROR: bad things")], tool_call_id="a")
    assert is_result_error(err_plain) is True

    err_exit = Message(role="tool", content=[TextPart(text="output\nExit code: 1\n")], tool_call_id="b")
    assert is_result_error(err_exit) is True

    ok_exit = Message(role="tool", content=[TextPart(text="output\nExit code: 0")], tool_call_id="c")
    assert is_result_error(ok_exit) is False

    mid_only = Message(role="tool", content=[TextPart(text="Exit code: 1\ndone")], tool_call_id="d")
    assert is_result_error(mid_only) is False

    legacy_sys = Message(
        role="tool", content=[TextPart(text="<system>ERROR: legacy</system>")], tool_call_id="e"
    )
    assert is_result_error(legacy_sys) is True
