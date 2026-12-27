from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from kimi_cli.config import cli_goal_mode
from kimi_cli.wire.types import TextPart

import kimix.utils.prompting as prompt_mod


@dataclass
class FakeStatus:
    context_usage: float
    context_tokens: int


class FakeToolset:
    def __init__(self, has_set_todo: bool = True) -> None:
        self.has_set_todo = has_set_todo

    def find(self, name: str) -> object | None:
        if name == "todo_list" and self.has_set_todo:
            return object()
        return None


class FakeAgent:
    def __init__(self, has_set_todo: bool = True) -> None:
        self.toolset = FakeToolset(has_set_todo=has_set_todo)


class FakeSoul:
    def __init__(self, has_set_todo: bool = True, closing_rounds: int | None = None) -> None:
        self.agent = FakeAgent(has_set_todo=has_set_todo)
        if closing_rounds is not None:
            from types import SimpleNamespace

            self._loop_control = SimpleNamespace(cli_closing_reminder_rounds=closing_rounds)


@dataclass
class TodoItemState:
    title: str
    status: str


class FakeState:
    def __init__(self, todos: list[TodoItemState] | None = None) -> None:
        self.todos = todos or []


class FakeCLISession:
    def __init__(self, todos: list[TodoItemState] | None = None) -> None:
        self.state = FakeState(todos=todos)


class FakeCLI:
    def __init__(self, has_set_todo: bool = True, todos: list[TodoItemState] | None = None, closing_rounds: int | None = None, current_prompt: str | None = None) -> None:
        self.soul = FakeSoul(has_set_todo=has_set_todo, closing_rounds=closing_rounds)
        self.session = FakeCLISession(todos=todos)
        self._runtime = type("FakeRuntime", (), {"role": "root", "current_prompt": current_prompt})()


class FakeSubTodoItemState:
    title: str
    status: str
    notes: str

    def __init__(self, title: str, status: str, notes: str = "") -> None:
        self.title = title
        self.status = status
        self.notes = notes


class FakeSessionWithCLI:
    def __init__(
        self,
        has_set_todo: bool = True,
        todos: list[TodoItemState] | None = None,
        context_usage: float = 0.125,
        context_tokens: int = 1024,
        closing_rounds: int | None = None,
        current_prompt: str | None = None,
    ) -> None:
        self._cli = FakeCLI(has_set_todo=has_set_todo, todos=todos, closing_rounds=closing_rounds, current_prompt=current_prompt)
        self.status = FakeStatus(context_usage=context_usage, context_tokens=context_tokens)
        self.cancelled = False
        self._cancel_event = None
        self._tmp_data = {}
        self.prompts: list[str] = []

    async def prompt(self, prompt: str, *, merge_wire_messages: bool = False) -> Any:
        self.last_prompt = prompt
        self.prompts.append(prompt)
        yield TextPart(text="prompt output")

    def cancel(self) -> None:
        self.cancelled = True


class FakeSessionWithoutCLI:
    def __init__(self, context_usage: float = 0.125, context_tokens: int = 1024) -> None:
        self.status = FakeStatus(context_usage=context_usage, context_tokens=context_tokens)
        self.cancelled = False
        self._cancel_event = None
        self._tmp_data = {}
        self.prompts: list[str] = []

    async def prompt(self, prompt: str, *, merge_wire_messages: bool = False) -> Any:
        self.last_prompt = prompt
        self.prompts.append(prompt)
        yield TextPart(text="prompt output")

    def cancel(self) -> None:
        self.cancelled = True


def _suppress_stream(monkeypatch: Any) -> None:
    monkeypatch.setattr(prompt_mod.base._stream, "colorful_print_word", lambda *args, **kwargs: None)
    monkeypatch.setattr(prompt_mod.base._stream, "print_word", lambda *args, **kwargs: None)
    monkeypatch.setattr(prompt_mod, "_print_usage", lambda *args, **kwargs: None)


def test_regular_prompt_stops_with_unfinished_todos(monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    session = FakeSessionWithCLI(
        todos=[TodoItemState(title="Left open", status="pending")], closing_rounds=2
    )
    asyncio.run(prompt_mod.prompt_async("hello", session=session, info_print=False))
    assert session.prompts == ["hello"]


def test_long_prompt_preserves_user_instructions(monkeypatch: Any, tmp_path: Path) -> None:
    _suppress_stream(monkeypatch)
    monkeypatch.chdir(tmp_path)
    request = "Summarize the following without running it.\n" + "example text " * 6000
    for goal in (False, True):
        session = FakeSessionWithCLI()
        asyncio.run(prompt_mod.prompt_async(request, session=session, info_print=False, goal=goal))
        assert session.prompts == [request.strip()]
        assert session._cli._runtime.current_prompt == request.strip()


def _capture_color_prints(monkeypatch: Any) -> list[str]:
    _suppress_stream(monkeypatch)
    printed: list[str] = []

    def _record(text: Any = "", *args: Any, **kwargs: Any) -> None:
        printed.append(str(text))

    monkeypatch.setattr(prompt_mod.base._stream, "colorful_print_word", _record)
    return printed


@pytest.mark.parametrize("goal", [False, True])
@pytest.mark.parametrize("non_interactive", [False, True])
def test_no_follow_up_reminder_when_todos_unfinished(
    monkeypatch: Any, goal: bool, non_interactive: bool
) -> None:
    """Unfinished todos and legacy closing-reminder config never add CLI turns."""
    printed = _capture_color_prints(monkeypatch)
    loop_control = SimpleNamespace(cli_closing_reminder_rounds=5)
    session = FakeSessionWithCLI(
        has_set_todo=True,
        todos=[
            TodoItemState(title="Analyze requirement", status="pending"),
            TodoItemState(title="Implement helper", status="in_progress"),
            TodoItemState(title="Run tests", status="done"),
        ],
        closing_rounds=5,
    )
    session._loop_control = loop_control
    session.non_interactive = non_interactive

    seen_goal_modes: list[bool] = []

    async def fake_run_single_prompt(*args: Any, **kwargs: Any) -> bool:
        seen_goal_modes.append(cli_goal_mode.get())
        return True

    run_single = AsyncMock(side_effect=fake_run_single_prompt)
    monkeypatch.setattr(prompt_mod, "_run_single_prompt", run_single)

    outer_goal = cli_goal_mode.get()
    prior_token = cli_goal_mode.set(not goal)
    try:
        asyncio.run(
            prompt_mod.prompt_async(
                "hello", session=session, info_print=False, goal=goal
            )
        )
        # Inside the enclosing scope the prior mode is restored once prompt_async exits.
        assert cli_goal_mode.get() is (not goal)
    finally:
        cli_goal_mode.reset(prior_token)
    assert cli_goal_mode.get() is outer_goal

    run_single.assert_awaited_once()
    assert seen_goal_modes == [goal]
    args = run_single.await_args.args
    assert args[0] is session
    assert args[1] == "hello"
    assert run_single.await_args.kwargs["label"] == "Start..."
    assert session.prompts == []
    assert not any("unfinished todo" in text for text in printed)


def test_no_reminder_when_all_todos_done(monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    session = FakeSessionWithCLI(
        has_set_todo=True,
        todos=[
            TodoItemState(title="Analyze requirement", status="done"),
            TodoItemState(title="Implement helper", status="done"),
        ],
    )

    asyncio.run(prompt_mod.prompt_async("hello", session=session, info_print=False, goal=True))

    assert session.prompts == ["hello"]


def test_no_reminder_when_todo_list_empty(monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    session = FakeSessionWithCLI(has_set_todo=True, todos=[])

    asyncio.run(prompt_mod.prompt_async("hello", session=session, info_print=False, goal=True))

    assert session.prompts == ["hello"]


def test_no_reminder_when_set_todo_tool_absent(monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    session = FakeSessionWithCLI(
        has_set_todo=False,
        todos=[TodoItemState(title="Analyze requirement", status="pending")],
    )

    asyncio.run(prompt_mod.prompt_async("hello", session=session, info_print=False, goal=True))

    assert session.prompts == ["hello"]


def test_prompt_async_works_without_cli_attribute(monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    session = FakeSessionWithoutCLI()

    asyncio.run(prompt_mod.prompt_async("hello", session=session, info_print=False))

    assert session.prompts == ["hello"]


def test_prompt_signatures_match_current_contract() -> None:
    expected = {
        "prompt_str",
        "session",
        "output_function",
        "info_print",
        "cancel_callable",
        "close_session_after_prompt",
        "merge_wire_messages",
        "export_todo_list_path",
        "format_output",
        "timeout",
        "sanitize",
        "show_thinking_stream",
        "goal",
    }
    for fn in (prompt_mod.prompt_async, prompt_mod.prompt):
        assert set(inspect.signature(fn).parameters) == expected


def test_prompt_sync_forwards_goal(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    async def fake_prompt_async(*args: Any, **kwargs: Any) -> None:
        captured["args"] = args
        captured["kwargs"] = kwargs

    def fake_run_on_event_loop(coro: Any) -> Any:
        return asyncio.run(coro)

    monkeypatch.setattr(prompt_mod, "prompt_async", fake_prompt_async)
    monkeypatch.setattr(prompt_mod, "run_on_event_loop", fake_run_on_event_loop)
    session = object()

    prompt_mod.prompt("hello", session=session, info_print=False, goal=True)
    assert captured["args"][0] == "hello"
    assert captured["args"][1] is session
    assert captured["kwargs"]["goal"] is True

    prompt_mod.prompt("hello again", session=session, info_print=False)
    assert captured["args"][0] == "hello again"
    assert captured["kwargs"]["goal"] is False


def test_no_follow_up_reminder_with_nested_unfinished_todos(monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    todo = SimpleNamespace(
        title="Parent task",
        status="in_progress",
        children=[
            SimpleNamespace(title="Sub task A", status="pending"),
            SimpleNamespace(title="Sub task B", status="done"),
        ],
    )
    session = FakeSessionWithCLI(
        has_set_todo=True, todos=[todo], closing_rounds=3, current_prompt=None
    )
    run_single = AsyncMock(return_value=True)
    monkeypatch.setattr(prompt_mod, "_run_single_prompt", run_single)

    asyncio.run(
        prompt_mod.prompt_async("hello", session=session, info_print=False, goal=True)
    )

    run_single.assert_awaited_once()
    assert run_single.await_args.args[1] == "hello"
    assert session.prompts == []
    assert session._cli.session.state.todos == []


@pytest.mark.parametrize("close_after", [False, True])
@pytest.mark.parametrize("goal", [False, True])
def test_unfinished_todos_exported_cleared_and_session_closed(
    monkeypatch: Any, tmp_path: Path, close_after: bool, goal: bool
) -> None:
    _suppress_stream(monkeypatch)
    todos = [
        TodoItemState(title="Left open", status="pending"),
        TodoItemState(title="Also open", status="in_progress"),
    ]
    session = FakeSessionWithCLI(has_set_todo=True, todos=todos, closing_rounds=4)
    export_path = tmp_path / "todos.json"
    run_single = AsyncMock(return_value=True)
    monkeypatch.setattr(prompt_mod, "_run_single_prompt", run_single)
    clear_todos = AsyncMock(wraps=prompt_mod._clear_session_todos)
    monkeypatch.setattr(prompt_mod, "_clear_session_todos", clear_todos)
    close_session = AsyncMock()
    monkeypatch.setattr(prompt_mod, "close_session_async", close_session)

    asyncio.run(
        prompt_mod.prompt_async(
            "hello",
            session=session,
            info_print=False,
            goal=goal,
            export_todo_list_path=export_path,
            close_session_after_prompt=close_after,
        )
    )

    run_single.assert_awaited_once()
    clear_todos.assert_awaited_once_with(session)
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported == [
        {"title": "Left open", "status": "pending"},
        {"title": "Also open", "status": "in_progress"},
    ]
    assert session._cli.session.state.todos == []
    if close_after:
        close_session.assert_awaited_once_with(session)
    else:
        close_session.assert_not_awaited()


def test_todos_are_cleared_after_prompt_async(monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    todos = [
        TodoItemState(title="Analyze requirement", status="pending"),
        TodoItemState(title="Implement helper", status="in_progress"),
        TodoItemState(title="Run tests", status="done"),
    ]
    session = FakeSessionWithCLI(has_set_todo=True, todos=todos)

    asyncio.run(prompt_mod.prompt_async("hello", session=session, info_print=False))

    assert session._cli.session.state.todos == []


class FakeCLISessionWithSave(FakeCLISession):
    def __init__(self, todos: list[TodoItemState] | None = None) -> None:
        super().__init__(todos=todos)
        self.saved = False

    def save_state(self) -> None:
        self.saved = True


class FakeRuntimeRoot:
    role: str = "root"


class FakeCLIRoot:
    def __init__(self, todos: list[TodoItemState] | None = None) -> None:
        self.session = FakeCLISessionWithSave(todos=todos)
        self._runtime = FakeRuntimeRoot()


class FakeSessionRoot:
    def __init__(self, todos: list[TodoItemState] | None = None) -> None:
        self._cli = FakeCLIRoot(todos=todos)


def test_root_todos_cleared_from_disk(monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    todos = [TodoItemState(title="task", status="pending")]
    session = FakeSessionRoot(todos=todos)

    asyncio.run(prompt_mod._clear_session_todos(session))

    assert session._cli.session.state.todos == []
    assert session._cli.session.saved is True


class FakeSubagentStore:
    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir

    def instance_dir(self, agent_id: str) -> Path:
        path = self._base_dir / agent_id
        path.mkdir(parents=True, exist_ok=True)
        return path


class FakeRuntimeSubagent:
    role: str = "subagent"

    def __init__(self, store: FakeSubagentStore, agent_id: str) -> None:
        self.subagent_store = store
        self.subagent_id = agent_id


class FakeCLISubagent:
    def __init__(self, state: FakeState, runtime: FakeRuntimeSubagent) -> None:
        self.session = FakeCLISession()
        self.session.state = state
        self._runtime = runtime


class FakeSessionSubagent:
    def __init__(self, state: FakeState, runtime: FakeRuntimeSubagent) -> None:
        self._cli = FakeCLISubagent(state, runtime)


def test_subagent_todos_cleared_from_disk(tmp_path: Path) -> None:
    store = FakeSubagentStore(tmp_path / "subagents")
    runtime = FakeRuntimeSubagent(store, "agent1")
    state = FakeState(todos=[TodoItemState(title="task", status="pending")])
    session = FakeSessionSubagent(state, runtime)

    state_file = store.instance_dir("agent1") / "state.json"
    state_file.write_text(json.dumps({"todos": [{"title": "old", "status": "pending"}], "other": "data"}))

    asyncio.run(prompt_mod._clear_session_todos(session))

    assert session._cli.session.state.todos == []
    data = json.loads(state_file.read_text(encoding="utf-8"))
    assert data.get("todos") == []
    assert data.get("other") == "data"


def test_prompt_exception_propagates_with_cleanup(
    monkeypatch: Any, tmp_path: Path
) -> None:
    printed = _capture_color_prints(monkeypatch)
    todos = [TodoItemState(title="Still pending", status="pending")]
    session = FakeSessionWithCLI(has_set_todo=True, todos=todos)
    export_path = tmp_path / "todos.json"

    run_single = AsyncMock(side_effect=RuntimeError("provider exploded"))
    monkeypatch.setattr(prompt_mod, "_run_single_prompt", run_single)
    close_session = AsyncMock()
    monkeypatch.setattr(prompt_mod, "close_session_async", close_session)
    clear_todos = AsyncMock(wraps=prompt_mod._clear_session_todos)
    monkeypatch.setattr(prompt_mod, "_clear_session_todos", clear_todos)

    outer_goal = cli_goal_mode.get()
    with pytest.raises(RuntimeError, match="provider exploded"):
        asyncio.run(
            prompt_mod.prompt_async(
                "hello",
                session=session,
                info_print=False,
                goal=True,
                close_session_after_prompt=True,
                export_todo_list_path=export_path,
            )
        )

    assert cli_goal_mode.get() is outer_goal
    run_single.assert_awaited_once()
    clear_todos.assert_awaited_once_with(session)
    close_session.assert_awaited_once_with(session)
    assert session._cli.session.state.todos == []
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported == [{"title": "Still pending", "status": "pending"}]
    assert not any("Prompt error" in text for text in printed)
    assert not any("prompt failed." in text for text in printed)


def test_goal_mode_restored_for_next_prompt_after_failure(monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    failing_session = FakeSessionWithCLI(
        todos=[TodoItemState(title="open", status="pending")]
    )
    seen_modes: list[bool | None] = []

    async def fail_then_succeed(*args: Any, **kwargs: Any) -> bool:
        seen_modes.append(cli_goal_mode.get())
        if len(seen_modes) == 1:
            raise RuntimeError("boom")
        return True

    run_single = AsyncMock(side_effect=fail_then_succeed)
    monkeypatch.setattr(prompt_mod, "_run_single_prompt", run_single)

    token = cli_goal_mode.set(False)
    try:
        with pytest.raises(RuntimeError, match="boom"):
            asyncio.run(
                prompt_mod.prompt_async(
                    "first", session=failing_session, info_print=False, goal=True
                )
            )
        assert cli_goal_mode.get() is False

        next_session = FakeSessionWithCLI()
        asyncio.run(
            prompt_mod.prompt_async("second", session=next_session, info_print=False)
        )
        assert cli_goal_mode.get() is False
    finally:
        cli_goal_mode.reset(token)

    assert run_single.await_count == 2
    assert seen_modes == [True, False]


def test_keyboard_interrupt_propagates_with_cleanup(monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    todos = [TodoItemState(title="Interrupted item", status="in_progress")]
    session = FakeSessionWithCLI(has_set_todo=True, todos=todos)
    run_single = AsyncMock(side_effect=KeyboardInterrupt())
    monkeypatch.setattr(prompt_mod, "_run_single_prompt", run_single)
    close_session = AsyncMock()
    monkeypatch.setattr(prompt_mod, "close_session_async", close_session)

    token = cli_goal_mode.set(False)
    try:
        with pytest.raises(KeyboardInterrupt):
            asyncio.run(
                prompt_mod.prompt_async(
                    "hello",
                    session=session,
                    info_print=False,
                    goal=True,
                    close_session_after_prompt=True,
                )
            )
        assert cli_goal_mode.get() is False
    finally:
        cli_goal_mode.reset(token)

    run_single.assert_awaited_once()
    close_session.assert_awaited_once_with(session)
    assert session._cli.session.state.todos == []


class FakeCLISubagentWithToolset(FakeCLISubagent):
    def __init__(self, state: FakeState, runtime: FakeRuntimeSubagent) -> None:
        super().__init__(state, runtime)
        self.soul = FakeSoul(has_set_todo=True)


class FakeSessionSubagentWithToolset:
    def __init__(self, state: FakeState, runtime: FakeRuntimeSubagent) -> None:
        self._cli = FakeCLISubagentWithToolset(state, runtime)


def test_get_session_todos_root_returns_state_todos() -> None:
    todos = [TodoItemState(title="Root task", status="pending")]
    session = FakeSessionWithCLI(has_set_todo=True, todos=todos)

    result = prompt_mod._get_session_todos(session)

    assert result == todos
    assert result[0].title == "Root task"


def test_get_session_todos_reads_subagent_state_file(tmp_path: Path) -> None:
    store = FakeSubagentStore(tmp_path / "subagents")
    runtime = FakeRuntimeSubagent(store, "agent1")
    state = FakeState(todos=[])
    session = FakeSessionSubagentWithToolset(state, runtime)

    state_file = store.instance_dir("agent1") / "state.json"
    state_file.write_text(
        json.dumps({"todos": [{"title": "Subagent task", "status": "pending"}]}),
        encoding="utf-8",
    )

    todos = prompt_mod._get_session_todos(session)

    assert len(todos) == 1
    assert todos[0].title == "Subagent task"
    assert todos[0].status == "pending"
    assert todos[0].children == []


def test_get_session_todos_reads_subagent_children_from_state_file(tmp_path: Path) -> None:
    store = FakeSubagentStore(tmp_path / "subagents")
    runtime = FakeRuntimeSubagent(store, "agent1")
    state = FakeState(todos=[])
    session = FakeSessionSubagentWithToolset(state, runtime)

    state_file = store.instance_dir("agent1") / "state.json"
    state_file.write_text(
        json.dumps(
            {
                "todos": [
                    {
                        "title": "Parent",
                        "status": "in_progress",
                        "children": [
                            {"title": "Child", "status": "pending"},
                            {"title": "Done child", "status": "done"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    todos = prompt_mod._get_session_todos(session)

    assert len(todos) == 1
    assert todos[0].title == "Parent"
    assert todos[0].status == "in_progress"
    assert [(c.title, c.status) for c in todos[0].children] == [
        ("Child", "pending"),
        ("Done child", "done"),
    ]


def test_export_todo_list_to_json(tmp_path: Path, monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    todos = [
        TodoItemState(title="Analyze requirement", status="pending"),
        TodoItemState(title="Implement helper", status="in_progress"),
        TodoItemState(title="Run tests", status="done"),
    ]
    session = FakeSessionWithCLI(has_set_todo=True, todos=todos)
    export_path = tmp_path / "todos.json"

    asyncio.run(
        prompt_mod.prompt_async(
            "hello",
            session=session,
            info_print=False,
            export_todo_list_path=export_path,
        )
    )

    assert export_path.exists()
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported == [
        {"title": "Analyze requirement", "status": "pending"},
        {"title": "Implement helper", "status": "in_progress"},
        {"title": "Run tests", "status": "done"},
    ]
    # Todos are cleared after exporting.
    assert session._cli.session.state.todos == []


def test_invalid_export_path_prints_error_and_clears(monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    errors: list[str] = []
    monkeypatch.setattr(prompt_mod.base, "print_error", errors.append)

    todos = [TodoItemState(title="task", status="pending")]
    session = FakeSessionWithCLI(has_set_todo=True, todos=todos)

    asyncio.run(
        prompt_mod.prompt_async(
            "hello",
            session=session,
            info_print=False,
            export_todo_list_path=Path("todos.txt"),
        )
    )

    assert any("Invalid todo list export path" in e for e in errors)
    # Falls back to default clear behavior.
    assert session._cli.session.state.todos == []


def test_export_session_todos_for_subagent(tmp_path: Path) -> None:
    store = FakeSubagentStore(tmp_path / "subagents")
    runtime = FakeRuntimeSubagent(store, "agent1")
    state = FakeState(todos=[])
    session = FakeSessionSubagentWithToolset(state, runtime)

    state_file = store.instance_dir("agent1") / "state.json"
    state_file.write_text(
        json.dumps({"todos": [{"title": "Subagent task", "status": "pending"}]})
    )

    export_path = tmp_path / "exported.json"
    asyncio.run(prompt_mod._export_session_todos(session, export_path))

    assert export_path.exists()
    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported == [{"title": "Subagent task", "status": "pending"}]
    # Source todos must remain untouched.
    data = json.loads(state_file.read_text(encoding="utf-8"))
    assert data["todos"] == [{"title": "Subagent task", "status": "pending"}]


def test_export_todo_list_includes_children(tmp_path: Path, monkeypatch: Any) -> None:
    """Exported JSON preserves the `children` nesting field."""
    _suppress_stream(monkeypatch)
    from types import SimpleNamespace

    todos = [
        SimpleNamespace(
            title="Parent",
            status="in_progress",
            children=[
                SimpleNamespace(title="Child", status="pending"),
            ],
        )
    ]
    session = FakeSessionWithCLI(has_set_todo=True, todos=todos)
    export_path = tmp_path / "todos.json"

    asyncio.run(
        prompt_mod.prompt_async(
            "hello",
            session=session,
            info_print=False,
            export_todo_list_path=export_path,
        )
    )

    exported = json.loads(export_path.read_text(encoding="utf-8"))
    assert exported == [
        {
            "title": "Parent",
            "status": "in_progress",
            "children": [{"title": "Child", "status": "pending"}],
        }
    ]


def test_multilevel_unfinished_todos_do_not_add_turns_and_are_cleared(
    monkeypatch: Any,
) -> None:
    _suppress_stream(monkeypatch)
    todo = SimpleNamespace(
        title="Level 0",
        status="in_progress",
        children=[
            SimpleNamespace(
                title="Level 1",
                status="pending",
                children=[
                    SimpleNamespace(title="Level 2", status="pending"),
                ],
            ),
        ],
    )
    session = FakeSessionWithCLI(has_set_todo=True, todos=[todo], closing_rounds=5)
    run_single = AsyncMock(return_value=True)
    monkeypatch.setattr(prompt_mod, "_run_single_prompt", run_single)

    asyncio.run(
        prompt_mod.prompt_async("hello", session=session, info_print=False, goal=True)
    )

    run_single.assert_awaited_once()
    assert session.prompts == []
    assert session._cli.session.state.todos == []


class FakePlannerSessionForPlan:
    def __init__(self, plan_file: Path) -> None:
        self._cancel_event = None
        self.prompts: list[str] = []
        self._plan_file = plan_file
        self._custom_data: dict[str, Any] = {}

    def get_custom_data(self) -> dict[str, Any]:
        return self._custom_data

    async def prompt(self, prompt_str: str, *, merge_wire_messages: bool = False) -> Any:
        self.prompts.append(prompt_str)
        if not self._plan_file.exists():
            self._plan_file.write_text("# Plan\n\n1. Do thing\n", encoding="utf-8")
        yield TextPart(text="plan output")

    def cancel(self) -> None:
        pass


class FakeExecutionSessionForPlan:
    def __init__(self) -> None:
        self.prompts: list[str] = []


def test_prompt_plan_async_prompts_execution_agent(tmp_path: Path, monkeypatch: Any) -> None:
    _suppress_stream(monkeypatch)
    plan_file = tmp_path / "plan.md"
    planner_session = FakePlannerSessionForPlan(plan_file)
    execution_session = FakeExecutionSessionForPlan()

    prompt_async_calls: list[tuple[str, Any, dict[str, Any]]] = []

    async def fake_create_session_async(*args: Any, **kwargs: Any) -> Any:
        return planner_session

    def fake_create_default_session() -> Any:
        return execution_session

    async def fake_create_default_session_async(*args: Any, **kwargs: Any) -> Any:
        return execution_session

    async def fake_close_session_async(session: Any) -> None:
        pass

    async def fake_prompt_async(prompt_str: str, session: Any, **kwargs: Any) -> None:
        prompt_async_calls.append((prompt_str, session, kwargs))
        session.prompts.append(prompt_str)

    monkeypatch.setattr(prompt_mod, "_create_session_async", fake_create_session_async)
    monkeypatch.setattr(prompt_mod, "_create_default_session", fake_create_default_session)
    monkeypatch.setattr(prompt_mod, "_create_default_session_async", fake_create_default_session_async)
    monkeypatch.setattr(prompt_mod, "close_session_async", fake_close_session_async)
    monkeypatch.setattr(prompt_mod, "prompt_async", fake_prompt_async)
    # ``os.startfile`` only exists on Windows; create it so the code under
    # test can be exercised on any platform.
    monkeypatch.setattr(prompt_mod.os, "startfile", lambda _path: None, raising=False)
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: "y")

    asyncio.run(prompt_mod.prompt_plan_async("test requirement", plan_file))

    # The planner was used to generate the plan.
    assert len(planner_session.prompts) >= 1

    # No planner export or todo import should happen
    planner_export_calls = [
        (p, s, k) for p, s, k in prompt_async_calls
        if s is planner_session and k.get("export_todo_list_path") is not None
    ]
    assert len(planner_export_calls) == 0

    # Execution prompts should implement the plan — and nothing else: the
    # machine-sent "review the plan" follow-up prompt was removed on purpose.
    assert any("implement the plan" in p for p in execution_session.prompts)
    assert not any("Review this plan" in p for p in execution_session.prompts)
    assert not any("Review the plan in" in p for p in execution_session.prompts)
    execution_prompts = [p for p in execution_session.prompts if p]
    assert len(execution_prompts) == 1, execution_prompts


def test_prompt_plan_async_falls_back_to_main_provider_without_sub_providers(tmp_path: Path, monkeypatch: Any) -> None:
    """When no `sub_providers` are configured, the planner session falls back
    to the main provider settings instead of failing with an empty provider dict.
    """
    _suppress_stream(monkeypatch)
    plan_file = tmp_path / "plan.md"
    planner_session = FakePlannerSessionForPlan(plan_file)
    execution_session = FakeExecutionSessionForPlan()

    captured_kwargs: dict[str, Any] = {}

    async def fake_create_session_async(*args: Any, **kwargs: Any) -> Any:
        captured_kwargs.update(kwargs)
        return planner_session

    async def fake_create_default_session_async(*args: Any, **kwargs: Any) -> Any:
        return execution_session

    async def fake_close_session_async(session: Any) -> None:
        pass

    async def fake_prompt_async(prompt_str: str, session: Any, **kwargs: Any) -> None:
        session.prompts.append(prompt_str)

    monkeypatch.setattr(prompt_mod, "_create_session_async", fake_create_session_async)
    monkeypatch.setattr(prompt_mod, "_create_default_session_async", fake_create_default_session_async)
    monkeypatch.setattr(prompt_mod, "close_session_async", fake_close_session_async)
    monkeypatch.setattr(prompt_mod, "prompt_async", fake_prompt_async)
    monkeypatch.setattr(prompt_mod.os, "startfile", lambda _path: None, raising=False)
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: "y")

    # No sub-providers configured at all — only a main provider.
    main_provider = {
        "model": "deepseek-v4-flash-official",
        "max_context_size": 1048576,
        "url": "http://v2.open.venus.oa.com/llmproxy",
        "type": "openai_legacy",
        "api_key": "key",
    }
    monkeypatch.setattr(prompt_mod.base, "_default_sub_providers", [])
    monkeypatch.setattr(prompt_mod.base, "_default_provider", dict(main_provider))

    asyncio.run(prompt_mod.prompt_plan_async("test requirement", plan_file))

    provider_dict = captured_kwargs.get("provider_dict", {})
    # The planner session must inherit the main provider settings.
    assert provider_dict.get("type") == "openai_legacy"
    assert provider_dict.get("model") == "deepseek-v4-flash-official"
    assert provider_dict.get("url") == "http://v2.open.venus.oa.com/llmproxy"


def test_prompt_plan_async_uses_planner_sub_provider_when_present(tmp_path: Path, monkeypatch: Any) -> None:
    """A configured planner sub-provider still wins over the main provider."""
    _suppress_stream(monkeypatch)
    plan_file = tmp_path / "plan.md"
    planner_session = FakePlannerSessionForPlan(plan_file)
    execution_session = FakeExecutionSessionForPlan()

    captured_kwargs: dict[str, Any] = {}

    async def fake_create_session_async(*args: Any, **kwargs: Any) -> Any:
        captured_kwargs.update(kwargs)
        return planner_session

    async def fake_create_default_session_async(*args: Any, **kwargs: Any) -> Any:
        return execution_session

    async def fake_close_session_async(session: Any) -> None:
        pass

    async def fake_prompt_async(prompt_str: str, session: Any, **kwargs: Any) -> None:
        session.prompts.append(prompt_str)

    monkeypatch.setattr(prompt_mod, "_create_session_async", fake_create_session_async)
    monkeypatch.setattr(prompt_mod, "_create_default_session_async", fake_create_default_session_async)
    monkeypatch.setattr(prompt_mod, "close_session_async", fake_close_session_async)
    monkeypatch.setattr(prompt_mod, "prompt_async", fake_prompt_async)
    monkeypatch.setattr(prompt_mod.os, "startfile", lambda _path: None, raising=False)
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: "y")

    planner_provider = {
        "model": "planner-model",
        "max_context_size": 65536,
        "url": "http://planner.example.com",
        "type": "openai_legacy",
        "role": "planner",
    }
    monkeypatch.setattr(prompt_mod.base, "_default_sub_providers", [dict(planner_provider)])
    monkeypatch.setattr(
        prompt_mod.base, "_default_provider",
        {"model": "main-model", "max_context_size": 1048576, "url": "http://main.example.com", "type": "openai_legacy"},
    )

    asyncio.run(prompt_mod.prompt_plan_async("test requirement", plan_file))

    provider_dict = captured_kwargs.get("provider_dict", {})
    assert provider_dict.get("model") == "planner-model"
    assert provider_dict.get("url") == "http://planner.example.com"


class TestCurrentPromptOnRuntime:
    """``runtime.current_prompt`` is stored for the todo tool, never for reminders."""

    def test_current_prompt_set_before_prompt_runs(self, monkeypatch: Any) -> None:
        _suppress_stream(monkeypatch)
        todos = [TodoItemState(title="task", status="pending")]
        session = FakeSessionWithCLI(todos=todos)
        seen: list[str | None] = []

        async def fake_run_single_prompt(*args: Any, **kwargs: Any) -> bool:
            seen.append(session._cli._runtime.current_prompt)
            return True

        monkeypatch.setattr(
            prompt_mod, "_run_single_prompt", AsyncMock(side_effect=fake_run_single_prompt)
        )

        asyncio.run(
            prompt_mod.prompt_async("my prompt", session=session, info_print=False, goal=True)
        )

        assert seen == ["my prompt"]
        assert session._cli._runtime.current_prompt == "my prompt"

    def test_current_prompt_not_truncated_on_runtime(self, monkeypatch: Any) -> None:
        _suppress_stream(monkeypatch)
        long_prompt = "A" * 150 + "B" * 150  # 300 chars
        session = FakeSessionWithCLI(
            todos=[TodoItemState(title="task", status="pending")],
            current_prompt="stale prompt",
        )

        asyncio.run(
            prompt_mod.prompt_async(long_prompt, session=session, info_print=False, goal=True)
        )

        assert session._cli._runtime.current_prompt == long_prompt
        assert session.prompts == [long_prompt]

    def test_prompt_without_runtime_attribute_still_completes(self, monkeypatch: Any) -> None:
        _suppress_stream(monkeypatch)
        session = FakeSessionWithCLI(todos=[TodoItemState(title="task", status="pending")])
        del session._cli._runtime
        run_single = AsyncMock(return_value=True)
        monkeypatch.setattr(prompt_mod, "_run_single_prompt", run_single)

        asyncio.run(
            prompt_mod.prompt_async("hello", session=session, info_print=False, goal=True)
        )

        run_single.assert_awaited_once()
        assert session._cli.session.state.todos == []


class TestPromptAsyncSetsCurrentPrompt:
    """Verify prompt_async stores current_prompt on the runtime."""

    def test_sets_current_prompt_on_runtime(self, monkeypatch: Any) -> None:
        """After prompt_async, runtime.current_prompt equals the prompt_str."""
        _suppress_stream(monkeypatch)
        todos = [TodoItemState(title="task", status="pending")]
        session = FakeSessionWithCLI(todos=todos)

        asyncio.run(prompt_mod.prompt_async("hello world", session=session, info_print=False))

        assert getattr(session._cli._runtime, "current_prompt", None) == "hello world"

    def test_current_prompt_persists_through_prompt_flow(self, monkeypatch: Any) -> None:
        """current_prompt is set before the main prompt runs."""
        _suppress_stream(monkeypatch)

        captured_prompt_during_run: list[str] = []
        original_prompt = FakeSessionWithCLI.prompt

        async def intercept_prompt(self: Any, prompt: str, **kwargs: Any) -> Any:
            rt = getattr(self._cli, "_runtime", None)
            cp = getattr(rt, "current_prompt", None) if rt is not None else None
            captured_prompt_during_run.append(cp or "")
            async for msg in original_prompt(self, prompt, **kwargs):
                yield msg

        monkeypatch.setattr(FakeSessionWithCLI, "prompt", intercept_prompt)

        todos = [TodoItemState(title="task", status="pending")]
        session = FakeSessionWithCLI(todos=todos)

        asyncio.run(prompt_mod.prompt_async("my prompt", session=session, info_print=False))

        assert any("my prompt" == cp for cp in captured_prompt_during_run), \
            f"current_prompt should be set before prompt runs, got: {captured_prompt_during_run}"
