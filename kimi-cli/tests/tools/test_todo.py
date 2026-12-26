"""Tests for TodoList tool."""

from __future__ import annotations

import pytest

from kimi_cli.soul.agent import Runtime
from kimi_cli.tools.todo import Params, Todo, TodoList
from kosong.tooling import ToolReturnValue


@pytest.fixture
def todo_list_tool(runtime: Runtime) -> TodoList:
    """Create a TodoList tool instance with runtime."""
    return TodoList(runtime)


class TestTodoListOutputNotEmpty:
    """Regression test for issue #1710: TodoList storm.

    The root cause is that TodoList returned output="" which meant the model
    only saw '<system>Todo list updated</system>' — no confirmation of what it
    saved. This led to repeated calls (a "storm") especially when Shell was disabled.
    """

    async def test_write_mode_returns_nonempty_output(self, todo_list_tool: TodoList):
        """When todos are provided, the tool must return a non-empty output
        so the model gets meaningful feedback (not just 'Todo list updated')."""
        params = Params(
            todos=[
                Todo(content="Analyze code", status="pending", notes=""),
                Todo(content="Write tests", status="in_progress", notes=""),
                Todo(content="Read requirements", status="done", notes=""),
            ]
        )
        result = await todo_list_tool(params)
        assert not result.is_error
        # The critical assertion: output must NOT be empty
        assert result.output != "", (
            "TodoList output must not be empty — this is the root cause of issue #1710. "
            "The model needs to see confirmation of the todo state it just set."
        )
        assert result.message == "Todo list updated."

    async def test_read_mode_returns_current_todos(self, todo_list_tool: TodoList):
        """When no todos are provided (None), the tool should return the current
        todo list from persistent storage, including status."""
        # First write some todos
        write_params = Params(
            todos=[
                Todo(content="Task A", status="pending", notes=""),
                Todo(content="Task B", status="done", notes=""),
            ]
        )
        await todo_list_tool(write_params)

        # Then read without providing todos
        read_params = Params(todos=None)
        result = await todo_list_tool(read_params)
        assert not result.is_error
        assert "Task A" in result.output
        assert "Task B" in result.output
        assert "pending" in result.output
        assert "done" in result.output

    async def test_read_mode_empty_list(self, todo_list_tool: TodoList):
        """Reading with no prior todos should return a clear empty message."""
        read_params = Params(todos=None)
        result = await todo_list_tool(read_params)
        assert not result.is_error
        assert result.output  # non-empty even when no todos

    async def test_default_mode_is_append(self, todo_list_tool: TodoList):
        """Calling Params(todos=[...]) without mode should merge (append behavior)."""
        await todo_list_tool(Params(todos=[Todo(content="Old task", status="pending", notes="")]))

        result = await todo_list_tool(
            Params(todos=[Todo(content="Old task", status="done", notes="")])
        )
        assert not result.is_error
        assert "mode='overwrite'" not in result.message

        read = await todo_list_tool(Params(todos=None))
        assert "[done] Old task" in read.output

    async def test_explicit_append_mode_merges(self, todo_list_tool: TodoList):
        """Calling Params(todos=[...], mode='append') should merge into existing list."""
        await todo_list_tool(Params(todos=[Todo(content="Old task", status="pending", notes="")]))

        result = await todo_list_tool(
            Params(todos=[Todo(content="Old task", status="done", notes="")], mode="append")
        )
        assert not result.is_error
        assert "mode='overwrite'" not in result.message

        read = await todo_list_tool(Params(todos=None))
        assert "[done] Old task" in read.output

    async def test_write_empty_list_replaces_with_force(self, todo_list_tool: TodoList):
        """Passing an empty list [] with mode='replace' + force=True clears all todos."""
        # Write some todos first
        write_params = Params(todos=[Todo(content="Task A", status="pending", notes="")])
        await todo_list_tool(write_params)

        # Clear with empty list + replace mode + force
        clear_params = Params(todos=[], mode="replace", force=True)
        result = await todo_list_tool(clear_params)
        assert not result.is_error
        assert result.output == (
            "Todo list replaced (0 total: 0 done, 0 in progress, 0 pending)"
        )
        assert "force=True" in result.message

        # Verify cleared
        read_params = Params(todos=None)
        result = await todo_list_tool(read_params)
        assert isinstance(result.output, str)
        assert "empty" in result.output.lower() or result.output.strip() == "Todo list is empty."

    async def test_write_empty_list_default_mode_is_noop(self, todo_list_tool: TodoList):
        """Passing an empty list [] with default mode (append) is a no-op: the
        list is left unchanged. Emptying the list now requires mode='clear'."""
        write_params = Params(todos=[Todo(content="Task A", status="pending", notes="")])
        await todo_list_tool(write_params)

        noop_params = Params(todos=[])
        result = await todo_list_tool(noop_params)
        assert not result.is_error
        assert "unchanged" in result.output
        assert result.message == "No todos provided; todo list unchanged."

        read_params = Params(todos=None)
        result = await todo_list_tool(read_params)
        assert "Task A" in result.output
        assert "[pending] Task A" in result.output

    async def test_replace_without_force_when_old_not_done_errors(self, todo_list_tool: TodoList):
        """mode='replace' when old todos are not all done errors."""
        write_params = Params(todos=[Todo(content="Task A", status="pending", notes="")])
        await todo_list_tool(write_params)

        replace_params = Params(
            todos=[Todo(content="New task", status="pending", notes="")], mode="replace"
        )
        result = await todo_list_tool(replace_params)
        assert result.is_error
        assert "Cannot replace todos" in result.output
        assert "Task A" in result.output

    async def test_replace_without_force_when_all_old_done_succeeds(
        self, todo_list_tool: TodoList
    ):
        """mode='replace' succeeds when all old todos are done."""
        write_params = Params(todos=[Todo(content="Task A", status="done", notes="")])
        await todo_list_tool(write_params)

        replace_params = Params(
            todos=[Todo(content="New task", status="pending", notes="")], mode="replace"
        )
        result = await todo_list_tool(replace_params)
        assert not result.is_error
        assert "New task" in str(result.display)
        assert "Task A" not in str(result.display)

    async def test_write_empty_list_when_all_done_clears(self, todo_list_tool: TodoList):
        """mode='clear' with an empty list when all old todos are done clears."""
        write_params = Params(todos=[Todo(content="Task A", status="done", notes="")])
        await todo_list_tool(write_params)

        clear_params = Params(todos=[], mode="clear")
        result = await todo_list_tool(clear_params)
        assert not result.is_error
        assert result.output == "Todo list cleared (0 total: 0 done, 0 in progress, 0 pending)"

        read_params = Params(todos=None)
        result = await todo_list_tool(read_params)
        assert "empty" in result.output.lower()

    async def test_root_todos_persisted_to_disk(self, todo_list_tool: TodoList, runtime: Runtime):
        """Write mode should persist todos to disk via SessionState."""
        from kimi_cli.session_state import load_session_state

        params = Params(
            todos=[
                Todo(content="Disk task", status="in_progress", notes=""),
                Todo(content="Another task", status="done", notes=""),
            ]
        )
        await todo_list_tool(params)

        # Verify by loading directly from disk, bypassing in-memory state
        disk_state = load_session_state(runtime.session.dir)
        assert len(disk_state.todos) == 2
        assert disk_state.todos[0].title == "Disk task"
        assert disk_state.todos[0].status == "in_progress"
        assert disk_state.todos[1].title == "Another task"
        assert disk_state.todos[1].status == "done"

    async def test_write_mode_display_block(self, todo_list_tool: TodoList):
        """Write mode should still produce TodoDisplayBlock for UI rendering."""
        from kimi_cli.tools.display import TodoDisplayBlock

        params = Params(todos=[Todo(content="UI task", status="pending", notes="")])
        result = await todo_list_tool(params)
        assert len(result.display) == 1
        assert isinstance(result.display[0], TodoDisplayBlock)
        assert result.display[0].items[0].title == "UI task"

    async def test_read_mode_no_display_block(self, todo_list_tool: TodoList):
        """Read mode should not produce display blocks (no UI side-effect)."""
        read_params = Params(todos=None)
        result = await todo_list_tool(read_params)
        assert result.display == []


class TestTodoListActiveSummary:
    """Tests for the active-todo summary appended to successful writes."""

    async def test_write_outputs_pending_and_in_progress_summary(self, todo_list_tool: TodoList):
        """Successful writes list pending and in_progress todos in output."""
        params = Params(
            todos=[
                Todo(content="Pending task", status="pending", notes=""),
                Todo(content="In progress task", status="in_progress", notes=""),
                Todo(content="Done task", status="done", notes=""),
            ]
        )
        result = await todo_list_tool(params)
        assert not result.is_error
        assert "- [pending] Pending task" in result.output
        assert "- [in progress] In progress task" in result.output
        assert "Done task" not in result.output

    async def test_write_summary_omits_done_items(self, todo_list_tool: TodoList):
        """When all todos are done, no active summary is emitted but all-done reminder appears."""
        params = Params(todos=[Todo(content="Only done", status="done", notes="")])
        result = await todo_list_tool(params)
        assert not result.is_error
        assert result.output.startswith(
            "Todo list updated (1 total: 1 done, 0 in progress, 0 pending)"
        )
        assert "All todos are done." in result.output
        assert "All todos are done." in result.message

    async def test_write_summary_preserved_when_all_done(self, todo_list_tool: TodoList):
        """Marking all active todos as done removes the active summary and shows all-done reminder."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Active A", status="pending", notes=""),
                    Todo(content="Active B", status="in_progress", notes=""),
                ]
            )
        )

        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Active A", status="done", notes=""),
                    Todo(content="Active B", status="done", notes=""),
                ]
            )
        )
        assert not result.is_error
        assert result.output.startswith(
            "Todo list updated (2 total: 2 done, 0 in progress, 0 pending)"
        )
        assert "All todos are done." in result.output
        assert "All todos are done." in result.message

    async def test_write_summary_with_force_warning(self, todo_list_tool: TodoList):
        """Warning from force=True is in message; active summary is in output."""
        await todo_list_tool(Params(todos=[Todo(content="Old task", status="pending", notes="")]))
        params = Params(
            todos=[
                Todo(content="Forced pending", status="pending", notes=""),
                Todo(content="Forced in progress", status="in_progress", notes=""),
            ],
            mode="replace",
            force=True,
        )
        result = await todo_list_tool(params)
        assert not result.is_error
        assert result.output.startswith("Todo list replaced")
        assert "- [pending] Forced pending" in result.output
        assert "- [in progress] Forced in progress" in result.output
        assert "mode" not in result.output
        assert "force=True" in result.message

    async def test_write_summary_order_matches_persisted_order(self, todo_list_tool: TodoList):
        """Active todos are listed in the exact order they appear after the write."""
        params = Params(
            todos=[
                Todo(content="First", status="pending", notes=""),
                Todo(content="Second", status="in_progress", notes=""),
                Todo(content="Third", status="pending", notes=""),
                Todo(content="Fourth", status="done", notes=""),
                Todo(content="Fifth", status="pending", notes=""),
            ]
        )
        result = await todo_list_tool(params)
        assert not result.is_error

        active_lines = [line for line in result.output.splitlines() if line.startswith("- [")]
        assert active_lines == [
            "- [pending] First",
            "- [in progress] Second",
            "- [pending] Third",
            "- [pending] Fifth",
        ]

    @pytest.mark.parametrize("goal", [False, True])
    async def test_all_done_review_is_scoped_to_goal(
        self, todo_list_tool: TodoList, runtime: Runtime, goal: bool
    ):
        from kimi_cli.config import cli_goal_mode

        runtime.current_prompt = "Implement Task A"
        with cli_goal_mode.set(goal):
            write = await todo_list_tool(
                Params(todos=[Todo(content="Task A", status="done", notes="")])
            )
            read = await todo_list_tool(Params(todos=None))
        for result in (write, read):
            assert not result.is_error
            for text in (result.output, result.message):
                assert "All todos are done." in text
                assert ("Please review the requirements again" in text) is goal
                assert ("Implement Task A" in text) is goal

    async def test_write_mode_all_done_shows_reminder(self, todo_list_tool: TodoList):
        """Write mode when all todos are done shows all-done reminder."""
        result = await todo_list_tool(
            Params(todos=[Todo(content="Single done", status="done", notes="")])
        )
        assert not result.is_error
        assert "All todos are done." in result.output
        assert "All todos are done." in result.message

    async def test_read_mode_not_all_done_no_reminder(self, todo_list_tool: TodoList):
        """Read mode when not all todos are done does not show all-done reminder."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Pending task", status="pending", notes=""),
                    Todo(content="Done task", status="done", notes=""),
                ]
            )
        )
        result = await todo_list_tool(Params(todos=None))
        assert not result.is_error
        assert "All todos are done." not in result.output
        assert "Current todo list displayed." in result.message


class TestTodoListIncrementalUpdate:
    """Test incremental update behavior when new todos are a subset of old."""

    async def test_incremental_update_status(self, todo_list_tool: TodoList):
        """Updating a subset of todos should only change their statuses."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="pending", notes=""),
                    Todo(content="B", status="in_progress", notes=""),
                    Todo(content="C", status="pending", notes=""),
                ]
            )
        )

        # Update only B and C
        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="B", status="done", notes=""),
                    Todo(content="C", status="in_progress", notes=""),
                ]
            )
        )
        assert not result.is_error

        # Read back and verify
        read_result = await todo_list_tool(Params(todos=None))
        assert "[pending] A" in read_result.output
        assert "[done] B" in read_result.output
        assert "[in_progress] C" in read_result.output

    async def test_incremental_update_preserves_order(self, todo_list_tool: TodoList):
        """Incremental update should preserve the original order of todos."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="First", status="pending", notes=""),
                    Todo(content="Second", status="pending", notes=""),
                    Todo(content="Third", status="pending", notes=""),
                ]
            )
        )

        # Update in reverse order
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Third", status="done", notes=""),
                    Todo(content="First", status="done", notes=""),
                ]
            )
        )

        read_result = await todo_list_tool(Params(todos=None))
        lines = read_result.output.splitlines()
        assert lines[1] == "- [done] First"
        assert lines[2] == "- [pending] Second"
        assert lines[3].startswith("- [done] Third")

    async def test_single_item_patch(self, todo_list_tool: TodoList):
        """Passing a single Todo instance should update just that item."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="pending", notes=""),
                    Todo(content="B", status="pending", notes=""),
                ]
            )
        )

        # Pass single Todo, not a list
        result = await todo_list_tool(Params(todos=Todo(content="B", status="done", notes="")))
        assert not result.is_error

        read_result = await todo_list_tool(Params(todos=None))
        assert "[pending] A" in read_result.output
        assert "[done] B" in read_result.output


class TestTodoListValidation:
    """Test validation rules for new todos."""

    async def test_duplicate_titles_rejected(self, todo_list_tool: TodoList):
        """Duplicate titles in new todos should return an error."""
        params = Params(
            todos=[
                Todo(content="Task A", status="pending", notes=""),
                Todo(content="Task B", status="in_progress", notes=""),
                Todo(content="Task A", status="done", notes=""),
            ]
        )
        result = await todo_list_tool(params)
        assert result.is_error
        assert "Duplicate todo titles found" in result.output


    async def test_todo_count_limit(self, todo_list_tool: TodoList):
        """More than 4096 todos should return an error."""
        todos = [Todo(content=f"Task {i}", status="pending", notes="") for i in range(4097)]
        params = Params(todos=todos)
        result = await todo_list_tool(params)
        assert result.is_error
        assert "exceeds maximum limit of 4096" in result.output

    async def test_replace_with_force_outputs_warning(self, todo_list_tool: TodoList):
        """force=True on mode='replace' should include a warning in the message."""
        await todo_list_tool(Params(todos=[Todo(content="Old task", status="pending", notes="")]))
        params = Params(
            todos=[Todo(content="Task", status="pending", notes="")], mode="replace", force=True
        )
        result = await todo_list_tool(params)
        assert not result.is_error
        assert "force=True" in result.message

    async def test_status_regression_blocked(self, todo_list_tool: TodoList):
        """Changing a done todo back to pending/in_progress should be blocked."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="pending", notes=""),
                    Todo(content="B", status="done", notes=""),
                ]
            )
        )

        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="done", notes=""),
                    Todo(content="B", status="pending", notes=""),
                ]
            )
        )
        assert result.is_error
        assert "Cannot regress completed todos" in result.output

        # No partial save on regression error: state stays as it was before the call
        read_result = await todo_list_tool(Params(todos=None))
        assert "[done] B" in read_result.output
        assert "[pending] A" in read_result.output


class TestTodoListNewListValidation:
    """Test error behavior when new todos contain items not in the old list."""

    async def test_new_todo_with_old_incomplete_appends(self, todo_list_tool: TodoList):
        """Append mode adds brand-new titles to the end of the existing list."""
        await todo_list_tool(Params(todos=[Todo(content="Old task", status="pending", notes="")]))

        result = await todo_list_tool(
            Params(todos=[Todo(content="New task", status="pending", notes="")])
        )
        assert not result.is_error

        read_result = await todo_list_tool(Params(todos=None))
        assert "[pending] Old task" in read_result.output
        assert "[pending] New task" in read_result.output

    async def test_new_todo_when_all_old_done_appends(self, todo_list_tool: TodoList):
        """Append mode keeps existing done items and appends new titles."""
        await todo_list_tool(Params(todos=[Todo(content="Old task", status="done", notes="")]))

        result = await todo_list_tool(
            Params(todos=[Todo(content="New task", status="pending", notes="")])
        )
        assert not result.is_error

        read_result = await todo_list_tool(Params(todos=None))
        assert "New task" in read_result.output
        assert "Old task" in read_result.output

    async def test_replace_with_force_bypasses_validation(self, todo_list_tool: TodoList):
        """mode='replace' + force=True should bypass the incomplete-todo check."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Old task", status="pending", notes=""),
                    Todo(content="Another old", status="in_progress", notes=""),
                ]
            )
        )

        result = await todo_list_tool(
            Params(
                todos=[Todo(content="New task", status="done", notes="")],
                mode="replace",
                force=True,
            )
        )
        assert not result.is_error

        read_result = await todo_list_tool(Params(todos=None))
        assert "New task" in read_result.output
        assert "Old task" not in read_result.output

    async def test_new_todo_mixed_with_old_titles_merges(self, todo_list_tool: TodoList):
        """Overlapping titles merge instead of erroring."""
        await todo_list_tool(Params(todos=[Todo(content="Keep me", status="pending", notes="")]))

        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Keep me", status="done", notes=""),
                    Todo(content="Brand new", status="pending", notes=""),
                ]
            )
        )
        assert not result.is_error
        assert "Keep me" in str(result.display)
        assert "Brand new" in str(result.display)

    async def test_subset_update_does_not_error(self, todo_list_tool: TodoList):
        """A strict subset of old titles should always succeed (incremental update)."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="pending", notes=""),
                    Todo(content="B", status="pending", notes=""),
                ]
            )
        )

        result = await todo_list_tool(Params(todos=[Todo(content="A", status="done", notes="")]))
        assert not result.is_error

    async def test_new_todo_when_old_empty_succeeds(self, todo_list_tool: TodoList):
        """Writing new todos when old list is empty should never error."""
        result = await todo_list_tool(
            Params(todos=[Todo(content="New task", status="pending", notes="")])
        )
        assert not result.is_error

    async def test_clear_when_old_empty_succeeds(self, todo_list_tool: TodoList):
        """Writing an empty list when old list is empty should succeed."""
        result = await todo_list_tool(Params(todos=[]))
        assert not result.is_error

    async def test_single_todo_when_old_empty_succeeds(self, todo_list_tool: TodoList):
        """Writing a single Todo when old list is empty should succeed."""
        result = await todo_list_tool(
            Params(todos=Todo(content="Only task", status="in_progress", notes=""))
        )
        assert not result.is_error


class TestTodoListSubagent:
    """Test TodoList behavior in subagent context."""

    async def test_subagent_uses_independent_storage(self, runtime: Runtime):
        """Subagent todos should be stored independently from root agent."""
        # Create root tool and set a todo
        root_tool = TodoList(runtime)
        await root_tool(Params(todos=[Todo(content="Root task", status="pending", notes="")]))

        # Create a subagent runtime
        subagent_runtime = runtime.copy_for_subagent(
            agent_id="test-sub-1",
            subagent_type="coder",
        )
        # Initialize the subagent instance directory
        assert subagent_runtime.subagent_store is not None
        subagent_runtime.subagent_store.instance_dir("test-sub-1", create=True)

        sub_tool = TodoList(subagent_runtime)

        # Subagent should start with empty todos
        result = await sub_tool(Params(todos=None))
        assert isinstance(result.output, str)
        assert "empty" in result.output.lower() or "Root task" not in result.output

        # Subagent writes its own todo
        await sub_tool(Params(todos=[Todo(content="Sub task", status="in_progress", notes="")]))
        result = await sub_tool(Params(todos=None))
        assert "Sub task" in result.output

        # Root agent should still have its own todo
        result = await root_tool(Params(todos=None))
        assert "Root task" in result.output
        assert "Sub task" not in result.output

    async def test_subagent_no_store_or_id_returns_error(self, runtime: Runtime):
        """When subagent_store or subagent_id is None, save returns an error."""
        subagent_runtime = runtime.copy_for_subagent(
            agent_id="test-sub-2",
            subagent_type="coder",
        )
        # Force store/id to None to simulate edge case
        subagent_runtime.subagent_store = None
        subagent_runtime.subagent_id = None

        tool = TodoList(subagent_runtime)

        # Write should return error since state file is unavailable
        result = await tool(Params(todos=[Todo(content="Ghost task", status="pending", notes="")]))
        assert result.is_error
        assert "Unable to save subagent todos" in result.output

        # Read should return empty
        result = await tool(Params(todos=None))
        assert not result.is_error
        assert isinstance(result.output, str)
        assert "empty" in result.output.lower()

    async def test_corrupted_subagent_state_file(self, runtime: Runtime):
        """Corrupted subagent state.json should be handled gracefully."""
        subagent_runtime = runtime.copy_for_subagent(
            agent_id="test-sub-3",
            subagent_type="coder",
        )
        assert subagent_runtime.subagent_store is not None
        instance_dir = subagent_runtime.subagent_store.instance_dir("test-sub-3", create=True)

        # Write corrupted JSON to state.json
        state_file = instance_dir / "state.json"
        state_file.write_text("not valid json {{{", encoding="utf-8")

        tool = TodoList(subagent_runtime)

        # Read should return empty (corrupted file treated as empty)
        result = await tool(Params(todos=None))
        assert not result.is_error
        assert isinstance(result.output, str)
        assert "empty" in result.output.lower()

        # Write should overwrite the corrupted file successfully
        result = await tool(Params(todos=[Todo(content="Recovery task", status="pending", notes="")]))
        assert not result.is_error

        # Verify recovery
        result = await tool(Params(todos=None))
        assert "Recovery task" in result.output

    async def test_subagent_malformed_individual_item(self, runtime: Runtime):
        """Malformed individual items in state.json should be skipped, valid ones preserved."""
        import json

        subagent_runtime = runtime.copy_for_subagent(
            agent_id="test-sub-4",
            subagent_type="coder",
        )
        assert subagent_runtime.subagent_store is not None
        instance_dir = subagent_runtime.subagent_store.instance_dir("test-sub-4", create=True)

        # Write JSON with one valid and one invalid todo item
        state_file = instance_dir / "state.json"
        state_file.write_text(
            json.dumps(
                {
                    "todos": [
                        {"title": "Valid task", "status": "pending"},
                        {"bad": "item"},  # missing title and status
                        {"title": "Also valid", "status": "done"},
                    ]
                }
            ),
            encoding="utf-8",
        )

        tool = TodoList(subagent_runtime)
        result = await tool(Params(todos=None))
        assert not result.is_error
        assert "Valid task" in result.output
        assert "Also valid" in result.output
        # The malformed item should be silently skipped
        assert "bad" not in result.output

    async def test_subagent_incremental_update(self, runtime: Runtime):
        """Incremental update should work in subagent context."""
        subagent_runtime = runtime.copy_for_subagent(
            agent_id="test-sub-incr",
            subagent_type="coder",
        )
        assert subagent_runtime.subagent_store is not None
        subagent_runtime.subagent_store.instance_dir("test-sub-incr", create=True)

        tool = TodoList(subagent_runtime)
        await tool(
            Params(
                todos=[
                    Todo(content="Sub A", status="pending", notes=""),
                    Todo(content="Sub B", status="pending", notes=""),
                ]
            )
        )

        # Incremental update
        result = await tool(Params(todos=[Todo(content="Sub A", status="done", notes="")]))
        assert not result.is_error

        read_result = await tool(Params(todos=None))
        assert "[done] Sub A" in read_result.output
        assert "[pending] Sub B" in read_result.output

    async def test_subagent_new_list_with_incomplete_appends(self, runtime: Runtime):
        """Append mode in subagent context appends brand-new titles."""
        subagent_runtime = runtime.copy_for_subagent(
            agent_id="test-sub-err",
            subagent_type="coder",
        )
        assert subagent_runtime.subagent_store is not None
        subagent_runtime.subagent_store.instance_dir("test-sub-err", create=True)

        tool = TodoList(subagent_runtime)
        await tool(Params(todos=[Todo(content="Sub task", status="in_progress", notes="")]))

        result = await tool(Params(todos=[Todo(content="New sub task", status="pending", notes="")]))
        assert not result.is_error

        read_result = await tool(Params(todos=None))
        assert "Sub task" in read_result.output
        assert "New sub task" in read_result.output


# --- Additional comprehensive tests ---


class TestTodoListFuzzyMatching:
    """Test fuzzy title matching and non-blocking warnings."""

    async def test_new_todo_typo_returns_nonblocking_warning(self, todo_list_tool: TodoList):
        """A typo in a new todo title warns but still appends the new title."""
        await todo_list_tool(
            Params(todos=[Todo(content="Implement feature", status="pending", notes="")])
        )

        result = await todo_list_tool(
            Params(todos=[Todo(content="Implement featuer", status="pending", notes="")])
        )
        assert not result.is_error
        assert "looks like existing" in result.message
        assert "Implement featuer" in result.message
        assert "Implement feature" in result.message

        read = await todo_list_tool(Params(todos=None))
        assert "[pending] Implement feature" in read.output
        assert "[pending] Implement featuer" in read.output

    async def test_new_todo_no_match_appends_without_warning(self, todo_list_tool: TodoList):
        """A completely unrelated title appends cleanly with no warning."""
        await todo_list_tool(Params(todos=[Todo(content="Old task", status="pending", notes="")]))

        result = await todo_list_tool(
            Params(todos=[Todo(content="Completely unrelated", status="pending", notes="")])
        )
        assert not result.is_error
        assert "looks like existing" not in result.message

        read = await todo_list_tool(Params(todos=None))
        assert "[pending] Old task" in read.output
        assert "[pending] Completely unrelated" in read.output

    def test_find_nearest_titles_helper_directly(self):
        """_find_nearest_titles should return nearest string matches."""
        nearest = TodoList._find_nearest_titles(["foo bar"], ["foo baz", "qux"], top_k=1)
        assert "foo bar" in nearest
        assert len(nearest["foo bar"]) == 1
        assert nearest["foo bar"][0].choice == "foo baz"

        empty_candidates = TodoList._find_nearest_titles(["foo"], [], top_k=1)
        assert empty_candidates == {"foo": []}

    def test_find_nearest_titles_exact_match(self):
        """An exact title should match itself."""
        nearest = TodoList._find_nearest_titles(["exact title"], ["exact title", "other"], top_k=1)
        assert nearest["exact title"][0].choice == "exact title"
        assert nearest["exact title"][0].score == 100.0

    def test_find_nearest_titles_typo(self):
        """A minor typo should return the correct title."""
        nearest = TodoList._find_nearest_titles(
            ["Implement featuer"], ["Implement feature", "Write tests"], top_k=1
        )
        assert nearest["Implement featuer"][0].choice == "Implement feature"
        assert nearest["Implement featuer"][0].score >= 60.0

    def test_find_nearest_titles_unrelated_returns_empty(self):
        """A completely unrelated title should return no suggestions."""
        nearest = TodoList._find_nearest_titles(["Completely unrelated"], ["Old task"], top_k=1)
        assert nearest["Completely unrelated"] == []

    def test_find_nearest_titles_word_reorder(self):
        """Reordered words with the same vocabulary still match."""
        nearest = TodoList._find_nearest_titles(["bug fix"], ["fix bug", "write tests"], top_k=1)
        assert nearest["bug fix"][0].choice == "fix bug"
        assert nearest["bug fix"][0].score >= 60.0

    def test_find_nearest_titles_processor_and_cutoff(self):
        """Optional processor and score_cutoff parameters are respected."""
        nearest = TodoList._find_nearest_titles(
            ["UPPER CASE"],
            ["upper case", "other"],
            top_k=1,
            score_cutoff=85.0,
            processor=str.lower,
        )
        assert nearest["UPPER CASE"][0].choice == "upper case"
        assert nearest["UPPER CASE"][0].score == 100.0

        # With a strict cutoff, a case-only difference should not match without
        # the processor, but the processor makes it match.
        no_processor = TodoList._find_nearest_titles(
            ["UPPER CASE"],
            ["upper case"],
            top_k=1,
            score_cutoff=85.0,
        )
        assert no_processor["UPPER CASE"] == []

    async def test_fuzzy_suggestions_in_subagent_context(self, runtime: Runtime):
        """Fuzzy warnings work as non-blocking messages in a subagent."""
        subagent_runtime = runtime.copy_for_subagent(
            agent_id="test-sub-fuzzy",
            subagent_type="coder",
        )
        assert subagent_runtime.subagent_store is not None
        subagent_runtime.subagent_store.instance_dir("test-sub-fuzzy", create=True)

        tool = TodoList(subagent_runtime)
        await tool(Params(todos=[Todo(content="Sub task", status="in_progress", notes="")]))

        result = await tool(Params(todos=[Todo(content="Sub taks", status="pending", notes="")]))
        assert not result.is_error
        assert "looks like existing" in result.message
        assert "Sub taks" in result.message
        assert "Sub task" in result.message

        read = await tool(Params(todos=None))
        assert "[in_progress] Sub task" in read.output
        assert "[pending] Sub taks" in read.output


class TestTodoListFuzzyAppendWarning:
    """Test fuzzy near-match warnings in append mode are non-blocking."""

    async def test_typo_in_append_mode_returns_warning(self, todo_list_tool: TodoList):
        """A minor typo warns, but the exact original stays and the typo is appended."""
        await todo_list_tool(
            Params(todos=[Todo(content="Implement feature", status="pending", notes="")])
        )

        result = await todo_list_tool(
            Params(todos=[Todo(content="Implement featuer", status="done", notes="")])
        )
        assert not result.is_error
        assert "looks like existing" in result.message
        assert "Implement featuer" in result.message
        assert "Implement feature" in result.message

        read = await todo_list_tool(Params(todos=None))
        assert "[pending] Implement feature" in read.output
        assert "[done] Implement featuer" in read.output

    async def test_word_reorder_is_a_conflict_not_a_duplicate(self, todo_list_tool: TodoList):
        """The same words in a new order is the same task: refuse, don't append."""
        await todo_list_tool(Params(todos=[Todo(content="Fix bug", status="pending", notes="")]))
        result = await todo_list_tool(
            Params(todos=[Todo(content="Bug fix", status="done", notes="")])
        )
        assert result.is_error
        assert 'near-duplicate of the existing "Fix bug"' in result.output
        assert '"status":"done"' in result.output  # the payload to send instead
        read = await todo_list_tool(Params(todos=None))
        assert "[pending] Fix bug" in read.output
        assert "Bug fix" not in read.output

    async def test_word_reorder_with_on_conflict_append(self, todo_list_tool: TodoList):
        """The escape hatch really does add the second item."""
        await todo_list_tool(Params(todos=[Todo(content="Fix bug", status="pending", notes="")]))
        added = await todo_list_tool.call(
            {"todos": [{"title": "Bug fix", "status": "done"}], "on_conflict": "append"}
        )
        assert not added.is_error, added.message
        read = await todo_list_tool(Params(todos=None))
        assert "[pending] Fix bug" in read.output
        assert "[done] Bug fix" in read.output

    async def test_case_only_difference_is_a_conflict(self, todo_list_tool: TodoList):
        """A case-only difference is the same item; on_conflict decides."""
        await todo_list_tool(
            Params(todos=[Todo(content="Implement Feature", status="pending", notes="")])
        )
        result = await todo_list_tool(
            Params(todos=[Todo(content="implement feature", status="done", notes="")])
        )
        assert result.is_error
        assert "near-duplicate" in result.output
        reuse = await todo_list_tool.call(
            {
                "todos": [{"title": "implement feature", "status": "done"}],
                "on_conflict": "reuse",
            }
        )
        assert not reuse.is_error, reuse.message
        read = await todo_list_tool(Params(todos=None))
        assert "[done] Implement Feature" in read.output
        assert "implement feature" not in read.output

    async def test_mixed_exact_and_fuzzy_returns_warning(self, todo_list_tool: TodoList):
        """Exact matches update; fuzzy near-matches append with a warning."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Exact match", status="pending", notes=""),
                    Todo(content="Fuzzy match", status="pending", notes=""),
                ]
            )
        )

        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Exact match", status="done", notes=""),
                    Todo(content="Fuzzy macth", status="done", notes=""),
                ]
            )
        )
        assert not result.is_error
        assert "looks like existing" in result.message
        assert "Fuzzy macth" in result.message
        assert "Fuzzy match" in result.message

        read = await todo_list_tool(Params(todos=None))
        assert "[done] Exact match" in read.output
        assert "[pending] Fuzzy match" in read.output
        assert "[done] Fuzzy macth" in read.output

    async def test_unrelated_title_appends_cleanly(self, todo_list_tool: TodoList):
        """A clearly unrelated title appends without any warning."""
        await todo_list_tool(Params(todos=[Todo(content="Old task", status="pending", notes="")]))

        result = await todo_list_tool(
            Params(todos=[Todo(content="Completely unrelated", status="pending", notes="")])
        )
        assert not result.is_error
        assert "looks like existing" not in result.message

        read = await todo_list_tool(Params(todos=None))
        assert "[pending] Old task" in read.output
        assert "[pending] Completely unrelated" in read.output


class TestTodoListNotes:
    """Tests for notes behavior and mode synonyms."""


    async def test_in_progress_output_includes_notes(self, todo_list_tool: TodoList):
        params = Params(
            todos=[
                Todo(content="Pending task", status="pending", notes=""),
                Todo(content="Active task", status="in_progress", notes="Working on tests"),
                Todo(content="Done task", status="done", notes=""),
            ]
        )
        result = await todo_list_tool(params)
        assert not result.is_error
        assert "- [in progress] Active task" in result.output
        assert "Notes: Working on tests" in result.output
        assert "Notes:" not in result.output.split("- [pending]")[1].split("\n")[0]

    async def test_in_progress_without_notes_omits_notes_line(self, todo_list_tool: TodoList):
        params = Params(todos=[Todo(content="Active task", status="in_progress", notes="")])
        result = await todo_list_tool(params)
        assert not result.is_error
        assert "- [in progress] Active task" in result.output
        assert "Notes:" not in result.output

    async def test_read_mode_includes_in_progress_notes(self, todo_list_tool: TodoList):
        await todo_list_tool(
            Params(todos=[Todo(content="Active task", status="in_progress", notes="Details here")])
        )
        result = await todo_list_tool(Params(todos=None))
        assert "Notes: Details here" in result.output

    async def test_merge_preserves_old_notes_when_new_notes_empty(self, todo_list_tool: TodoList):
        await todo_list_tool(
            Params(todos=[Todo(content="Task A", status="pending", notes="Keep me")])
        )
        result = await todo_list_tool(
            Params(todos=[Todo(content="Task A", status="in_progress", notes="")])
        )
        assert not result.is_error
        read = await todo_list_tool(Params(todos=None))
        assert "Notes: Keep me" in read.output


class TestTodoListInternals:
    """Test internal helper methods directly."""

    def test_find_duplicate_titles(self):
        """_find_duplicate_titles returns all duplicates or None."""
        from kimi_cli.tools.todo import TodoList

        assert TodoList._find_duplicate_titles([]) is None
        assert (
            TodoList._find_duplicate_titles([Todo(content="A", status="pending", notes="")]) is None
        )
        assert (
            TodoList._find_duplicate_titles(
                [
                    Todo(content="A", status="pending", notes=""),
                    Todo(content="B", status="done", notes=""),
                ]
            )
            is None
        )
        assert TodoList._find_duplicate_titles(
            [
                Todo(content="A", status="pending", notes=""),
                Todo(content="B", status="done", notes=""),
                Todo(content="A", status="in_progress", notes=""),
            ]
        ) == ["A"]
        assert TodoList._find_duplicate_titles(
            [
                Todo(content="A", status="pending", notes=""),
                Todo(content="B", status="done", notes=""),
                Todo(content="A", status="in_progress", notes=""),
                Todo(content="B", status="pending", notes=""),
            ]
        ) == ["A", "B"]

    def test_merge_node_updates_notes_when_filled_and_different(self) -> None:
        """An upsert replaces filled-in notes and applies the sent status."""
        tool = TodoList.__new__(TodoList)
        old = Todo(title="A", status="pending", notes="old notes")
        new = Todo.model_validate({"title": "A", "status": "done", "notes": "new notes"})
        merged = tool._merge_node(old, new, Params(), [])
        assert isinstance(merged, Todo)
        assert (merged.title, merged.status, merged.notes) == ("A", "done", "new notes")

    def test_merge_node_keeps_old_notes_when_new_none_or_empty(self) -> None:
        """Omitted or blank notes keep what is stored (non-destructive upsert)."""
        tool = TodoList.__new__(TodoList)
        old = Todo(title="A", status="pending", notes="old notes")
        for payload in ({"title": "A", "status": "done"}, {"title": "A", "notes": ""}):
            merged = tool._merge_node(old, Todo.model_validate(payload), Params(), [])
            assert isinstance(merged, Todo)
            assert merged.notes == "old notes"

    def test_merge_node_keeps_status_when_not_sent(self) -> None:
        """An upsert that omits `status` must not reset progress."""
        tool = TodoList.__new__(TodoList)
        old = Todo(title="A", status="done", notes="n")
        merged = tool._merge_node(old, Todo.model_validate({"title": "A", "notes": "x"}), Params(), [])
        assert isinstance(merged, Todo)
        assert merged.status == "done"

    def test_upsert_in_container_updates_existing_and_appends_new(self) -> None:
        tool = TodoList.__new__(TodoList)
        container = [Todo(title="A", status="pending", notes="")]
        out, summary = tool._upsert_in_container(
            container, Todo.model_validate({"title": "A", "status": "done"}), Params(), [], where="todos[0]"
        )
        assert not isinstance(out, ToolReturnValue)
        assert [t.status for t in out] == ["done"]
        assert summary == 'Updated "A" (status=done).'
        out2, summary2 = tool._upsert_in_container(
            list(out), Todo.model_validate({"title": "B"}), Params(), [], where="todos[1]"
        )
        assert not isinstance(out2, ToolReturnValue)
        assert [t.title for t in out2] == ["A", "B"]
        assert summary2 == "Created \"B\"."

    def test_upsert_rejects_near_duplicate_titles_by_default(self) -> None:
        """Same words, different numbering = the same task re-declared."""
        tool = TodoList.__new__(TodoList)
        container = [Todo(title="1. README lines 55-63", status="pending", notes="")]
        out, _ = tool._upsert_in_container(
            container,
            Todo.model_validate({"title": "README: lines 55-63", "status": "done"}),
            Params(),
            [],
            where="todos[0]",
        )
        assert isinstance(out, ToolReturnValue) and out.is_error
        assert "README lines 55-63" in out.output

    def test_upsert_allows_numbered_siblings(self) -> None:
        """"Task 10" is not "Task 0": different words, no conflict."""
        tool = TodoList.__new__(TodoList)
        container = [Todo(title="Task 0", status="pending", notes="")]
        out, _ = tool._upsert_in_container(
            container, Todo.model_validate({"title": "Task 10"}), Params(), [], where="todos[1]"
        )
        assert not isinstance(out, ToolReturnValue)
        assert [t.title for t in out] == ["Task 0", "Task 10"]

    def test_find_conflict_matches_reordered_words_only(self) -> None:
        tool = TodoList.__new__(TodoList)
        container = [Todo(title="Fix login bug in auth", status="pending", notes="")]
        probe = lambda t: tool._find_conflict(t, container)  # noqa: E731
        assert probe("auth fix login bug in") == "Fix login bug in auth"
        assert probe("1. Fix login bug in auth") == "Fix login bug in auth"
        assert probe("FIX LOGIN BUG IN AUTH") == "Fix login bug in auth"
        assert probe("Fix login bug in auth.py") is None  # a different word
        assert probe("Fix logout bug in auth") is None

class TestTodoListRegression:
    """Test edge cases around status regression and overwrite mode."""

    async def test_regression_allowed_with_force(self, todo_list_tool: TodoList):
        """mode='replace' + force=True allows regressing done todos."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="pending", notes=""),
                    Todo(content="B", status="done", notes=""),
                ]
            )
        )

        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="done", notes=""),
                    Todo(content="B", status="pending", notes=""),
                ],
                mode="replace",
                force=True,
            )
        )
        assert not result.is_error
        assert "force=True" in result.message

        read = await todo_list_tool(Params(todos=None))
        assert "[pending] B" in read.output

    async def test_multiple_duplicate_titles(self, todo_list_tool: TodoList):
        """Multiple duplicate titles are still rejected."""
        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="pending", notes=""),
                    Todo(content="B", status="pending", notes=""),
                    Todo(content="C", status="pending", notes=""),
                    Todo(content="B", status="done", notes=""),
                    Todo(content="D", status="pending", notes=""),
                ]
            )
        )
        assert result.is_error
        assert "Duplicate todo titles found" in result.output

    async def test_all_done_replace_with_mixed_old_new(self, todo_list_tool: TodoList):
        """When all old are done, new list with mix of old (still done) and new titles works."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Old A", status="done", notes=""),
                    Todo(content="Old B", status="done", notes=""),
                ]
            )
        )

        # Old A stays done, New C is added — no regression
        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Old A", status="done", notes=""),
                    Todo(content="New C", status="in_progress", notes=""),
                ]
            )
        )
        assert not result.is_error

        read = await todo_list_tool(Params(todos=None))
        assert "Old A" in read.output
        assert "Old B" in read.output
        assert "New C" in read.output

    async def test_display_block_on_regression_error(self, todo_list_tool: TodoList):
        """Regression error response includes TodoDisplayBlock."""
        from kimi_cli.tools.display import TodoDisplayBlock

        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="pending", notes=""),
                    Todo(content="B", status="done", notes=""),
                ]
            )
        )

        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="done", notes=""),
                    Todo(content="B", status="pending", notes=""),
                ]
            )
        )
        assert result.is_error
        assert len(result.display) == 1
        assert isinstance(result.display[0], TodoDisplayBlock)
        items = result.display[0].items
        assert any(i.title == "A" and i.status == "done" for i in items)
        assert any(i.title == "B" and i.status == "done" for i in items)

    async def test_update_all_to_done_then_replace(self, todo_list_tool: TodoList):
        """Mark all as done, then replace with completely new list."""
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="pending", notes=""),
                    Todo(content="B", status="in_progress", notes=""),
                ]
            )
        )

        # Mark all done
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="done", notes=""),
                    Todo(content="B", status="done", notes=""),
                ]
            )
        )

        # Replace with new list using replace (all old todos are done)
        result = await todo_list_tool(
            Params(todos=[Todo(content="C", status="pending", notes="")], mode="replace")
        )
        assert not result.is_error

        read = await todo_list_tool(Params(todos=None))
        assert "[pending] C" in read.output
        assert "[done] A" not in read.output
        assert "[done] B" not in read.output
        # The replaced done todos are archived rather than silently dropped
        assert "Archived: 2 completed todo(s)." in read.output


class TestTodoListReplaceForceMode:
    """Test the replace write mode and its force flag (incl. legacy spellings)."""

    async def test_replace_with_force_replaces_incomplete_todos(self, todo_list_tool: TodoList):
        await todo_list_tool(Params(todos=[Todo(content="Old task", status="pending", notes="")]))
        result = await todo_list_tool(
            Params(
                todos=[Todo(content="New task", status="done", notes="")],
                mode="replace",
                force=True,
            )
        )
        assert not result.is_error
        assert "force=True" in result.message
        read = await todo_list_tool(Params(todos=None))
        assert "New task" in read.output
        assert "Old task" not in read.output

    async def test_replace_with_force_on_empty_list_no_warning(self, todo_list_tool: TodoList):
        """When the existing todo list is empty, a force replace should not warn."""
        result = await todo_list_tool(
            Params(
                todos=[Todo(content="New task", status="pending", notes="")],
                mode="replace",
                force=True,
            )
        )
        assert not result.is_error
        assert "force_overwrite" not in result.message
        assert "force=True" not in result.message
        assert result.message == "Todo list replaced."

    async def test_legacy_force_overwrite_mode_still_accepted(self, todo_list_tool: TodoList):
        """Legacy mode='force_overwrite' maps to mode='replace' + force=True."""
        await todo_list_tool(Params(todos=[Todo(content="Old task", status="pending", notes="")]))
        result = await todo_list_tool(
            Params(todos=[Todo(content="New task", status="done", notes="")], mode="force_overwrite")
        )
        assert not result.is_error
        assert "force=True" in result.message
        read = await todo_list_tool(Params(todos=None))
        assert "New task" in read.output
        assert "Old task" not in read.output

    async def test_legacy_overwrite_mode_maps_to_replace(self, todo_list_tool: TodoList):
        """Legacy mode='overwrite' maps to replace (all-done guard preserved)."""
        # Unfinished old todos block the legacy overwrite spelling.
        await todo_list_tool(Params(todos=[Todo(content="Old task", status="pending", notes="")]))
        result = await todo_list_tool(
            Params(todos=[Todo(content="New task", status="done", notes="")], mode="overwrite")
        )
        assert result.is_error
        assert "Cannot replace todos" in result.output


class TestTodoListCallingJsonString:
    """Regression tests for JSON-string todos passed through the tool-call layer.

    Some callers serialize ``todos`` as a JSON string instead of a nested object/list.
    TodoList should parse these strings and treat them the same as native dict/list input.
    """

    async def test_todos_as_json_string_accepted(self, todo_list_tool: TodoList):
        """A JSON-array string for ``todos`` should be parsed and accepted."""
        result = await todo_list_tool.call(
            {
                "mode": "overwrite",
                "todos": '[{"title": "Build DXC", "status": "in_progress"}]',
            }
        )
        assert not result.is_error
        assert "Build DXC" in result.message or "Build DXC" in result.output

        read = await todo_list_tool(Params(todos=None))
        assert "[in_progress] Build DXC" in read.output

    async def test_single_todo_as_json_string_accepted(self, todo_list_tool: TodoList):
        """A JSON-object string representing a single todo should be accepted."""
        result = await todo_list_tool.call(
            {
                "mode": "overwrite",
                "todos": '{"title": "Build DXC", "status": "in_progress"}',
            }
        )
        assert not result.is_error
        assert "Build DXC" in result.message or "Build DXC" in result.output

    async def test_repairable_json_string_accepted(self, todo_list_tool: TodoList):
        """A string with a repairable JSON syntax error should be fixed and accepted."""
        result = await todo_list_tool.call(
            {
                "mode": "overwrite",
                "todos": '[{"title": "Build DXC", "status": "in_progress"',  # missing closing bracket
            }
        )
        assert not result.is_error
        assert "Build DXC" in result.message or "Build DXC" in result.output

    async def test_invalid_json_string_returns_validation_error(self, todo_list_tool: TodoList):
        """A JSON string that parses to an invalid todo structure should still error."""
        result = await todo_list_tool.call(
            {
                "mode": "overwrite",
                "todos": "[1, 2, 3]",
            }
        )
        assert result.is_error

    async def test_plain_string_becomes_one_item(self, todo_list_tool: TodoList):
        """A bare string for `todos` is one item, not a validation error."""
        result = await todo_list_tool.call(
            {
                "todos": "just a plain title",
            }
        )
        assert not result.is_error, result.message
        assert "just a plain title" in result.output


class TestTodoListEmptyBody:
    """Regression tests for empty or malformed tool arguments."""

    async def test_empty_dict_returns_current_list(self, todo_list_tool: TodoList):
        """Calling TodoList with an empty object should enter read mode."""
        result = await todo_list_tool.call({})
        assert not result.is_error
        assert isinstance(result.output, str)

    async def test_none_arguments_return_validation_error(self, todo_list_tool: TodoList):
        """A literal null/None argument should be a validation error, not a crash."""
        from kosong.tooling.error import ToolValidateError

        result = await todo_list_tool.call(None)
        assert isinstance(result, ToolValidateError)
        assert "JSON object" in result.message

    async def test_list_arguments_return_validation_error(self, todo_list_tool: TodoList):
        """A list argument should be a validation error, not a crash."""
        from kosong.tooling.error import ToolValidateError

        result = await todo_list_tool.call([])
        assert isinstance(result, ToolValidateError)
        assert "JSON object" in result.message

    async def test_tuple_like_arguments_return_validation_error(self, todo_list_tool: TodoList):
        """A tuple-like argument should be a validation error, not a raw dict() crash."""
        from kosong.tooling.error import ToolValidateError

        result = await todo_list_tool.call([("a", "b", "c")])
        assert isinstance(result, ToolValidateError)
        assert "JSON object" in result.message


class TestTodoListProgressCounters:
    """Tests for the progress-counter stats line on successful writes."""

    async def test_success_output_contains_counts_line(self, todo_list_tool: TodoList):
        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="done", notes=""),
                    Todo(content="B", status="in_progress", notes=""),
                    Todo(content="C", status="pending", notes=""),
                    Todo(content="D", status="pending", notes=""),
                ]
            )
        )
        assert not result.is_error
        assert result.output.startswith(
            "Todo list updated (4 total: 1 done, 1 in progress, 2 pending)"
        )

    async def test_counts_correct_after_merge(self, todo_list_tool: TodoList):
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="pending", notes=""),
                    Todo(content="B", status="pending", notes=""),
                ]
            )
        )
        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="done", notes=""),
                    Todo(content="C", status="in_progress", notes=""),
                ]
            )
        )
        assert not result.is_error
        assert result.output.startswith(
            "Todo list updated (3 total: 1 done, 1 in progress, 1 pending)"
        )


class TestTodoListInProgressConstraint:
    """Tests for single in_progress enforcement."""

    async def test_multiple_in_progress_rejected(self, todo_list_tool: TodoList):
        """Multiple in_progress items should be rejected when auto_fix=False."""
        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="in_progress", notes=""),
                    Todo(content="B", status="in_progress", notes=""),
                    Todo(content="C", status="in_progress", notes=""),
                ],
                auto_fix=False,
            )
        )
        assert result.is_error
        assert "Multiple items are in_progress" in result.output

    async def test_auto_fix_resolves_conflict(self, todo_list_tool: TodoList):
        """auto_fix=True resolves multiple in_progress by marking extras as done.

        The LAST in_progress item (the current focus) is kept; earlier ones are
        demoted to done.
        """
        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="in_progress", notes=""),
                    Todo(content="B", status="in_progress", notes=""),
                ],
                auto_fix=True,
            )
        )
        assert not result.is_error
        assert "Auto-fixed \"A\"" in result.message
        assert "keeping \"B\" in_progress" in result.message
        read = await todo_list_tool(Params(todos=None))
        assert "[in_progress] B" in read.output or "[in progress] B" in read.output
        assert "[done] A" in read.output or "[done]" in read.output

    async def test_auto_fix_keeps_last_in_progress(self, todo_list_tool: TodoList):
        """Regression: auto-fix must keep the LAST in_progress item, not the first.

        Mirrors a real harness log: the agent sent a full list where the current
        focus (Phase 4) and a stale in_progress item (Phase 2) were both marked
        in_progress. The old auto-fix kept the FIRST one (Phase 2) and demoted
        Phase 4 to done, so the agent's follow-up correction ("Phase 2 done,
        Phase 4 in_progress") hit the regression guard and required force=True.
        """
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Phase 1 — Baseline", status="done", notes=""),
                    Todo(content="Phase 2 — File I/O", status="in_progress", notes=""),
                    Todo(content="Phase 3 — Shell", status="done", notes=""),
                    Todo(content="Phase 4 — Cross-cutting", status="pending", notes=""),
                    Todo(content="Phase 5 — Tests", status="pending", notes=""),
                    Todo(content="Phase 6 — Verification", status="pending", notes=""),
                ],
                mode="replace",
                force=True,
            )
        )
        # Next full-list write: Phase 2 still in_progress (stale) and the agent
        # activates Phase 4 (the current focus) — exactly the log scenario.
        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Phase 1 — Baseline", status="done", notes=""),
                    Todo(content="Phase 2 — File I/O", status="in_progress", notes=""),
                    Todo(content="Phase 3 — Shell", status="done", notes=""),
                    Todo(content="Phase 4 — Cross-cutting", status="in_progress", notes=""),
                    Todo(content="Phase 5 — Tests", status="pending", notes=""),
                    Todo(content="Phase 6 — Verification", status="pending", notes=""),
                ]
            )
        )
        assert not result.is_error
        read = await todo_list_tool(Params(todos=None))
        assert "[in_progress] Phase 4" in read.output, (
            "the current focus must stay in_progress, not the stale first item"
        )
        assert "[done] Phase 2" in read.output, (
            "the stale in_progress item must be auto-fixed to done"
        )
        # The agent's correction must succeed WITHOUT force: no regression guard
        # error, because Phase 4 was never wrongly demoted.
        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Phase 1 — Baseline", status="done", notes=""),
                    Todo(content="Phase 2 — File I/O", status="done", notes=""),
                    Todo(content="Phase 3 — Shell", status="done", notes=""),
                    Todo(content="Phase 4 — Cross-cutting", status="in_progress", notes=""),
                    Todo(content="Phase 5 — Tests", status="pending", notes=""),
                    Todo(content="Phase 6 — Verification", status="pending", notes=""),
                ]
            )
        )
        assert not result.is_error
        assert "Cannot regress completed todos" not in result.output

    async def test_auto_fix_demotes_child_in_progress(self, todo_list_tool: TodoList):
        """Auto-fix must demote extra in_progress items nested under children too.

        The single-in_progress constraint is global across the whole tree; the
        auto-fix must keep exactly one in_progress node wherever it lives.
        """
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Parent", status="in_progress", notes="", children=[
                        Todo(content="Child", status="in_progress", notes=""),
                    ]),
                    Todo(content="Sibling", status="in_progress", notes=""),
                ]
            )
        )
        assert not (await todo_list_tool(Params(todos=None))).is_error
        read = await todo_list_tool(Params(todos=None))
        # DFS pre-order: Parent, Child, Sibling — the LAST in_progress (Sibling)
        # is kept; Parent and Child are demoted to done.
        assert "[done] Parent" in read.output
        assert "  - [done] Child" in read.output
        assert "[in_progress] Sibling" in read.output

    async def test_single_in_progress_no_error(self, todo_list_tool: TodoList):
        """Single in_progress item should work without error."""
        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="A", status="in_progress", notes=""),
                    Todo(content="B", status="pending", notes=""),
                ]
            )
        )
        assert not result.is_error

    async def test_force_bypasses_single_in_progress(self, todo_list_tool: TodoList):
        """force=True should bypass the single in_progress constraint."""
        result = await todo_list_tool(
            Params(
                todos=[
                    Todo(content="X", status="in_progress", notes=""),
                    Todo(content="Y", status="in_progress", notes=""),
                ],
                mode="replace",
                force=True,
            )
        )
        assert not result.is_error


class TestTodoListActionableErrors:
    """Tests for next-step hints appended to blocking errors."""

    async def test_regression_error_contains_next_step(self, todo_list_tool: TodoList):
        await todo_list_tool(Params(todos=[Todo(content="B", status="done", notes="")]))

        result = await todo_list_tool(
            Params(todos=[Todo(content="B", status="pending", notes="")])
        )
        assert result.is_error
        assert "Cannot regress completed todos" in result.output
        assert "Next step:" in result.output
        assert "force=True" in result.output

    async def test_clear_error_contains_next_step(self, todo_list_tool: TodoList):
        await todo_list_tool(Params(todos=[Todo(content="A", status="pending", notes="")]))

        result = await todo_list_tool(Params(todos=[], mode="clear"))
        assert result.is_error
        assert "Cannot clear todos" in result.output
        assert "Next step:" in result.output
        assert "force=True" in result.output


class TestTodoListReadTruncation:
    """Tests for read-mode output truncation on very long lists."""

    async def test_read_truncates_after_100_items(self, todo_list_tool: TodoList):
        todos = [Todo(content=f"Task {i:03d}", status="pending", notes="") for i in range(150)]
        await todo_list_tool(Params(todos=todos, mode="replace", force=True))

        result = await todo_list_tool(Params(todos=None))
        assert not result.is_error
        shown = [line for line in result.output.splitlines() if line.startswith("- [")]
        assert len(shown) == 100
        assert shown[0] == "- [pending] Task 000"
        assert shown[-1] == "- [pending] Task 099"
        assert "... and 50 more (150 pending, 0 in_progress, 0 done total)" in result.output

    async def test_read_no_truncation_at_100_items(self, todo_list_tool: TodoList):
        todos = [Todo(content=f"Task {i:03d}", status="pending", notes="") for i in range(100)]
        await todo_list_tool(Params(todos=todos, mode="replace", force=True))

        result = await todo_list_tool(Params(todos=None))
        assert not result.is_error
        shown = [line for line in result.output.splitlines() if line.startswith("- [")]
        assert len(shown) == 100
        assert "... and" not in result.output


class TestTodoListArchive:
    """Tests for auto-archiving of completed todos on replace/clear."""

    async def test_replace_archives_done_todos(self, todo_list_tool: TodoList):
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Done A", status="done", notes=""),
                    Todo(content="Done B", status="done", notes=""),
                ]
            )
        )

        result = await todo_list_tool(
            Params(todos=[Todo(content="Fresh", status="pending", notes="")], mode="replace")
        )
        assert not result.is_error

        read = await todo_list_tool(Params(todos=None))
        assert "[pending] Fresh" in read.output
        assert "Archived: 2 completed todo(s)." in read.output

    async def test_clear_archives_done_todos(self, todo_list_tool: TodoList):
        await todo_list_tool(Params(todos=[Todo(content="Done A", status="done", notes="")]))

        result = await todo_list_tool(Params(todos=[], mode="clear"))
        assert not result.is_error

        read = await todo_list_tool(Params(todos=None))
        assert "empty" in read.output.lower()
        assert "Archived: 1 completed todo(s)." in read.output

    async def test_force_replace_archives_only_dropped_done_todos(
        self, todo_list_tool: TodoList
    ):
        await todo_list_tool(
            Params(
                todos=[
                    Todo(content="Done kept", status="done", notes=""),
                    Todo(content="Done dropped", status="done", notes=""),
                    Todo(content="Pending dropped", status="pending", notes=""),
                ]
            )
        )

        result = await todo_list_tool(
            Params(
                todos=[Todo(content="Done kept", status="pending", notes="")],
                mode="replace",
                force=True,
            )
        )
        assert not result.is_error

        read = await todo_list_tool(Params(todos=None))
        # Only "Done dropped" is archived: kept titles and unfinished items are not.
        assert "Archived: 1 completed todo(s)." in read.output

    async def test_append_merge_does_not_archive(self, todo_list_tool: TodoList):
        await todo_list_tool(Params(todos=[Todo(content="Done A", status="done", notes="")]))

        result = await todo_list_tool(
            Params(todos=[Todo(content="New B", status="pending", notes="")])
        )
        assert not result.is_error

        read = await todo_list_tool(Params(todos=None))
        assert "Archived:" not in read.output

    async def test_archive_capped_at_500(self, todo_list_tool: TodoList):
        todos = [Todo(content=f"Old {i}", status="done", notes="") for i in range(550)]
        await todo_list_tool(Params(todos=todos, mode="replace", force=True))

        result = await todo_list_tool(
            Params(todos=[Todo(content="Fresh", status="pending", notes="")], mode="replace")
        )
        assert not result.is_error

        read = await todo_list_tool(Params(todos=None))
        assert "Archived: 500 completed todo(s)." in read.output

    async def test_archive_persisted_to_disk(self, todo_list_tool: TodoList, runtime: Runtime):
        from kimi_cli.session_state import load_session_state

        await todo_list_tool(Params(todos=[Todo(content="Done A", status="done", notes="")]))
        await todo_list_tool(
            Params(todos=[Todo(content="Fresh", status="pending", notes="")], mode="overwrite")
        )

        disk_state = load_session_state(runtime.session.dir)
        assert len(disk_state.archived_todos) == 1
        assert disk_state.archived_todos[0].title == "Done A"
        assert disk_state.archived_todos[0].status == "done"

    async def test_subagent_archive_on_overwrite(self, runtime: Runtime):
        subagent_runtime = runtime.copy_for_subagent(
            agent_id="test-sub-archive",
            subagent_type="coder",
        )
        assert subagent_runtime.subagent_store is not None
        subagent_runtime.subagent_store.instance_dir("test-sub-archive", create=True)

        tool = TodoList(subagent_runtime)
        await tool(Params(todos=[Todo(content="Sub done", status="done", notes="")]))
        result = await tool(
            Params(todos=[Todo(content="Sub fresh", status="pending", notes="")], mode="overwrite")
        )
        assert not result.is_error

        read = await tool(Params(todos=None))
        assert "[pending] Sub fresh" in read.output
        assert "Archived: 1 completed todo(s)." in read.output


class TestTodoListSubagentSaveFailure:
    """Tests for graceful subagent persistence failures."""

    async def test_subagent_write_failure_returns_error(
        self, runtime: Runtime, monkeypatch: pytest.MonkeyPatch
    ):
        import kimi_cli.utils.io as io_utils

        subagent_runtime = runtime.copy_for_subagent(
            agent_id="test-sub-savefail",
            subagent_type="coder",
        )
        assert subagent_runtime.subagent_store is not None
        subagent_runtime.subagent_store.instance_dir("test-sub-savefail", create=True)

        def _boom(*args: object, **kwargs: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(io_utils, "atomic_json_write", _boom)

        tool = TodoList(subagent_runtime)
        result = await tool(Params(todos=[Todo(content="Doomed", status="pending", notes="")]))
        assert result.is_error
        assert "Failed to save subagent todos" in result.output
        assert "disk full" in result.output


class TestTodoSchemaNotRecursive:
    """Regression test: providers like Moonshot reject tool parameter schemas
    containing recursive JSON Schema references (HTTP 400
    ``json_schema_refs_recursive``). The ``Todo`` model is recursive at
    runtime (``children: list[Todo]``), but the emitted schema must be
    bounded so no ``$ref`` cycle survives ``deref_json_schema``."""

    def _collect_refs(self, node: object, path: str = "$") -> list[tuple[str, str]]:
        refs: list[tuple[str, str]] = []
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "$ref":
                    refs.append((path, str(value)))
                else:
                    refs.extend(self._collect_refs(value, f"{path}.{key}"))
        elif isinstance(node, list):
            for idx, value in enumerate(node):
                refs.extend(self._collect_refs(value, f"{path}[{idx}]"))
        return refs

    def test_params_schema_derefs_without_cycles(self) -> None:
        from kosong.utils.jsonschema import deref_json_schema

        wire = deref_json_schema(Params.model_json_schema())
        assert self._collect_refs(wire) == []

    def test_tool_base_parameters_have_no_refs(self, todo_list_tool: TodoList) -> None:
        """The exact schema sent on the wire (CallableTool2 build path)."""
        assert self._collect_refs(todo_list_tool.base.parameters) == []

    def test_child_items_are_leaf_shaped(self) -> None:
        schema = Params.model_json_schema()
        todo_def = schema["$defs"]["Todo"]
        child_items = todo_def["properties"]["children"]["items"]
        # Leaf copy carries the todo fields but no nested children property.
        assert "children" not in child_items["properties"]
        assert {"title", "status", "notes"} <= set(child_items["properties"])
        # the edit-only keys make no sense inside a written sub-tree
        assert not {"rename_to", "complete", "parent"} & set(child_items["properties"])
        assert "children" not in child_items.get("required", [])

    def test_runtime_recursion_still_validates(self) -> None:
        """Schema truncation must not affect runtime nesting depth."""
        todo = Todo.model_validate(
            {
                "content": "root",
                "status": "in_progress",
                "children": [
                    {
                        "content": "a",
                        "status": "pending",
                        "children": [
                            {
                                "content": "b",
                                "status": "done",
                                "children": [{"content": "c", "status": "pending"}],
                            }
                        ],
                    }
                ],
            }
        )
        depth = 0
        node = todo
        while node.children:
            depth += 1
            node = node.children[0]
        assert depth == 3
