"""Concurrency regression test for todo_list."""

from __future__ import annotations

import asyncio

from kimi_cli.session import Session
from kimi_cli.session_state import load_session_state
from kimi_cli.tools.todo import Params, Todo, TodoList


async def test_concurrent_todo_merge_calls_keep_both(
    todo_list_tool: TodoList, session: Session
) -> None:
    r1, r2 = await asyncio.wait_for(
        asyncio.gather(
            todo_list_tool(
                Params(todos=[Todo(content="Alpha task", status="pending", notes="")])
            ),
            todo_list_tool(
                Params(todos=[Todo(content="Beta task", status="pending", notes="")])
            ),
        ),
        timeout=10,
    )
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    read = await todo_list_tool(Params(todos=None))
    assert not read.is_error
    assert "Alpha task" in read.output
    assert "Beta task" in read.output

    # Persisted state must be valid JSON with both items.
    state = load_session_state(session.dir)
    titles = {item.title for item in state.todos}
    assert {"Alpha task", "Beta task"} <= titles
