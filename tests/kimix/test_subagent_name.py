"""Sub-agent session names: required, unique while working, released when done.

The ``subagent`` tool identifies a session by its caller-provided ``name``
instead of a generated hex uuid.  Within one main agent session a name cannot
be shared by two *currently working* sub-agents, but the name is released as
soon as a run finishes (success, failure or close) so later sub-agents can use
it again.  Names in different main sessions are independent.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from kaos.path import KaosPath
from pydantic import ValidationError

from kimix.base import MessageType
from kimi_cli.tools.subagent import (
    Agent,
    AgentClose,
    AgentCloseParams,
    AgentList,
    AgentListParams,
    SubAgentParams,
    _active_names,
    _active_runs,
    _agent_entries,
    _agent_sessions,
    _child_parent,
    _children_by_parent,
)


@pytest.fixture(autouse=True)
def _clean_registries():
    def _clear() -> None:
        _active_names.clear()
        _active_runs.clear()
        _agent_entries.clear()
        _agent_sessions.clear()
        _children_by_parent.clear()
        _child_parent.clear()

    _clear()
    yield
    _clear()


def _parent(session_id: str, work_dir: Path) -> MagicMock:
    session = MagicMock()
    session.id = session_id
    session.work_dir = KaosPath(str(work_dir))
    session.custom_data = {}
    session.custom_config = {"chat_provider": None}
    session._cli = None
    return session


def _sub_session(session_id: str) -> MagicMock:
    session = MagicMock()
    session.id = session_id
    session._closed = False
    session.get_custom_config.return_value = {}
    session.close = AsyncMock()
    return session


def _capturing_prompt(seen: list[str], text: str = "done"):
    async def _mock(*, prompt_str: str, output_function: Any = None, **kwargs: Any) -> None:
        seen.append(prompt_str)
        if output_function is not None:
            output_function(text, MessageType.Text)

    return _mock


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


def test_name_is_required_and_must_be_path_safe() -> None:
    with pytest.raises(ValidationError):
        SubAgentParams(prompt="do it")  # type: ignore[call-arg]
    for bad in ("", "   ", "..", "a/b", "a\\b", "bad:name", "trailing. "):
        with pytest.raises(ValidationError):
            SubAgentParams(name=bad, prompt="do it")

    parsed = SubAgentParams(name="researcher", prompt="do it")
    assert parsed.name == "researcher"
    assert SubAgentParams.model_json_schema()["properties"]["name"]["type"] == "string"
    assert "name" in SubAgentParams.model_json_schema()["required"]


# ---------------------------------------------------------------------------
# Name becomes the session id/name (no generated hex uuid)
# ---------------------------------------------------------------------------


async def test_name_is_used_as_session_id_and_output_name(tmp_path: Path) -> None:
    parent = _parent("named-parent", tmp_path)
    captured: list[str] = []
    with (
        patch("kimix.utils._create_session_async", new_callable=AsyncMock) as mock_create,
        patch("kimix.utils.prompt_async", side_effect=_capturing_prompt(captured)),
        patch("kimix.utils.close_session_async", new_callable=AsyncMock),
    ):
        mock_create.return_value = _sub_session("researcher")
        result = await Agent(parent)(SubAgentParams(name="researcher", prompt="solo"))

    assert not result.is_error, result.message
    assert mock_create.await_args.kwargs["session_id"] == "researcher"
    assert result.extras["name"] == "researcher"
    assert result.extras["session_id"] == "researcher"
    assert "Session ID: researcher" in result.output
    assert result.extras["output_file"].endswith(".kimix_cache/temp_researcher.md")
    assert not re.search(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-", result.output)
    assert captured == ["solo"]


# ---------------------------------------------------------------------------
# Uniqueness while working, release when done
# ---------------------------------------------------------------------------


async def test_same_name_rejected_while_working_then_released(tmp_path: Path) -> None:
    parent = _parent("unique-parent", tmp_path)
    created: list[MagicMock] = []
    started = asyncio.Event()
    release = asyncio.Event()

    def fake_create(**kwargs: Any) -> MagicMock:
        session = _sub_session(kwargs["session_id"])
        created.append(session)
        return session

    async def gated_prompt(
        *, prompt_str: str, output_function: Any = None, **kwargs: Any
    ) -> None:
        if prompt_str == "first":
            started.set()
            await release.wait()
        if output_function is not None:
            output_function(f"result:{prompt_str}", MessageType.Text)

    with (
        patch(
            "kimix.utils._create_session_async",
            new_callable=AsyncMock,
            side_effect=fake_create,
        ),
        patch("kimix.utils.prompt_async", new_callable=AsyncMock, side_effect=gated_prompt),
        patch("kimix.utils.close_session_async", new_callable=AsyncMock),
    ):
        agent = Agent(parent)
        first = asyncio.create_task(agent(SubAgentParams(name="worker", prompt="first")))
        await asyncio.wait_for(started.wait(), timeout=5)

        # Same name while the first sub-agent is still working: rejected before
        # creating any session.
        conflict = await agent(SubAgentParams(name="worker", prompt="second"))
        assert conflict.is_error
        assert "worker" in conflict.message
        assert "already in use" in conflict.message
        assert "currently running" in conflict.message
        assert len(created) == 1

        release.set()
        first_result = await asyncio.wait_for(first, timeout=5)
        assert not first_result.is_error, first_result.message

        # The first sub-agent is done (and its session closed by default), so
        # the name is released for a later sub-agent.
        again = await agent(SubAgentParams(name="worker", prompt="third"))
        assert not again.is_error, again.message
        assert again.extras["session_id"] == "worker"
        assert len(created) == 2

    assert _active_names == {}
    assert _active_runs == {}


async def test_name_released_after_failed_run(tmp_path: Path) -> None:
    parent = _parent("failed-parent", tmp_path)

    async def failing_prompt(*, prompt_str: str, **kwargs: Any) -> None:
        raise RuntimeError("boom")

    with (
        patch("kimix.utils._create_session_async", new_callable=AsyncMock) as mock_create,
        patch("kimix.utils.prompt_async", new_callable=AsyncMock, side_effect=failing_prompt),
        patch("kimix.utils.close_session_async", new_callable=AsyncMock),
    ):
        mock_create.return_value = _sub_session("flaky")
        agent = Agent(parent)
        failed = await agent(SubAgentParams(name="flaky", prompt="first"))
        assert failed.is_error

        mock_create.return_value = _sub_session("flaky")
        with patch(
            "kimix.utils.prompt_async",
            new_callable=AsyncMock,
            side_effect=_capturing_prompt([]),
        ):
            retried = await agent(SubAgentParams(name="flaky", prompt="second"))
        assert not retried.is_error, retried.message

    assert _active_names == {}


async def test_same_name_allowed_in_different_main_sessions(tmp_path: Path) -> None:
    parent_a = _parent("main-a", tmp_path / "a")
    parent_b = _parent("main-b", tmp_path / "b")
    started_a = asyncio.Event()
    release = asyncio.Event()

    async def gated_prompt(
        *, prompt_str: str, output_function: Any = None, **kwargs: Any
    ) -> None:
        if prompt_str == "a":
            started_a.set()
            await release.wait()
        if output_function is not None:
            output_function("done", MessageType.Text)

    def fake_create(**kwargs: Any) -> MagicMock:
        return _sub_session(kwargs["session_id"])

    with (
        patch(
            "kimix.utils._create_session_async",
            new_callable=AsyncMock,
            side_effect=fake_create,
        ),
        patch("kimix.utils.prompt_async", new_callable=AsyncMock, side_effect=gated_prompt),
        patch("kimix.utils.close_session_async", new_callable=AsyncMock),
    ):
        task_a = asyncio.create_task(
            Agent(parent_a)(SubAgentParams(name="shared", prompt="a"))
        )
        await asyncio.wait_for(started_a.wait(), timeout=5)
        result_b = await Agent(parent_b)(SubAgentParams(name="shared", prompt="b"))
        assert not result_b.is_error, result_b.message
        release.set()
        result_a = await asyncio.wait_for(task_a, timeout=5)
        assert not result_a.is_error, result_a.message

    assert _active_names == {}


async def test_finished_kept_open_session_remains_resumable_by_name(tmp_path: Path) -> None:
    parent = _parent("resume-parent", tmp_path)
    with (
        patch("kimix.utils._create_session_async", new_callable=AsyncMock) as mock_create,
        patch("kimix.utils.prompt_async", side_effect=_capturing_prompt([])),
        patch("kimix.utils.close_session_async", new_callable=AsyncMock),
    ):
        child = _sub_session("keeper")
        mock_create.return_value = child
        agent = Agent(parent)
        first = await agent(
            SubAgentParams(name="keeper", prompt="first", close_session=False)
        )
        assert not first.is_error, first.message
        assert _active_names == {}  # name released once the run is done

        second = await agent(
            SubAgentParams(name="keeper", prompt="second", close_session=False)
        )
        assert not second.is_error, second.message
        assert second.extras["session_id"] == "keeper"
        mock_create.assert_awaited_once()  # resumed the same named session

    listing = await AgentList(parent)(AgentListParams())
    assert not listing.is_error
    assert '"name": "keeper"' in listing.output
    assert '"session_id": "keeper"' in listing.output

    with patch("kimix.utils.close_session_async", new_callable=AsyncMock):
        closed = await AgentClose(parent)(AgentCloseParams(agent_id="keeper"))
    assert not closed.is_error
    assert closed.output == "Session keeper closed."
