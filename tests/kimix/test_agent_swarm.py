"""Tests for the AgentSwarm tool."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from kaos.path import KaosPath

from kimix.base import MessageType
from kimi_cli.tools.swarm import (
    AgentSwarm,
    AgentSwarmParams,
    SwarmSubagentResult,
    SwarmTask,
    _expand_template,
    _render_results,
    _run_swarm,
    _validate_uniqueness,
)


@pytest.fixture
def mock_session(tmp_path: Path) -> MagicMock:
    session = MagicMock()
    session.id = "parent-swarm-session"
    session.custom_data = {}
    session.custom_config = {"provider_dict": {"name": "mock"}}
    session.work_dir = KaosPath(str(tmp_path))
    return session


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_params_accepts_prompt_prefix():
    """prompt_prefix + items as alternative to prompt_template."""
    params = AgentSwarmParams(
        description="test",
        prompt_prefix="Please fix: ",
        items=["file1.py", "file2.py"],
    )
    assert params.prompt_prefix == "Please fix: "
    expanded = _expand_template(None, ["file1.py"], prefix=params.prompt_prefix)
    assert expanded == ["Please fix: file1.py"]


# ---------------------------------------------------------------------------
# Template expansion and uniqueness
# ---------------------------------------------------------------------------
def test_expand_template():
    assert _expand_template("process {{item}}", ["a", "b"]) == [
        "process a",
        "process b",
    ]


def test_validate_uniqueness_ok():
    _validate_uniqueness(["p1", "p2"])


def test_validate_uniqueness_detects_duplicates():
    with pytest.raises(ValueError, match="must be unique"):
        _validate_uniqueness(["p1", "p1"])


# ---------------------------------------------------------------------------
# SkipThisTool / visibility
# ---------------------------------------------------------------------------
def test_agent_swarm_available_without_swarm_session(mock_session: MagicMock):
    mock_session.custom_data = {}
    tool = AgentSwarm(mock_session)
    assert tool.name == "workflow"
    assert tool.first_class is False


def test_agent_swarm_skipped_when_subagent_disabled():
    from kimi_cli.tools import SkipThisTool

    session = MagicMock()
    session.custom_data = {}
    session.custom_config = {"config_json": {"subagent": False}}
    with pytest.raises(SkipThisTool):
        AgentSwarm(session)


def test_agent_swarm_available_in_non_subagent_session(mock_session: MagicMock):
    tool = AgentSwarm(mock_session)
    assert tool.name == "workflow"


# ---------------------------------------------------------------------------
# Recursive guard and exclusivity
# ---------------------------------------------------------------------------
async def test_recursive_sub_agent_call_rejected(mock_session: MagicMock):
    mock_session.custom_config["is_sub_agent"] = True
    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="test",
        prompt_template="do {{item}}",
        items=["a", "b"],
    ))
    assert result.is_error is True
    assert "Recursive" in result.message


async def test_concurrent_call_rejected(mock_session: MagicMock):
    mock_session.custom_data["agent_swarm_in_flight"] = True
    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="test",
        prompt_template="do {{item}}",
        items=["a", "b"],
    ))
    assert result.is_error is True
    assert "already in progress" in result.message


# ---------------------------------------------------------------------------
# XML rendering
# ---------------------------------------------------------------------------
def test_render_results():
    results = [
        SwarmSubagentResult(index=0, agent_id="a1", output="ok", success=True),
        SwarmSubagentResult(
            index=1, agent_id="a2", output="bad <value>", success=False, error="err"
        ),
    ]
    xml = _render_results(results, "my swarm")
    assert "<agent_swarm_result>" in xml
    assert "my swarm" in xml
    # Check new elapsed attribute
    assert 'elapsed="-"' in xml
    assert 'success="true"' in xml
    assert 'success="false"' in xml
    assert "bad &lt;value&gt;" in xml
    assert "err" in xml
    assert "output_file=" not in xml


# ---------------------------------------------------------------------------
# Execution with mocked prompt_async
# ---------------------------------------------------------------------------
async def test_successful_parallel_execution(mock_session: MagicMock, monkeypatch):
    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        output_function(f"result for {prompt_str}", MessageType.Text)

    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr(
        "kimix.utils.close_session_async", AsyncMock()
    )

    fake_sub = SimpleNamespace(id="sub-1", get_custom_config=lambda: {})
    created: list[dict[str, object]] = []

    async def fake_create_session_async(**kwargs):
        created.append(kwargs)
        return fake_sub

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="test swarm",
        prompt_template="process {{item}}",
        items=["a", "b"],
    ))

    assert result.is_error is False
    assert "<succeeded>2</succeeded>" in result.output
    assert "result for process a" in result.output
    assert "result for process b" in result.output
    assert len(created) == 2


async def test_failed_subagent_returned_in_order(mock_session: MagicMock, monkeypatch):
    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        if "a" in prompt_str:
            output_function("ok", MessageType.Text)
        else:
            raise RuntimeError("boom")

    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr(
        "kimix.utils.close_session_async", AsyncMock()
    )

    fake_sub = SimpleNamespace(id="sub-1", get_custom_config=lambda: {})

    async def fake_create_session_async(**kwargs):
        return fake_sub

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="test",
        prompt_template="process {{item}}",
        items=["a", "b"],
    ))

    assert "<succeeded>1</succeeded>" in result.output
    assert "<failed>1</failed>" in result.output
    # Verify order is preserved.
    assert result.output.index("index=\"0\"") < result.output.index("index=\"1\"")


# ---------------------------------------------------------------------------
# Resume via resume_agent_ids
# ---------------------------------------------------------------------------
async def test_rate_limit_retry(mock_session: MagicMock, monkeypatch):
    from kimi_agent_sdk import APIStatusError

    calls: list[int] = []

    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        calls.append(len(calls))
        if len(calls) < 2:
            raise APIStatusError(
                status_code=429,
                message="rate limit exceeded",
            )
        output_function("ok after retry", MessageType.Text)

    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr(
        "kimix.utils.close_session_async", AsyncMock()
    )

    fake_sub = SimpleNamespace(id="sub-1", get_custom_config=lambda: {})

    async def fake_create_session_async(**kwargs):
        return fake_sub

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    # Patch sleep to keep tests fast.
    monkeypatch.setattr("asyncio.sleep", AsyncMock())

    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="test",
        prompt_template="do {{item}}",
        items=["a"],
        resume_agent_ids={"agent-old": "old prompt"},
    ))

    assert result.is_error is False
    # Two sub-agents were dispatched; the first one retried once, so we expect
    # three prompt_async calls in total.
    assert len(calls) == 3
    assert "ok after retry" in result.output


async def test_resume_agent_ids(mock_session: MagicMock, monkeypatch):
    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        output_function(f"resumed {prompt_str}", MessageType.Text)

    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr(
        "kimix.utils.close_session_async", AsyncMock()
    )

    fake_sub = SimpleNamespace(id="sub-1", get_custom_config=lambda: {})
    created: list[dict[str, object]] = []

    async def fake_create_session_async(**kwargs):
        created.append(kwargs)
        return fake_sub

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="resume test",
        prompt_template="process {{item}}",
        items=["new"],
        resume_agent_ids={"agent-old": "old prompt"},
    ))

    assert result.is_error is False
    assert "<total>2</total>" in result.output
    assert "resumed old prompt" in result.output
    resumed_kwargs = [c for c in created if c.get("session_id") == "agent-old"]
    assert len(resumed_kwargs) == 1
    assert resumed_kwargs[0].get("resume") is True


# ---------------------------------------------------------------------------
# Subagent parity: session options, prompt flags, claims, cancellation
# ---------------------------------------------------------------------------
async def test_fresh_workers_are_anonymous(mock_session: MagicMock, monkeypatch):
    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        output_function("ok", MessageType.Text)

    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr("kimix.utils.close_session_async", AsyncMock())
    created: list[dict[str, object]] = []

    async def fake_create_session_async(**kwargs):
        created.append(kwargs)
        return SimpleNamespace(id=kwargs["session_id"], get_custom_config=lambda: {})

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="anonymous test",
        prompt_template="do {{item}}",
        items=["a", "b"],
    ))

    assert result.is_error is False
    assert len(created) == 2
    assert all(c.get("anonymous") is True for c in created)
    assert all(c.get("weaker_provider") is False for c in created)


async def test_resume_existing_session_dir_not_anonymous(
    mock_session: MagicMock, monkeypatch, tmp_path: Path
):
    from kimi_cli.tools.subagent import _session_dir

    _session_dir(mock_session, "resumed-a").mkdir(parents=True)

    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        output_function("ok", MessageType.Text)

    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr("kimix.utils.close_session_async", AsyncMock())
    created: list[dict[str, object]] = []

    async def fake_create_session_async(**kwargs):
        created.append(kwargs)
        return SimpleNamespace(id=kwargs["session_id"], get_custom_config=lambda: {})

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="resume anonymous",
        prompt_template="do {{item}}",
        items=["a", "b"],
        resume_agent_ids={"resumed-a": "resume prompt"},
    ))

    assert result.is_error is False
    resumed = [c for c in created if c.get("session_id") == "resumed-a"]
    assert len(resumed) == 1
    assert resumed[0].get("anonymous") is False
    fresh = [c for c in created if c.get("session_id") != "resumed-a"]
    assert fresh and all(c.get("anonymous") is True for c in fresh)


async def test_resume_colliding_active_session_rejected(
    mock_session: MagicMock, monkeypatch
):
    from kimi_cli.tools.subagent import (
        _claim_session_run,
        _parent_scope,
        _release_session_run,
    )

    scope = _parent_scope(mock_session)
    owner_token = _claim_session_run("busy-agent", scope)
    try:
        prompts: list[str] = []

        async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
            prompts.append(prompt_str)
            output_function("ok", MessageType.Text)

        monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
        monkeypatch.setattr("kimix.utils.close_session_async", AsyncMock())
        created: list[dict[str, object]] = []

        async def fake_create_session_async(**kwargs):
            created.append(kwargs)
            return SimpleNamespace(id=kwargs["session_id"], get_custom_config=lambda: {})

        monkeypatch.setattr(
            "kimix.utils._create_session_async", fake_create_session_async
        )

        tool = AgentSwarm(mock_session)
        result = await tool(AgentSwarmParams(
            description="collision",
            prompt_template="do {{item}}",
            items=["a", "b"],
            resume_agent_ids={"busy-agent": "resume busy prompt"},
        ))

        assert result.is_error is False
        assert "<failed>1</failed>" in result.output
        assert "currently running" in result.output
        assert all(c.get("session_id") != "busy-agent" for c in created)
        assert "resume busy prompt" not in prompts
    finally:
        _release_session_run("busy-agent", owner_token, scope)


async def test_run_swarm_cancels_siblings_on_cancellation(
    mock_session: MagicMock, monkeypatch
):
    from kimi_cli.tools.subagent import (
        _agent_sessions,
        _claim_session_run,
        _release_session_run,
        _children_by_parent,
        _parent_scope,
    )

    started_count = 0
    cancelled_count = 0
    both_started = asyncio.Event()

    async def hanging_prompt(*, prompt_str, session, output_function, **kwargs):
        nonlocal started_count, cancelled_count
        started_count += 1
        if started_count >= 2:
            both_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled_count += 1
            raise

    close_mock = AsyncMock()
    monkeypatch.setattr("kimix.utils.prompt_async", hanging_prompt)
    monkeypatch.setattr("kimix.utils.close_session_async", close_mock)
    created_ids: list[str] = []

    async def fake_create_session_async(**kwargs):
        created_ids.append(kwargs["session_id"])
        return SimpleNamespace(
            id=kwargs["session_id"], get_custom_config=lambda: {}
        )

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    tasks = [
        SwarmTask(prompt="a", agent_id=None, index=0),
        SwarmTask(prompt="b", agent_id=None, index=1),
    ]
    swarm_task = asyncio.create_task(_run_swarm(tasks, "coder", mock_session))
    await asyncio.wait_for(both_started.wait(), timeout=5)
    swarm_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await swarm_task

    assert cancelled_count == 2
    assert close_mock.await_count == 2
    assert len(created_ids) == 2
    assert not _children_by_parent.get("parent-swarm-session")
    for created_id in created_ids:
        assert created_id not in _agent_sessions
        # Claim was released: re-claiming must succeed.
        scope = _parent_scope(mock_session)
        token = _claim_session_run(created_id, scope)
        _release_session_run(created_id, token, scope)


async def test_prompt_async_receives_subagent_flags(
    mock_session: MagicMock, monkeypatch
):
    config = SimpleNamespace(
        subagent=True,
        show_thinking_stream=True,
        loop_control=SimpleNamespace(constraint_ledger_max_tokens=500),
    )
    seen: list[dict[str, object]] = []

    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        seen.append(kwargs)
        output_function("ok", MessageType.Text)

    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr("kimix.utils.close_session_async", AsyncMock())

    async def fake_create_session_async(**kwargs):
        return SimpleNamespace(id=kwargs["session_id"], get_custom_config=lambda: {})

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    tool = AgentSwarm(mock_session, config=config)
    result = await tool(AgentSwarmParams(
        description="flags",
        prompt_template="do {{item}}",
        items=["a", "b"],
    ))

    assert result.is_error is False
    assert len(seen) == 2
    assert all(call.get("ensure_todo_finished") is False for call in seen)
    assert all(call.get("show_thinking_stream") is True for call in seen)


@pytest.mark.parametrize("enabled", [False, True])
async def test_constraint_ledger_injected_into_swarm_prompts(
    mock_session: MagicMock, monkeypatch, enabled: bool
):
    from kimi_cli.config import Config
    from kimi_cli.soul.constraint_ledger import CONSTRAINT_BLOCK_HEADER

    class _FakeLedger:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def render_for_prompt(self, max_tokens: int = 500) -> str:
            self.calls.append(max_tokens)
            return f"{CONSTRAINT_BLOCK_HEADER}\n- must keep X"

    ledger = _FakeLedger()
    mock_session.constraint_ledger = ledger
    prompts: list[str] = []

    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        prompts.append(prompt_str)
        output_function("ok", MessageType.Text)

    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr("kimix.utils.close_session_async", AsyncMock())

    async def fake_create_session_async(**kwargs):
        return SimpleNamespace(id=kwargs["session_id"], get_custom_config=lambda: {})

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    config = Config()
    if not enabled:
        config.loop_control.constraint_ledger_enabled = False
    tool = AgentSwarm(mock_session, config=config)
    result = await tool(AgentSwarmParams(
        description="ledger",
        prompt_template="do {{item}}",
        items=["a", "b"],
    ))
    assert result.is_error is False
    assert len(prompts) == 2
    for prompt, item in zip(prompts, ["a", "b"]):
        assert prompt.startswith(f"{CONSTRAINT_BLOCK_HEADER}\n- must keep X") is enabled
        assert prompt.endswith(f"do {item}")
    if not enabled:
        assert not ledger.calls
    calls_before = len(ledger.calls)

    prompts.clear()
    result2 = await tool(AgentSwarmParams(
        description="ledger-no-dup",
        prompt_template=f"{CONSTRAINT_BLOCK_HEADER}\ndo {{{{item}}}}",
        items=["x", "y"],
    ))
    assert result2.is_error is False
    assert len(prompts) == 2
    assert all(prompt.count(CONSTRAINT_BLOCK_HEADER) == 1 for prompt in prompts)
    assert len(ledger.calls) == calls_before


async def test_long_worker_output_saved_and_previewed(
    mock_session: MagicMock, monkeypatch, tmp_path: Path
):
    long_text = "START" + ("x" * 10_000) + "END"

    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        output_function(long_text, MessageType.Text)

    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr("kimix.utils.close_session_async", AsyncMock())

    async def fake_create_session_async(**kwargs):
        return SimpleNamespace(id=kwargs["session_id"], get_custom_config=lambda: {})

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="long output",
        prompt_template="do {{item}}",
        items=["a", "b"],
    ))

    assert result.is_error is False
    assert "report preview:" in result.output
    assert 'output_file="' in result.output
    assert len(result.output) < len(long_text) * 2
    files = list((tmp_path / ".kimix_cache").glob("temp_*.md"))
    assert len(files) == 2
    assert all(f.read_text(encoding="utf-8") == long_text for f in files)


async def test_large_prompt_offloaded_via_shared_temp_helper(
    mock_session: MagicMock, monkeypatch
):
    prompts: list[str] = []

    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        prompts.append(prompt_str)
        output_function("ok", MessageType.Text)

    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr("kimix.utils.close_session_async", AsyncMock())

    async def fake_create_session_async(**kwargs):
        return SimpleNamespace(id=kwargs["session_id"], get_custom_config=lambda: {})

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    big = "y" * (110 * 1024)
    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="large prompt",
        prompt_template=big + " {{item}}",
        items=["a", "b"],
    ))

    assert result.is_error is False
    assert len(prompts) == 2
    for prompt in prompts:
        assert prompt.startswith("Please read the task from `")
        assert ".kimix_cache/tmp_" in prompt
        shown = prompt.split("`", 2)[1]
        assert Path(shown).read_text(encoding="utf-8").startswith(big)


async def test_parent_child_session_registry_cleaned_up(
    mock_session: MagicMock, monkeypatch
):
    from kimi_cli.tools.subagent import (
        _agent_sessions,
        _child_parent,
        _children_by_parent,
    )

    fail = {"value": False}

    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        if fail["value"]:
            raise RuntimeError("boom")
        output_function("ok", MessageType.Text)

    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr("kimix.utils.close_session_async", AsyncMock())
    created_ids: list[str] = []

    async def fake_create_session_async(**kwargs):
        created_ids.append(kwargs["session_id"])
        return SimpleNamespace(
            id=kwargs["session_id"], get_custom_config=lambda: {}
        )

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="registry success",
        prompt_template="do {{item}}",
        items=["a", "b"],
    ))
    assert result.is_error is False
    assert len(created_ids) == 2
    assert not _children_by_parent.get("parent-swarm-session")
    for child_id in created_ids:
        assert child_id not in _agent_sessions
        assert child_id not in _child_parent

    created_ids.clear()
    fail["value"] = True
    result2 = await tool(AgentSwarmParams(
        description="registry failure",
        prompt_template="do {{item}}",
        items=["c", "d"],
    ))
    assert result2.is_error is False
    assert "<failed>2</failed>" in result2.output
    assert len(created_ids) == 2
    assert not _children_by_parent.get("parent-swarm-session")
    for child_id in created_ids:
        assert child_id not in _agent_sessions
        assert child_id not in _child_parent


async def test_specialist_review_imports_compatible(
    mock_session: MagicMock, monkeypatch
):
    from kimix.utils.system_prompt import SystemPromptType
    from kimi_cli.tools.swarm import (
        SwarmTask as ImportedSwarmTask,
        _mark_session_read_only,
        _resolve_subagent_session,
    )

    runtime = SimpleNamespace(read_only=False)
    fake_sub = SimpleNamespace(
        id="ro-1",
        get_custom_config=lambda: {},
        _cli=SimpleNamespace(_runtime=runtime),
        custom_data={},
    )

    async def fake_create_session_async(**kwargs):
        return fake_sub

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    task = ImportedSwarmTask(prompt="review this", agent_id=None, index=0)
    session, session_id, resolved_prompt = await _resolve_subagent_session(
        task,
        "explore",
        mock_session,
        work_dir_override=Path(str(mock_session.work_dir)),
        agent_file_override=Path("agent_readonly.json"),
        agent_type_override=SystemPromptType.Reader,
    )
    assert session is fake_sub
    assert session_id
    assert "review this" in resolved_prompt
    _mark_session_read_only(session)
    assert runtime.read_only is True


async def test_running_session_cancel_event_not_closed(
    mock_session: MagicMock, monkeypatch
):
    """A resolved session with an active _cancel_event must not be closed."""
    from kimi_cli.tools.subagent import (
        _claim_session_run,
        _parent_scope,
        _release_session_run,
    )
    from kimi_cli.tools.swarm import _run_subagent_task

    active_session = SimpleNamespace(
        id="active-ro-id",
        _cancel_event=asyncio.Event(),
        get_custom_config=lambda: {},
    )
    close_mock = AsyncMock()
    monkeypatch.setattr("kimix.utils.close_session_async", close_mock)
    monkeypatch.setattr(
        "kimix.utils._create_session_async", AsyncMock(return_value=active_session)
    )
    prompt_mock = AsyncMock()
    monkeypatch.setattr("kimix.utils.prompt_async", prompt_mock)

    result = await _run_subagent_task(
        SwarmTask(prompt="resume", agent_id="active-ro-id", index=0),
        "coder",
        mock_session,
    )

    assert result.success is False
    assert "currently running or was closed" in (result.error or "")
    assert close_mock.await_count == 0
    assert prompt_mock.await_count == 0
    # Claim must have been released cleanly.
    scope = _parent_scope(mock_session)
    token = _claim_session_run("active-ro-id", scope)
    _release_session_run("active-ro-id", token, scope)


def test_weaker_provider_appends_note_to_swarm_base(
    mock_session: MagicMock, monkeypatch
):
    from kimi_cli.tools.subagent import _WEAKER_PROVIDER_NOTE

    monkeypatch.setattr("kimi_cli.tools.subagent._weaker_provider", lambda _s: True)
    tool = AgentSwarm(mock_session)
    assert _WEAKER_PROVIDER_NOTE in tool.base.description
    # Calling twice returns the cached copy.
    assert tool.base is tool.base


def test_inject_constraint_ledger_reads_disk_and_isolates_errors(tmp_path: Path):
    from kimi_cli.soul.constraint_ledger import CONSTRAINT_BLOCK_HEADER
    from kimi_cli.tools.subagent import _inject_constraint_ledger

    assert _inject_constraint_ledger("hello", None, None) == "hello"
    active = SimpleNamespace(render_for_prompt=lambda max_tokens: "keep X")
    session = SimpleNamespace(constraint_ledger=active)
    assert _inject_constraint_ledger("hello", session, None) == "keep X\n\nhello"

    broken_ledger = SimpleNamespace(
        render_for_prompt=lambda max_tokens=500: (_ for _ in ()).throw(
            RuntimeError("ledger exploded")
        )
    )
    broken_session = SimpleNamespace(constraint_ledger=broken_ledger, dir=None)
    assert _inject_constraint_ledger("hello", broken_session, None) == "hello"

    # Disk fallback: empty/missing ledger returns prompt unchanged; invalid JSONL
    # never raises.
    cache_dir = tmp_path / ".kimix_cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "constraint_ledger.jsonl").write_text(
        "{not valid json\n", encoding="utf-8"
    )
    disk_session = SimpleNamespace(constraint_ledger=None, dir=tmp_path)
    out = _inject_constraint_ledger("task text", disk_session, None)
    assert out.endswith("task text")
    assert CONSTRAINT_BLOCK_HEADER not in out or "task text" in out


# ---------------------------------------------------------------------------
# parallel_sample mode (P7 best-of-N) validation
# ---------------------------------------------------------------------------


async def test_swarm_subagent_inherits_parent_work_dir(
    mock_session: MagicMock, monkeypatch
):
    """Swarm sub-agent sessions must inherit the parent session's work_dir so
    they resolve relative paths and AGENTS.md against the same repo."""
    fake_prompt = AsyncMock(side_effect=lambda *, prompt_str, session, output_function, **kwargs: output_function(f"ok {prompt_str}", MessageType.Text))
    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt)
    monkeypatch.setattr("kimix.utils.close_session_async", AsyncMock())
    fake_sub = SimpleNamespace(id="sub-wd", get_custom_config=lambda: {})
    created: list[dict[str, object]] = []

    async def fake_create_session_async(**kwargs):
        created.append(kwargs)
        return fake_sub

    monkeypatch.setattr(
        "kimix.utils._create_session_async", fake_create_session_async
    )

    work_dir = mock_session.work_dir
    tool = AgentSwarm(mock_session)
    result = await tool(AgentSwarmParams(
        description="test swarm wd",
        prompt_template="process {{item}}",
        items=["x", "y"],
    ))
    assert result.is_error is False
    assert created, "sub-agent session should have been created"
    assert all(c.get("work_dir") == work_dir for c in created)
