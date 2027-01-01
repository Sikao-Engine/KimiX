"""Turn-level regression tests: a request must never end on a model turn.

Background: the verification gate used to append its nudge as a
``<system-reminder>``-only user message. ``_step`` starts with
``strip_system_reminders``, so the nudge was deleted before the LLM ever saw
it and the request history ended on the assistant turn. Strict providers
reject that outright — Gemini answers::

    Error code: 400 - "Requests ending with a model turn are not supported."

which is exactly what a plan-mode planner hit right after ``write_plan``
succeeded (the plan was written, the run still failed).

Covered here:
- the gate nudge survives as a real user message and reaches the model;
- a read-only (plan-mode) session gets no extra turn after its final answer;
- ``_repair_model_tail`` keeps *any* request valid if a continuation is lost.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Self

import pytest
from pydantic import BaseModel

import kimi_cli.soul.kimisoul as kimisoul_module
from kimi_cli.config import LoopControl, cli_goal_mode
from kimi_cli.llm import LLM
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.context import Context
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.message import is_system_reminder_message
from kimi_cli.soul.toolset import KimiToolset
from kosong.chat_provider import StreamedMessagePart, ThinkingEffort, TokenUsage
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import CallableTool2, Tool, ToolOk, ToolReturnValue


class _Params(BaseModel):
    value: str = ""


class _StubTool(CallableTool2[_Params]):
    """Named tool stub so tool classification sees the real tool name."""

    params = _Params
    description = "Stub tool for gate tests."

    def __init__(self, name: str) -> None:
        super().__init__(name=name, description="Stub tool for gate tests.")

    async def __call__(self, params: _Params) -> ToolReturnValue:
        return ToolOk(output=f"{self.name} ok")


class _Stream:
    def __init__(self, parts: list[StreamedMessagePart]) -> None:
        self._iter = self._to_stream(parts)

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> StreamedMessagePart:
        return await self._iter.__anext__()

    async def _to_stream(
        self, parts: list[StreamedMessagePart]
    ) -> AsyncIterator[StreamedMessagePart]:
        for part in parts:
            yield part

    @property
    def id(self) -> str | None:
        return "gate-tail"

    @property
    def usage(self) -> TokenUsage | None:
        return None


class _ScriptedProvider:
    """Replays a fixed script: first an edit tool call, then plain text."""

    name = "scripted"

    def __init__(self) -> None:
        self.histories: list[list[Message]] = []

    def model_name(self) -> str:
        return "scripted"

    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> _Stream:
        step = len(self.histories)
        self.histories.append(list(history))
        if step == 0:
            return _Stream(
                [
                    ToolCall(
                        id="tc-write",
                        function=ToolCall.FunctionBody(
                            name="write", arguments='{"path":"a.py","content":"x"}'
                        ),
                    )
                ]
            )
        return _Stream([TextPart(text=f"finished {step}")])

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self


def _runtime_with_provider(runtime: Runtime, provider: _ScriptedProvider) -> Runtime:
    llm = LLM(chat_provider=provider, max_context_size=100_000, capabilities=set())
    return Runtime(
        config=runtime.config,
        llm=llm,
        session=runtime.session,
        builtin_args=runtime.builtin_args,
        denwa_renji=runtime.denwa_renji,
        approval=runtime.approval,
        labor_market=runtime.labor_market,
        environment=runtime.environment,
        notifications=runtime.notifications,
        background_tasks=runtime.background_tasks,
        skills=runtime.skills,
        oauth=runtime.oauth,
        additional_dirs=runtime.additional_dirs,
        skills_dirs=runtime.skills_dirs,
        role=runtime.role,
        read_only=runtime.read_only,
    )


def _make_soul(
    runtime: Runtime, provider: _ScriptedProvider, tool_names: Sequence[str], tmp_path: Path
) -> KimiSoul:
    toolset = KimiToolset()
    for name in tool_names:
        toolset.add(_StubTool(name))
    agent = Agent(
        name="Gate Tail Agent",
        system_prompt="Test system prompt.",
        toolset=toolset,
        runtime=_runtime_with_provider(runtime, provider),
    )
    return KimiSoul(agent, context=Context(file_backend=tmp_path / "history.jsonl"))


def _tail_roles(provider: _ScriptedProvider) -> list[str]:
    return [history[-1].role for history in provider.histories if history]


def test_verification_controls_are_off_by_default() -> None:
    control = LoopControl()
    assert not control.verification_gate_enabled
    assert not control.convergence_gate_enabled
    assert not control.adaptive_retry_enabled
    assert not control.capability_escalation_enabled
    assert not control.specialist_review_enabled
    assert control.cli_closing_reminder_rounds == 0
    assert control.stream_loop_recovery_rounds == 2
    assert control.stream_loop_guard_enabled
    assert control.tool_loop_guard_enabled
    assert control.git_context_enabled
    assert not control.auto_memory_retrieval_enabled
    assert control.constraint_ledger_enabled
    assert control.todo_compact_injection_enabled
    assert not control.routing_enabled
    assert control.prefix_change_notices_enabled
    assert not control.llm_notifications_enabled
    assert control.working_state_injection_enabled
    assert control.subagent_min_summary_chars == 0


def test_worker_guidance_is_on_by_default_while_gates_stay_off() -> None:
    """Soft prompt guidance defaults on; it is text only, never a gate."""
    control = LoopControl()
    assert control.worker_guidance_enabled is True
    assert control.tool_guidance_enabled is True
    assert control.verification_gate_enabled is False
    assert control.convergence_gate_enabled is False
    assert control.adaptive_retry_enabled is False
    assert control.capability_escalation_enabled is False
    assert control.specialist_review_enabled is False


@pytest.mark.asyncio
@pytest.mark.parametrize("piped", [False, True])
async def test_goal_then_regular_turn_on_same_session(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, piped: bool
) -> None:
    from types import SimpleNamespace

    from kimix.utils import prompting

    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    monkeypatch.setattr(prompting.base._stream, "print_word", lambda *_: None)
    runtime.config.loop_control.non_interactive = piped
    provider = _ScriptedProvider()
    soul = _make_soul(runtime, provider, ["write", "bash"], tmp_path)
    session = SimpleNamespace(_cli=SimpleNamespace(soul=soul))
    before = runtime.config.loop_control.model_dump()
    histories: list[list[list[Message]]] = []
    retry: list[bool] = []

    async def submit(_session: object, text: str, *_args: object, **_kwargs: object) -> bool:
        provider.histories = []
        await soul._turn(Message(role="user", content=text))
        histories.append(provider.histories)
        retry.append(soul._retry_policy.enabled)
        assert runtime.config.loop_control.model_dump() == before
        return True

    monkeypatch.setattr(prompting, "_run_single_prompt", submit)
    for goal in (False, True, False, True):
        await prompting.prompt_async(
            f"edit number {len(histories)}", session=session, goal=goal
        )
        assert cli_goal_mode.get() is None
    assert [len(history) for history in histories] == [2, 4, 2, 4]
    assert retry == [False, True, False, True]
    for regular, goal_history in zip(histories[::2], histories[1::2], strict=True):
        assert regular[1][-1].role == "tool"
        assert "[verify]" in goal_history[1][-1].extract_text(" ")
        assert "[verification-gate]" in goal_history[2][-1].extract_text(" ")
    assert runtime.config.loop_control.model_dump() == before


@pytest.mark.asyncio
async def test_goal_reviews_only_its_own_edits(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kimi_cli.tools.file.scope_guard import EditArtifact

    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    provider = _ScriptedProvider()
    soul = _make_soul(runtime, provider, ["write", "bash"], tmp_path)
    old = EditArtifact("old", "old.py", "a", "b", "+old", "1")
    new = EditArtifact("new", "a.py", "a", "b", "+new", "2")
    edits = [old]
    monkeypatch.setattr("kimi_cli.tools.file.scope_guard.get_edit_artifacts", lambda _: edits[:])
    reviewed = []

    async def write(_tool: _StubTool, _params: _Params) -> ToolReturnValue:
        edits.append(new)
        return ToolOk(output="written")

    def review(changes, **kwargs):
        reviewed.append(changes)
        return kimisoul_module._specialist_review.SpecialistReviewResult()

    monkeypatch.setattr(_StubTool, "__call__", write)
    monkeypatch.setattr(kimisoul_module._specialist_review, "analyze_specialist_review", review)
    with cli_goal_mode.set(True):
        await soul._turn(Message(role="user", content="edit one file"))
        await soul._turn(Message(role="user", content="explain a concept"))
    assert reviewed == [[new.to_dict()]]


@pytest.mark.asyncio
async def test_gate_nudge_reaches_model_as_real_user_message(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The nudge must survive ``strip_system_reminders`` and keep the tail valid."""
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    provider = _ScriptedProvider()
    # ``bash`` makes the toolset verification-capable, so the edit nudge fires.
    runtime.config.loop_control.verification_gate_enabled = True
    soul = _make_soul(runtime, provider, ["write", "bash"], tmp_path)

    outcome = await soul._turn(Message(role="user", content="implement it"))

    # request 1 (user) -> write call, request 2 (tool) -> text,
    # request 3 (nudge) -> text, request 4 (second nudge, max_nudges=2)
    assert len(provider.histories) == 4
    assert outcome.stop_reason == "no_tool_calls"
    assert "assistant" not in _tail_roles(provider), (
        f"a request ended on a model turn: {_tail_roles(provider)}"
    )
    nudge = provider.histories[2][-1]
    assert nudge.role == "user"
    assert "[verification-gate]" in nudge.extract_text(" ")
    assert not is_system_reminder_message(nudge)
    # ...and it is persisted, so the stored history matches what was sent.
    assert "[verification-gate]" in soul.context.history[-2].extract_text(" ")


@pytest.mark.asyncio
async def test_read_only_session_gets_no_extra_turn_after_answer(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plan mode: the turn ends on the done answer (no post-answer nudge)."""
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    runtime.read_only = True
    runtime.config.loop_control.verification_gate_enabled = True
    provider = _ScriptedProvider()
    soul = _make_soul(runtime, provider, ["write", "bash"], tmp_path)

    outcome = await soul._turn(Message(role="user", content="write the plan"))

    assert len(provider.histories) == 2, "read-only session was nudged into an extra turn"
    assert outcome.stop_reason == "no_tool_calls"
    assert outcome.step_count == 2
    assert "assistant" not in _tail_roles(provider)
    assert not any(
        "[verification-gate]" in message.extract_text(" ") for message in soul.context.history
    )


@pytest.mark.asyncio
async def test_regular_turn_does_not_invent_a_user_request(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    provider = _ScriptedProvider()
    soul = _make_soul(runtime, provider, ["write"], tmp_path)
    history = [Message(role="assistant", content="done")]
    assert await soul._repair_model_tail(history) == history
    assert soul.context.history == []
    request = "<system-reminder>literal user text</system-reminder>"
    await soul._turn(Message(role="user", content=request))
    assert provider.histories[0][-1].extract_text(" ") == request
    assert soul._working_state_for_compaction() is soul._working_state_store


@pytest.mark.asyncio
@pytest.mark.usefixtures("goal_mode")
async def test_repair_model_tail_appends_continuation(
    runtime: Runtime,
    tmp_path: Path,
) -> None:
    """A lost continuation is repaired instead of failing the provider request."""
    provider = _ScriptedProvider()
    soul = _make_soul(runtime, provider, ["write"], tmp_path)
    history = [
        Message(role="user", content=[TextPart(text="do it")]),
        Message(role="assistant", content=[TextPart(text="done")]),
    ]

    repaired = await soul._repair_model_tail(history)

    assert repaired[:-1] == history
    assert repaired[-1].role == "user"
    assert "[continuation]" in repaired[-1].extract_text(" ")
    assert soul.context.history[-1].role == "user"


@pytest.mark.asyncio
async def test_repair_model_tail_leaves_tool_call_tail_alone(
    runtime: Runtime,
    tmp_path: Path,
) -> None:
    """An assistant tool-call tail is completed by its tool results, not a nudge."""
    provider = _ScriptedProvider()
    soul = _make_soul(runtime, provider, ["write"], tmp_path)
    history = [
        Message(role="user", content=[TextPart(text="do it")]),
        Message(
            role="assistant",
            content=[],
            tool_calls=[
                ToolCall(
                    id="tc-1",
                    function=ToolCall.FunctionBody(
                        name="write", arguments='{"path":"a.py","content":"x"}'
                    ),
                )
            ],
        ),
    ]

    assert await soul._repair_model_tail(history) == history
    assert soul.context.history == []
