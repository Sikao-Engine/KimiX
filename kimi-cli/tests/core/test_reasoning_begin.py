"""``KimiSoul`` announces the start of backend reasoning with ``ReasoningBegin``.

``ThinkPart`` is mergeable, so consumers reading ``wire.ui_side(merge=True)``
(e.g. ``prompt_async(..., merge_wire_messages=True)`` in the ``subagent`` tool
and the supervisor's implementation step) only receive the merged reasoning
block after it ends. ``ReasoningBegin`` is emitted right before the first
visible ``ThinkPart`` of each response so the CLI can print ``thinking...``
while the provider is still thinking.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, Self

import pytest
from pydantic import BaseModel

import kimi_cli.soul.kimisoul as kimisoul_module
from kimi_cli.llm import LLM
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.context import Context
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.wire.types import ReasoningBegin
from kosong.chat_provider import StreamedMessagePart, ThinkingEffort, TokenUsage
from kosong.message import Message, TextPart, ThinkPart, ToolCall
from kosong.tooling import CallableTool2, Tool, ToolOk, ToolReturnValue


class _Params(BaseModel):
    value: str = ""


class _DummyTool(CallableTool2[_Params]):
    name = "ToolA"
    description = "Dummy tool that always succeeds."
    params = _Params

    async def __call__(self, params: _Params) -> ToolReturnValue:
        return ToolOk(output="a")


class _Stream:
    def __init__(self, parts: Sequence[StreamedMessagePart]) -> None:
        self._iterator = self._iterate(parts)

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> StreamedMessagePart:
        return await self._iterator.__anext__()

    async def _iterate(self, parts: Sequence[StreamedMessagePart]) -> AsyncIterator[StreamedMessagePart]:
        for part in parts:
            yield part

    @property
    def id(self) -> str | None:
        return "reasoning-begin"

    @property
    def usage(self) -> TokenUsage | None:
        return None


class _ScriptedProvider:
    name = "scripted"

    def __init__(self, script: Sequence[Sequence[StreamedMessagePart]]) -> None:
        self._script = list(script)
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "scripted"

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> _Stream:
        index = min(self.calls, len(self._script) - 1)
        self.calls += 1
        return _Stream(self._script[index])


def _make_soul(runtime: Runtime, provider: _ScriptedProvider, tmp_path: Path) -> KimiSoul:
    runtime.llm = LLM(
        chat_provider=provider,
        max_context_size=100_000,
        capabilities=set(),
    )
    toolset = KimiToolset()
    toolset.add(_DummyTool())
    agent = Agent(
        name="Reasoning Begin Test Agent",
        system_prompt="Test system prompt.",
        toolset=toolset,
        runtime=runtime,
    )
    return KimiSoul(agent, context=Context(file_backend=tmp_path / "history.jsonl"))


def _capture_wire(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    sent: list[Any] = []
    monkeypatch.setattr(kimisoul_module, "wire_send", sent.append)
    return sent


@pytest.mark.asyncio
async def test_reasoning_begin_precedes_first_visible_think_part(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ScriptedProvider(
        [
            [
                # Empty reasoning deltas are filtered out before the callback.
                ThinkPart(think=""),
                # An encrypted-only signature carries no visible reasoning text
                # and must not open the collapsed ``thinking...`` display.
                ThinkPart(think="", encrypted="opaque-signature"),
                ThinkPart(think="first "),
                ThinkPart(think="second"),
                TextPart(text="done"),
            ]
        ]
    )
    soul = _make_soul(runtime, provider, tmp_path)
    sent = _capture_wire(monkeypatch)

    outcome = await soul._turn(Message(role="user", content="hi"))

    assert outcome.stop_reason == "no_tool_calls"
    reasoning_signals = [msg for msg in sent if isinstance(msg, ReasoningBegin)]
    assert reasoning_signals == [ReasoningBegin()]
    begin_index = sent.index(ReasoningBegin())
    assert sent[begin_index + 1] == ThinkPart(think="first ")
    assert sent[begin_index + 2] == ThinkPart(think="second")


@pytest.mark.asyncio
async def test_reasoning_begin_is_emitted_once_per_reasoning_step(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ScriptedProvider(
        [
            [
                ThinkPart(think="planning the call"),
                ToolCall(
                    id="tc-1",
                    function=ToolCall.FunctionBody(name="ToolA", arguments='{"value":"x"}'),
                ),
            ],
            [ThinkPart(think="interpreting the result"), TextPart(text="done")],
        ]
    )
    soul = _make_soul(runtime, provider, tmp_path)
    sent = _capture_wire(monkeypatch)

    outcome = await soul._turn(Message(role="user", content="go"))

    assert outcome.stop_reason == "no_tool_calls"
    assert provider.calls == 2
    assert [msg for msg in sent if isinstance(msg, ReasoningBegin)] == [
        ReasoningBegin(),
        ReasoningBegin(),
    ]


@pytest.mark.asyncio
async def test_no_reasoning_begin_without_visible_reasoning(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _ScriptedProvider([[TextPart(text="plain answer")]])
    soul = _make_soul(runtime, provider, tmp_path)
    sent = _capture_wire(monkeypatch)

    outcome = await soul._turn(Message(role="user", content="hi"))

    assert outcome.stop_reason == "no_tool_calls"
    assert not any(isinstance(msg, ReasoningBegin) for msg in sent)
