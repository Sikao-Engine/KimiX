"""The soul stamps the instant it issues each interactive LLM request.

``KimiSoul.last_request_started_at`` is what the collapsed ``thinking...``
display measures a reasoning block's tokens/second over: the window has to open
at the *request*, so the provider's time-to-first-token (the prefill of the
whole prompt) is charged to the rate instead of being dropped from the
denominator.  These tests pin the two properties that display relies on:

* the stamp is taken before the request reaches the provider (never after the
  first streamed part);
* every request re-stamps it, so a later block is measured against its own
  request rather than the first one of the turn.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Self

import pytest
from pydantic import BaseModel

import kimi_cli.soul.kimisoul as kimisoul_module
from kimi_cli.llm import LLM
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.context import Context
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.toolset import KimiToolset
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
    """Replays one scripted response."""

    def __init__(self, parts: Sequence[StreamedMessagePart]) -> None:
        self._iterator = self._iterate(parts)

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> StreamedMessagePart:
        return await self._iterator.__anext__()

    async def _iterate(
        self, parts: Sequence[StreamedMessagePart]
    ) -> AsyncIterator[StreamedMessagePart]:
        for part in parts:
            yield part

    @property
    def id(self) -> str | None:
        return "stamp"

    @property
    def usage(self) -> TokenUsage | None:
        return None


class _StampingProvider:
    """Chat provider that timestamps every call, i.e. every request it serves."""

    name = "stamp"

    def __init__(self, script: Sequence[Sequence[StreamedMessagePart]]) -> None:
        self._script = list(script)
        self.calls_at: list[float] = []

    @property
    def model_name(self) -> str:
        return "stamp"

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
        self.calls_at.append(time.monotonic())
        index = min(len(self.calls_at) - 1, len(self._script) - 1)
        return _Stream(self._script[index])


def _make_soul(runtime: Runtime, provider: _StampingProvider, tmp_path: Path) -> KimiSoul:
    runtime.llm = LLM(
        chat_provider=provider,
        max_context_size=100_000,
        capabilities=set(),
    )
    toolset = KimiToolset()
    toolset.add(_DummyTool())
    agent = Agent(
        name="Stamp Test Agent",
        system_prompt="Test system prompt.",
        toolset=toolset,
        runtime=runtime,
    )
    return KimiSoul(agent, context=Context(file_backend=tmp_path / "history.jsonl"))


@pytest.mark.asyncio
async def test_request_stamp_precedes_the_provider_call(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stamp is taken before the request goes out, never after."""
    provider = _StampingProvider([[ThinkPart(think="pondering"), TextPart(text="done")]])
    soul = _make_soul(runtime, provider, tmp_path)
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)

    assert soul.last_request_started_at is None
    before = time.monotonic()
    outcome = await soul._turn(Message(role="user", content="hi"))
    after = time.monotonic()

    assert outcome.stop_reason == "no_tool_calls"
    assert len(provider.calls_at) == 1
    stamped = soul.last_request_started_at
    assert stamped is not None
    # Before the provider saw the request (so TTFT is inside the window the
    # reasoning display measures) and after the turn started.
    assert before <= stamped <= provider.calls_at[0] <= after


@pytest.mark.asyncio
async def test_each_step_restamps_the_request_instant(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later reasoning block is measured against its own request."""
    provider = _StampingProvider(
        [
            [
                ToolCall(
                    id="tc-1",
                    function=ToolCall.FunctionBody(name="ToolA", arguments='{"value":"x"}'),
                )
            ],
            [ThinkPart(think="second thought"), TextPart(text="done")],
        ]
    )
    soul = _make_soul(runtime, provider, tmp_path)
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)

    outcome = await soul._turn(Message(role="user", content="go"))

    assert outcome.stop_reason == "no_tool_calls"
    assert len(provider.calls_at) == 2
    stamped = soul.last_request_started_at
    assert stamped is not None
    # The stamp moved with the second request instead of staying at the first.
    assert provider.calls_at[0] < stamped <= provider.calls_at[1]
