"""E2E: a sub-agent asks the main agent through ``ask`` (mock LLM provider).

The real ``subagent`` tool loads ``agent_subagent.json`` (which registers the
``ask`` tool), creates a child session, and injects a runtime-only
:class:`~kimi_cli.tools.ask.MainAgentAskBridge`.  A scripted ``MockChatProvider``
subclass drives the whole exchange through real ``KimiSoul`` loops:

1. main agent emits a ``subagent`` tool call;
2. the sub-agent emits an ``ask`` tool call with a question;
3. the bridge answers from the suspended parent soul as a side question;
4. the sub-agent receives the answer and finishes;
5. the main agent receives the sub-agent tool result and finishes.

The provider records every request, so the assertions check the actual tool
schemas each agent saw (``ask`` is visible only in the child), that the question
reached the parent's side question, and that the parent's answer was delivered
back to the child's tool result.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import orjson
import pytest
from kaos.path import KaosPath
from kimi_cli.tools.ask import BRIDGE_CUSTOM_DATA_KEY, MainAgentAskBridge
from kimi_cli.tools.subagent import (
    Agent,
    SubAgentParams,
    _active_runs,
    _agent_entries,
    _agent_sessions,
    _child_parent,
    _children_by_parent,
)
from kosong.chat_provider import StreamedMessagePart, ThinkingEffort
from kosong.chat_provider.mock import MockChatProvider, MockStreamedMessage
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import Tool

from kimix.utils.session import _create_session_async, close_session_async
from kimix.utils.system_prompt import SystemPromptType

MAIN_PROMPT = "Delegate the fruit-picking task to a sub-agent."
CHILD_TASK = "Pick one fruit and report it."
QUESTION = "Which fruit should the sub-agent use?"
ANSWER = "banana"
SUBAGENT_FINAL = "Sub-agent finished with the fruit."
MAIN_FINAL = "Main agent finished."

PROVIDER = {
    "type": "openai_legacy",
    "model": "mock-subagent-ask",
    "url": "http://mock.invalid",
    "api_key": "mock-key",
    "max_context_size": 128000,
}


@dataclass
class _ProviderCall:
    kind: str
    tool_names: tuple[str, ...]
    last_text: str


class _MockSubagentAskProvider(MockChatProvider):
    """A ``MockChatProvider`` subclass scripting the main and child agents."""

    def __init__(self, question: str = QUESTION, answer: str = ANSWER) -> None:
        super().__init__([])
        self.question = question
        self.answer = answer
        self.calls: list[_ProviderCall] = []

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> MockStreamedMessage:
        tool_names = tuple(sorted(tool.name for tool in tools))
        last = history[-1] if history else None
        last_text = last.extract_text() if last is not None else ""

        if "ask" in tool_names:
            if any(message.role == "tool" for message in history):
                kind = "subagent_final"
                parts: list[StreamedMessagePart] = [TextPart(text=SUBAGENT_FINAL)]
            else:
                kind = "subagent_ask"
                arguments = orjson.dumps({"prompt": self.question}).decode("utf-8")
                parts = [
                    ToolCall(
                        id="ask-1",
                        function=ToolCall.FunctionBody(name="ask", arguments=arguments),
                    )
                ]
        elif self.question in last_text:
            kind = "main_answer"
            parts = [TextPart(text=self.answer)]
        elif last is not None and last.role == "user" and MAIN_PROMPT in last_text:
            kind = "main_dispatch"
            arguments = orjson.dumps({"name": "fruit-picker", "prompt": CHILD_TASK}).decode("utf-8")
            parts = [
                ToolCall(
                    id="sub-1",
                    function=ToolCall.FunctionBody(name="subagent", arguments=arguments),
                )
            ]
        else:
            kind = "main_final"
            parts = [TextPart(text=MAIN_FINAL)]

        self.calls.append(
            _ProviderCall(kind=kind, tool_names=tool_names, last_text=last_text)
        )
        return MockStreamedMessage(parts)


@pytest.fixture(autouse=True)
def _clean_subagent_registries():
    def _clear() -> None:
        _agent_entries.clear()
        _agent_sessions.clear()
        _children_by_parent.clear()
        _child_parent.clear()
        _active_runs.clear()

    _clear()
    yield
    _clear()


@pytest.mark.asyncio
async def test_subagent_ask_reaches_main_agent_with_mock_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KIMI_SHARE_DIR", str(tmp_path / "share"))
    import kimix.base as base

    monkeypatch.setattr(base, "_default_yolo", True)
    monkeypatch.setattr(base, "_quiet", True)

    provider = _MockSubagentAskProvider()
    session = None
    try:
        session = await _create_session_async(
            session_id="subagent-ask-e2e",
            work_dir=KaosPath(str(tmp_path)),
            agent_type=SystemPromptType.Worker,
            provider_dict=dict(PROVIDER),
            chat_provider=provider,
            resume=False,
        )
        main_soul = session._cli.soul
        assert main_soul.runtime.soul is main_soul
        async for _message in session.prompt(MAIN_PROMPT):
            pass
        history = list(main_soul.context.history)
    finally:
        if session is not None:
            await close_session_async(session)

    dispatch, child_ask, main_answer, child_final, main_final = provider.calls
    assert [call.kind for call in provider.calls] == [
        "main_dispatch",
        "subagent_ask",
        "main_answer",
        "subagent_final",
        "main_final",
    ]
    # The ask tool is gated to the sub-agent session; the main agent does not
    # get it (it has no bridge in its custom_data).
    assert "subagent" in dispatch.tool_names
    assert "ask" not in dispatch.tool_names
    assert "ask" in child_ask.tool_names
    assert "ask" not in main_answer.tool_names
    # The question reached the parent agent as a side question, and its answer
    # came back as the child's tool result (visible in the child's next request).
    assert QUESTION in main_answer.last_text
    assert ANSWER in child_final.last_text
    assert history and history[-1].role == "assistant"
    assert MAIN_FINAL in history[-1].extract_text()


@pytest.mark.asyncio
async def test_init_slash_restores_the_owning_soul_and_ask_still_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KIMI_SHARE_DIR", str(tmp_path / "share"))
    import kimix.base as base

    monkeypatch.setattr(base, "_default_yolo", True)
    monkeypatch.setattr(base, "_quiet", True)

    provider = _MockSubagentAskProvider()
    session = None
    try:
        session = await _create_session_async(
            session_id="subagent-ask-after-init",
            work_dir=KaosPath(str(tmp_path)),
            agent_type=SystemPromptType.Worker,
            provider_dict=dict(PROVIDER),
            chat_provider=provider,
            resume=False,
        )
        main_soul = session._cli.soul
        original_history_index = main_soul.runtime.history_index
        async for _message in session.prompt("/init"):
            pass
        # ``/init`` builds a temporary KimiSoul on the same Runtime; it must
        # restore the owning soul and history index after the slash command.
        assert main_soul.runtime.soul is main_soul
        assert main_soul.runtime.history_index is original_history_index
        async for _message in session.prompt(MAIN_PROMPT):
            pass
    finally:
        if session is not None:
            await close_session_async(session)

    assert [call.kind for call in provider.calls] == [
        "main_final",
        "main_dispatch",
        "subagent_ask",
        "main_answer",
        "subagent_final",
        "main_final",
    ]
    assert QUESTION in provider.calls[3].last_text
    assert ANSWER in provider.calls[4].last_text


@pytest.mark.asyncio
async def test_idle_parent_tool_call_falls_back_to_the_live_sdk_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KIMI_SHARE_DIR", str(tmp_path / "share"))
    import kimix.base as base

    monkeypatch.setattr(base, "_default_yolo", True)
    monkeypatch.setattr(base, "_quiet", True)

    provider = _MockSubagentAskProvider()
    session = None
    try:
        session = await _create_session_async(
            session_id="subagent-ask-idle-parent",
            work_dir=KaosPath(str(tmp_path)),
            agent_type=SystemPromptType.Worker,
            provider_dict=dict(PROVIDER),
            chat_provider=provider,
            resume=False,
        )
        main_soul = session._cli.soul
        assert not main_soul.is_running()
        # The tool receives the CLI session (no ``prompt()`` method); the
        # idle-parent fallback must prompt the live SDK wrapper by session id.
        tool = Agent(main_soul.runtime.session, main_soul.runtime.config, main_soul.runtime)
        result = await tool(SubAgentParams(name="agent-268", prompt=CHILD_TASK))
        assert not result.is_error, result.message
    finally:
        if session is not None:
            await close_session_async(session)

    assert [call.kind for call in provider.calls] == [
        "subagent_ask",
        "main_answer",
        "subagent_final",
    ]
    assert QUESTION in provider.calls[1].last_text
    assert ANSWER in provider.calls[2].last_text


def test_subagent_tool_injects_or_propagates_the_ask_bridge(tmp_path: Path) -> None:
    parent = SimpleNamespace(
        id="parent-ask-bridge",
        work_dir=KaosPath(str(tmp_path)),
        custom_config={"chat_provider": None},
        custom_data={},
    )
    tool = Agent(parent)
    bridge = tool._ask_bridge_custom_data()[BRIDGE_CUSTOM_DATA_KEY]
    assert isinstance(bridge, MainAgentAskBridge)
    assert bridge.parent_session is parent
    # Sibling sub-agents of one parent tool instance share the bridge so their
    # questions serialize on the parent's lock.
    assert tool._ask_bridge_custom_data()[BRIDGE_CUSTOM_DATA_KEY] is bridge

    # A shared tool instance can be reused by a temporary soul (``/init``) or
    # after the parent soul changes; the shared bridge follows the current one.
    class _Soul:
        context = object()
        _runtime = object()

        @staticmethod
        def is_running() -> bool:
            return True

    new_soul = _Soul()
    runtime = SimpleNamespace(soul=new_soul)
    refreshed_tool = Agent(
        SimpleNamespace(
            id="refreshed-parent",
            work_dir=KaosPath(str(tmp_path)),
            custom_config={"chat_provider": None},
            custom_data={},
        ),
        runtime=runtime,
    )
    first = refreshed_tool._ask_bridge_custom_data()[BRIDGE_CUSTOM_DATA_KEY]
    assert first.parent_soul is new_soul
    second_soul = _Soul()
    runtime.soul = second_soul
    refreshed = refreshed_tool._ask_bridge_custom_data()[BRIDGE_CUSTOM_DATA_KEY]
    assert refreshed is first
    assert refreshed.parent_soul is second_soul

    # A bridged parent (supervisor workflow's Student) passes its own bridge
    # down unchanged, so a Student's sub-agent asks the supervisor.
    supervisor_bridge = object()
    bridged_parent = SimpleNamespace(
        id="student-ask-bridge",
        work_dir=KaosPath(str(tmp_path)),
        custom_config={"chat_provider": None},
        custom_data={BRIDGE_CUSTOM_DATA_KEY: supervisor_bridge},
    )
    propagated: dict[str, Any] = Agent(bridged_parent)._ask_bridge_custom_data()
    assert propagated == {BRIDGE_CUSTOM_DATA_KEY: supervisor_bridge}
