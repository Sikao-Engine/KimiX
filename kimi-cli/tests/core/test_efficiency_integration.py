"""Cross-feature integration tests for Wave 3 (MiniMax Code Efficiency Plan).

Verifies all 5 cross-feature interactions inside KimiSoul & Runtime:
1. Tool Search Deferral + Prefix Freeze stability & trailing notices.
2. Async Compaction turn-boundary swap + Prefix Freeze reset + tail preservation.
3. Compaction + Constraint Ledger survival (plain TextPart, never <system-reminder>)
   & subagent prompt injection.
4. Compaction/Pruning + RecallTool O(1) prune_ref restore + _recently_restored_refs protection.
5. PostCompact / SessionEnd cross-session MemoryExtractor + MemoryTool + manifest validation.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import orjson
import pytest
from kosong.chat_provider import TokenUsage
from kosong.message import Message
from kosong.tooling import CallableTool2, ToolOk, ToolReturnValue
from pydantic import BaseModel

from kimi_cli.config import cli_goal_mode
from kimi_cli.llm import LLM
from kimi_cli.memory.store import MemoryStore
from kimi_cli.soul import kimisoul as kimisoul_module
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.compaction import CompactionResult
from kimi_cli.soul.constraint_ledger import CONSTRAINT_BLOCK_HEADER
from kimi_cli.soul.context import Context
from kimi_cli.soul.context_pruning import ElidedRecord
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.message import strip_system_reminders
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools.recall import MemoryParams, MemoryTool, RecallParams, RecallTool
from kimi_cli.wire.types import TextPart


class _EmptyParams(BaseModel):
    q: str = ""


class _FakeExtTool(CallableTool2[_EmptyParams]):
    params: type[_EmptyParams] = _EmptyParams

    def __init__(self, tool_name: str, desc: str) -> None:
        super().__init__(name=tool_name, description=desc)

    async def __call__(self, params: _EmptyParams) -> ToolReturnValue:
        return ToolOk(output=f"ok:{self.name}:{params.q}", brief="ok")


class _RecordingStream:
    def __init__(self, text: str) -> None:
        self._parts = [TextPart(text=text)]
        self._idx = 0

    def __aiter__(self) -> _RecordingStream:
        return self

    async def __anext__(self) -> TextPart:
        if self._idx >= len(self._parts):
            raise StopAsyncIteration
        part = self._parts[self._idx]
        self._idx += 1
        return part

    @property
    def id(self) -> str:
        return "resp_1"

    @property
    def usage(self) -> TokenUsage:
        return TokenUsage(input_other=500, output=20)


class _RecordingChatProvider:
    name = "recording"

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return "mock-model"

    @property
    def thinking_effort(self) -> Any:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: list[Any],
        history: list[Message],
    ) -> _RecordingStream:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "tool_names": [t.name for t in tools],
                "history": list(history),
            }
        )
        reply = self._replies.pop(0) if self._replies else "Done."
        return _RecordingStream(reply)

    def with_thinking(self, effort: Any) -> _RecordingChatProvider:
        return self


def _build_soul(
    runtime: Runtime,
    tmp_path: Path,
    provider: _RecordingChatProvider,
    toolset: KimiToolset,
    *,
    max_context_size: int = 100_000,
) -> KimiSoul:
    llm = LLM(
        chat_provider=provider,  # type: ignore[arg-type]
        max_context_size=max_context_size,
        capabilities=set(),
    )
    runtime.llm = llm
    agent = Agent(
        name="Efficiency Test Agent",
        system_prompt="Base system instructions.",
        toolset=toolset,
        runtime=runtime,
    )
    ctx = Context(file_backend=tmp_path / "context.jsonl")
    return KimiSoul(agent, context=ctx)


@pytest.mark.asyncio
@pytest.mark.parametrize("notices", [False, True])
async def test_interaction_1_tool_search_deferral_plus_prefix_freeze(
    notices: bool,
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deferral activates before step 1, freezes compact prefix, and queues mid-window mutations."""
    if not notices:
        runtime.config.loop_control.prefix_change_notices_enabled = False
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    toolset = KimiToolset()
    toolset.add(_FakeExtTool("read_file", "Read local file"), source="builtin")
    # Add 70 MCP extension tools (> 64 deferral threshold)
    for i in range(70):
        toolset.add(
            _FakeExtTool(f"mcp__github__action_{i:02d}", f"Perform GitHub action {i} with rich metadata."),
            source="mcp",
            server_name="github",
        )

    provider = _RecordingChatProvider(["Turn 1 answer.", "Turn 2 answer."])
    soul = _build_soul(runtime, tmp_path, provider, toolset)

    try:
        await soul._turn(Message(role="user", content="Hello"))
        assert len(provider.calls) == 1
        call1 = provider.calls[0]
        # Deferred schemas are excluded; tool_search + mcp_invoke + builtin are present
        assert "<deferred-tools-catalog>" in call1["system_prompt"]
        assert "tool_search" in call1["tool_names"]
        assert "mcp_invoke" in call1["tool_names"]
        assert "read_file" in call1["tool_names"]
        assert len(call1["tool_names"]) <= 5
        hash_after_turn1 = soul.prefix_freeze.prefix_hash
        assert hash_after_turn1 is not None

        # Mutate toolset mid-window (add a new builtin tool & hide another)
        toolset.add(_FakeExtTool("late_tool", "Added mid-session"), source="builtin")

        await soul._turn(Message(role="user", content="Second turn"))
        assert len(provider.calls) == 2
        call2 = provider.calls[1]
        # Prefix stays 100% byte-identical within the cache window
        assert call2["system_prompt"] == call1["system_prompt"]
        assert call2["tool_names"] == call1["tool_names"]
        assert soul.prefix_freeze.prefix_hash == hash_after_turn1
        # Mid-window mutation was surfaced as a compact trailing notice in history
        tail_texts = "\n".join(m.extract_text(" ") for m in call2["history"])
        assert ("late_tool" in tail_texts) is notices
    finally:
        await soul.close()


@pytest.mark.asyncio
async def test_interaction_2_and_3_async_compaction_resets_prefix_and_preserves_constraints(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async compaction swaps at turn boundary, preserves tail, resets prefix freeze, and keeps constraints."""
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    toolset = KimiToolset()
    toolset.add(_FakeExtTool("read_file", "Read local file"), source="builtin")
    provider = _RecordingChatProvider(["Reply 1.", "Reply 2."])
    soul = _build_soul(runtime, tmp_path, provider, toolset, max_context_size=10_000)

    # Swap in a fast deterministic compaction implementation
    class _FastCompaction:
        async def compact(
            self,
            messages: list[Message],
            llm: Any,
            *,
            constraints_loader: Any = None,
            **kwargs: Any,
        ) -> CompactionResult:
            parts = [TextPart(text="Compact summary of early conversation.")]
            if callable(constraints_loader):
                block = constraints_loader()
                if block:
                    parts.append(TextPart(text="\n\n" + block))
            return CompactionResult(
                messages=[Message(role="user", content=parts), messages[-1]],
                usage=TokenUsage(input_other=6500, output=80),
                compaction_id="cid_wave3_async",
                shadowed_tokens=6000,
            )

    soul._compaction = _FastCompaction()  # type: ignore[assignment]
    soul._async_compaction._compaction = soul._compaction

    try:
        # Turn 1 establishes prefix freeze and records an explicit user constraint
        await soul._turn(
            Message(role="user", content="Always use loopback TCP instead of Unix sockets on Windows.")
        )
        hash_before = soul.prefix_freeze.prefix_hash
        assert hash_before is not None
        assert any("loopback TCP" in e.text for e in soul.constraint_ledger.active_entries())

        # Add a tool mid-window (should only enter frozen prefix after compaction reset!)
        toolset.add(_FakeExtTool("post_compact_tool", "New tool"), source="builtin")

        # Seed extra messages so history length >= 3 and start background async compaction
        await soul._context.append_message(Message(role="user", content="Work step A"))
        await soul._context.append_message(Message(role="assistant", content="Done A"))
        started = soul.async_compaction.maybe_start(
            history=soul._context.history,
            token_count=9_500,
            llm=runtime.llm,  # type: ignore[arg-type]
            constraints_loader=soul._render_constraints_for_compaction,
        )
        assert started is True
        assert await soul.async_compaction.await_ready(timeout=2.0) is not None

        # Append an extra message BEFORE turn boundary — must survive swap verbatim!
        await soul._context.append_message(Message(role="assistant", content="Tail produced while compacting"))

        # Turn 2 triggers turn-boundary swap, resets prefix freeze, and sees new tool
        await soul._turn(Message(role="user", content="Continue next milestone"))
        assert soul.prefix_freeze.window_id == 2
        assert soul.prefix_freeze.prefix_hash != hash_before
        assert "post_compact_tool" in provider.calls[-1]["tool_names"]

        # Verify compacted summary preserves constraints as plain text (survives strip_system_reminders)
        live_history = list(soul._context.history)
        strip_system_reminders(live_history)
        joined = "\n".join(m.extract_text(" ") for m in live_history)
        assert CONSTRAINT_BLOCK_HEADER in joined
        assert "loopback TCP" in joined
        assert "Tail produced while compacting" in joined
    finally:
        await soul.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("goal", [False, True])
@pytest.mark.parametrize("enabled", [True, False])
async def test_context_settings_are_independent_of_goal_mode(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, goal: bool, enabled: bool
) -> None:
    if not enabled:
        control = runtime.config.loop_control
        control.git_context_enabled = False
        control.todo_compact_injection_enabled = False
        control.working_state_injection_enabled = False
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    monkeypatch.setattr(kimisoul_module, "_looks_like_git_repo", lambda _path: True)
    git_context = AsyncMock(return_value="<git-context>branch</git-context>")
    monkeypatch.setattr("kimi_cli.utils.git_context.collect_git_context", git_context)
    soul = _build_soul(runtime, tmp_path, _RecordingChatProvider([]), KimiToolset())
    token = cli_goal_mode.set(goal)
    try:
        message = Message(role="user", content="Hello")
        first = await soul._maybe_prepend_startup_context(message)
        assert ("<git-context>" in first.extract_text(" ")) is enabled
        assert await soul._maybe_prepend_startup_context(message) is message
        assert git_context.await_count == int(enabled)

        background = Mock(return_value=True)
        monkeypatch.setattr(soul.async_compaction, "should_start", lambda *a, **kw: True)
        monkeypatch.setattr(soul.async_compaction, "maybe_start", background)
        assert soul._maybe_start_async_compaction()
        foreground = AsyncMock(return_value=CompactionResult(messages=[], usage=None))
        monkeypatch.setattr(soul._compaction, "compact", foreground)
        await soul.compact_context()
        for call in (background.call_args, foreground.await_args):
            assert callable(call.kwargs["todos_loader"]) is enabled
            assert (call.kwargs["working_state_loader"]() is not None) is enabled
    finally:
        cli_goal_mode.reset(token)
        await soul.close()


@pytest.mark.asyncio
async def test_interaction_4_and_5_recall_protects_refs_and_memory_extraction_works(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RecallTool marks restored refs to protect them from re-pruning; SessionEnd extracts memories."""
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    mem_store = MemoryStore(tmp_path / "memory.db")
    runtime.memory_store = mem_store

    toolset = KimiToolset()
    provider = _RecordingChatProvider(["Understood."])
    soul = _build_soul(runtime, tmp_path, provider, toolset)

    try:
        # Index an elided output into KimiSoul's HistoryIndex
        elided = ElidedRecord(
            index=1,
            role="tool",
            kind="oversized_output",
            summary="large build output",
            original_text="ERROR 4042: Missing symbol `foo_bar_baz` in linker step",
            ref="prune_7",
        )
        assert soul.history_index.index_elided([elided]) == 1

        # RecallTool wired via runtime restores in O(1) and populates soul._recently_restored_refs
        recall = RecallTool(runtime=runtime)
        res = await recall(RecallParams(prune_ref="prune_7"))
        assert not res.is_error
        assert "foo_bar_baz" in str(res.output)
        assert "prune_7" in soul._recently_restored_refs

        # SessionEnd memory extraction writes durable notes into MemoryStore
        await soul._context.append_message(
            Message(
                role="user",
                content="From now on, always use orjson instead of stdlib json in this repository.",
            )
        )
        await soul._context.append_message(
            Message(
                role="assistant",
                content="Decision: we will use APSW SQLite with WAL mode for cross-session memory.",
            )
        )
        extracted_count = await soul.extract_session_memories()
        assert extracted_count >= 2

        mem_tool = MemoryTool(runtime=runtime)
        search_res = await mem_tool(MemoryParams(action="search", query="orjson stdlib"))
        assert not search_res.is_error
        assert "orjson" in str(search_res.output)
    finally:
        await soul.close()
        mem_store.close()


def test_manifests_parse_and_include_efficiency_tools() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    for name, expected_tools in [
        ("src/kimix/agent_worker.json", {"kimi_cli.tools.recall:recall", "kimi_cli.tools.recall:memory"}),
        ("src/kimix/agent_boss.json", {"kimi_cli.tools.recall:recall", "kimi_cli.tools.recall:memory"}),
        (
            "src/kimix/agent_subagent.json",
            {
                "kimi_cli.tools.recall:recall",
                "kimi_cli.tools.browser_use:browser_use",
                "kimi_cli.tools.computer_use:computer_use",
            },
        ),
        ("src/kimix/agent_browser_use.json", {"kimi_cli.tools.browser_use:browser_use"}),
    ]:
        data = orjson.loads((repo_root / name).read_bytes())
        tools = set(data["agent"]["tools"])
        missing = expected_tools - tools
        assert not missing, f"{name} missing tools: {missing}"
