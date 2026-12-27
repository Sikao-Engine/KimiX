"""Regression tests for the compaction-workflow review fixes.

Covers:
- deterministic history shrink (``context_shrink``) and balanced pairing,
- chunked compaction when a single summarization request cannot fit,
- visible-summary accounting / guard (reasoning tokens no longer count),
- ``compaction_provider_output_cap`` signaling an illegal request,
- output-budget key injection / retry escalation cloning in ``llm.py``,
- overhead-aware request input estimates,
- KimiSoul deterministic shrink fallback and failure hysteresis.
"""

from __future__ import annotations

import pytest

from kosong.chat_provider import TokenUsage
from kosong.message import Message, ToolCall
from kosong.tooling import Tool
from kosong.tooling.simple import SimpleToolset

from kimi_cli.config import LoopControl
from kimi_cli.llm import (
    with_output_budget_cap,
    with_raised_output_budget,
)
from kimi_cli.soul.compaction import (
    CompactionInputTooLarge,
    SimpleCompaction,
    compaction_provider_output_cap,
)
from kimi_cli.soul.context import Context
from kimi_cli.soul.context_budget import output_headroom
from kimi_cli.soul.context_shrink import shrink_messages_to_budget
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.tool_pairing import balanced_cut_indices
from kimi_cli.utils.tokens import (
    count_message_tokens,
    estimate_request_overhead,
)
from kimi_cli.wire.types import TextPart


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _Stream:
    def __init__(self, parts, usage: TokenUsage | None = None) -> None:
        self._parts = list(parts)
        self._usage = usage
        self._index = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._index >= len(self._parts):
            raise StopAsyncIteration
        part = self._parts[self._index]
        self._index += 1
        return part

    @property
    def id(self) -> str | None:
        return "test-stream"

    @property
    def usage(self) -> TokenUsage | None:
        return self._usage


class _RecordingProvider:
    name = "recording-compaction-provider"

    def __init__(self, parts=None, *, usage: TokenUsage | None = None) -> None:
        self._parts = parts if parts is not None else [TextPart(text="short summary")]
        self._usage = usage
        self.calls: list[dict] = []
        self._generation_kwargs: dict = {"max_tokens": 4096}

    @property
    def model_name(self) -> str:
        return self.name

    @property
    def thinking_effort(self):
        return None

    async def generate(self, system_prompt, tools, history):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "tools": list(tools),
                "history": list(history),
            }
        )
        return _Stream(self._parts, self._usage)


class _LLM:
    def __init__(self, provider, max_context_size: int) -> None:
        self.chat_provider = provider
        self.max_context_size = max_context_size
        self.model_config = None
        self.capabilities = set()

    @property
    def model_name(self) -> str:
        return self.chat_provider.model_name


class _ClonableProvider:
    def __init__(self, name: str = "kimi", kwargs: dict | None = None) -> None:
        self.name = name
        self.model_name = "fake-model"
        self._generation_kwargs = dict(kwargs or {})

    def with_generation_kwargs(self, **kwargs):
        cloned = _ClonableProvider(self.name, {**self._generation_kwargs, **kwargs})
        return cloned


def _tool_pair_messages() -> list[Message]:
    call = ToolCall(
        id="call_1",
        function=ToolCall.FunctionBody(name="read_file", arguments="{}"),
    )
    return [
        Message(role="user", content=[TextPart(text="first question")]),
        Message(role="assistant", content=[TextPart(text="old answer")]),
        Message(role="user", content=[TextPart(text="second question")]),
        Message(role="assistant", content=[], tool_calls=[call]),
        Message(
            role="tool",
            content=[TextPart(text="tool output " * 80)],
            tool_call_id="call_1",
        ),
        Message(role="user", content=[TextPart(text="latest question")]),
        Message(role="assistant", content=[TextPart(text="latest answer")]),
    ]


# ---------------------------------------------------------------------------
# context_budget.output_headroom
# ---------------------------------------------------------------------------


class TestOutputHeadroom:
    def test_subtracts_margin(self):
        # 200K window: margin = max(4096, 2%) = 4096
        assert output_headroom(200_000, 190_000) == 200_000 - 190_000 - 4096
        assert output_headroom(200_000, 100_000) == 95_904

    def test_exhausted_returns_zero(self):
        assert output_headroom(200_000, 196_000) == 0
        assert output_headroom(200_000, 250_000) == 0
        assert output_headroom(0, 0) == 0

    def test_explicit_margin(self):
        assert output_headroom(1000, 100, safety_margin_tokens=50) == 850


# ---------------------------------------------------------------------------
# llm.py output-budget helpers
# ---------------------------------------------------------------------------


class TestOutputBudgetHelpers:
    def test_cap_injects_key_when_provider_stores_none(self):
        provider = _ClonableProvider("kimi", {"temperature": 0.6})
        capped = with_output_budget_cap(provider, 1_000)
        assert capped is not provider
        assert capped._generation_kwargs["max_tokens"] == 1_000
        # original untouched
        assert "max_tokens" not in provider._generation_kwargs

    def test_cap_injects_provider_specific_key(self):
        provider = _ClonableProvider("openai-responses", {"temperature": 0.6})
        capped = with_output_budget_cap(provider, 2_000)
        assert capped._generation_kwargs["max_output_tokens"] == 2_000

    def test_cap_does_not_raise_when_key_is_present(self):
        provider = _ClonableProvider("kimi", {"max_tokens": 100})
        assert with_output_budget_cap(provider, 50_000) is provider

    def test_cap_without_generation_kwargs_dict_is_unchanged(self):
        class _Bare:
            name = "x"
            model_name = "m"

        bare = _Bare()
        assert with_output_budget_cap(bare, 1000) is bare  # type: ignore[arg-type]

    def test_raised_budget_clones_and_updates_all_aliases(self):
        provider = _ClonableProvider(
            "kimi", {"max_tokens": 4_000, "max_completion_tokens": 4_000}
        )
        raised = with_raised_output_budget(provider, 8_000)
        assert raised is not provider
        assert raised._generation_kwargs == {
            "max_tokens": 8_000,
            "max_completion_tokens": 8_000,
        }
        # Shared provider must never be mutated by a retry.
        assert provider._generation_kwargs == {
            "max_tokens": 4_000,
            "max_completion_tokens": 4_000,
        }

    def test_raised_budget_injects_key_when_absent(self):
        provider = _ClonableProvider("openai-responses", {"temperature": 1.0})
        raised = with_raised_output_budget(provider, 16_000)
        assert raised._generation_kwargs["max_output_tokens"] == 16_000

    def test_raised_budget_noop_below_current(self):
        provider = _ClonableProvider("kimi", {"max_tokens": 20_000})
        assert with_raised_output_budget(provider, 8_000) is provider


# ---------------------------------------------------------------------------
# context_shrink
# ---------------------------------------------------------------------------


class TestDeterministicShrink:
    def test_fitting_history_is_unchanged(self):
        messages = _tool_pair_messages()
        budget = count_message_tokens(messages) + 100
        assert shrink_messages_to_budget(messages, token_budget=budget) == messages

    def test_drops_oldest_middle_and_preserves_balanced_tail(self):
        messages = _tool_pair_messages()
        budget = count_message_tokens(messages) - 1
        shrunk = shrink_messages_to_budget(messages, token_budget=budget)
        assert shrunk != messages
        assert count_message_tokens(shrunk) <= budget
        # no orphan tool result / split call-result pair
        cuts = balanced_cut_indices(shrunk)
        assert len(shrunk) in cuts
        # the newest tail survives
        assert shrunk[-1] == messages[-1]

    def test_preserves_first_message_when_it_fits_with_tail(self):
        messages = _tool_pair_messages()
        first_and_tail = [messages[0], messages[-2], messages[-1]]
        budget = count_message_tokens(first_and_tail)
        shrunk = shrink_messages_to_budget(messages, token_budget=budget)
        assert shrunk[0] == messages[0]
        assert shrunk[-2:] == messages[-2:]
        assert count_message_tokens(shrunk) <= budget

    def test_never_leaves_tool_result_without_its_call(self):
        messages = _tool_pair_messages()
        # Budget that only fits the latest exchange (not the tool pair).
        last_two = messages[-2:]
        budget = count_message_tokens(last_two)
        shrunk = shrink_messages_to_budget(messages, token_budget=budget)
        assert len(shrunk) <= 2
        roles = [m.role for m in shrunk]
        if "tool" in roles:
            assert "assistant" in roles

    def test_clips_text_when_even_newest_message_too_large(self):
        huge = Message(role="user", content=[TextPart(text="a" * 20_000)])
        messages = [
            Message(role="user", content=[TextPart(text="old")]),
            Message(role="assistant", content=[TextPart(text="old answer")]),
            huge,
        ]
        shrunk = shrink_messages_to_budget(messages, token_budget=100)
        assert shrunk
        assert count_message_tokens(shrunk) <= 100
        assert shrunk[-1].role == "user"
        assert len(shrunk[-1].extract_text()) < len("a" * 20_000)


# ---------------------------------------------------------------------------
# compaction: provider cap, chunking, visible summary guard
# ---------------------------------------------------------------------------


class TestCompactionProviderCapSemantics:
    @staticmethod
    def _llm(window: int = 100_000, live_cap: int | None = 8_000, model_cap=None):
        provider = _ClonableProvider("kimi", {"max_tokens": live_cap} if live_cap else {})
        llm = _LLM(provider, window)
        llm.model_config = (
            type("ModelCfg", (), {"max_tokens": model_cap})() if model_cap else None
        )
        return llm

    def test_known_window_without_headroom_returns_none(self):
        llm = self._llm(window=100_000)
        # 100K - 99K - 4K margin < 0 -> cannot fit, caller must chunk/shrink
        assert (
            compaction_provider_output_cap(
                llm,
                summary_cap=12_000,
                request_input_tokens=99_000,
                thinking_active=False,
            )
            is None
        )
        assert (
            compaction_provider_output_cap(
                llm,
                summary_cap=12_000,
                request_input_tokens=99_000,
                thinking_active=True,
            )
            is None
        )

    def test_live_cap_is_bounded_by_model_max_output(self):
        llm = self._llm(window=1_000_000, live_cap=384_000, model_cap=64_000)
        cap = compaction_provider_output_cap(
            llm,
            summary_cap=25_000,
            request_input_tokens=100_000,
            thinking_active=True,
        )
        assert cap == 64_000

    def test_unknown_window_keeps_legacy_behavior(self):
        llm = self._llm(window=0)
        assert (
            compaction_provider_output_cap(
                llm,
                summary_cap=25_000,
                request_input_tokens=1_000,
                thinking_active=True,
            )
            is None
        )
        assert (
            compaction_provider_output_cap(
                llm,
                summary_cap=25_000,
                request_input_tokens=1_000,
                thinking_active=False,
            )
            == 25_000
        )


class TestChunkedCompaction:
    @staticmethod
    def _large_messages(count: int = 12) -> list[Message]:
        messages = [
            Message(role="system", content=[TextPart(text="System note")])
        ]
        for index in range(count):
            role = "user" if index % 2 == 0 else "assistant"
            messages.append(
                Message(
                    role=role,
                    content=[TextPart(text=f"message {index} " + "lorem ipsum " * 300)],
                )
            )
        return messages

    async def test_single_request_too_large_uses_chunked_summarization(self):
        messages = self._large_messages()
        provider = _RecordingProvider()
        llm = _LLM(provider, max_context_size=10_000)
        result = await SimpleCompaction(max_preserved_messages=2).compact(
            messages,
            llm,  # type: ignore[arg-type]
            aligned_system_prompt="SYSTEM PROMPT",
            aligned_tools=[],
        )
        # Multiple legacy chunk calls were issued.
        assert len(provider.calls) >= 2
        assert result.compaction_id
        assert result.shadowed_tokens > 0
        first_text = result.messages[0].extract_text(" ")
        assert "Previous context has been compacted" in first_text
        # Two-phase Reduce may merge per-chunk parts into one deduplicated summary.
        assert "## Summary part" in first_text or "short summary" in first_text
        # Every chunk request must fit the window (with summary cap + margin).
        for call in provider.calls:
            assert call["system_prompt"]  # legacy compaction prompt
            assert len(call["history"]) == 1

    async def test_window_too_small_raises_compaction_input_too_large(self):
        messages = self._large_messages(count=4)
        provider = _RecordingProvider()
        llm = _LLM(provider, max_context_size=100)
        with pytest.raises(CompactionInputTooLarge):
            await SimpleCompaction(max_preserved_messages=2).compact(
                messages,
                llm,  # type: ignore[arg-type]
                aligned_system_prompt="SYSTEM PROMPT",
                aligned_tools=[],
            )
        assert provider.calls == []


class TestVisibleSummaryGuard:
    async def test_tool_call_only_summary_is_discarded_as_noop(self):
        messages = _tool_pair_messages()
        call = ToolCall(
            id="c2", function=ToolCall.FunctionBody(name="read_file", arguments="{}")
        )
        provider = _RecordingProvider(parts=[call])
        llm = _LLM(provider, max_context_size=100_000)
        result = await SimpleCompaction(max_preserved_messages=2).compact(
            messages,
            llm,  # type: ignore[arg-type]
            aligned_system_prompt="SYSTEM PROMPT",
            aligned_tools=[],
        )
        assert list(result.messages) == messages
        assert result.compaction_id == ""
        assert result.shadowed_tokens == 0

    async def test_reasoning_heavy_usage_does_not_discard_small_visible_summary(self):
        messages = _tool_pair_messages()
        usage = TokenUsage(input_other=0, output=50_000)
        provider = _RecordingProvider(parts=[TextPart(text="tiny")], usage=usage)
        llm = _LLM(provider, max_context_size=100_000)
        result = await SimpleCompaction(max_preserved_messages=2).compact(
            messages,
            llm,  # type: ignore[arg-type]
            aligned_system_prompt="SYSTEM PROMPT",
            aligned_tools=[],
        )
        assert result.compaction_id
        assert result.usage is usage


# ---------------------------------------------------------------------------
# KimiSoul helpers
# ---------------------------------------------------------------------------


def _bare_soul_for_shrink(tmp_path, messages: list[Message], *, window: int = 10_000):
    provider = _ClonableProvider("kimi", {"max_tokens": 2_000})
    provider.model_name = "fake-model"
    runtime_llm = type(
        "LLM",
        (),
        {
            "chat_provider": provider,
            "max_context_size": window,
            "model_config": None,
            "capabilities": set(),
        },
    )()
    soul = object.__new__(KimiSoul)
    soul._runtime = type(
        "Runtime",
        (),
        {
            "llm": runtime_llm,
            "config": type("Cfg", (), {"max_tokens": 2_000})(),
        },
    )()
    soul._loop_control = LoopControl()
    soul._agent = type(
        "Agent",
        (),
        {
            "toolset": SimpleToolset(),
            "get_system_prompt": lambda self, is_compacting=False, compact_export_path=None: "sys",
        },
    )()
    soul._history_index = type(
        "HI", (), {"mark_compacted": lambda self: None, "save": lambda self: None}
    )()
    soul._prefix_freeze = type("PF", (), {"reset": lambda self, reason="": None})()
    return soul


class TestKimiSoulShrinkAndHysteresis:
    @pytest.mark.asyncio
    async def test_force_shrink_context_replaces_history(self, tmp_path):
        messages = []
        for index in range(10):
            messages.append(
                Message(
                    role="user" if index % 2 == 0 else "assistant",
                    content=[TextPart(text=f"msg {index} " + "word " * 600)],
                )
            )
        context = Context(file_backend=tmp_path / "context.jsonl")
        await context.restore()
        await context.append_message(messages)
        await context.update_token_count(50_000)
        soul = _bare_soul_for_shrink(tmp_path, messages)
        soul._context = context

        shrunk = await soul._force_shrink_context(reason="test")
        assert shrunk is True
        assert len(context.history) < len(messages)
        assert context.token_count < 50_000
        # The rebuilt estimate is written into the token count.
        assert context.token_count == soul._estimate_context_tokens("sys")

    @pytest.mark.asyncio
    async def test_force_shrink_context_returns_false_when_already_fits(self, tmp_path):
        context = Context(file_backend=tmp_path / "context.jsonl")
        await context.restore()
        await context.append_message(
            [
                Message(role="user", content=[TextPart(text="short")]),
                Message(role="assistant", content=[TextPart(text="ok")]),
            ]
        )
        soul = _bare_soul_for_shrink(tmp_path, [])
        soul._context = context
        assert await soul._force_shrink_context(reason="test") is False

    def test_record_auto_compaction_failure_bumps_streak(self):
        soul = object.__new__(KimiSoul)
        soul._compaction_no_progress = 0
        soul._last_auto_compaction_step = -1
        soul._record_auto_compaction_failure(step_no=7)
        assert soul._compaction_no_progress == 1
        assert soul._last_auto_compaction_step == 7
        soul._record_auto_compaction_failure(step_no=8)
        assert soul._compaction_no_progress == 2

    def test_estimate_request_input_tokens_adds_overhead_delta(self):
        provider = _ClonableProvider("kimi", {"max_tokens": 4_000})
        provider.model_name = "fake-model"
        soul = object.__new__(KimiSoul)
        soul._runtime = type(
            "Runtime",
            (),
            {
                "llm": type(
                    "LLM",
                    (),
                    {
                        "chat_provider": provider,
                        "max_context_size": 200_000,
                    },
                )(),
                "config": type("Cfg", (), {"max_tokens": 4_000})(),
            },
        )()
        soul._context = type(
            "Ctx",
            (),
            {"token_count": 10_000, "token_count_with_pending": 10_000},
        )()
        soul._last_request_overhead_tokens = 100
        tools = [
            Tool(
                name="read_file",
                description="Read a file. " * 200,
                parameters={"type": "object", "properties": {}},
            )
        ]
        overhead_now = estimate_request_overhead("system prompt " * 100, tools, model=soul.model_name)
        assert overhead_now > 100
        estimated = soul._estimate_request_input_tokens(
            [], "system prompt " * 100, tools, extra_pending_tokens=50
        )
        assert estimated == 10_000 + (overhead_now - 100) + 50
