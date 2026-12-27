"""The compaction reservation must follow the live provider output budget.

``config.max_tokens`` is only the *configured* budget. The value the provider is
really asked for lives in the provider's generation kwargs and can drift:

- providers inject their own default when no budget is configured;
- ``KimiSoul._before_step_retry_sleep`` raises the cap by 1.5x per think-only
  retry without touching the config.

Reserving from a stale/smaller value under-estimates the next request's output
need, so :func:`effective_max_output_tokens` is the single source of truth.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from kimi_cli.llm import (
    _wrap_generate_with_loop_detection,
    clone_provider_with_generation_kwargs,
    effective_max_output_tokens,
    output_token_kwarg_name,
    with_output_budget_cap,
)
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.utils.tokens import (
    count_message_tokens,
    count_tool_tokens,
    estimate_request_overhead,
)
from kimi_cli.wire.types import TextPart, ThinkPart
from kosong.message import Message, ToolCall
from kosong.tooling import Tool


class _FakeProvider:
    """Minimal stand-in for a kosong chat provider."""

    def __init__(
        self,
        name: str = "kimi",
        *,
        model_name: str = "fake-model",
        generation_kwargs: dict[str, object] | None = None,
        max_completion_tokens: int | None = None,
    ) -> None:
        self.name = name
        self.model_name = model_name
        self._generation_kwargs = generation_kwargs
        if max_completion_tokens is not None:
            self.max_completion_tokens = max_completion_tokens


class TestOutputTokenKwargName:
    def test_openai_responses(self):
        assert output_token_kwarg_name(_FakeProvider("openai-responses")) == "max_output_tokens"

    def test_google_genai(self):
        assert output_token_kwarg_name(_FakeProvider("google_genai")) == "max_output_tokens"

    def test_other_providers_use_max_tokens(self):
        for name in ("kimi", "anthropic", "openai_legacy", "deepseek"):
            assert output_token_kwarg_name(_FakeProvider(name)) == "max_tokens"

    def test_provider_without_a_name(self):
        assert output_token_kwarg_name(object()) == "max_tokens"

    def test_prefers_the_key_the_provider_actually_stores(self):
        """Thinking openai_legacy stores max_completion_tokens; max_tokens would conflict."""
        provider = _FakeProvider(generation_kwargs={"max_completion_tokens": 384_000})
        assert output_token_kwarg_name(provider) == "max_completion_tokens"
        provider = _FakeProvider(generation_kwargs={"max_output_tokens": 32_000})
        assert output_token_kwarg_name(provider) == "max_output_tokens"


class _ClonableProvider(_FakeProvider):
    """Fake provider supporting ``with_generation_kwargs`` for clamp tests."""

    def __init__(self, *, generation_kwargs: dict[str, object], **kwargs: object) -> None:
        super().__init__(generation_kwargs=dict(generation_kwargs), **kwargs)
        self.clone_count = 0

    def with_generation_kwargs(self, **kwargs: object) -> _ClonableProvider:
        merged = dict(self._generation_kwargs or {})
        merged.update(kwargs)
        cloned = _ClonableProvider(
            name=self.name,
            model_name=self.model_name,
            generation_kwargs=merged,
        )
        cloned.clone_count = self.clone_count + 1
        return cloned


class TestEffectiveMaxOutputTokens:
    def test_generation_kwarg_is_the_live_cap(self):
        provider = _FakeProvider(generation_kwargs={"max_tokens": 96_000})
        assert effective_max_output_tokens(provider) == 96_000

    def test_max_output_tokens_providers(self):
        provider = _FakeProvider(
            "openai-responses", generation_kwargs={"max_output_tokens": 32_768}
        )
        assert effective_max_output_tokens(provider) == 32_768

    def test_max_completion_tokens_attribute(self):
        provider = _FakeProvider(max_completion_tokens=8_192)
        assert effective_max_output_tokens(provider) == 8_192

    def test_generation_kwarg_wins_over_the_attribute(self):
        provider = _FakeProvider(
            generation_kwargs={"max_tokens": 96_000}, max_completion_tokens=8_192
        )
        assert effective_max_output_tokens(provider) == 96_000

    def test_max_completion_tokens_generation_kwarg_is_the_live_cap(self):
        provider = _FakeProvider(generation_kwargs={"max_completion_tokens": 384_000})
        assert effective_max_output_tokens(provider) == 384_000

    def test_no_cap_returns_none(self):
        assert effective_max_output_tokens(_FakeProvider()) is None
        assert effective_max_output_tokens(_FakeProvider(generation_kwargs={})) is None
        assert effective_max_output_tokens(_FakeProvider(generation_kwargs=None)) is None

    def test_invalid_values_are_ignored(self):
        assert effective_max_output_tokens(_FakeProvider(generation_kwargs={"max_tokens": 0})) is None
        assert (
            effective_max_output_tokens(_FakeProvider(generation_kwargs={"max_tokens": "big"}))
            is None
        )
        assert (
            effective_max_output_tokens(
                _FakeProvider(generation_kwargs={"max_tokens": None})
            )
            is None
        )


class TestCloneProviderWithGenerationKwargs:
    @pytest.mark.asyncio
    async def test_clone_keeps_loop_detection_but_uses_cloned_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")

        class _Provider:
            name = "fake"
            model_name = "fake-model"

            def __init__(self) -> None:
                self._generation_kwargs = {"max_tokens": 100}
                self.seen: list[dict[str, object]] = []

            def with_generation_kwargs(self, **kwargs: object) -> _Provider:
                cloned = copy.copy(self)
                cloned._generation_kwargs = {**self._generation_kwargs, **kwargs}
                return cloned

            async def generate(self, system_prompt, tools, history):
                self.seen.append(dict(self._generation_kwargs))

                class _Stream:
                    def __aiter__(self):
                        return self

                    async def __anext__(self):
                        raise StopAsyncIteration

                return _Stream()

        provider = _Provider()
        _wrap_generate_with_loop_detection(provider)  # type: ignore[arg-type]
        cloned = clone_provider_with_generation_kwargs(provider, max_tokens=10)
        stream = await cloned.generate("", [], [])
        async for _ in stream:
            pass
        assert cloned.seen == [{"max_tokens": 10}]
        assert provider._generation_kwargs == {"max_tokens": 100}


def _bare_soul(provider: _FakeProvider | None, config_max_tokens: int | None) -> KimiSoul:
    soul = object.__new__(KimiSoul)
    soul._runtime = SimpleNamespace(
        llm=None
        if provider is None
        else SimpleNamespace(chat_provider=provider, max_context_size=200_000),
        config=SimpleNamespace(max_tokens=config_max_tokens),
    )
    return soul


class TestSoulOutputBudget:
    def test_escalated_provider_cap_wins_over_the_config(self):
        """A think-only retry raised 64K -> 96K; reserve 96K, not the stale 64K."""
        soul = _bare_soul(_FakeProvider(generation_kwargs={"max_tokens": 96_000}), 64_000)
        assert soul._effective_max_output_tokens() == 96_000

    def test_falls_back_to_the_config(self):
        soul = _bare_soul(_FakeProvider(), 64_000)
        assert soul._effective_max_output_tokens() == 64_000

    def test_unset_everywhere_returns_none(self):
        soul = _bare_soul(_FakeProvider(), None)
        assert soul._effective_max_output_tokens() is None

    def test_no_llm_returns_none(self):
        assert _bare_soul(None, 64_000)._effective_max_output_tokens() is None


class TestWithOutputBudgetCap:
    def test_clamps_only_caps_that_exceed_the_budget(self):
        provider = _ClonableProvider(
            generation_kwargs={
                "max_completion_tokens": 384_000,
                "max_tokens": 300_000,
                "temperature": 0.7,
            }
        )
        clamped = with_output_budget_cap(provider, 180_000)
        assert clamped is not provider
        assert clamped._generation_kwargs == {
            "max_completion_tokens": 180_000,
            "max_tokens": 180_000,
            "temperature": 0.7,
        }
        # Original provider is untouched (shared across subagents/compaction).
        assert provider._generation_kwargs["max_completion_tokens"] == 384_000

    def test_returns_same_provider_when_no_clamp_needed(self):
        provider = _ClonableProvider(generation_kwargs={"max_tokens": 4_096})
        assert with_output_budget_cap(provider, 180_000) is provider
        assert with_output_budget_cap(provider, None) is provider
        assert with_output_budget_cap(provider, 0) is provider

    def test_provider_without_generation_kwargs_is_returned_unchanged(self):
        provider = _FakeProvider()
        assert with_output_budget_cap(provider, 1_000) is provider


class TestSoulRequestOutputClamp:
    def _soul(self, window: int, provider: _ClonableProvider, config_max: int) -> KimiSoul:
        soul = object.__new__(KimiSoul)
        soul._runtime = SimpleNamespace(
            llm=SimpleNamespace(chat_provider=provider, max_context_size=window),
            config=SimpleNamespace(max_tokens=config_max),
        )
        return soul

    def test_ds_flash_preset_uses_remaining_window_at_80_percent(self):
        provider = _ClonableProvider(generation_kwargs={"max_completion_tokens": 384_000})
        soul = self._soul(1_000_000, provider, 384_000)
        # 790K input leaves 1M - 790K - 20K margin = 190K output.
        clamped = soul._clamp_provider_for_request(provider, 790_000)
        assert clamped._generation_kwargs["max_completion_tokens"] == 190_000
        # Early in the session the configured 384K still fits unchanged.
        early = soul._clamp_provider_for_request(provider, 100_000)
        assert early._generation_kwargs["max_completion_tokens"] == 384_000

    def test_request_input_tokens_counts_overhead_on_fresh_context(self):
        provider = _ClonableProvider(generation_kwargs={"max_tokens": 8_000})
        soul = self._soul(200_000, provider, 8_000)
        soul._context = SimpleNamespace(
            token_count=0,
            token_count_with_pending=0,

        )
        history = [Message(role="user", content=[TextPart(text="hello world")])]
        tools = [
            Tool(
                name="read_file",
                description="Read a file from disk. " * 10,
                parameters={"type": "object", "properties": {}},
            )
        ]
        estimated = soul._estimate_request_input_tokens(history, "system prompt", tools)
        expected = count_message_tokens(history, model=soul.model_name) + (
            estimate_request_overhead("system prompt", tools, model=soul.model_name)
        )
        assert estimated == expected
        assert estimated > count_message_tokens(history, model=soul.model_name)

    def test_request_input_tokens_adds_extra_pending_without_overhead_baseline(self):
        provider = _ClonableProvider(generation_kwargs={"max_tokens": 8_000})
        soul = self._soul(200_000, provider, 8_000)
        soul._context = SimpleNamespace(
            token_count=50_000,
            token_count_with_pending=52_000,
        )
        soul._last_request_overhead_tokens = None
        history = [Message(role="user", content=[TextPart(text="hello")])]
        estimated = soul._estimate_request_input_tokens(
            history, "system prompt", [], extra_pending_tokens=750
        )
        assert estimated == 52_750


class TestPostCompactionEstimate:
    """The rebuilt-context estimate must include the non-history request parts."""

    @staticmethod
    def _soul(tools: list[Tool], history: list[Message]) -> KimiSoul:
        soul = object.__new__(KimiSoul)
        soul._agent = SimpleNamespace(toolset=SimpleNamespace(tools=tools))
        soul._runtime = SimpleNamespace(
            llm=SimpleNamespace(
                chat_provider=_FakeProvider(model_name="gpt-4"),
                max_context_size=200_000,
            ),
            config=SimpleNamespace(max_tokens=64_000),
        )
        soul._context = SimpleNamespace(history=history)
        return soul

    def test_tool_schemas_are_counted(self):
        tools = [
            Tool(
                name="read_file",
                description="Read a file from disk. " * 20,
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            )
        ]
        history = [Message(role="user", content=[TextPart(text="hello world")])]
        soul = self._soul(tools, history)

        history_tokens = count_message_tokens(history, model=soul.model_name)
        assert soul._estimate_context_tokens(None) == history_tokens + count_tool_tokens(
            tools, model=soul.model_name
        )
        assert soul._estimate_context_tokens(None) > history_tokens

    def test_system_prompt_is_counted(self):
        history = [Message(role="user", content=[TextPart(text="hello")])]
        soul = self._soul([], history)
        with_prompt = soul._estimate_context_tokens("You are a helpful agent. " * 10)
        without_prompt = soul._estimate_context_tokens(None)
        assert with_prompt > without_prompt
        assert with_prompt == without_prompt + estimate_request_overhead(
            "You are a helpful agent. " * 10, [], model=soul.model_name
        )

    def test_empty_toolset_adds_nothing(self):
        history = [Message(role="user", content=[TextPart(text="hi")])]
        soul = self._soul([], history)
        assert soul._estimate_context_tokens(None) == count_message_tokens(
            history, model=soul.model_name
        )

    def test_reasoning_parts_are_counted(self):
        """Preserved thinking is echoed back by openai/anthropic/kimi providers."""
        history = [
            Message(
                role="assistant",
                content=[ThinkPart(think="thinking " * 100), TextPart(text="answer")],
            )
        ]
        soul = self._soul([], history)
        think_only = [Message(role="assistant", content=[ThinkPart(think="thinking " * 100)])]
        text_only = [Message(role="assistant", content=[TextPart(text="answer")])]

        estimated = soul._estimate_context_tokens(None)
        assert estimated == count_message_tokens(history, model=soul.model_name)
        assert estimated == (
            count_message_tokens(think_only, model=soul.model_name)
            + count_message_tokens(text_only, model=soul.model_name)
        )
        assert estimated > count_message_tokens(text_only, model=soul.model_name)

    def test_tool_calls_and_tool_results_are_counted(self):
        """Preserved tool input and tool return output occupy context after compaction."""
        call = ToolCall(
            id="call_1",
            function=ToolCall.FunctionBody(name="write_file", arguments="x" * 4000),
        )
        history = [
            Message(role="assistant", content=[], tool_calls=[call]),
            Message(role="tool", content=[TextPart(text="y" * 800)], tool_call_id="call_1"),
        ]
        soul = self._soul([], history)

        estimated = soul._estimate_context_tokens(None)
        text_only = [
            Message(role="assistant", content=[]),
            Message(role="tool", content=[TextPart(text="y" * 800)], tool_call_id="call_1"),
        ]
        without_tool_input = count_message_tokens(text_only, model=soul.model_name)
        assert estimated == count_message_tokens(history, model=soul.model_name)
        assert estimated > without_tool_input
