"""Bottom-level throughput measurement of streamed LLM responses.

A tokens-per-second figure has to describe the *network* stream: from the first
part that reached this client to the last one.  Measured anywhere above the
receiving loop it is wrong in both directions — a merged wire stream hands a
whole reasoning block over as one ``ThinkPart`` (≈0 s for thousands of tokens,
which produced absurd rates), a slow consumer stretches the very same window,
and starting the clock at the request folds the provider's time-to-first-token
into the model's generation rate.  ``kosong.generate`` therefore timestamps
every part it receives and reports the window as ``StreamTiming``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from time import perf_counter
from typing import Any

import pytest
from kosong import StepResult, StreamTiming, generate, step
from kosong._generate import MIN_STREAM_SECONDS
from kosong.chat_provider import (
    ChatProvider,
    StreamedMessage,
    StreamedMessagePart,
    ThinkingEffort,
    TokenUsage,
)
from kosong.chat_provider.mock import MockChatProvider
from kosong.message import Message, TextPart, ThinkPart
from kosong.tooling import Tool
from kosong.tooling.simple import SimpleToolset

_PART_DELAY = 0.05
"""Gap between two consecutive parts of the scripted stream."""


class _ScriptedStream(StreamedMessage):
    """A stream that delivers its parts with a controllable cadence."""

    def __init__(
        self,
        parts: Sequence[StreamedMessagePart],
        *,
        delay: float = _PART_DELAY,
        first_delay: float = 0.0,
        usage: TokenUsage | None = None,
    ) -> None:
        self._parts = list(parts)
        self._delay = delay
        self._first_delay = first_delay
        self._usage = usage
        self._iterator = self._iterate()

    async def _iterate(self) -> AsyncIterator[StreamedMessagePart]:
        for index, part in enumerate(self._parts):
            wait = self._first_delay if index == 0 else self._delay
            if wait > 0:
                await asyncio.sleep(wait)
            yield part

    def __aiter__(self) -> AsyncIterator[StreamedMessagePart]:
        return self

    async def __anext__(self) -> StreamedMessagePart:
        return await self._iterator.__anext__()

    def id(self) -> str | None:
        return "scripted"

    @property
    def usage(self) -> TokenUsage | None:
        return self._usage


class _ScriptedProvider(ChatProvider):
    """A chat provider replaying one scripted stream."""

    name = "scripted"

    def __init__(
        self,
        parts: Sequence[StreamedMessagePart],
        *,
        usage: TokenUsage | None = None,
        **stream_kwargs: Any,
    ) -> None:
        self._parts = list(parts)
        self._usage = usage
        self._stream_kwargs = stream_kwargs

    @property
    def model_name(self) -> str:
        return "scripted"

    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> _ScriptedStream:
        return _ScriptedStream(self._parts, usage=self._usage, **self._stream_kwargs)

    def with_thinking(self, effort: ThinkingEffort) -> _ScriptedProvider:
        return self


def _generate(provider: ChatProvider, **kwargs: Any):
    return asyncio.run(generate(provider, system_prompt="", tools=[], history=[], **kwargs))


# ---------------------------------------------------------------------------
# The measured window
# ---------------------------------------------------------------------------


def test_generate_measures_the_window_between_the_first_and_last_part() -> None:
    """The window starts at the first *part*, not at the request."""
    provider = _ScriptedProvider(
        [ThinkPart(think="reasoning "), TextPart(text="answer"), TextPart(text="!")],
        delay=0.05,
        first_delay=0.1,
        usage=TokenUsage(input_other=10, output=60),
    )

    result = _generate(provider)

    timing = result.timing
    assert timing is not None
    assert timing.part_count == 3
    assert timing.first_part_at is not None
    assert timing.last_part_at is not None
    assert timing.output_tokens == 60
    # Two inter-part gaps of ~50 ms are inside the window; the 100 ms before the
    # first part is time-to-first-token and must stay outside of it.
    assert 0.07 <= timing.seconds < 0.6
    assert timing.time_to_first_token is not None
    assert timing.time_to_first_token >= 0.08


def test_time_to_first_token_never_slows_the_rate_down() -> None:
    """A provider that thinks for a while before its first part is not "slow"."""
    provider = _ScriptedProvider(
        [TextPart(text="a"), TextPart(text="b")],
        delay=0.3,
        first_delay=0.2,
        usage=TokenUsage(input_other=1, output=100),
    )

    timing = _generate(provider).timing

    assert timing is not None
    assert timing.time_to_first_token is not None
    assert timing.time_to_first_token >= 0.18
    # Only the gap between the two parts counts, i.e. ~0.3 s rather than ~0.5 s.
    seconds = timing.seconds
    assert seconds is not None
    assert 0.25 <= seconds < 0.45
    assert timing.tokens_per_second == pytest.approx(100 / seconds)


def test_part_timestamps_are_taken_before_the_consumer_sees_them() -> None:
    """The clock is read in the receive loop, not in whatever renders the part."""
    seen_at: list[float] = []

    async def on_message_part(_part: StreamedMessagePart) -> None:
        seen_at.append(perf_counter())

    provider = _ScriptedProvider(
        [TextPart(text="a"), TextPart(text="b")],
        delay=0.03,
        usage=TokenUsage(input_other=1, output=12),
    )

    timing = _generate(provider, on_message_part=on_message_part).timing

    assert timing is not None
    assert len(seen_at) == 2
    assert timing.first_part_at is not None and timing.first_part_at <= seen_at[0]
    assert timing.last_part_at is not None and timing.last_part_at <= seen_at[-1]


def test_a_single_shot_response_reports_no_rate() -> None:
    """A provider that never streams has no window to divide by."""
    provider = _ScriptedProvider(
        [TextPart(text="a"), TextPart(text="b"), TextPart(text="c")],
        delay=0.0,
        usage=TokenUsage(input_other=1, output=300),
    )

    timing = _generate(provider).timing

    assert timing is not None
    assert timing.seconds is not None
    assert timing.seconds < MIN_STREAM_SECONDS
    assert timing.tokens_per_second is None
    # The timeline itself stays truthful: only the *rate* is meaningless.
    assert timing.part_count == 3
    assert timing.output_tokens == 300


def test_missing_usage_keeps_the_token_count_unknown() -> None:
    """Gateways without a usage chunk leave the count to the caller."""
    provider = _ScriptedProvider([TextPart(text="a"), TextPart(text="b")], delay=0.3)

    timing = _generate(provider).timing

    assert timing is not None
    assert timing.output_tokens is None
    assert timing.tokens_per_second is None

    enriched = timing.with_output_tokens(120)
    assert enriched.output_tokens == 120
    seconds = timing.seconds
    assert seconds is not None
    assert enriched.tokens_per_second == pytest.approx(120 / seconds)
    # The record is frozen: enriching never mutates the measured timing.
    assert timing.output_tokens is None


def test_a_method_shaped_usage_shim_reports_no_token_count() -> None:
    """Shims that expose ``usage`` as a plain method must not poison the timing."""
    provider = MockChatProvider(message_parts=[TextPart(text="a"), TextPart(text="b")])

    timing = _generate(provider).timing

    assert timing is not None
    assert timing.part_count == 2
    assert timing.output_tokens is None


def test_stream_timing_without_instants_reports_nothing() -> None:
    empty = StreamTiming()
    assert empty.seconds is None
    assert empty.time_to_first_token is None
    assert empty.tokens_per_second is None

    partial = StreamTiming(request_at=1.0, first_part_at=2.0)
    assert partial.seconds is None
    assert partial.time_to_first_token == 1.0
    assert partial.tokens_per_second is None


# ---------------------------------------------------------------------------
# Propagation
# ---------------------------------------------------------------------------


def test_step_result_carries_the_measured_timing() -> None:
    provider = _ScriptedProvider(
        [TextPart(text="hello "), TextPart(text="world")],
        delay=0.05,
        usage=TokenUsage(input_other=3, output=9),
    )

    async def run():
        return await step(provider, system_prompt="", toolset=SimpleToolset(), history=[])

    result = asyncio.run(run())

    assert isinstance(result.timing, StreamTiming)
    assert result.timing.part_count == 2
    assert result.timing.output_tokens == 9
    assert result.timing.seconds is not None


def test_step_result_without_a_stream_has_no_timing() -> None:
    """A ``StepResult`` built by hand (no ``generate`` call) reports no timing."""
    result = StepResult(
        "id",
        Message(role="assistant", content=[TextPart(text="hi")]),
        None,
        [],
        {},
    )
    assert result.timing is None
