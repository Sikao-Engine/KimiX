"""The per-step throughput the soul reports on ``StatusUpdate``.

``StreamTiming`` is measured in ``kosong.generate``'s receive loop, i.e. between
the first and the last part that actually arrived from the provider.  The soul
turns that into the rate it puts on the wire, falling back to a token estimate
when a gateway never sends a usage chunk.
"""

from __future__ import annotations

import pytest

from kimi_cli.soul.kimisoul import StreamThroughput, _stream_throughput
from kimi_cli.utils.tokens import estimate_output_tokens
from kimi_cli.wire.types import StatusUpdate
from kosong import StepResult, StreamTiming
from kosong.chat_provider import TokenUsage
from kosong.message import Message, TextPart, ThinkPart, ToolCall


def _step_result(
    *,
    message: Message | None = None,
    usage: TokenUsage | None = None,
    timing: StreamTiming | None = None,
) -> StepResult:
    return StepResult(
        "msg-1",
        message
        if message is not None
        else Message(role="assistant", content=[TextPart(text="hi")]),
        usage,
        [],
        {},
        timing=timing,
    )


def test_throughput_uses_the_provider_reported_output_tokens() -> None:
    timing = StreamTiming(
        request_at=1.0,
        first_part_at=2.0,
        last_part_at=12.0,
        part_count=40,
        output_tokens=900,
    )

    throughput = _stream_throughput(
        _step_result(usage=TokenUsage(input_other=10, output=900), timing=timing)
    )

    assert throughput == StreamThroughput(
        stream_seconds=10.0,
        tokens_per_second=90.0,
        time_to_first_token=1.0,
    )


def test_throughput_falls_back_to_a_token_estimate_without_usage() -> None:
    message = Message(
        role="assistant",
        content=[ThinkPart(think="reasoning " * 40), TextPart(text="answer " * 30)],
        tool_calls=[
            ToolCall(
                id="call-1",
                function=ToolCall.FunctionBody(name="bash", arguments='{"command": "ls"}'),
            )
        ],
    )
    timing = StreamTiming(first_part_at=0.0, last_part_at=5.0, part_count=12)

    throughput = _stream_throughput(_step_result(message=message, timing=timing))

    expected_tokens = estimate_output_tokens(message)
    assert expected_tokens > 0
    assert throughput.tokens_per_second == pytest.approx(expected_tokens / 5.0)


def test_throughput_is_absent_without_a_measured_stream() -> None:
    assert _stream_throughput(_step_result()) == StreamThroughput()


def test_throughput_is_absent_when_the_window_is_too_short() -> None:
    """A non-streamed response keeps its timeline but reports no rate."""
    timing = StreamTiming(first_part_at=0.0, last_part_at=0.01, part_count=3, output_tokens=500)

    throughput = _stream_throughput(
        _step_result(usage=TokenUsage(input_other=0, output=500), timing=timing)
    )

    assert throughput.stream_seconds == pytest.approx(0.01)
    assert throughput.tokens_per_second is None


def test_status_update_carries_the_metrics_over_the_wire() -> None:
    update = StatusUpdate(
        token_usage=TokenUsage(input_other=1, output=90),
        stream_seconds=3.0,
        tokens_per_second=30.0,
        time_to_first_token=0.75,
    )

    payload = update.model_dump(mode="json")

    assert payload["stream_seconds"] == 3.0
    assert payload["tokens_per_second"] == 30.0
    assert payload["time_to_first_token"] == 0.75
    restored = StatusUpdate.model_validate(payload)
    assert restored.tokens_per_second == 30.0
    assert restored.time_to_first_token == 0.75


def test_status_update_without_timing_still_loads() -> None:
    """Older records (and non-step updates) simply report no throughput."""
    legacy = StatusUpdate.model_validate({"token_usage": {"input_other": 1, "output": 90}})
    assert legacy.tokens_per_second is None
    assert legacy.stream_seconds is None
    assert legacy.time_to_first_token is None
