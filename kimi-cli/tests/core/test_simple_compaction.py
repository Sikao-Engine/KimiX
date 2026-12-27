from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import pytest
from inline_snapshot import snapshot
from kosong.chat_provider import TokenUsage
from kosong.message import AudioURLPart, ImageURLPart, Message, ToolCall, VideoURLPart
from kosong.tooling import Tool

import kimi_cli.prompts as prompts
from kimi_cli.llm import LLM
from kimi_cli.soul.compaction import (
    CompactionOptions,
    CompactionResult,
    SimpleCompaction,
    SummarizationInput,
    SurfaceChangedError,
    compaction_provider_output_cap,
    should_auto_compact,
)
from kimi_cli.soul.context_budget import compaction_threshold, context_reserve
from kimi_cli.soul.compaction import CompactMode, _MODE_GUIDANCE
from kimi_cli.soul.compaction_ledger import CompactionLedger
from kimi_cli.soul.tool_pairing import balanced_cut_indices
from kimi_cli.utils.tokens import count_message_tokens
from kimi_cli.wire.types import TextPart, ThinkPart


def test_prepare_returns_original_when_not_enough_messages():
    messages = [Message(role="user", content=[TextPart(text="Only one message")])]

    result = SimpleCompaction(max_preserved_messages=2).prepare(messages)

    assert result == snapshot(
        SimpleCompaction.PrepareResult(
            compact_message=None,
            to_preserve=[Message(role="user", content=[TextPart(text="Only one message")])],
        )
    )


def test_prepare_skips_compaction_with_only_preserved_messages():
    messages = [
        Message(role="user", content=[TextPart(text="Latest question")]),
        Message(role="assistant", content=[TextPart(text="Latest reply")]),
    ]

    result = SimpleCompaction(max_preserved_messages=2).prepare(messages)

    assert result == snapshot(
        SimpleCompaction.PrepareResult(
            compact_message=None,
            to_preserve=[
                Message(role="user", content=[TextPart(text="Latest question")]),
                Message(role="assistant", content=[TextPart(text="Latest reply")]),
            ],
        )
    )


def test_prepare_builds_compact_message_and_preserves_tail():
    messages = [
        Message(role="system", content=[TextPart(text="System note")]),
        Message(
            role="user",
            content=[TextPart(text="Old question"), ThinkPart(think="Hidden thoughts")],
        ),
        Message(role="assistant", content=[TextPart(text="Old answer")]),
        Message(role="user", content=[TextPart(text="Latest question")]),
        Message(role="assistant", content=[TextPart(text="Latest answer")]),
    ]

    result = SimpleCompaction(max_preserved_messages=2).prepare(messages)

    # Phase 6: first message (system) is always preserved
    assert result.compact_message == snapshot(
        Message(
            role="user",
            content=[
                TextPart(text="## Message 1\nRole: user\nContent:\n"),
                TextPart(text="Old question"),
                TextPart(text="## Message 2\nRole: assistant\nContent:\n"),
                TextPart(text="Old answer"),
                TextPart(text="\n" + prompts.COMPACT + "\n\n" + _MODE_GUIDANCE[CompactMode.BALANCED]),
            ],
        )
    )
    assert result.to_preserve == snapshot(
        [
            Message(role="system", content=[TextPart(text="System note")]),
            Message(role="user", content=[TextPart(text="Latest question")]),
            Message(role="assistant", content=[TextPart(text="Latest answer")]),
        ]
    )


# --- CompactionResult.estimated_token_count tests ---


def test_estimated_token_count_ignores_usage_output_for_summary():
    """Stored size comes from the messages themselves, not usage.output.

    Provider usage.output can include reasoning tokens for thinking models,
    while the stored summary only carries visible text.
    """
    summary_msg = Message(role="user", content=[TextPart(text="compacted summary")])
    preserved_msg = Message(
        role="user",
        content=[TextPart(text="a" * 80)],  # 80 chars → 20 tokens
    )
    usage = TokenUsage(input_other=1000, output=150, input_cache_read=0)

    result = CompactionResult(messages=[summary_msg, preserved_msg], usage=usage)

    expected_summary = count_message_tokens([summary_msg])
    assert result.estimated_token_count == expected_summary + 20
    assert result.estimated_token_count != 150 + 20


def test_estimated_token_count_without_usage_estimates_all_from_text():
    """Without usage (no LLM call), all messages are estimated from text content."""
    messages = [
        Message(role="user", content=[TextPart(text="a" * 100)]),
        Message(role="assistant", content=[TextPart(text="b" * 200)]),
    ]
    result = CompactionResult(messages=messages, usage=None)

    assert result.estimated_token_count == 300 // 4


def test_estimated_token_count_includes_think_parts():
    """ThinkPart content is returned to the provider, so it counts as context."""
    messages = [
        Message(
            role="user",
            content=[
                TextPart(text="a" * 40),
                ThinkPart(think="b" * 400),
            ],
        ),
    ]
    result = CompactionResult(messages=messages, usage=None)

    assert result.estimated_token_count == 10 + 100
    assert result.estimated_token_count == count_message_tokens(messages)


def test_estimated_token_count_with_usage_counts_preserved_think_parts():
    """Preserved messages keep their reasoning tokens in the post-compaction count."""
    summary_msg = Message(role="user", content=[TextPart(text="compacted summary")])
    preserved_msg = Message(
        role="assistant",
        content=[ThinkPart(think="b" * 400), TextPart(text="a" * 80)],
    )
    usage = TokenUsage(input_other=1000, output=150, input_cache_read=0)

    result = CompactionResult(messages=[summary_msg, preserved_msg], usage=usage)

    summary_tokens = count_message_tokens([summary_msg])
    assert result.estimated_token_count == summary_tokens + count_message_tokens([preserved_msg])
    assert result.estimated_token_count == summary_tokens + 100 + 20


def test_estimated_token_count_counts_tool_calls_and_tool_results():
    """Preserved and compacted tool input/output must be included in token estimates."""
    call = ToolCall(
        id="call_1",
        function=ToolCall.FunctionBody(name="write_file", arguments="x" * 4000),
    )
    tool_call_msg = Message(role="assistant", content=[], tool_calls=[call])
    tool_result_msg = Message(
        role="tool", content=[TextPart(text="y" * 800)], tool_call_id="call_1"
    )
    summary_msg = Message(role="user", content=[TextPart(text="summary")])

    without_usage = CompactionResult(messages=[tool_call_msg, tool_result_msg], usage=None)
    assert without_usage.estimated_token_count == count_message_tokens(
        [tool_call_msg, tool_result_msg]
    )
    # 4000 chars of arguments (1000) + 800 chars of tool output (200) + ids/names
    assert without_usage.estimated_token_count >= 1200

    usage = TokenUsage(input_other=500, output=50, input_cache_read=0)
    with_usage = CompactionResult(
        messages=[summary_msg, tool_call_msg, tool_result_msg], usage=usage
    )
    assert with_usage.estimated_token_count == count_message_tokens(
        [summary_msg, tool_call_msg, tool_result_msg]
    )
    assert with_usage.estimated_token_count == count_message_tokens(
        [summary_msg]
    ) + count_message_tokens([tool_call_msg, tool_result_msg])
    assert with_usage.estimated_token_count >= count_message_tokens([summary_msg]) + 1200


async def test_compact_shadowed_tokens_include_tool_call_arguments():
    """The compacted-region estimate (and shrink check) must count tool-call input."""
    call = ToolCall(
        id="call_big",
        function=ToolCall.FunctionBody(name="write_file", arguments="z" * 8000),
    )
    messages = [
        Message(role="system", content=[TextPart(text="System note")]),
        Message(role="user", content=[TextPart(text="Old question " * 20)]),
        Message(
            role="assistant",
            content=[TextPart(text="Writing file")],
            tool_calls=[call],
        ),
        Message(role="tool", content=[TextPart(text="ok")], tool_call_id="call_big"),
        Message(role="user", content=[TextPart(text="Older question 2 " * 20)]),
        Message(role="assistant", content=[TextPart(text="Older answer 2")]),
        Message(role="user", content=[TextPart(text="Latest question")]),
        Message(role="assistant", content=[TextPart(text="Latest answer")]),
    ]
    provider = RecordingProvider(parts=[TextPart(text="short summary")])
    llm = _fake_llm(provider)

    result = await SimpleCompaction(max_preserved_messages=2).compact(messages, llm)

    assert result.compaction_id  # compaction was accepted, not discarded
    assert result.shadowed_tokens == count_message_tokens(messages[1:6])
    assert result.shadowed_tokens >= 2000


def test_estimated_token_count_empty_messages():
    """Empty message list should return 0."""
    result = CompactionResult(messages=[], usage=None)
    assert result.estimated_token_count == 0


def test_prepare_appends_custom_instruction():
    messages = [
        Message(role="user", content=[TextPart(text="Old question")]),
        Message(role="assistant", content=[TextPart(text="Old answer")]),
        Message(role="user", content=[TextPart(text="Latest question")]),
        Message(role="assistant", content=[TextPart(text="Latest answer")]),
    ]

    result = SimpleCompaction(max_preserved_messages=2).prepare(
        messages, custom_instruction="Preserve all discussions about the database"
    )

    assert result.compact_message is not None
    parts = result.compact_message.content
    last_part = parts[-1]
    assert isinstance(last_part, TextPart)
    # Custom instruction should be merged into the same TextPart as the COMPACT prompt
    assert last_part.text.startswith("\n" + prompts.COMPACT)
    assert "User's Custom Compaction Instruction" in last_part.text
    assert "Preserve all discussions about the database" in last_part.text


def test_prepare_without_custom_instruction_unchanged():
    """When no custom_instruction is given, the compact message should end with the COMPACT prompt."""
    messages = [
        Message(role="user", content=[TextPart(text="Old question")]),
        Message(role="assistant", content=[TextPart(text="Old answer")]),
        Message(role="user", content=[TextPart(text="Latest question")]),
        Message(role="assistant", content=[TextPart(text="Latest answer")]),
    ]

    result = SimpleCompaction(max_preserved_messages=2).prepare(messages)

    assert result.compact_message is not None
    parts = result.compact_message.content
    last_part = parts[-1]
    assert isinstance(last_part, TextPart)
    assert last_part.text == "\n" + prompts.COMPACT + "\n\n" + _MODE_GUIDANCE[CompactMode.BALANCED]


# --- should_auto_compact tests ---


class TestShouldAutoCompact:
    """Auto-compaction trigger across model context sizes.

    The trigger is ``tokens >= min(window * ratio, window - reserve)``, where
    the reserve is the output budget + safety margin, the configured
    free-space floor (clamped to a quarter of the window) and a 5% window
    floor.
    """

    def test_200k_model_triggers_by_reserved(self):
        """200K model with a zero output budget: the 50K policy floor wins."""
        # reserve = max(0 + 4096, min(50K, 50K), 10K) = 50K -> trigger at 150K
        assert should_auto_compact(
            150_000, 200_000, trigger_ratio=0.85, reserved_context_size=50_000, max_tokens=0
        )
        # One token below the boundary -> no trigger.
        assert not should_auto_compact(
            149_999, 200_000, trigger_ratio=0.85, reserved_context_size=50_000, max_tokens=0
        )
        # The ratio ceiling fires as well.
        assert should_auto_compact(
            170_000, 200_000, trigger_ratio=0.85, reserved_context_size=50_000, max_tokens=0
        )

    def test_200k_model_below_threshold(self):
        """200K model: 140K tokens is below both thresholds."""
        # Unset max_tokens -> 50K (window/4) + 4096 -> trigger at 145_904.
        assert not should_auto_compact(
            140_000, 200_000, trigger_ratio=0.85, reserved_context_size=50_000
        )

    def test_1m_model_triggers_by_ratio(self):
        """1M model: the 85% ratio fires at 850K."""
        assert should_auto_compact(
            850_000, 1_000_000, trigger_ratio=0.85, reserved_context_size=50_000
        )

    def test_1m_model_below_ratio_threshold(self):
        """1M model with a zero output budget: the ratio is the only threshold."""
        assert not should_auto_compact(
            840_000, 1_000_000, trigger_ratio=0.85, reserved_context_size=50_000, max_tokens=0
        )
        assert should_auto_compact(
            850_000, 1_000_000, trigger_ratio=0.85, reserved_context_size=50_000, max_tokens=0
        )

    def test_custom_ratio_triggers_earlier(self):
        """ratio=0.7 triggers at 70% while the reserve leaves more room."""
        assert should_auto_compact(
            140_000, 200_000, trigger_ratio=0.7, reserved_context_size=50_000
        )
        assert not should_auto_compact(
            139_999, 200_000, trigger_ratio=0.7, reserved_context_size=50_000
        )

    def test_zero_tokens_never_triggers(self):
        """Empty context should never trigger compaction."""
        assert not should_auto_compact(
            0, 200_000, trigger_ratio=0.85, reserved_context_size=50_000
        )

    def test_ratio_binds_when_the_reserve_is_small(self):
        """Large window, small output budget: the ratio is the binding knob."""
        limit = compaction_threshold(
            1_000_000, trigger_ratio=0.8, reserved_context_size=50_000, max_tokens=8_000
        )
        assert limit == 800_000
        assert should_auto_compact(
            limit, 1_000_000, trigger_ratio=0.8, reserved_context_size=50_000, max_tokens=8_000
        )
        assert not should_auto_compact(
            limit - 1, 1_000_000, trigger_ratio=0.8, reserved_context_size=50_000, max_tokens=8_000
        )

    def test_reserve_binds_when_the_output_budget_is_large(self):
        """200K window, 64K output: the 25%-clamped policy floor binds at 75%.

        The output reserve is capped at 15% of the window (30K) and no longer
        pushes the trigger to 66%. The configured output budget is clamped per
        request to what fits.
        """
        limit = compaction_threshold(
            200_000, trigger_ratio=0.8, reserved_context_size=75_000, max_tokens=64_000
        )
        assert limit == 150_000
        # A legal output budget still fits at the trigger point.
        assert limit + 30_000 + 4_096 <= 200_000

    def test_policy_floor_is_clamped_to_a_quarter_of_the_window(self):
        """An absolute floor cannot dominate a large window."""
        assert context_reserve(200_000, reserved_context_size=75_000, max_tokens=0) == 50_000
        assert context_reserve(1_000_000, reserved_context_size=75_000, max_tokens=0) == 75_000

    def test_free_space_floor_scales_with_the_window(self):
        """Even a zero output budget keeps 5% of the window free."""
        assert (
            context_reserve(
                200_000, reserved_context_size=0, max_tokens=0, safety_margin_tokens=0
            )
            == 10_000
        )
        assert (
            context_reserve(
                1_000_000, reserved_context_size=0, max_tokens=0, safety_margin_tokens=0
            )
            == 50_000
        )

    def test_compaction_never_skippable_above_the_threshold(self):
        """Pruning may skip compaction only strictly below the threshold."""
        limit = compaction_threshold(
            200_000, trigger_ratio=0.99, reserved_context_size=75_000, max_tokens=0
        )
        assert limit == 150_000
        assert should_auto_compact(
            limit, 200_000, trigger_ratio=0.99, reserved_context_size=75_000, max_tokens=0
        )
        assert not should_auto_compact(
            limit - 1, 200_000, trigger_ratio=0.99, reserved_context_size=75_000, max_tokens=0
        )

    def test_large_max_tokens_expands_reserved_boundary(self):
        """1M window, 384K output capability: the reserve is capped at 15%."""
        max_context = 1_048_576
        limit = compaction_threshold(
            max_context,
            trigger_ratio=0.85,
            reserved_context_size=75_000,
            max_tokens=384_000,
            safety_margin_tokens=4096,
        )
        # Output reserve = min(384K, 15% * window) = 157_287, plus 4K margin.
        assert limit == max_context - (157_287 + 4_096)
        assert should_auto_compact(
            limit,
            max_context,
            trigger_ratio=0.85,
            reserved_context_size=75_000,
            max_tokens=384_000,
            safety_margin_tokens=4096,
        )
        assert not should_auto_compact(
            limit - 1,
            max_context,
            trigger_ratio=0.85,
            reserved_context_size=75_000,
            max_tokens=384_000,
            safety_margin_tokens=4096,
        )

    def test_safety_margin_expands_reserved_boundary(self):
        """With no policy/free-space floor the margin itself sets the boundary."""
        max_context = 200_000
        kwargs = {
            "trigger_ratio": 0.99,
            "reserved_context_size": 3_000,
            "max_tokens": 0,
            "safety_margin_tokens": 4096,
            "min_free_context_ratio": 0.0,
        }
        limit = compaction_threshold(max_context, **kwargs)
        assert limit == max_context - 4096  # 195_904
        assert should_auto_compact(limit, max_context, **kwargs)
        assert not should_auto_compact(limit - 1, max_context, **kwargs)

    def test_output_budget_larger_than_the_window_keeps_the_input_floor(self):
        """An infeasible output budget cannot reserve the whole window."""
        limit = compaction_threshold(
            100_000,
            trigger_ratio=0.85,
            reserved_context_size=75_000,
            max_tokens=384_000,
            safety_margin_tokens=4096,
        )
        # reserve = clamped policy floor (25% of 100K) -> trigger at 75K
        assert limit == 75_000

    def test_max_tokens_dominates_a_small_policy_floor(self):
        """Capped output reserve (30K + 4K margin) is below the 50K policy floor."""
        assert (
            compaction_threshold(
                200_000,
                trigger_ratio=0.85,
                reserved_context_size=75_000,
                max_tokens=50_000,
                safety_margin_tokens=4096,
            )
            == 150_000
        )

    def test_none_max_tokens_reserves_a_quarter_of_the_window(self):
        """An unset budget resolves to window/4, then is capped at 15%."""
        assert (
            compaction_threshold(
                200_000,
                trigger_ratio=0.99,
                reserved_context_size=75_000,
                max_tokens=None,
                safety_margin_tokens=4096,
            )
            == 150_000
        )

    def test_256k_context_with_64k_max_tokens_no_premature_trigger(self):
        """Regression: a 256K window with 64K output must not compact at ~27%."""
        max_context, max_tokens = 256_000, 64_000
        kwargs = {
            "trigger_ratio": 0.8,
            "reserved_context_size": 75_000,
            "max_tokens": max_tokens,
            "safety_margin_tokens": 4096,
        }
        limit = compaction_threshold(max_context, **kwargs)
        # Policy floor clamped to 25% (64K) binds; the ratio would be 204.8K.
        assert limit == 192_000
        assert not should_auto_compact(71_265, max_context, **kwargs)
        assert not should_auto_compact(120_000, max_context, **kwargs)
        assert should_auto_compact(limit, max_context, **kwargs)


def test_prepare_only_keeps_text_parts_in_compaction():
    """Compaction input should only contain TextPart (whitelist approach).

    Non-text parts (media, think, etc.) are filtered out because the compaction
    API endpoint only supports text content.

    Fixes: https://github.com/MoonshotAI/kimi-cli/issues/1395
    Fixes: https://github.com/MoonshotAI/kimi-cli/issues/1390
    """
    # Phase 6: prepend a system message so the media-rich user msg stays in to_compact
    messages = [
        Message(role="system", content=[TextPart(text="System prompt")]),
        Message(
            role="user",
            content=[
                TextPart(text="Analyze these files:"),
                ImageURLPart(image_url=ImageURLPart.ImageURL(url="data:image/png;base64,IMG")),
                AudioURLPart(audio_url=AudioURLPart.AudioURL(url="data:audio/mp3;base64,AUD")),
                VideoURLPart(video_url=VideoURLPart.VideoURL(url="data:video/mp4;base64,VID")),
                ThinkPart(think="internal reasoning"),
            ],
        ),
        Message(role="assistant", content=[TextPart(text="I can see all the media files.")]),
        Message(role="user", content=[TextPart(text="What's your conclusion?")]),
    ]

    result = SimpleCompaction(max_preserved_messages=1).prepare(messages)

    assert result.compact_message is not None
    # Verify only TextPart remains in the compaction request
    for part in result.compact_message.content:
        assert isinstance(part, TextPart), (
            f"Only TextPart should be in compaction input, got {type(part).__name__}"
        )

    # Text content should be preserved
    texts = [p.text for p in result.compact_message.content if isinstance(p, TextPart)]
    assert any("Analyze these files:" in t for t in texts)
    assert any("I can see all the media files." in t for t in texts)


def test_prepare_preserves_media_parts_in_recent_messages():
    """Media parts in preserved (recent) messages should remain untouched."""
    messages = [
        Message(role="user", content=[TextPart(text="Old question")]),
        Message(role="assistant", content=[TextPart(text="Old answer")]),
        Message(
            role="user",
            content=[
                TextPart(text="Look at this video:"),
                VideoURLPart(video_url=VideoURLPart.VideoURL(url="data:video/mp4;base64,VID")),
            ],
        ),
        Message(role="assistant", content=[TextPart(text="Nice video!")]),
    ]

    result = SimpleCompaction(max_preserved_messages=2).prepare(messages)

    # Phase 6: first message is prepended, so video is in to_preserve[1]
    # Find the preserved message that contains the video part
    video_msg = None
    for msg in result.to_preserve:
        if any(isinstance(p, VideoURLPart) for p in msg.content):
            video_msg = msg
            break
    assert video_msg is not None, "Expected a preserved message with VideoURLPart"


def test_prepare_selects_cascade_prompt_at_depth_3():
    """When 3+ messages in to_compact are already compaction summaries, prepare()
    should select the COMPACT_CASCADE prompt and report cascade_depth >= 3."""
    from kimi_cli.soul.message import system

    summary_prefix = "Previous context has been compacted. Here is the compaction output:"
    messages = [
        Message(role="user", content=[TextPart(text="Original request")]),
        Message(role="user", content=[system(summary_prefix), TextPart(text="summary 1")]),
        Message(role="user", content=[system(summary_prefix), TextPart(text="summary 2")]),
        Message(role="user", content=[system(summary_prefix), TextPart(text="summary 3")]),
        Message(role="user", content=[TextPart(text="Latest question")]),
        Message(role="assistant", content=[TextPart(text="Latest answer")]),
    ]

    result = SimpleCompaction(max_preserved_messages=2).prepare(messages)

    # Original request is preserved by Phase 6; Latest Q+A are preserved by tail.
    # to_compact should contain the 3 summary messages.
    assert result.cascade_depth >= 3
    assert result.compact_message is not None
    parts = result.compact_message.content
    last_part = parts[-1]
    assert isinstance(last_part, TextPart)
    assert prompts.COMPACT_CASCADE in last_part.text


def test_prepare_selects_normal_prompt_below_depth_3():
    """When fewer than 3 messages are compaction summaries, prepare() should select
    the normal COMPACT prompt."""
    from kimi_cli.soul.message import system

    summary_prefix = "Previous context has been compacted. Here is the compaction output:"
    messages = [
        Message(role="user", content=[system(summary_prefix), TextPart(text="summary 1")]),
        Message(role="assistant", content=[TextPart(text="ok")]),
        Message(role="user", content=[TextPart(text="Latest question")]),
        Message(role="assistant", content=[TextPart(text="Latest answer")]),
    ]

    result = SimpleCompaction(max_preserved_messages=2).prepare(messages)

    assert result.cascade_depth < 3
    assert result.compact_message is not None
    parts = result.compact_message.content
    last_part = parts[-1]
    assert isinstance(last_part, TextPart)
    assert prompts.COMPACT in last_part.text
    assert prompts.COMPACT_CASCADE not in last_part.text


# --- Merged from tests/test_first_turn_preservation.py ---

class TestFirstTurnPreservation:
    """Test that the first message is always preserved."""

    def test_first_message_preserved_when_not_in_tail(self):
        msgs = [
            Message(role="user", content=[TextPart(text="Original request: build a web app")]),
            Message(role="assistant", content=[TextPart(text="Okay, let me start.")]),
            Message(role="user", content=[TextPart(text="Use React")]),
            Message(role="assistant", content=[TextPart(text="Sure.")]),
            Message(role="user", content=[TextPart(text="Add routing")]),
            Message(role="assistant", content=[TextPart(text="Done.")]),
        ]
        result = SimpleCompaction(max_preserved_messages=2).prepare(msgs)
        assert result.to_preserve[0] == msgs[0]
        if result.compact_message is not None:
            texts = [p.text for p in result.compact_message.content if isinstance(p, TextPart)]
            assert "Original request" not in " ".join(texts)

    def test_no_duplicate_messages(self):
        msgs = [
            Message(role="user", content=[TextPart(text="First")]),
            Message(role="assistant", content=[TextPart(text="Second")]),
            Message(role="user", content=[TextPart(text="Third")]),
        ]
        result = SimpleCompaction(max_preserved_messages=3).prepare(msgs)
        assert result.compact_message is None
        ids = [id(m) for m in result.to_preserve]
        assert len(ids) == len(set(ids))

    def test_first_message_already_in_tail_no_duplicate(self):
        msgs = [
            Message(role="user", content=[TextPart(text="Only one")]),
            Message(role="assistant", content=[TextPart(text="Reply")]),
        ]
        result = SimpleCompaction(max_preserved_messages=2).prepare(msgs)
        assert result.compact_message is None
        assert len(result.to_preserve) == 2

    def test_system_first_message_preserved(self):
        msgs = [
            Message(role="system", content=[TextPart(text="System prompt")]),
            Message(role="user", content=[TextPart(text="User asks something")]),
            Message(role="assistant", content=[TextPart(text="Assistant replies")]),
            Message(role="user", content=[TextPart(text="Follow up")]),
        ]
        result = SimpleCompaction(max_preserved_messages=1).prepare(msgs)
        assert result.to_preserve[0] == msgs[0]


# --- Merged from tests/test_compaction_cascade.py ---

class TestDetectCascadeDepth:
    """Test cascade depth detection."""

    def test_no_compaction_messages(self):
        msgs = [
            Message(role="user", content=[TextPart(text="Hello")]),
            Message(role="assistant", content=[TextPart(text="Hi")]),
        ]
        from kimi_cli.soul.compaction import _detect_cascade_depth

        assert _detect_cascade_depth(msgs) == 0

    def test_one_compaction_message(self):
        msgs = [
            Message(role="user", content=[TextPart(text="Previous context has been compacted. Summary.")]),
            Message(role="user", content=[TextPart(text="New question")]),
        ]
        from kimi_cli.soul.compaction import _detect_cascade_depth

        assert _detect_cascade_depth(msgs) == 1

    def test_three_compaction_messages(self):
        msgs = [
            Message(role="user", content=[TextPart(text="Previous context has been compacted. A")]),
            Message(role="user", content=[TextPart(text="Previous context has been compacted. B")]),
            Message(role="user", content=[TextPart(text="Previous context has been compacted. C")]),
        ]
        from kimi_cli.soul.compaction import _detect_cascade_depth

        assert _detect_cascade_depth(msgs) == 3


# ---------------------------------------------------------------------------
# P4: decision & verification summary sections
# ---------------------------------------------------------------------------


def _compaction_messages() -> list[Message]:
    return [
        Message(role="system", content=[TextPart(text="System note")]),
        Message(role="user", content=[TextPart(text="Old question")]),
        Message(role="assistant", content=[TextPart(text="Old answer")]),
        Message(role="user", content=[TextPart(text="Older question 2")]),
        Message(role="assistant", content=[TextPart(text="Older answer 2")]),
        Message(role="user", content=[TextPart(text="Latest question")]),
        Message(role="assistant", content=[TextPart(text="Latest answer")]),
    ]


def test_prepare_includes_decision_sections_when_enabled():
    result = SimpleCompaction(
        max_preserved_messages=2, decision_section_enabled=True
    ).prepare(_compaction_messages())

    assert result.compact_message is not None
    prompt_text = result.compact_message.extract_text(" ")
    assert "## Decisions & Conclusions" in prompt_text
    assert "## Verification Status" in prompt_text


def test_prepare_omits_decision_sections_by_default():
    result = SimpleCompaction(max_preserved_messages=2).prepare(_compaction_messages())

    assert result.compact_message is not None
    prompt_text = result.compact_message.extract_text(" ")
    assert "## Decisions & Conclusions" not in prompt_text
    assert "## Verification Status" not in prompt_text


# --- preserve_depth_override (Phase 4 prerequisite) -----------------------


def test_compaction_options_preserve_depth_override_defaults_none():
    assert CompactionOptions().preserve_depth_override is None


def test_prepare_respects_preserve_depth_override():
    """preserve_depth_override bypasses the configured preserve depth entirely."""
    messages = [
        Message(role="user", content=[TextPart(text="Q1")]),
        Message(role="assistant", content=[TextPart(text="A1")]),
        Message(role="user", content=[TextPart(text="Q2")]),
        Message(role="assistant", content=[TextPart(text="A2")]),
        Message(role="user", content=[TextPart(text="Q3")]),
        Message(role="assistant", content=[TextPart(text="A3")]),
    ]
    result = SimpleCompaction(max_preserved_messages=1).prepare(
        messages, options=CompactionOptions(preserve_depth_override=2)
    )

    assert result.compact_message is not None
    texts = " ".join(
        p.text for m in result.to_preserve for p in m.content if isinstance(p, TextPart)
    )
    # override=2 keeps the last 2 user/assistant messages (Q3, A3) plus the
    # Phase-6 first message (Q1); the older pair is compacted
    assert "Q3" in texts and "A3" in texts
    assert "Q2" not in texts and "A2" not in texts
    assert "A1" not in texts


def test_prepare_without_override_uses_configured_depth():
    messages = [
        Message(role="user", content=[TextPart(text="Q1")]),
        Message(role="assistant", content=[TextPart(text="A1")]),
        Message(role="user", content=[TextPart(text="Q2")]),
        Message(role="assistant", content=[TextPart(text="A2")]),
        Message(role="user", content=[TextPart(text="Q3")]),
        Message(role="assistant", content=[TextPart(text="A3")]),
    ]
    result = SimpleCompaction(max_preserved_messages=1).prepare(messages)

    assert result.compact_message is not None
    texts = " ".join(
        p.text for m in result.to_preserve for p in m.content if isinstance(p, TextPart)
    )
    # configured depth=1 keeps only the last 1 user/assistant message (A3) plus
    # the Phase-6 first message (Q1); Q3 is compacted
    assert "A3" in texts
    assert "Q3" not in texts
    assert "Q2" not in texts and "A2" not in texts


# --- balanced tool-pairing cuts in prepare --------------------------------


def _tool_pair_history():
    call1 = ToolCall(id="c1", function=ToolCall.FunctionBody(name="bash", arguments="{}"))
    return [
        Message(role="user", content=[TextPart(text="Q0")]),
        Message(
            role="assistant",
            content=[TextPart(text="Thinking")],
            tool_calls=[call1],
        ),
        Message(role="tool", content=[TextPart(text="R1")], tool_call_id="c1"),
        Message(role="user", content=[TextPart(text="Q1")]),
        Message(role="assistant", content=[TextPart(text="A1")]),
    ]


def test_prepare_balanced_cuts_do_not_split_tool_pairs():
    """With balanced cuts on, the preserved tail never splits a call/result pair."""
    messages = _tool_pair_history()
    result = SimpleCompaction(max_preserved_messages=1).prepare(messages)

    assert result.compact_message is not None
    # the (call c1, R1) pair is compacted together
    compact_text = result.compact_message.extract_text(" ")
    assert "Thinking" in compact_text
    assert "R1" in compact_text
    # preserved tail = [Q0 (Phase 6), A1]
    assert result.to_preserve == [messages[0], messages[4]]
    assert len(result.to_preserve) == 2
    # the final boundary is a balanced cut of the original history
    assert len(messages) - len(result.to_preserve) in balanced_cut_indices(messages)


def test_prepare_balanced_cuts_snaps_mid_pair_boundary():
    """A history ending mid call/result pair: the preserved tail must not split it.

    The raw boundary (index 2) falls between the assistant call and its result;
    balanced cuts snap it left so the whole history is preserved instead.
    """
    call1 = ToolCall(id="c1", function=ToolCall.FunctionBody(name="bash", arguments="{}"))
    messages = [
        Message(role="user", content=[TextPart(text="Q0")]),
        Message(role="assistant", content=[TextPart(text="C")], tool_calls=[call1]),
        Message(role="user", content=[TextPart(text="M")]),
        Message(role="tool", content=[TextPart(text="R1")], tool_call_id="c1"),
        Message(role="user", content=[TextPart(text="Q1")]),
        Message(role="assistant", content=[TextPart(text="A1")]),
    ]
    result = SimpleCompaction(max_preserved_messages=3).prepare(messages)

    assert result.compact_message is None
    assert result.to_preserve == messages


def test_prepare_balanced_cuts_false_keeps_legacy_boundary():
    """Opt-out (balanced_cuts=False) restores the legacy boundary exactly: the
    call/result pair may be split."""
    messages = _tool_pair_history()
    balanced = SimpleCompaction(max_preserved_messages=1).prepare(messages)
    legacy = SimpleCompaction(max_preserved_messages=1, balanced_cuts=False).prepare(messages)

    # no tool messages in this history → identical legacy and balanced output
    assert legacy == balanced


def test_prepare_balanced_cuts_false_legacy_split_mid_pair():
    """On a history where the legacy boundary splits a pair, balanced_cuts=False
    keeps the split exactly as before."""
    call1 = ToolCall(id="c1", function=ToolCall.FunctionBody(name="bash", arguments="{}"))
    messages = [
        Message(role="user", content=[TextPart(text="Q0")]),
        Message(role="assistant", content=[TextPart(text="C")], tool_calls=[call1]),
        Message(role="user", content=[TextPart(text="M")]),
        Message(role="tool", content=[TextPart(text="R1")], tool_call_id="c1"),
        Message(role="user", content=[TextPart(text="Q1")]),
        Message(role="assistant", content=[TextPart(text="A1")]),
    ]
    result = SimpleCompaction(max_preserved_messages=3, balanced_cuts=False).prepare(messages)

    assert result.compact_message is not None
    # legacy: the call is compacted while its result is preserved (pair split)
    assert messages[1] not in result.to_preserve
    assert messages[3] in result.to_preserve


# ---------------------------------------------------------------------------
# Phase 2: KV-cache-aligned summarization input + generate path
# ---------------------------------------------------------------------------


def _aligned_tools() -> list[Tool]:
    return [
        Tool(
            name="bash",
            description="Run a shell command",
            parameters={"type": "object", "properties": {}},
        )
    ]


class StaticStreamedMessage:
    """Minimal kosong ``StreamedMessage`` for fake providers."""

    def __init__(self, parts: Sequence[object], usage: TokenUsage | None = None) -> None:
        self._parts = list(parts)
        self._usage = usage

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._parts:
            raise StopAsyncIteration
        return self._parts.pop(0)

    @property
    def id(self) -> str:
        return "compaction-fake"

    @property
    def usage(self) -> TokenUsage | None:
        return self._usage


class RecordingProvider:
    """Fake chat provider that records ``generate(...)`` arguments and returns
    a static stream. ``on_generate`` (optional) runs inside ``generate`` and can
    mutate state to simulate mid-flight conversation changes."""

    name = "recording-compaction-provider"

    def __init__(
        self,
        parts: Sequence[object],
        usage: TokenUsage | None = None,
        on_generate=None,
    ) -> None:
        self._parts = parts
        self._usage = usage
        self._on_generate = on_generate
        self.calls: list[dict] = []

    @property
    def model_name(self) -> str:
        return self.name

    @property
    def thinking_effort(self):
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> StaticStreamedMessage:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "tools": list(tools),
                "history": list(history),
            }
        )
        if self._on_generate is not None:
            await self._on_generate(self, system_prompt, tools, history)
        return StaticStreamedMessage(self._parts, usage=self._usage)

    def with_thinking(self, effort):
        return self


def _fake_llm(provider) -> LLM:
    return LLM(chat_provider=provider, max_context_size=200_000, capabilities=set())


def test_prepare_builds_summarization_input_when_aligned_args_passed():
    messages = _compaction_messages()
    tools = _aligned_tools()

    result = SimpleCompaction(max_preserved_messages=2).prepare(
        messages, aligned_system_prompt="SYSTEM PROMPT", aligned_tools=tools
    )

    si = result.summarization_input
    assert si is not None
    assert isinstance(si, SummarizationInput)
    assert si.system_prompt == "SYSTEM PROMPT"
    assert list(si.tools) == tools
    # replay is the real contiguous request prefix (through preserve_start),
    # including the preserved first message
    assert list(si.messages) == messages[:5]
    # instruction is a user message whose text is byte-identical to the legacy
    # compact_message tail (same prompt-building code path)
    assert si.instruction.role == "user"
    assert si.instruction.content == [result.compact_message.content[-1]]
    assert prompts.COMPACT in si.instruction.extract_text(" ")


def test_prepare_summarization_input_none_without_aligned_args():
    result = SimpleCompaction(max_preserved_messages=2).prepare(_compaction_messages())
    assert result.summarization_input is None


def test_prepare_summarization_input_none_when_region_empty():
    """No aligned input when prepare decides nothing needs compaction."""
    messages = [
        Message(role="user", content=[TextPart(text="Latest question")]),
        Message(role="assistant", content=[TextPart(text="Latest reply")]),
    ]
    result = SimpleCompaction(max_preserved_messages=2).prepare(
        messages, aligned_system_prompt="SYSTEM", aligned_tools=_aligned_tools()
    )
    assert result.compact_message is None
    assert result.summarization_input is None


async def test_compact_kv_aligned_path_calls_generate_with_region_and_instruction():
    messages = _compaction_messages()
    tools = _aligned_tools()
    provider = RecordingProvider(parts=[TextPart(text="short summary")])
    llm = _fake_llm(provider)
    compactor = SimpleCompaction(max_preserved_messages=2)
    prepared = compactor.prepare(
        messages, aligned_system_prompt="SYSTEM PROMPT", aligned_tools=tools
    )

    result = await compactor.compact(
        messages,
        llm,
        aligned_system_prompt="SYSTEM PROMPT",
        aligned_tools=tools,
    )

    assert len(provider.calls) == 1
    call = provider.calls[0]
    assert call["system_prompt"] == "SYSTEM PROMPT"
    assert call["tools"] == tools
    assert call["history"][:-1] == list(prepared.summarization_input.messages)
    instruction = call["history"][-1]
    assert instruction.role == "user"
    base_instruction = prepared.summarization_input.instruction.extract_text(" ")
    actual_instruction = instruction.extract_text(" ")
    assert actual_instruction.startswith(base_instruction)
    assert "Do NOT call any tools" in actual_instruction
    assert prompts.COMPACT in actual_instruction

    # downstream handling identical to the legacy path
    assert result.messages[0].role == "user"
    assert result.messages[0].extract_text(" ").startswith(
        "<system>Previous context has been compacted. Here is the compaction output:</system>"
    )
    assert result.messages[1:] == list(prepared.to_preserve)
    assert result.usage is None


async def test_compact_legacy_path_uses_flattened_message_and_empty_tools():
    messages = _compaction_messages()
    provider = RecordingProvider(parts=[TextPart(text="short summary")])
    llm = _fake_llm(provider)

    result = await SimpleCompaction(max_preserved_messages=2).compact(messages, llm)

    assert len(provider.calls) == 1
    call = provider.calls[0]
    assert call["system_prompt"] == (
        "You are a helpful assistant that compacts conversation context."
    )
    assert call["tools"] == []
    assert len(call["history"]) == 1
    assert call["history"][0].role == "user"
    assert prompts.COMPACT in call["history"][0].extract_text(" ")
    # the envelope applies to the legacy path too
    assert len(result.compaction_id) == 32
    assert result.shadowed_tokens == count_message_tokens(messages[1:5])


# ---------------------------------------------------------------------------
# Phase 3: transactional envelope — shrink / stability / ledger
# ---------------------------------------------------------------------------


async def test_compact_ignores_usage_output_when_visible_summary_is_small():
    """usage.output includes reasoning tokens; the shrink check uses visible text."""
    messages = _compaction_messages()
    usage = TokenUsage(input_other=0, output=1000)
    provider = RecordingProvider(parts=[TextPart(text="tiny")], usage=usage)
    llm = _fake_llm(provider)

    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages, llm, aligned_system_prompt="SYSTEM PROMPT", aligned_tools=[]
    )

    assert result.compaction_id
    assert result.usage is usage
    assert result.shadowed_tokens > 0
    first_text = result.messages[0].extract_text(" ")
    assert "Previous context has been compacted" in first_text
    assert "tiny" in first_text
    assert len(provider.calls) == 1


async def test_compact_gives_up_when_visible_summary_not_smaller():
    messages = _compaction_messages()
    # Visible summary (20k chars ≈ 5k tokens) is far larger than the compacted
    # region: the summary is discarded and the compaction degrades to a no-op.
    provider = RecordingProvider(parts=[TextPart(text="x" * 20_000)])
    llm = _fake_llm(provider)

    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages, llm, aligned_system_prompt="SYSTEM PROMPT", aligned_tools=[]
    )

    assert list(result.messages) == messages
    assert result.compaction_id == ""
    assert result.shadowed_tokens == 0
    assert len(provider.calls) == 1


def test_compaction_shrink_error_is_retained_but_never_raised():
    """Deprecated public name: kept importable for back-compat, unused by the
    shrink check (which now discards an oversized summary instead of raising)."""
    from kimi_cli.soul.compaction import CompactionShrinkError

    assert issubclass(CompactionShrinkError, Exception)


async def test_compact_gives_up_for_long_summary_without_usage():
    messages = _compaction_messages()
    # no usage → summary tokens estimated from text; a 20k-char summary is
    # far larger than the compacted region
    provider = RecordingProvider(parts=[TextPart(text="x" * 20_000)])
    llm = _fake_llm(provider)

    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages, llm, aligned_system_prompt="SYSTEM PROMPT"
    )

    assert list(result.messages) == messages
    assert result.compaction_id == ""
    assert result.shadowed_tokens == 0


async def test_compact_context_silently_noops_on_oversized_summary(tmp_path):
    """Regression for the reported `/compact` traceback.

    ``KimiSoul.compact_context`` used to abort with ``CompactionShrinkError``
    (``manual`` variants became ``ManualCompactionError('summary')``) when the
    generated summary was not smaller than the region it replaced. The oversized
    summary is now silently given up on: the compaction completes as a no-op, the
    history is re-appended untouched and the wire sees a clean ``CompactionEnd``.
    """
    from pathlib import Path
    from unittest.mock import AsyncMock, MagicMock, patch

    from kimi_cli.soul.kimisoul import KimiSoul
    from kimi_cli.wire.types import CompactionEnd
    from kosong.tooling.empty import EmptyToolset

    messages = _compaction_messages()
    # Visible summary larger than the shadowed region → discarded as a no-op.
    # (A huge usage.output alone must NOT reject a small visible summary: it
    # includes reasoning tokens that are stripped before storage.)
    usage = TokenUsage(input_other=0, output=999_999)
    provider = RecordingProvider(
        parts=[TextPart(text="x" * 20_000)], usage=usage
    )
    llm = _fake_llm(provider)

    soul = object.__new__(KimiSoul)
    runtime = MagicMock()
    runtime.llm = llm
    runtime.role = "non-root"  # skip the active-task-snapshot branch
    runtime.background_tasks = MagicMock()
    runtime.session.id = "test-session"
    runtime.session.work_dir = tmp_path
    runtime.session.dir = tmp_path
    soul._runtime = runtime

    ctx = MagicMock()
    ctx.history = list(messages)
    ctx.token_count = 10_000
    ctx.clear = AsyncMock()
    ctx.write_system_prompt = AsyncMock()
    ctx.append_message = AsyncMock()
    ctx.update_token_count = AsyncMock()
    soul._context = ctx

    agent = MagicMock()
    agent.toolset = EmptyToolset()  # → legacy flattened compaction path
    agent.get_system_prompt.return_value = "sys"
    soul._agent = agent

    loop_control = MagicMock()
    loop_control.max_retries_per_step = 1
    loop_control.todo_compact_injection_enabled = False
    loop_control.todo_compact_injection_max_items = 20
    soul._loop_control = loop_control

    soul._compaction = SimpleCompaction(max_preserved_messages=2)
    soul._compaction_ledger = None
    soul._llm_request_recorder = MagicMock()
    soul._recorder_restored = True
    soul._history_index = MagicMock()
    soul._hook_engine = MagicMock()
    soul._hook_engine.trigger = AsyncMock()
    soul._injection_providers = []
    soul._recently_restored_refs = set()
    soul._pruner = MagicMock()
    soul._compact_cache_dir = []

    ends: list[object] = []
    with (
        patch("kimi_cli.soul.kimisoul.wire_send", side_effect=lambda evt: ends.append(evt)),
        patch(
            "kimi_cli.soul.kimisoul.perform_export",
            new_callable=AsyncMock,
            return_value=(Path("/tmp/fake-export.md"), 0),
        ),
    ):
        await soul.compact_context(manual=True)  # must not raise

    # the summary was generated once and then discarded
    assert len(provider.calls) == 1
    # a no-op must NOT clear/rewrite the context or swap the system prompt
    ctx.clear.assert_not_awaited()
    ctx.append_message.assert_not_awaited()
    ctx.write_system_prompt.assert_not_awaited()
    # ... but the context-usage estimate is refreshed
    ctx.update_token_count.assert_awaited()
    # a clean CompactionEnd (no error, nothing shadowed) closes the transaction
    assert len(ends) == 2
    end = ends[-1]
    assert isinstance(end, CompactionEnd)
    assert getattr(end, "error", None) is None
    assert end.shadowed_tokens == 0


async def test_compact_stability_check_raises_when_messages_mutated():
    messages = _compaction_messages()

    async def mutate(_provider, _system_prompt, _tools, _history):
        messages.append(Message(role="user", content=[TextPart(text="intruder")]))

    provider = RecordingProvider(
        parts=[TextPart(text="short summary")], on_generate=mutate
    )
    llm = _fake_llm(provider)

    with pytest.raises(SurfaceChangedError, match="conversation changed"):
        await SimpleCompaction(max_preserved_messages=2).compact(
            messages, llm, aligned_system_prompt="SYSTEM PROMPT", aligned_tools=[]
        )


def test_compaction_result_defaults_for_legacy_construction():
    result = CompactionResult(messages=[], usage=None)
    assert result.compaction_id == ""
    assert result.shadowed_tokens == 0


async def test_compact_result_propagates_compaction_id_and_shadowed_tokens():
    messages = _compaction_messages()
    provider = RecordingProvider(parts=[TextPart(text="short summary")])
    llm = _fake_llm(provider)

    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages, llm, aligned_system_prompt="SYSTEM PROMPT", aligned_tools=[]
    )

    assert len(result.compaction_id) == 32
    assert all(c in "0123456789abcdef" for c in result.compaction_id)
    # shadowed region is the original messages compacted (indices 1..4)
    assert result.shadowed_tokens == count_message_tokens(messages[1:5])


async def test_compact_writes_ledger_record_on_success(tmp_path):
    messages = _compaction_messages()
    ledger = CompactionLedger(tmp_path / "ledger.jsonl")
    provider = RecordingProvider(parts=[TextPart(text="short summary")])
    llm = _fake_llm(provider)

    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages,
        llm,
        aligned_system_prompt="SYSTEM PROMPT",
        aligned_tools=[],
        ledger=ledger,
    )

    rec = ledger.latest()
    assert rec is not None
    assert rec.compaction_id == result.compaction_id
    assert rec.error is None
    assert rec.shrank is True
    assert rec.shadowed_range == (1, 5)
    assert rec.shadowed_tokens == result.shadowed_tokens
    assert rec.summary_tokens == count_message_tokens(
        [Message(role="user", content=[TextPart(text="short summary")])]
    )


async def test_compact_abandoned_summary_finalizes_ledger_without_error(tmp_path):
    messages = _compaction_messages()
    ledger = CompactionLedger(tmp_path / "ledger.jsonl")
    # Visible summary larger than the shadowed region → the shrink check
    # discards the summary after the transaction started; the transaction still
    # finishes cleanly (no error, shrank=False).  Ledger summary_tokens must be
    # the visible (stored) summary estimate, not provider usage.output.
    usage = TokenUsage(input_other=0, output=999_999)
    huge_summary = "x" * 20_000
    provider = RecordingProvider(parts=[TextPart(text=huge_summary)], usage=usage)
    llm = _fake_llm(provider)

    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages,
        llm,
        aligned_system_prompt="SYSTEM PROMPT",
        aligned_tools=[],
        ledger=ledger,
    )

    assert list(result.messages) == messages
    rec = ledger.latest()
    assert rec is not None
    assert rec.error is None
    assert rec.shrank is False
    assert rec.summary_tokens == count_message_tokens(
        [Message(role="assistant", content=[TextPart(text=huge_summary)])]
    )
    assert rec.shadowed_tokens == count_message_tokens(messages[1:5])
    assert rec.compaction_id  # the started transaction is still accounted for
    assert rec.compaction_id != result.compaction_id  # result reports a no-op


async def test_compact_legacy_path_with_ledger_records_shadowed_tokens(tmp_path):
    """The legacy path reconstructs to_compact exactly for ledger accounting."""
    messages = _compaction_messages()
    ledger = CompactionLedger(tmp_path / "ledger.jsonl")
    provider = RecordingProvider(parts=[TextPart(text="short summary")])
    llm = _fake_llm(provider)

    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages, llm, ledger=ledger
    )

    rec = ledger.latest()
    assert rec is not None
    assert rec.shrank is True
    assert rec.shadowed_tokens == result.shadowed_tokens
    assert rec.shadowed_tokens == count_message_tokens(messages[1:5])


async def test_compact_with_ledger_never_raises_on_broken_ledger_path(tmp_path):
    """Failure isolation: a ledger that cannot be written must not break compact."""
    messages = _compaction_messages()
    blocker = tmp_path / "blocker.txt"
    blocker.write_text("file")
    ledger = CompactionLedger(blocker / "ledger.jsonl")  # parent is a file
    provider = RecordingProvider(parts=[TextPart(text="short summary")])
    llm = _fake_llm(provider)

    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages,
        llm,
        aligned_system_prompt="SYSTEM PROMPT",
        aligned_tools=[],
        ledger=ledger,
    )

    assert len(result.compaction_id) == 32
    summary_text = result.messages[0].extract_text(" ")
    assert summary_text.startswith(
        "<system>Previous context has been compacted. Here is the compaction output:</system>"
    )
    assert "compaction_generation: 1" in summary_text
    assert summary_text.endswith(" short summary")


async def test_compact_error_ledger_failure_does_not_mask_real_exception(tmp_path):
    """Even when the ledger record_end fails on the error path, the original
    exception still propagates."""
    messages = _compaction_messages()
    blocker = tmp_path / "blocker.txt"
    blocker.write_text("file")
    ledger = CompactionLedger(blocker / "ledger.jsonl")  # broken path

    async def boom(*_args) -> None:
        raise RuntimeError("provider exploded")

    provider = RecordingProvider(parts=[TextPart(text="tiny")], on_generate=boom)
    llm = _fake_llm(provider)

    with pytest.raises(RuntimeError, match="provider exploded"):
        await SimpleCompaction(max_preserved_messages=2).compact(
            messages,
            llm,
            aligned_system_prompt="SYSTEM PROMPT",
            aligned_tools=[],
            ledger=ledger,
        )


def test_manual_compaction_error_codes_exist():
    from kimi_cli.soul.compaction import ManualCompactionError

    for code in ("busy", "cancelled", "changed", "summary", "commit", "persistence"):
        exc = ManualCompactionError(code)  # type: ignore[arg-type]
        assert exc.code == code
    assert "summary" in str(ManualCompactionError("summary"))


def test_surface_fingerprint_helper():
    from kimi_cli.soul.compaction import _surface_fingerprint

    messages = [
        Message(role="user", content=[TextPart(text="hello")]),
        Message(role="assistant", content=[TextPart(text="world")]),
    ]
    fp = _surface_fingerprint(messages)
    assert fp.history_len == 2
    assert fp.token_count == count_message_tokens(messages)
    assert fp.last_message_text == "world"
    assert _surface_fingerprint([]).last_message_text is None


class TestCompactionProviderOutputCap:
    @staticmethod
    def _llm(max_context: int = 1_000_000, live_cap: int = 384_000) -> SimpleNamespace:
        provider = SimpleNamespace(
            name="openai",
            model_name="fake-model",
            _generation_kwargs={"max_tokens": live_cap},
        )
        return SimpleNamespace(
            chat_provider=provider,
            max_context_size=max_context,
            model_name="fake-model",
            model_config=SimpleNamespace(max_tokens=live_cap),
        )

    def test_thinking_model_gets_remaining_window_not_summary_cap(self):
        """25K total (reasoning shares the budget) can starve thinking compaction."""
        cap = compaction_provider_output_cap(
            self._llm(),
            summary_cap=25_000,
            request_input_tokens=800_000,
            thinking_active=True,
        )
        assert cap == 180_000  # 1M - 800K - 20K margin

    def test_non_thinking_model_uses_the_summary_cap(self):
        cap = compaction_provider_output_cap(
            self._llm(),
            summary_cap=25_000,
            request_input_tokens=800_000,
            thinking_active=False,
        )
        assert cap == 25_000

    def test_overflow_recovery_clamps_to_what_fits(self):
        """Even a thinking model's compaction request must be legal at 700K input."""
        cap = compaction_provider_output_cap(
            self._llm(),
            summary_cap=25_000,
            request_input_tokens=700_000,
            thinking_active=True,
        )
        assert cap == 280_000  # full 384K would overflow 700K + 384K > 1M
        assert 700_000 + cap + 20_000 <= 1_000_000

    def test_tight_remaining_window_below_summary_cap_wins(self):
        llm = self._llm()
        assert (
            compaction_provider_output_cap(
                llm,
                summary_cap=25_000,
                request_input_tokens=970_000,
                thinking_active=False,
            )
            == 10_000
        )
        assert (
            compaction_provider_output_cap(
                llm,
                summary_cap=25_000,
                request_input_tokens=970_000,
                thinking_active=True,
            )
            == 10_000
        )

    def test_unknown_or_zero_window(self):
        llm = SimpleNamespace(chat_provider=object(), max_context_size=0)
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
