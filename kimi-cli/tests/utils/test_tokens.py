"""Tests for kimi_cli.utils.tokens — model-aware token counting."""

from __future__ import annotations

import orjson
import pytest

from kimi_cli.utils.tokens import (
    MessageTokenSegments,
    _estimate_chars_tokens,
    _is_cjk_text,
    count_message_tokens,
    count_tokens,
    count_tool_tokens,
    estimate_output_tokens,
    estimate_request_overhead,
    extract_message_token_segments,
)
from kimi_cli.wire.types import ImageURLPart, TextPart, ThinkPart
from kosong.message import Message, ToolCall
from kosong.tooling import Tool


class TestIsCjkText:
    def test_empty_is_not_cjk(self):
        assert _is_cjk_text("") is False

    def test_english_is_not_cjk(self):
        assert _is_cjk_text("Hello world") is False

    def test_mixed_below_threshold(self):
        # Use a long ASCII prefix to drop CJK ratio below 0.15
        assert _is_cjk_text("Hello world 世") is False  # 1 CJK / 14 chars ≈ 0.07

    def test_mixed_above_threshold(self):
        text = "Hello世界"
        cjk_ratio = 2 / len(text)
        assert cjk_ratio > 0.15
        assert _is_cjk_text(text) is True

    def test_pure_cjk(self):
        assert _is_cjk_text("你好世界") is True

    def test_korean(self):
        assert _is_cjk_text("안녕하세요") is True

    def test_japanese(self):
        assert _is_cjk_text("こんにちは") is True


class TestEstimateCharsTokens:
    def test_empty(self):
        assert _estimate_chars_tokens("") == 0

    def test_english_ascii(self):
        text = "a" * 400
        assert _estimate_chars_tokens(text) == 100  # 400 // 4

    def test_cjk_text(self):
        text = "你" * 300
        assert _estimate_chars_tokens(text) == 300

    def test_mixed_code(self):
        text = "def foo():\n    return '你好'"
        expected = max(1, int(len(text) / 3.5))
        assert _estimate_chars_tokens(text) == expected

    def test_near_boundary_ascii(self):
        """Text with >95% ASCII should use // 4."""
        text = "a" * 96 + "你" * 4
        assert _estimate_chars_tokens(text) == max(1, len(text) // 4)

    def test_mixed_not_cjk_uses_3_5(self):
        """Mixed text where CJK is below threshold uses // 3.5."""
        text = "a" * 95 + "你" * 5
        expected = max(1, int(len(text) / 3.5))
        assert _estimate_chars_tokens(text) == expected


class TestCountTokens:
    def test_empty(self):
        assert count_tokens("") == 0

    def test_english_fallback(self):
        text = "a" * 400
        assert count_tokens(text) == 100

    def test_cjk_fallback(self):
        text = "你" * 300
        assert count_tokens(text) == 300

    def test_with_model_no_tiktoken(self):
        """If tiktoken is not installed or model is unknown, fall back."""
        text = "hello world"
        result = count_tokens(text, model="unknown-model-xyz")
        assert result > 0

    def test_model_aware_when_tiktoken_available(self):
        pytest.importorskip("tiktoken")
        text = "hello world"
        # tiktoken should give a concrete count for a known model
        result = count_tokens(text, model="gpt-4")
        assert result == 2  # "hello" = 1, " world" = 1 for cl100k_base


class TestCountMessageTokens:
    def test_empty_messages(self):
        assert count_message_tokens([]) == 0

    def test_single_text_message(self):
        msg = Message(role="user", content=[TextPart(text="a" * 400)])
        assert count_message_tokens([msg]) == 100

    def test_counts_think_parts(self):
        """Providers return reasoning to the model, so it occupies the context."""
        from kimi_cli.wire.types import ThinkPart

        msg = Message(
            role="user",
            content=[TextPart(text="a" * 40), ThinkPart(think="b" * 400)],
        )
        assert count_message_tokens([msg]) == 10 + 100

    def test_counts_tool_calls_and_tool_return_output(self):
        """Tool input (name + arguments) and tool results are echoed back to the LLM."""
        call = ToolCall(
            id="call_1",
            function=ToolCall.FunctionBody(
                name="write_file",
                arguments='{"path": "a.py", "content": "' + "x" * 400 + '"}',
            ),
        )
        assistant = Message(
            role="assistant",
            content=[ThinkPart(think="y" * 400), TextPart(text="z" * 40)],
            tool_calls=[call],
        )
        tool_result = Message(
            role="tool",
            content=[TextPart(text="w" * 800)],
            tool_call_id="call_1",
        )

        expected = (
            count_tokens("call_1")
            + count_tokens("write_file")
            + count_tokens(call.function.arguments or "")
            + count_tokens("y" * 400)
            + count_tokens("z" * 40)
            + count_tokens("call_1")  # tool result's tool_call_id
            + count_tokens("w" * 800)
        )
        assert count_message_tokens([assistant, tool_result]) == expected

    def test_counts_tool_calls_with_empty_content(self):
        """An assistant message carrying only tool_calls must not estimate as 0."""
        arguments = '{"command": "' + "ls -la " * 100 + '"}'
        call = ToolCall(
            id="call_2",
            function=ToolCall.FunctionBody(name="bash", arguments=arguments),
        )
        msg = Message(role="assistant", content=[], tool_calls=[call])

        assert count_message_tokens([msg]) > 0
        assert count_message_tokens([msg]) == (
            count_tokens("call_2") + count_tokens("bash") + count_tokens(arguments)
        )

    def test_counts_message_and_tool_call_identifiers(self):
        """``name``, ``tool_call_id`` and ``ToolCall.id`` are sent in the request."""
        call = ToolCall(
            id="toolu_123",
            function=ToolCall.FunctionBody(name="probe", arguments="{}"),
        )
        msgs = [
            Message(role="user", name="alice", content=[]),
            Message(role="assistant", content=[], tool_calls=[call]),
            Message(role="tool", content=[], tool_call_id="toolu_123"),
        ]
        expected = (
            count_tokens("alice")
            + count_tokens("toolu_123")
            + count_tokens("probe")
            + count_tokens("{}")
            + count_tokens("toolu_123")
        )
        assert count_message_tokens(msgs) == expected

    def test_handles_none_tool_call_arguments(self):
        call = ToolCall(
            id="call_none",
            function=ToolCall.FunctionBody(name="ping", arguments=None),
        )
        msg = Message(role="assistant", content=[], tool_calls=[call])
        assert count_message_tokens([msg]) == count_tokens("call_none") + count_tokens("ping")

    def test_excludes_opaque_encrypted_signatures(self):
        """Encrypted blobs/signatures are not plaintext model tokens."""
        blob = "gAAAAA" * 500
        call = ToolCall(
            id="c1",
            function=ToolCall.FunctionBody(name="bash", arguments="{}"),
            extras={"thought_signature": blob},
        )
        msg = Message(
            role="assistant",
            content=[ThinkPart(think="hmm", encrypted=blob)],
            tool_calls=[call],
        )
        plain = Message(
            role="assistant",
            content=[ThinkPart(think="hmm")],
            tool_calls=[
                ToolCall(id="c1", function=ToolCall.FunctionBody(name="bash", arguments="{}"))
            ],
        )
        assert count_message_tokens([msg]) == count_message_tokens([plain])

    def test_multiple_messages(self):
        msgs = [
            Message(role="user", content=[TextPart(text="a" * 200)]),
            Message(role="assistant", content=[TextPart(text="b" * 400)]),
        ]
        assert count_message_tokens(msgs) == 50 + 100

    def test_model_param_passed_through(self):
        pytest.importorskip("tiktoken")
        msg = Message(role="user", content=[TextPart(text="hello world")])
        assert count_message_tokens([msg], model="gpt-4") == 2


class TestExtractMessageTokenSegments:
    """The shared message-type abstraction behind both token estimators."""

    def test_projects_each_segment_kind_into_its_bucket(self):
        call = ToolCall(
            id="call_1",
            function=ToolCall.FunctionBody(name="bash", arguments='{"command": "ls"}'),
        )
        msg = Message(
            role="assistant",
            name="agent",
            content=[TextPart(text="answer"), ThinkPart(think="reasoning")],
            tool_calls=[call],
        )
        tool_msg = Message(role="tool", content=[TextPart(text="ok")], tool_call_id="call_1")

        segments = extract_message_token_segments(msg)
        assert segments == MessageTokenSegments(
            visible=("answer",),
            reasoning=("reasoning",),
            tool_input=("bash", '{"command": "ls"}'),
            metadata=("agent", "call_1"),
        )
        assert tuple(segments.generated()) == (
            "reasoning",
            "answer",
            "bash",
            '{"command": "ls"}',
        )
        assert tuple(segments.echoed()) == (
            "agent",
            "call_1",
            "reasoning",
            "answer",
            "bash",
            '{"command": "ls"}',
        )
        assert extract_message_token_segments(tool_msg).metadata == ("call_1",)

    def test_skips_empty_parts_and_non_text_payloads(self):
        call = ToolCall(
            id="",
            function=ToolCall.FunctionBody(name="ping", arguments=None),
            extras={"thought_signature": "opaque"},
        )
        msg = Message(
            role="assistant",
            content=[
                TextPart(text=""),
                ThinkPart(think="", encrypted="opaque"),
                ImageURLPart(image_url=ImageURLPart.ImageURL(url="data:image/png;base64,AAA")),
            ],
            tool_calls=[call],
        )
        segments = extract_message_token_segments(msg)
        assert segments == MessageTokenSegments(tool_input=("ping",))
        assert tuple(segments.echoed()) == ("ping",)

    def test_both_estimators_are_scopes_over_the_same_projection(self):
        call = ToolCall(
            id="call_1",
            function=ToolCall.FunctionBody(name="bash", arguments='{"command": "ls"}'),
        )
        msg = Message(
            role="assistant",
            name="agent",
            content=[TextPart(text="answer"), ThinkPart(think="reasoning")],
            tool_calls=[call],
        )
        segments = extract_message_token_segments(msg)
        assert count_message_tokens([msg]) == sum(
            count_tokens(s) for s in segments.echoed()
        )
        assert estimate_output_tokens(msg) == sum(
            count_tokens(s) for s in segments.generated()
        )


class TestBackwardsCompatibility:
    """Ensure the new token estimator stays within 5% of old behaviour on English."""

    def test_english_estimate_within_five_percent(self):
        text = "The quick brown fox jumps over the lazy dog. " * 20
        old_estimate = len(text) // 4
        new_estimate = count_tokens(text)
        diff = abs(new_estimate - old_estimate) / old_estimate
        assert diff <= 0.05


def _tool(name: str = "probe", description: str = "d" * 400) -> Tool:
    return Tool(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )


class TestCountToolTokens:
    """Tool schemas are request input but live outside the message history."""

    def test_empty_toolset_costs_nothing(self):
        assert count_tool_tokens([]) == 0
        assert count_tool_tokens(()) == 0

    def test_schema_is_counted(self):
        assert count_tool_tokens([_tool()]) > 0

    def test_more_tools_cost_more(self):
        one = count_tool_tokens([_tool("a")])
        three = count_tool_tokens([_tool("a"), _tool("b"), _tool("c")])
        assert three > one

    def test_longer_descriptions_cost_more(self):
        short = count_tool_tokens([_tool(description="x")])
        long = count_tool_tokens([_tool(description="x" * 4_000)])
        assert long > short

    def test_count_matches_the_serialized_schemas(self):
        tool = _tool()
        expected = count_tokens(
            orjson.dumps([tool.model_dump(exclude_none=True)]).decode()
        )
        assert count_tool_tokens([tool]) == expected

    def test_broken_serialization_falls_back_to_the_tool_name(self):
        class Broken:
            name = "broken-tool"

            def model_dump(self, **kwargs):
                raise TypeError("boom")

        assert count_tool_tokens([Broken()]) > 0

    def test_single_broken_tool_preserves_other_tool_schemas(self):
        class Broken:
            name = "broken-tool"

            def model_dump(self, **kwargs):
                raise TypeError("boom")

        valid = _tool("valid-tool", description="x" * 4_000)
        combined = count_tool_tokens([Broken(), valid])
        assert combined > count_tool_tokens([valid])


class TestEstimateRequestOverhead:
    """The non-history part of a request: system prompt + tool schemas."""

    def test_nothing_to_count(self):
        assert estimate_request_overhead(None, []) == 0

    def test_system_prompt_only(self):
        prompt = "You are a helpful agent."
        assert estimate_request_overhead(prompt, []) == count_tokens(prompt)

    def test_tools_only(self):
        tools = [_tool()]
        assert estimate_request_overhead(None, tools) == count_tool_tokens(tools)

    def test_prompt_and_tools_add_up(self):
        tools = [_tool()]
        prompt = "You are a helpful agent."
        assert estimate_request_overhead(prompt, tools) == (
            count_tokens(prompt) + count_tool_tokens(tools)
        )


class TestEstimateOutputTokens:
    """The completion-token estimate used when a provider reports no usage."""

    def test_empty_message(self):
        assert estimate_output_tokens(Message(role="assistant", content=[])) == 0

    def test_counts_reasoning_and_text(self):
        reasoning = "let me think about this " * 10
        text = "the answer is 42 " * 10
        message = Message(
            role="assistant",
            content=[ThinkPart(think=reasoning), TextPart(text=text)],
        )
        expected = count_tokens(reasoning) + count_tokens(text)
        assert estimate_output_tokens(message) == expected
        assert expected > 0

    def test_counts_tool_call_arguments(self):
        arguments = '{"command": "' + "x" * 200 + '"}'
        call = ToolCall(
            id="call-1",
            function=ToolCall.FunctionBody(name="bash", arguments=arguments),
        )
        message = Message(role="assistant", content=[], tool_calls=[call])
        expected = count_tokens(call.function.name) + count_tokens(arguments)
        assert estimate_output_tokens(message) == expected

    def test_counts_every_output_kind_together(self):
        call = ToolCall(
            id="call-1",
            function=ToolCall.FunctionBody(name="bash", arguments='{"command": "ls"}'),
        )
        message = Message(
            role="assistant",
            content=[ThinkPart(think="hmm"), TextPart(text="ok")],
            tool_calls=[call],
        )
        expected = (
            count_tokens("hmm")
            + count_tokens("ok")
            + count_tokens("bash")
            + count_tokens('{"command": "ls"}')
        )
        assert estimate_output_tokens(message) == expected
