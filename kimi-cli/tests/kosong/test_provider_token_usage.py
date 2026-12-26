"""Accounting controls for each wire format, using local SDK values only."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from anthropic.types import Message, MessageDeltaEvent, MessageStartEvent
from google.genai.types import GenerateContentResponse
from openai.types.chat import ChatCompletionChunk
from openai.types.responses import Response, ResponseUsage

from kosong.chat_provider import StreamedMessage, TokenUsage
from kosong.chat_provider.echo.dsl import parse_echo_script
from kosong.chat_provider.kimi import KimiStreamedMessage
from kosong.chat_provider.simulated import SimulatedReply, simulated_usage
from kosong.contrib.chat_provider.anthropic import AnthropicStreamedMessage
from kosong.contrib.chat_provider.google_genai import GoogleGenAIStreamedMessage
from kosong.contrib.chat_provider.openai_legacy import OpenAILegacyStreamedMessage
from kosong.contrib.chat_provider.openai_responses import OpenAIResponsesStreamedMessage


async def _events(*events: Any) -> AsyncIterator[Any]:
    for event in events:
        yield event


async def _consume(message: StreamedMessage) -> TokenUsage:
    async for _ in message:
        pass
    usage = message.usage
    assert usage is not None
    return usage


@pytest.mark.parametrize("kimi", [False, True])
async def test_chat_usage_with_provider_cache_and_choice_usage(kimi: bool) -> None:
    usage = {
        "prompt_tokens": 40,
        "completion_tokens": 10,
        "total_tokens": 50,
        "completion_tokens_details": {"reasoning_tokens": 7},
        "prompt_tokens_details": {"cache_write_tokens": 2},
        ("cached_tokens" if kimi else "prompt_cache_hit_tokens"): 12,
    }
    chunk = ChatCompletionChunk.model_validate(
        {
            "id": "local",
            "created": 1,
            "model": "mock",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "usage": usage}],
        }
    )
    stream: Any = _events(chunk, chunk)
    message = KimiStreamedMessage(stream) if kimi else OpenAILegacyStreamedMessage(stream, None)
    result = await _consume(message)
    assert (result.reasoning_tokens, result.output, result.total) == (7, 10, 50)
    assert (result.input_other, result.input_cache_read, result.input_cache_creation) == (26, 12, 2)


@pytest.mark.parametrize(
    "event", [None, "response.completed", "response.incomplete", "response.failed"]
)
async def test_responses_usage(event: str | None) -> None:
    usage = ResponseUsage.model_validate(
        {
            "input_tokens": 40,
            "output_tokens": 10,
            "total_tokens": 50,
            "input_tokens_details": {"cached_tokens": 12, "cache_write_tokens": 2},
            "output_tokens_details": {"reasoning_tokens": 7},
        }
    )
    response = Response.model_construct(id="local", output=[], usage=usage)
    source: Any = response
    if event:
        end = SimpleNamespace(type=event, response=response)
        sparse = usage.model_copy(update={"output_tokens_details": None})
        source = _events(
            end,
            end,
            SimpleNamespace(type=event, response=response.model_copy(update={"usage": sparse})),
            SimpleNamespace(type=event, response=response.model_copy(update={"usage": None})),
        )
    result = await _consume(OpenAIResponsesStreamedMessage(source))
    assert (result.reasoning_tokens, result.output, result.total) == (7, 10, 50)
    assert (result.input_other, result.input_cache_read, result.input_cache_creation) == (26, 12, 2)


@pytest.mark.parametrize("stream", [False, True])
async def test_anthropic_thinking_is_included_in_output(stream: bool) -> None:
    usage = {
        "input_tokens": 26,
        "cache_read_input_tokens": 12,
        "cache_creation_input_tokens": 2,
        "output_tokens": 10,
        "output_tokens_details": {"thinking_tokens": 7},
    }
    response = Message.model_validate(
        {
            "id": "local",
            "model": "mock",
            "role": "assistant",
            "type": "message",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 26, "output_tokens": 1} if stream else usage,
        }
    )

    @asynccontextmanager
    async def manager() -> AsyncIterator[AsyncIterator[Any]]:
        start = MessageStartEvent(message=response, type="message_start")
        delta = MessageDeltaEvent.model_validate(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": usage,
            }
        )
        yield _events(start, delta, delta)

    source: Any = manager() if stream else response
    result = await _consume(AnthropicStreamedMessage(source))
    assert (result.reasoning_tokens, result.output, result.total) == (7, 10, 50)
    assert (result.input_other, result.input_cache_read, result.input_cache_creation) == (26, 12, 2)


@pytest.mark.parametrize("thoughts", [None, 0, 7])
@pytest.mark.parametrize("stream", [False, True])
async def test_gemini_thoughts_are_separate_from_candidates(
    thoughts: int | None, stream: bool
) -> None:
    response = GenerateContentResponse.model_validate(
        {
            "usage_metadata": {
                "prompt_token_count": 38,
                "cached_content_token_count": 12,
                "tool_use_prompt_token_count": 2,
                "candidates_token_count": 3,
                "thoughts_token_count": thoughts,
                "total_token_count": 43 + (thoughts or 0),
            }
        }
    )
    assert response.usage_metadata is not None
    tail = response.usage_metadata.model_copy(update={"thoughts_token_count": None})
    sparse = response.model_copy(update={"usage_metadata": tail})
    source = _events(response, response, sparse) if stream else response
    result = await _consume(GoogleGenAIStreamedMessage(source))
    assert result.reasoning_tokens == thoughts
    assert result.total == 43 + (thoughts or 0)
    assert (result.input_other, result.input_cache_read) == (28, 12)
    assert result.output == 3 + (thoughts or 0)


async def test_gemini_invalid_details_cannot_inflate_totals() -> None:
    response = GenerateContentResponse.model_validate(
        {
            "usage_metadata": {
                "prompt_token_count": 40,
                "cached_content_token_count": 41,
                "candidates_token_count": 10,
                "thoughts_token_count": 11,
                "total_token_count": 50,
            }
        }
    )
    result = await _consume(GoogleGenAIStreamedMessage(response))
    assert result.reasoning_tokens is None
    assert (result.input_other, result.input_cache_read, result.output, result.total) == (
        40,
        0,
        10,
        50,
    )


def test_scripted_providers_explicit_usage() -> None:
    _, _, usage = parse_echo_script('usage: {"output": 10, "reasoning_tokens": 7}')
    assert usage is not None and usage.reasoning_tokens == 7
    reply = SimulatedReply.text_reply("ok").with_usage(output=10, reasoning_tokens=7)
    assert reply.usage == usage == simulated_usage(output_tokens=10, reasoning_tokens=7)
