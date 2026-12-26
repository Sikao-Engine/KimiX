"""Side question ("/btw") - answer a quick question without interrupting the main conversation.

Uses the same system_prompt + normalized history + tool definitions as the main
agent to maximize prompt cache hits.  Tools are declared (for cache) but denied
at execution time.  maxTurns=2 so if the LLM mistakenly calls a tool on the
first turn, the error result gives it a second chance to answer with text.

The question and response are NOT written to the main context history.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING

import kosong
from kosong.message import Message, ToolCall
from kosong.tooling import Tool, ToolError, ToolResult

from kimi_cli.llm import with_output_budget_cap
from kimi_cli.soul import LLMNotSet, wire_send
from kimi_cli.soul.context_budget import request_output_budget
from kimi_cli.soul.message import normalize_history
from kimi_cli.soul.message import strip_system_reminders, system_reminder
from kimi_cli.soul.stream_filter import _EmptyPartFilteredChatProvider
from kimi_cli.utils.logging import logger
from kimi_cli.utils.tokens import count_message_tokens, estimate_request_overhead
from kimi_cli.wire.types import BtwBegin, BtwEnd, TextPart

if TYPE_CHECKING:
    from kosong.chat_provider import StreamedMessagePart

    from kimi_cli.soul.kimisoul import KimiSoul

_BTW_MAX_TURNS = 2

SIDE_QUESTION_SYSTEM_REMINDER = """\
This is a side question from the user. Answer directly in a single response.

IMPORTANT:
- You are a separate, lightweight instance answering one question.
- The main agent continues independently — do NOT reference being interrupted.
- Do NOT call any tools. All tool calls are disabled and will be rejected.
  Even though tool definitions are visible in this request, they exist only
  for technical reasons (prompt cache). You MUST NOT use them.
- Respond ONLY with text based on what you already know from the conversation.
- This is a one-off response — no follow-up turns.
- If you don't know the answer, say so directly."""


# ---------------------------------------------------------------------------
# DenyAllToolset: advertises tools (cache match) but rejects every call
# ---------------------------------------------------------------------------


class _DenyAllToolset:
    """A toolset that exposes the same tool definitions as the agent (for prompt
    cache matching) but rejects every tool call with an error message."""

    def __init__(self, source_tools: list[Tool]) -> None:
        self._tools = source_tools

    @property
    def tools(self) -> list[Tool]:
        return self._tools

    def handle(self, tool_call: ToolCall) -> ToolResult:
        return ToolResult(
            tool_call_id=tool_call.id,
            return_value=ToolError(
                message="Tool calls are disabled for side questions. Answer with text only.",
                brief="denied",
            ),
        )


# ---------------------------------------------------------------------------
# Context construction
# ---------------------------------------------------------------------------


def _build_btw_context(soul: KimiSoul, question: str) -> tuple[str, list[Message], _DenyAllToolset]:
    """Build the system prompt, history, and toolset matching the main agent's
    frozen prefix so the provider can reuse the prompt cache."""
    live_builder = getattr(soul, "_build_live_system_prompt", None)
    live_prompt = (
        live_builder()
        if callable(live_builder)
        else soul._agent.get_system_prompt()  # pyright: ignore[reportPrivateUsage]
    )
    toolset_obj = soul._agent.toolset  # pyright: ignore[reportPrivateUsage]
    sorted_tools = getattr(toolset_obj, "sorted_tools", None)
    live_tools = (
        list(sorted_tools) if sorted_tools is not None else list(toolset_obj.tools)
    )

    prefix_freeze = getattr(soul, "_prefix_freeze", None)
    if prefix_freeze is not None and prefix_freeze.enabled:
        system_prompt, frozen_tools = prefix_freeze.get_frozen(
            live_prompt, live_tools
        )
        tools = list(frozen_tools)
    else:
        system_prompt, tools = live_prompt, live_tools
    stripped = list(soul.context.history)
    strip_system_reminders(stripped)
    effective_history = normalize_history(stripped)
    control = getattr(soul, "_loop_control", None)
    notice = (
        prefix_freeze.render_window_notices()
        if prefix_freeze is not None and getattr(control, "prefix_change_notices_enabled", True)
        else None
    )
    if notice:
        effective_history = [
            *effective_history,
            Message(role="user", content=[TextPart(text=notice)]),
        ]

    wrapped = f"{system_reminder(SIDE_QUESTION_SYSTEM_REMINDER).text}\n\n{question}"
    side_message = Message(role="user", content=wrapped)
    toolset = _DenyAllToolset(tools)

    return system_prompt, [*effective_history, side_message], toolset


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


async def execute_side_question(
    soul: KimiSoul,
    question: str,
    on_text_chunk: Callable[[str], None] | None = None,
) -> tuple[str | None, str | None]:
    """Execute a side question and return (response, error).

    Runs up to ``_BTW_MAX_TURNS`` steps.  On the first step, if the LLM
    returns a tool call instead of text, the denied tool result is appended
    to the history and a second step gives the LLM another chance.

    Args:
        soul: The KimiSoul instance (for context and chat_provider access).
        question: The user's side question.
        on_text_chunk: Optional callback for streaming text chunks.

    Returns:
        (response_text, None) on success, (None, error_message) on failure.
    """
    try:
        if soul._runtime.llm is None:  # pyright: ignore[reportPrivateUsage]
            _error_type = "LLMNotSet"
            return None, "LLM is not set."

        chat_provider = soul._runtime.llm.chat_provider  # pyright: ignore[reportPrivateUsage]
        # Filter empty content blocks (empty reasoning/text deltas some
        # OpenAI-compatible backends interleave mid-stream) before kosong
        # merges the stream — same defense as the main agent step and
        # compaction (see kimi_cli.soul.stream_filter).
        system_prompt, history, toolset = _build_btw_context(soul, question)
        # The side question replays the full main history through the same
        # provider; clamp its output budget so input + output fits the window.
        model_name = getattr(chat_provider, "model_name", None)
        input_tokens = count_message_tokens(history, model=model_name) + (
            estimate_request_overhead(system_prompt, toolset.tools, model=model_name)
        )
        output_budget = request_output_budget(
            soul._runtime.llm.max_context_size,  # pyright: ignore[reportPrivateUsage]
            input_tokens,
            max_tokens=soul._effective_max_output_tokens(),  # pyright: ignore[reportPrivateUsage]
        )
        if output_budget is None:
            return None, (
                "The side question does not fit in the remaining context window."
            )
        filtered_provider = _EmptyPartFilteredChatProvider(
            with_output_budget_cap(chat_provider, output_budget)
        )

        text_chunks: list[str] = []

        def _on_part(part: StreamedMessagePart) -> None:
            if isinstance(part, TextPart) and part.text:
                text_chunks.append(part.text)
                if on_text_chunk is not None:
                    on_text_chunk(part.text)

        # Multi-turn loop: give the LLM a second chance if it calls tools
        for turn in range(_BTW_MAX_TURNS):
            step_t0 = time.monotonic()
            try:
                async with soul._request_gate.foreground():  # pyright: ignore[reportPrivateUsage]
                    result = await kosong.step(
                        filtered_provider,
                        system_prompt,
                        toolset,
                        history,
                        on_message_part=_on_part,
                    )
            except BaseException as exc:
                soul._record_usage(
                    None,
                    call_kind="btw",
                    elapsed_s=time.monotonic() - step_t0,
                    step_no=getattr(soul, "_current_step_no", None),
                    attempt=turn + 1,
                    status=(
                        "cancelled"
                        if isinstance(exc, asyncio.CancelledError)
                        else "failed"
                    ),
                    error_type=type(exc).__name__,
                    success=False,
                )
                raise
            usage = getattr(result, "usage", None)
            if usage is not None:
                message_id = getattr(result, "id", None)
                soul._record_usage(
                    usage,
                    call_kind="btw",
                    elapsed_s=time.monotonic() - step_t0,
                    step_no=getattr(soul, "_current_step_no", None),
                    attempt=turn + 1,
                    status="ok",
                    message_id=message_id,
                )
                soul._record_api_key_usage(usage, message_id=message_id)

            # Check for text response — but only accept it if the LLM
            # didn't also call tools (mixed text+tool = incomplete preamble).
            response_text = "".join(text_chunks).strip()
            if response_text and not result.tool_calls:
                return response_text, None

            # No text — did the LLM try to call a tool?
            tool_results = await result.tool_results()
            if not result.tool_calls:
                break  # No text, no tool calls — give up

            # Tool calls were denied. If we have turns left, feed the error
            # back so the LLM can try again with text.
            if turn + 1 < _BTW_MAX_TURNS:
                # Build the next history: original + assistant message + tool error results
                history = [
                    *history,
                    result.message,
                    *[_tool_result_to_message(tr) for tr in tool_results],
                ]
                text_chunks.clear()  # Reset for next turn
                continue

            # Last turn and still no text — report the tool call attempt
            tool_names = [tc.function.name for tc in result.tool_calls]
            return None, (
                f"Side question tried to call tools ({', '.join(tool_names)}) "
                "instead of answering directly. Try rephrasing or ask in the main conversation."
            )

        return None, "No response received."
    except Exception as e:
        logger.warning("Side question failed: {error}", error=e)
        return None, str(e)


def _tool_result_to_message(tool_result: ToolResult) -> Message:
    """Convert a ToolResult to a tool-result Message for history."""
    content = tool_result.return_value.message or "Tool call denied."
    return Message(
        role="tool",
        content=content,
        tool_call_id=tool_result.tool_call_id,
    )


# ---------------------------------------------------------------------------
# Wire-based entry point (for web UI / non-interactive)
# ---------------------------------------------------------------------------


async def run_side_question(soul: KimiSoul, question: str) -> None:
    """Execute a side question via wire events."""
    if soul._runtime.llm is None:  # pyright: ignore[reportPrivateUsage]
        raise LLMNotSet()

    btw_id = uuid.uuid4().hex[:12]
    wire_send(BtwBegin(id=btw_id, question=question))

    try:
        response, error = await execute_side_question(soul, question)
        if response:
            wire_send(BtwEnd(id=btw_id, response=response))
        else:
            wire_send(BtwEnd(id=btw_id, error=error or "No response received."))
    except Exception as e:
        logger.warning("Side question failed: {error}", error=e)
        wire_send(BtwEnd(id=btw_id, error=str(e)))
