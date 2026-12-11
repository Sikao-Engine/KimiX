from collections.abc import Sequence
from dataclasses import dataclass, replace
from time import perf_counter

from loguru import logger

from kosong.chat_provider import (
    APIConnectionError,
    APIEmptyResponseError,
    APITimeoutError,
    ChatProvider,
    StreamedMessage,
    StreamedMessagePart,
    TokenUsage,
)
from kosong.message import ContentPart, Message, TextPart, ThinkPart, ToolCall
from kosong.tooling import Tool
from kosong.utils.aio import Callback, callback

MIN_STREAM_SECONDS = 0.05
"""Shortest first-part→last-part window that counts as a *streamed* response.

A provider that answers in one shot (``stream = False``, or a gateway that
buffers the whole body) delivers every part inside the same event-loop
iteration, so the window between its first and its last part is milliseconds
wide. Dividing completion tokens by that window yields a meaningless
six-figure "tokens per second"; such responses report no throughput at all
(:attr:`StreamTiming.tokens_per_second` is ``None``) while every other
timing (start, end, part count) is still reported truthfully.  The threshold
is deliberately low: a short answer from a fast model may genuinely stream
for only ~100 ms, and its rate is still worth reporting.
"""


@dataclass(frozen=True, slots=True)
class StreamTiming:
    """Where in wall-clock time one streamed LLM response spent its bytes.

    Every instant is a :func:`time.perf_counter` value taken by
    :func:`generate`, i.e. the moment *this client* received the part, not the
    moment it called the provider and not the moment the UI finished rendering
    it.  That is the window real throughput has to be measured over:

    * starting the clock at the request (or at the first *printed* chunk) mixes
      the provider's time-to-first-token into the rate and under-reports it;
    * stopping it when the consumer stops rendering (``StatusUpdate`` handling,
      wire merging, a slow terminal) folds client-side latency into the window
      and mis-reports it in either direction;
    * a merged wire stream delivers a whole reasoning block as *one*
      ``ThinkPart``, so any clock started when that part is handed to the UI
      spans ≈ 0 s while carrying thousands of tokens.

    The window here is measured where the parts actually arrive, once per LLM
    request, and it covers every part type (reasoning, text and tool-call
    arguments) of that response.
    """

    request_at: float | None = None
    """``perf_counter()`` when the request was handed to the chat provider."""
    first_part_at: float | None = None
    """``perf_counter()`` when the first streamed part arrived (*any* part)."""
    last_part_at: float | None = None
    """``perf_counter()`` when the last streamed part arrived."""
    part_count: int = 0
    """How many parts the provider streamed for this response."""
    output_tokens: int | None = None
    """Completion tokens reported by the provider, when it reports usage."""

    @property
    def seconds(self) -> float | None:
        """Seconds the provider kept streaming parts (``first`` → ``last``).

        ``None`` when fewer than two parts were timestamped or the clock did
        not advance — there is no window to divide by.
        """
        if self.first_part_at is None or self.last_part_at is None:
            return None
        span = self.last_part_at - self.first_part_at
        return span if span > 0 else None

    @property
    def time_to_first_token(self) -> float | None:
        """Seconds from sending the request to receiving the first part."""
        if self.request_at is None or self.first_part_at is None:
            return None
        ttft = self.first_part_at - self.request_at
        return ttft if ttft >= 0 else None

    @property
    def tokens_per_second(self) -> float | None:
        """Completion tokens per second over :attr:`seconds`.

        ``None`` when the token count is unknown, the window is missing, or the
        response was not actually streamed (see :data:`MIN_STREAM_SECONDS`).
        """
        seconds = self.seconds
        if seconds is None or seconds < MIN_STREAM_SECONDS or not self.output_tokens:
            return None
        return self.output_tokens / seconds

    def with_output_tokens(self, output_tokens: int | None) -> StreamTiming:
        """A copy of this timing carrying *output_tokens* instead of the usage count.

        Used by callers that must fall back to a local token estimate because
        the provider never reported usage for this response.
        """
        return replace(self, output_tokens=output_tokens)


def _reported_output_tokens(stream: StreamedMessage) -> int | None:
    """Completion tokens *stream* reported, if it reported any.

    Read after the stream is exhausted, which is when a provider's final usage
    chunk has landed.  The ``isinstance`` guard keeps a shim that exposes
    ``usage`` as a plain method (instead of the property every real provider
    implements) from poisoning the timing: it simply reports no token count.
    """
    usage = stream.usage
    return usage.output if isinstance(usage, TokenUsage) else None


async def generate(
    chat_provider: ChatProvider,
    system_prompt: str,
    tools: Sequence[Tool],
    history: Sequence[Message],
    *,
    on_message_part: Callback[[StreamedMessagePart], None] | None = None,
    on_tool_call: Callback[[ToolCall], None] | None = None,
) -> GenerateResult:
    """
    Generate one message based on the given context.
    Parts of the message will be streamed to the specified callbacks if provided.

    Args:
        chat_provider: The chat provider to use for generation.
        system_prompt: The system prompt to use for generation.
        tools: The tools available for the model to call.
        history: The message history to use for generation.
        on_message_part: An optional callback to be called for each raw message part.
        on_tool_call: An optional callback to be called for each complete tool call.

    Returns:
        A tuple of the generated message and the token usage (if available).
        All parts in the message are guaranteed to be complete and merged as much as possible.

    Raises:
        APIConnectionError: If the API connection fails.
        APITimeoutError: If the API request times out.
        APIStatusError: If the API returns a status code of 4xx or 5xx.
        APIEmptyResponseError: If the API returns an empty response.
        ChatProviderError: If any other recognized chat provider error occurs.
    """
    message = Message(role="assistant", content=[])
    pending_part: StreamedMessagePart | None = None  # message part that is currently incomplete

    logger.trace("Generating with history: {history}", history=history)
    # ── stream clock ──────────────────────────────────────────────────────────
    # Every instant below is taken in this receive loop, i.e. when the part
    # physically arrived from the provider, before the caller's callback gets
    # to render anything. That keeps the measured window a property of the
    # *network stream*, not of how fast (or how lazily) the consumer drains it.
    request_at = perf_counter()
    first_part_at: float | None = None
    last_part_at: float | None = None
    part_count = 0
    stream = await chat_provider.generate(system_prompt, tools, history)

    def _timing() -> StreamTiming:
        """Timeline of this response (usage is final only after the stream ends)."""
        return StreamTiming(
            request_at=request_at,
            first_part_at=first_part_at,
            last_part_at=last_part_at,
            part_count=part_count,
            output_tokens=_reported_output_tokens(stream),
        )

    try:
        async for part in stream:
            part_at = perf_counter()
            if first_part_at is None:
                first_part_at = part_at
            last_part_at = part_at
            part_count += 1
            logger.trace("Received part: {part}", part=part)
            if on_message_part:
                await callback(on_message_part, part.model_copy(deep=True))

            if pending_part is None:
                pending_part = part
            elif not pending_part.merge_in_place(part):  # try merge into the pending part
                # unmergeable part must push the pending part to the buffer
                _message_append(message, pending_part)
                if isinstance(pending_part, ToolCall) and on_tool_call:
                    await callback(on_tool_call, pending_part)
                pending_part = part
    except (APITimeoutError, APIConnectionError) as exc:
        # The stream died mid-flight (stalled connection / dropped transport)
        # *after* some parts were already delivered. If a complete tool call
        # was fully streamed before the failure, salvage it: the backend
        # (observed with GLM/bigmodel while writing long tool call arguments)
        # sometimes stops sending the trailing keep-alive/finish chunks after
        # the arguments are complete. Discarding the message here would throw
        # away perfectly valid work and push the caller into the retry /
        # session-restart path, visibly "stopping" the turn right when the
        # tool call was about to run.
        if isinstance(pending_part, ToolCall) and _is_complete_tool_call(pending_part):
            logger.warning(
                "Stream failed with {error_type} after a complete tool call "
                "'{name}'; salvaging the tool call instead of failing the step.",
                error_type=type(exc).__name__,
                name=pending_part.function.name,
            )
            _message_append(message, pending_part)
            if on_tool_call:
                await callback(on_tool_call, pending_part)
            pending_part = None
            if message.content or message.tool_calls:
                return GenerateResult(
                    id=stream.id,
                    message=message,
                    usage=stream.usage,
                    timing=_timing(),
                )
        raise

    # end of message
    if pending_part is not None:
        _message_append(message, pending_part)
        if isinstance(pending_part, ToolCall) and on_tool_call:
            await callback(on_tool_call, pending_part)

    if not message.content and not message.tool_calls:
        raise APIEmptyResponseError("The API returned an empty response.")

    # A response with only ThinkPart (no TextPart, no tool calls) indicates an
    # abnormal termination — typically a stream interruption or max_tokens
    # exhaustion during reasoning.  The model should always produce visible
    # output after thinking; a think-only response is never intentional.
    think_parts = [p for p in message.content if isinstance(p, ThinkPart)]
    has_think = bool(think_parts)
    has_text = any(isinstance(p, TextPart) and p.text.strip() for p in message.content)
    if has_think and not has_text and not message.tool_calls:
        reason_len = sum(len(p.think) for p in think_parts)
        raise APIEmptyResponseError(
            "The API returned a response containing only thinking content "
            "without any text or tool calls. This usually indicates the "
            "stream was interrupted or the output token budget was exhausted "
            f"during reasoning. (reasoning text length: {reason_len} characters)"
        )

    return GenerateResult(
        id=stream.id,
        message=message,
        usage=stream.usage,
        timing=_timing(),
    )


@dataclass(frozen=True, slots=True)
class GenerateResult:
    """The result of a generation."""

    id: str | None
    """The ID of the generated message."""
    message: Message
    """The generated message."""
    usage: TokenUsage | None
    """The token usage of the generated message."""
    timing: StreamTiming | None = None
    """When this response was streamed, as this client saw it (``None`` for
    synthetic streams that never went through :func:`generate`)."""


def _sanitize_tool_call_arguments(tool_call: ToolCall) -> None:
    """Repair invalid-JSON tool call arguments in place before the call is
    dispatched to tools and appended to the generated message.

    Some gateways stream duplicated argument chunks which merge into strings
    like ``'{}{}'``; such arguments may execute leniently (json_repair) but
    poison the persisted history — strict backends 400 on them when echoed
    back.  The repair keeps history sendable.  See
    ``kosong.utils.jsonx.sanitize_tool_arguments``.
    """
    from kosong.utils.jsonx import sanitize_tool_arguments

    original = tool_call.function.arguments
    sanitized = sanitize_tool_arguments(original)
    if sanitized != original:
        logger.warning(
            "Repaired invalid tool call arguments for '{name}': {original!r} -> {sanitized!r}",
            name=tool_call.function.name,
            original=original,
            sanitized=sanitized,
        )
        tool_call.function.arguments = sanitized


def _is_complete_tool_call(tool_call: ToolCall) -> bool:
    """Whether *tool_call* carries complete, strict-parseable JSON object arguments.

    Used by the stream-failure salvage path: only a tool call whose arguments
    form a valid JSON object is safe to execute when the stream died without a
    terminal chunk. Truncated arguments stay on the normal error path (they are
    unreliable to act on and are repaired to ``'{}'`` only for history reuse).
    """
    import orjson

    arguments = tool_call.function.arguments
    if not arguments:
        # A tool call with no arguments at all is treated as complete (the
        # same convention as ``validate_tool_call_arguments``).
        return True
    try:
        parsed = orjson.loads(arguments)
    except orjson.JSONDecodeError:
        return False
    return isinstance(parsed, dict)


def _message_append(message: Message, part: StreamedMessagePart) -> None:
    match part:
        case ContentPart():
            message.content.append(part)
        case ToolCall():
            _sanitize_tool_call_arguments(part)
            if message.tool_calls is None:
                message.tool_calls = []
            message.tool_calls.append(part)
        case _:
            # may be an orphaned `ToolCallPart`
            return
