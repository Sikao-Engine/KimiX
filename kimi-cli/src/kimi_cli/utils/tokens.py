from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import orjson

from kimi_cli.native_loader import (
    get_compat as _native_get_compat,
    get_module as _native_get_module,
    use_native as _native_use_native,
)

# Resolved once at import time (stable runtime: result never changes).
_NATIVE_TEXT = _native_get_module("text")
# Pure-Python reference implementation (canonical copy lives in the shim);
# resolved lazily to avoid an import-time dependency on the shim package.
_COMPAT_TEXT = None


def _compat_text():
    global _COMPAT_TEXT
    if _COMPAT_TEXT is None:
        _COMPAT_TEXT = _native_get_compat("text")
    return _COMPAT_TEXT

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from kosong.message import Message
    from kosong.tooling import Tool

MEDIA_PART_TOKEN_ESTIMATE = 256
"""Coarse per-media-part context charge for budget estimates."""


def _is_cjk_text(text: str, threshold: float = 0.15) -> bool:
    """Return True if the fraction of CJK characters exceeds *threshold*."""
    # Native acceleration: kimix_native.text.is_cjk_text (bit-identical).
    if _native_use_native("TEXT") and _NATIVE_TEXT is not None:
        return _NATIVE_TEXT.is_cjk_text(text, threshold)
    return _compat_text()._compat_is_cjk_text(text, threshold)


def _estimate_chars_tokens(text: str) -> int:
    """Language-aware character heuristic.

    - English / mostly-ASCII  → ~4 chars per token
    - CJK-detected text       → ~1 token per character (conservative upper
      estimate for ideographic languages, where each character is often its own token)
    - Mixed / code            → ~3.5 chars per token (split the difference)
    """
    if not text:
        return 0
    # Native acceleration: kimix_native.text.estimate_chars_tokens.
    if _native_use_native("TEXT") and _NATIVE_TEXT is not None:
        return _NATIVE_TEXT.estimate_chars_tokens(text)
    return _compat_text()._compat_estimate(text)


@functools.lru_cache(maxsize=64)
def _cached_encoding(model: str):
    """Resolve and cache a tiktoken encoding for *model* (None when unknown)."""
    try:
        import tiktoken

        return tiktoken.encoding_for_model(model)
    except Exception:
        return None


def count_tokens(text: str, model: str | None = None) -> int:
    """Count tokens in *text* using the best available method.

    If ``tiktoken`` is installed and *model* is provided, the model-specific
    encoding is used.  Otherwise falls back to a language-aware character
    heuristic that is more accurate than a flat ``len(text) // 4``.
    """
    if model:
        enc = _cached_encoding(model)
        if enc is not None:
            try:
                return len(enc.encode(text))
            except Exception:
                pass
    return _estimate_chars_tokens(text)


@dataclass(frozen=True, slots=True)
class MessageTokenSegments:
    """Model-visible text segments of one message, grouped by origin.

    Single abstraction over Kosong's ``Message`` / ``ContentPart`` / ``ToolCall``
    layout for token accounting. :func:`extract_message_token_segments` fills
    these buckets once so individual estimators only select a scope instead of
    re-walking message fields with their own ``isinstance`` chains:

    - ``visible``: ``TextPart`` text (user/assistant output and tool results).
    - ``reasoning``: ``ThinkPart`` plaintext reasoning echoed to providers.
    - ``tool_input``: assistant ``ToolCall`` function names and JSON arguments.
    - ``metadata``: wire correlation fields (``Message.name``,
      ``Message.tool_call_id`` and ``ToolCall.id``).

    Opaque cryptographic blobs (``ThinkPart.encrypted`` signatures / encrypted
    reasoning and ``ToolCall.extras`` thought signatures) are not plaintext
    model tokens. Media parts (``ImageURLPart`` / ``AudioURLPart`` /
    ``VideoURLPart``) consume provider-specific vision/audio tokens rather than
    text tokens. Both are intentionally omitted from these text segments.
    """

    visible: tuple[str, ...] = ()
    reasoning: tuple[str, ...] = ()
    tool_input: tuple[str, ...] = ()
    metadata: tuple[str, ...] = ()

    def generated(self) -> Iterator[str]:
        """Yield segments the model generated (completion tokens)."""
        yield from self.reasoning
        yield from self.visible
        yield from self.tool_input

    def echoed(self) -> Iterator[str]:
        """Yield every segment sent back to the provider in a later request."""
        yield from self.metadata
        yield from self.generated()


def extract_message_token_segments(message: Message) -> MessageTokenSegments:
    """Project *message* into its canonical :class:`MessageTokenSegments`.

    This is the only place that needs to know how Kosong stores text,
    reasoning, tool calls and correlation ids on a message; empty segments and
    non-text parts are skipped.
    """
    from kimi_cli.wire.types import TextPart, ThinkPart

    visible: list[str] = []
    reasoning: list[str] = []
    for part in message.content:
        if isinstance(part, TextPart):
            if part.text:
                visible.append(part.text)
        elif isinstance(part, ThinkPart):
            if part.think:
                reasoning.append(part.think)

    tool_input: list[str] = []
    metadata: list[str] = []
    if message.name:
        metadata.append(message.name)
    if message.tool_call_id:
        metadata.append(message.tool_call_id)
    for call in message.tool_calls or ():
        if call.id:
            metadata.append(call.id)
        if call.function.name:
            tool_input.append(call.function.name)
        if call.function.arguments:
            tool_input.append(call.function.arguments)

    return MessageTokenSegments(
        visible=tuple(visible),
        reasoning=tuple(reasoning),
        tool_input=tuple(tool_input),
        metadata=tuple(metadata),
    )


def _count_segments(segments: Iterable[str], model: str | None) -> int:
    total = 0
    for text in segments:
        total += count_tokens(text, model=model)
    return total


def count_message_tokens(messages: Sequence[Message], model: str | None = None) -> int:
    """Estimate tokens for a sequence of messages.

    Sums the request-echoed segments of every message (see
    :func:`extract_message_token_segments`): visible output text and tool
    return output, reasoning content, assistant tool-call input (function name
    and arguments), and wire correlation ids/names. All of these occupy the
    context window when the history is sent back to the provider.

    System prompts and tool schemas live outside the message history; add
    :func:`estimate_request_overhead` when estimating a full request.
    """
    total = 0
    for msg in messages:
        total += _count_segments(extract_message_token_segments(msg).echoed(), model)
        for part in msg.content:
            if getattr(part, "type", None) in ("image_url", "audio_url", "video_url"):
                total += MEDIA_PART_TOKEN_ESTIMATE
    return total


def estimate_output_tokens(message: Message, model: str | None = None) -> int:
    """Estimate the completion tokens of one generated assistant message.

    Throughput needs a token count for every response it reports. Providers
    normally send the final usage chunk, but some gateways omit it (proxies,
    non-usage-aware backends), so the count falls back to this estimate. It
    covers every token the model *generated* — reasoning, visible text and
    tool-call arguments — i.e. what ``TokenUsage.output`` would have counted,
    which keeps the reported rate comparable across providers. Wire metadata
    (message/tool-call ids and names) is excluded.
    """
    return _count_segments(extract_message_token_segments(message).generated(), model)


def count_tool_tokens(tools: Sequence[Tool], model: str | None = None) -> int:
    """Estimate the token cost of the tool schemas sent with every request.

    Tool definitions are part of the request's input but live outside the
    message history, so :func:`count_message_tokens` never sees them. They are
    serialized the same way a provider sends them (JSON) and counted as one
    blob; an empty/missing toolset costs nothing.
    """
    if not tools:
        return 0
    try:
        payload = orjson.dumps([tool.model_dump(exclude_none=True) for tool in tools]).decode()
    except Exception:  # noqa: BLE001 - counting must never break the caller
        dumped: list[object] = []
        for tool in tools:
            try:
                dumped.append(tool.model_dump(exclude_none=True))
            except Exception:  # noqa: BLE001
                dumped.append(
                    {
                        "name": str(getattr(tool, "name", "")),
                        "description": str(getattr(tool, "description", "")),
                        "parameters": getattr(tool, "parameters", None),
                    }
                )
        try:
            payload = orjson.dumps(dumped).decode()
        except Exception:  # noqa: BLE001
            payload = " ".join(str(getattr(tool, "name", "")) for tool in tools)
    return count_tokens(payload, model=model)


def estimate_request_overhead(
    system_prompt: str | None,
    tools: Sequence[Tool],
    model: str | None = None,
) -> int:
    """Estimate the non-history part of a request (system prompt + tool schemas).

    Providers bill the system prompt and the tool schemas on every request, so
    any token count that must match the provider-reported usage has to include
    them on top of :func:`count_message_tokens`.
    """
    overhead = count_tokens(system_prompt, model=model) if system_prompt else 0
    return overhead + count_tool_tokens(tools, model=model)
