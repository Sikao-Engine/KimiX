from __future__ import annotations

from collections.abc import Sequence

import regex as re
from kosong.message import Message
from kosong.tooling.error import ToolRuntimeError

from kimi_cli.llm import ModelCapability
from kimi_cli.notifications import is_notification_message
from kimi_cli.wire.types import (
    ContentPart,
    ImageURLPart,
    TextPart,
    ThinkPart,
    ToolResult,
    VideoURLPart,
)


def system(message: str) -> ContentPart:
    return TextPart(text=f"<system>{message}</system>")


def system_reminder(message: str) -> TextPart:
    return TextPart(text=f"<system-reminder>\n{message}\n</system-reminder>")


def is_system_reminder_message(message: Message) -> bool:
    """Check whether a message is an internal system-reminder user message."""
    if message.role != "user" or len(message.content) != 1:
        return False
    part = message.content[0]
    if not isinstance(part, TextPart):
        return False
    stripped = part.text.strip()
    return stripped.startswith("<system-reminder>") and stripped.endswith(
        "</system-reminder>"
    )


COMPACTION_SUMMARY_MARKER = "Previous context has been compacted"
"""Marker text present in the user-role summary message emitted by compaction."""


def is_compaction_summary_message(message: Message) -> bool:
    """True for the user-role summary message emitted by compaction."""
    if message.role != "user":
        return False
    return any(
        isinstance(part, TextPart)
        and COMPACTION_SUMMARY_MARKER in part.text
        for part in message.content
    )


def strip_system_reminders(history: list[Message]) -> int:
    """Remove all standalone system-reminder user messages from *history* in-place.

    Returns the number of messages removed.
    """
    removed = 0
    i = 0
    while i < len(history):
        if is_system_reminder_message(history[i]):
            history.pop(i)
            removed += 1
        else:
            i += 1
    return removed


def normalize_history(history: Sequence[Message]) -> list[Message]:
    """Merge adjacent user messages to produce a clean API input sequence.

    Ephemeral ``<system-reminder>`` user messages are **never** merged (the
    same exemption as notification messages): they are re-injected fresh on
    every step, so merging them into a real user message would make the
    request-time message boundary differ from storage and churn the provider
    prefix cache on every step.

    Only ``user`` role messages are merged. Assistant and tool messages are
    never merged because their ``tool_calls`` / ``tool_call_id`` fields form
    linked pairs that must stay intact.
    """
    if not history:
        return []

    result: list[Message] = []
    for msg in history:
        if (
            result
            and result[-1].role == msg.role
            and msg.role == "user"
            and not is_notification_message(result[-1])
            and not is_notification_message(msg)
            and not is_system_reminder_message(result[-1])
            and not is_system_reminder_message(msg)
        ):
            merged_content = list(result[-1].content) + list(msg.content)
            result[-1] = Message(role="user", content=merged_content)
        else:
            result.append(msg)
    return result


def tool_result_to_message(tool_result: ToolResult) -> Message:
    """Convert a tool result to a message (single TextPart for plain text)."""
    rv = tool_result.return_value
    raw_parts = _output_to_content_parts(rv.output) if rv.output else []
    plain_only = isinstance(rv.output, str) or all(
        isinstance(p, TextPart) for p in raw_parts
    )

    if plain_only:
        body = "\n".join(
            p.text.rstrip("\r\n")
            for p in raw_parts
            if isinstance(p, TextPart) and p.text
        ).strip("\n")
        if rv.is_error:
            msg = (
                rv.message
                or rv.brief
                or f"{type(rv).__name__}: tool call failed."
            ).strip()
            if isinstance(rv, ToolRuntimeError):
                msg = f"{msg}\n(Unexpected internal tool error.)"
            if msg.startswith("Exit code:"):
                text = f"{body.rstrip()}\n{msg}" if body else f"(no output)\n{msg}"
            else:
                head = msg if msg[:6].upper() == "ERROR:" else f"ERROR: {msg}"
                text = f"{head}\n\n{body}" if body else head
        else:
            note = (rv.message or "").strip()
            if note and body:
                text = f"{note}\n\n{body}"
            elif body:
                text = body
            elif note:
                text = note
            else:
                text = "Tool output is empty."
        content: list[ContentPart] = [TextPart(text=text)]
    else:
        # Non-text / multimedia output keeps the multi-part layout with
        # <system> metadata and the non-text TextPart guard.
        if rv.is_error:
            message = rv.message
            if not message:
                message = (
                    rv.brief
                    or f"{type(rv).__name__}: tool call failed."
                )
            if isinstance(rv, ToolRuntimeError):
                message += "\nThis is an unexpected error and the tool is probably not working."
            content = [system(f"ERROR: {message}")]
            if rv.output:
                content.extend(_output_to_content_parts(rv.output))
        else:
            content = []
            if rv.message:
                content.append(system(rv.message))
            if rv.output:
                content.extend(_output_to_content_parts(rv.output))
            if not content:
                content.append(system("Tool output is empty."))
            elif not any(isinstance(part, TextPart) for part in content):
                # Ensure at least one TextPart exists so the LLM API won't reject
                # the message with "text content is empty" (see #1663).
                content.insert(0, system("Tool returned non-text content."))

    return Message(
        role="tool",
        content=content,
        tool_call_id=tool_result.tool_call_id,
    )


# ── Layer 1 — coalesce identical <system> metadata ──────────────────────

_SYSTEM_RE = re.compile(r"^<system>(.*)</system>$", re.DOTALL)
_SYSTEM_OPEN = "<system>"
_SYSTEM_CLOSE = "</system>"


def _extract_system_text(part: TextPart) -> str | None:
    """Return the inner text of a ``<system>…</system>`` TextPart, or ``None``."""
    if not isinstance(part, TextPart):
        return None
    text = part.text.strip()
    m = _SYSTEM_RE.match(text)
    if m:
        return m.group(1).strip()
    return None


def coalesce_tool_metadata(history: list[Message]) -> int:
    """Merge adjacent identical ``<system>…</system>` metadata across tool messages.

    When consecutive tool-role messages start with the **same** system
    metadata line (e.g. ``<system>Results truncated to 20 lines.</system>``),
    keep only the first occurrence and remove the redundant copies from
    subsequent messages.  The first message's system block is annotated
    with ``[×N]`` so the model knows *N* results shared this note.

    It is safe because the
    information is purely cosmetic metadata, not user-visible tool output.

    Args:
        history: The conversation messages (modified **in-place**).

    Returns:
        The number of system TextParts removed.
    """
    removed = 0
    i = 0
    while i < len(history) - 1:
        msg = history[i]
        next_msg = history[i + 1]
        if (
            msg.role == "tool"
            and next_msg.role == "tool"
            and msg.content
            and next_msg.content
        ):
            sys_text = _extract_system_text(msg.content[0])
            # Only truly cosmetic metadata may be coalesced. ERROR markers and
            # non-text fallbacks carry semantics and must stay per-message.
            safe_to_coalesce = (
                sys_text is not None
                and not sys_text.startswith("ERROR:")
                and sys_text != "Tool returned non-text content."
                and sys_text != "Tool output is empty."
            )
            if safe_to_coalesce:
                # Look ahead — count how many consecutive tool messages
                # share this exact system metadata.
                run = 0
                j = i + 1
                while (
                    j < len(history)
                    and history[j].role == "tool"
                    and history[j].content
                    and _extract_system_text(history[j].content[0]) == sys_text
                ):
                    run += 1
                    j += 1
                if run > 0:
                    removable = [
                        k
                        for k in range(i + 1, j)
                        if len(history[k].content) > 1
                        and any(
                            isinstance(part, TextPart)
                            for part in history[k].content[1:]
                        )
                    ]
                    if removable:
                        new_inner = f"[×{len(removable) + 1}] {sys_text}"
                        msg.content[0] = TextPart(
                            text=f"{_SYSTEM_OPEN}{new_inner}{_SYSTEM_CLOSE}"
                        )
                    # Remove the system part from each subsequent message,
                    # but never leave a message without a TextPart (provider
                    # invariants reject text-less tool results / media-only).
                    for k in removable:
                        history[k].content = history[k].content[1:]
                        removed += 1
                    i = j  # skip past the coalesced run
                    continue
        i += 1
    return removed


def coalesce_content_parts(content: list[ContentPart]) -> list[ContentPart]:
    """Merge adjacent ``<system>…</system>`` TextParts within a single content list.

    Multiple system blocks that are adjacent (separated only by other system
    blocks) are merged into one, with their inner text concatenated.

    Returns a new list (does not modify *content*).
    """
    if not content:
        return content
    result: list[ContentPart] = []
    pending_system_texts: list[str] = []

    def flush() -> None:
        if pending_system_texts:
            merged = ". ".join(pending_system_texts)
            result.append(TextPart(text=f"{_SYSTEM_OPEN}{merged}{_SYSTEM_CLOSE}"))
            pending_system_texts.clear()

    for part in content:
        sys_text = _extract_system_text(part)
        if sys_text is not None:
            pending_system_texts.append(sys_text)
        else:
            flush()
            result.append(part)
    flush()
    return result


def _output_to_content_parts(
    output: str | ContentPart | Sequence[ContentPart],
) -> list[ContentPart]:
    content: list[ContentPart] = []
    match output:
        case str(text):
            if text:
                content.append(TextPart(text=text))
        case ContentPart():
            content.append(output)
        case _:
            content.extend(output)
    return content


def check_message(
    message: Message, model_capabilities: set[ModelCapability]
) -> set[ModelCapability]:
    """Check the message content, return the missing model capabilities."""
    capabilities_needed = set[ModelCapability]()
    for part in message.content:
        if isinstance(part, ImageURLPart):
            capabilities_needed.add("image_in")
        elif isinstance(part, VideoURLPart):
            capabilities_needed.add("video_in")
        elif isinstance(part, ThinkPart):
            capabilities_needed.add("thinking")
    return capabilities_needed - model_capabilities
