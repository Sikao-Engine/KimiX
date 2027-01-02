"""Deterministic history shrink — the last-resort context-window guard.

LLM-based compaction is best-effort: its own summarization request can fail,
be suppressed by hysteresis, or be skipped because the provider is unreachable.
The context-window invariant (``input + output + margin <= max_context_size``)
must not depend on that call succeeding, so every failure path falls back to
this module: drop the oldest middle history at **balanced tool-pair cuts**,
keep the first message (primacy) and the newest complete tail that fits the
request budget, and only as a final resort clip the text of the newest balanced
tail group.

Nothing here mutates the caller's messages; callers replace their stored
history with the returned list.
"""

from __future__ import annotations

from collections.abc import Sequence

from kosong.message import Message

from kimi_cli.soul.tool_pairing import balanced_cut_indices
from kimi_cli.utils.tokens import count_message_tokens, count_tokens
from kimi_cli.wire.types import ContentPart, TextPart, ThinkPart

_SHRINK_THINK_ELISION_MIN_CHARS = 256
_SHRINK_THINK_STUB = "[thinking-elided: shrink]"


def _elide_thinking_for_shrink(messages: Sequence[Message]) -> list[Message]:
    """Return a copy of *messages* with unencrypted large ``ThinkPart`` blocks elided.

    Keeps a short non-empty ``ThinkPart`` stub so providers that require
    ``reasoning_content`` on assistant tool-call messages still accept the
    history, while preventing a huge reasoning block from forcing
    :func:`shrink_messages_to_budget` to drop the original user prompt or wipe
    tool results.
    """
    out: list[Message] = []
    for msg in messages:
        if msg.role != "assistant":
            out.append(msg)
            continue
        changed = False
        new_content: list[ContentPart] = []
        for part in msg.content:
            if (
                isinstance(part, ThinkPart)
                and part.encrypted is None
                and isinstance(part.think, str)
                and len(part.think) >= _SHRINK_THINK_ELISION_MIN_CHARS
                and part.think != _SHRINK_THINK_STUB
            ):
                new_content.append(ThinkPart(think=_SHRINK_THINK_STUB))
                changed = True
            else:
                new_content.append(part)
        if changed:
            cloned = msg.model_copy(deep=False)
            cloned.content = new_content
            out.append(cloned)
        else:
            out.append(msg)
    return out


def _clip_text_to_tokens(text: str, max_tokens: int, model: str | None) -> str:
    """Return the longest prefix of *text* fitting *max_tokens* (binary search)."""
    if max_tokens <= 0 or not text:
        return ""
    if count_tokens(text, model=model) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(text[:mid], model=model) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip()


def _truncate_messages_to_budget(
    messages: Sequence[Message],
    token_budget: int,
    *,
    model: str | None,
) -> list[Message]:
    """Clip text content of *messages* so the group fits *token_budget*.

    Non-text content (tool calls, reasoning, metadata) is preserved so tool
    pairing stays intact; only visible text is shortened (and later messages
    are truncated first when the group still exceeds the budget).
    """
    budget = max(0, int(token_budget))
    remaining = budget
    results: list[Message] = []
    for message in messages:
        fixed_parts = [
            part for part in message.content if not isinstance(part, TextPart)
        ]
        fixed_tokens = count_message_tokens(
            [message.model_copy(update={"content": fixed_parts})],
            model=model,
        )
        remaining = max(0, remaining - fixed_tokens)
        new_content = []
        text_budget = remaining
        for part in message.content:
            if not isinstance(part, TextPart):
                new_content.append(part)
                continue
            if text_budget <= 0:
                continue
            clipped = _clip_text_to_tokens(part.text, text_budget, model)
            if clipped:
                new_content.append(TextPart(text=clipped))
                text_budget = max(
                    0, text_budget - count_tokens(clipped, model=model)
                )
        remaining = text_budget
        results.append(message.model_copy(update={"content": new_content}))
    return results


def _last_balanced_tail(messages: Sequence[Message]) -> list[Message]:
    """Return the smallest complete tail group that starts at a balanced cut."""
    try:
        cuts = sorted(
            cut for cut in balanced_cut_indices(messages) if 0 <= cut < len(messages)
        )
    except ValueError:
        # Unbalanced history: keep only the newest message.
        return list(messages[-1:]) if messages else []
    if not cuts:
        return list(messages[-1:]) if messages else []
    return list(messages[cuts[-1] :])


def shrink_messages_to_budget(
    messages: Sequence[Message],
    *,
    token_budget: int,
    model: str | None = None,
) -> list[Message]:
    """Deterministically shrink *messages* to at most *token_budget* tokens.

    - The history is returned unchanged when it already fits.
    - Otherwise the oldest middle history is dropped at a **balanced** cut
      (never splitting an assistant tool call from its tool result), keeping
      the newest suffix that fits.
    - The very first message is preserved when it fits alongside that suffix
      (primacy bias, matching compaction's Phase-6 behavior).
    - If even the newest complete tail group exceeds the budget, its visible
      text is clipped (tool calls/results stay paired).
    """
    history = list(messages)
    if not history:
        return []
    budget = max(0, int(token_budget))
    if count_message_tokens(history, model=model) <= budget:
        return history

    # Elide large unencrypted ThinkPart reasoning blocks first before dropping
    # any messages. A single huge reasoning block (e.g. 40K-60K tokens) would
    # otherwise push the newest balanced tail over budget and force dropping
    # history[0] (the original task prompt) and earlier tool results.
    history = _elide_thinking_for_shrink(history)
    if count_message_tokens(history, model=model) <= budget:
        return history

    try:
        cuts = sorted(balanced_cut_indices(history))
    except ValueError:
        cuts = list(range(len(history) + 1))

    first = history[0]
    first_tokens = count_message_tokens([first], model=model)
    for cut in cuts:
        if cut >= len(history):
            continue
        suffix = history[cut:]
        tail_tokens = count_message_tokens(suffix, model=model)
        include_first = cut > 0 and tail_tokens + first_tokens <= budget
        total = tail_tokens + (first_tokens if include_first else 0)
        if total <= budget:
            return ([first] + suffix) if include_first else list(suffix)

    # Even the newest message (balanced tail group) does not fit: clip text.
    tail = _last_balanced_tail(history)
    return _truncate_messages_to_budget(tail, budget, model=model)
