from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, runtime_checkable

import regex as re

import kimi_cli.prompts as prompts
import kosong
from kimi_cli.llm import (
    LLM,
    effective_max_output_tokens,
    with_output_budget_cap,
)
from kimi_cli.session_state import TodoItemState, format_todo_injection
from kimi_cli.soul.compaction_ledger import CompactionLedger, CompactionRecord
from kimi_cli.soul.context_budget import (
    MAX_POLICY_FREE_RATIO,
    MIN_FREE_CONTEXT_RATIO,
    compaction_threshold,
    request_output_budget,
    safety_margin_for_window,
)
from kimi_cli.soul.llm_request_recorder import LLMRequestRecorder
from kimi_cli.soul.message import (
    COMPACTION_SUMMARY_MARKER,
    is_compaction_summary_message,
    is_system_reminder_message,
    system,
)
from kimi_cli.soul.stream_filter import _EmptyPartFilteredChatProvider
from kimi_cli.soul.tool_pairing import (
    balanced_cut_indices,
    message_tool_call_delta,
    nearest_balanced_cut_before,
)
from kimi_cli.soul.working_state import (
    WORKING_STATE_ANCHOR_HEADING,
    validate_compaction_summary,  # noqa: F401 — retained for import compatibility
    validate_compaction_summary_detailed,
)
from kimi_cli.tools.file.output_utils import fold_text_preview
from kimi_cli.utils.logging import logger
from kimi_cli.utils.tokens import (
    count_message_tokens,
    count_tokens,
    estimate_request_overhead,
)
from kimi_cli.wire.types import ContentPart, TextPart, ThinkPart
from kosong.chat_provider import TokenUsage
from kosong.message import Message, ToolCallPart
from kosong.tooling import Tool
from kosong.tooling.empty import EmptyToolset

DEFAULT_SOFT_COMPACTION_RATIO = 0.6
DEFAULT_HARD_SUMMARY_TOKEN_CAP = 25_000
LEGACY_COMPACTION_SYSTEM_PROMPT = "You are a helpful assistant that compacts conversation context."


def _sum_token_usage(
    total: TokenUsage | None, extra: TokenUsage | None
) -> TokenUsage | None:
    """Accumulate provider usage across chunked compaction calls."""
    if extra is None:
        return total
    if total is None:
        return extra.model_copy()
    return TokenUsage(
        input_other=total.input_other + extra.input_other,
        output=total.output + extra.output,
        input_cache_read=total.input_cache_read + extra.input_cache_read,
        input_cache_creation=total.input_cache_creation + extra.input_cache_creation,
        reasoning_tokens=(
            total.reasoning_tokens + extra.reasoning_tokens
            if total.reasoning_tokens is not None and extra.reasoning_tokens is not None
            else None
        ),
    )


def compute_summary_token_cap(
    max_context_size: int,
    *,
    soft_trigger_ratio: float = DEFAULT_SOFT_COMPACTION_RATIO,
    hard_cap: int = DEFAULT_HARD_SUMMARY_TOKEN_CAP,
) -> int:
    """Compute bounded compaction summary token cap: ``min(0.2 * L_soft, 25_000)``."""
    ratio = (
        float(soft_trigger_ratio)
        if isinstance(soft_trigger_ratio, (int, float))
        and not isinstance(soft_trigger_ratio, bool)
        else DEFAULT_SOFT_COMPACTION_RATIO
    )
    cap = (
        int(hard_cap)
        if isinstance(hard_cap, int) and not isinstance(hard_cap, bool)
        else DEFAULT_HARD_SUMMARY_TOKEN_CAP
    )
    if not isinstance(max_context_size, int) or max_context_size <= 0:
        return cap
    l_soft = max(1, int(max_context_size * ratio))
    return max(512, min(int(0.2 * l_soft), cap))


class CompactionInputTooLarge(Exception):
    """The compaction request cannot fit the context window.

    Raised before any LLM call when even the smallest possible chunk (system
    prompt + instruction + one message) would exceed the legal request budget.
    Callers must fall back to deterministic history shrink instead of sending
    an impossible request.
    """


def _flatten_message_parts(
    message: Message,
    index: int,
    *,
    include_extras: bool = True,
    max_tool_text_chars: int = 0,
) -> list[ContentPart]:
    """Flatten one message into the legacy text format used by chunked compaction.

    Tool-call names/arguments are always kept; reasoning and media only when
    ``include_extras`` is true.  Tool result text longer than
    ``max_tool_text_chars`` is replaced with a bounded head+tail preview.
    """
    parts: list[ContentPart] = [
        TextPart(text=f"## Message {index + 1}\nRole: {message.role}\nContent:\n")
    ]
    for part in message.content:
        if isinstance(part, TextPart):
            text = part.text
            if (
                max_tool_text_chars > 0
                and message.role == "tool"
                and len(text) > max_tool_text_chars
            ):
                text = fold_text_preview(text, max_tool_text_chars).text
            parts.append(TextPart(text=text))
        elif include_extras and isinstance(part, ThinkPart):
            if part.think:
                parts.append(TextPart(text=f"[Reasoning]\n{part.think}\n"))
        elif include_extras and getattr(part, "type", None) in (
            "image_url",
            "audio_url",
            "video_url",
        ):
            parts.append(TextPart(text=f"[{getattr(part, 'type', 'media')} omitted]\n"))
    if message.tool_calls:
        for call in message.tool_calls:
            function = getattr(call, "function", None)
            name = getattr(function, "name", "") if function is not None else ""
            arguments = getattr(function, "arguments", "") if function is not None else ""
            parts.append(
                TextPart(text=f"[Tool call] {name}({arguments or ''})\n")
            )
    return parts


def _parts_token_count(
    parts: Sequence[ContentPart], model: str | None = None
) -> int:
    return sum(
        count_tokens(part.text, model=model)
        for part in parts
        if isinstance(part, TextPart) and part.text
    )


def _clip_parts_to_token_budget(
    parts: Sequence[ContentPart],
    max_tokens: int,
    model: str | None = None,
) -> list[ContentPart]:
    """Keep as much text from *parts* as fits *max_tokens* (binary-search cut)."""
    if max_tokens <= 0:
        return []
    remaining = max_tokens
    clipped_parts: list[ContentPart] = []
    for part in parts:
        if not isinstance(part, TextPart) or not part.text:
            continue
        part_tokens = count_tokens(part.text, model=model)
        if part_tokens <= remaining:
            clipped_parts.append(TextPart(text=part.text))
            remaining -= part_tokens
            continue
        lo, hi = 0, len(part.text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if count_tokens(part.text[:mid], model=model) <= remaining:
                lo = mid
            else:
                hi = mid - 1
        clipped = part.text[:lo].rstrip()
        if clipped:
            clipped_parts.append(TextPart(text=clipped))
        break
    return clipped_parts


def _build_chunk_message_parts(
    to_compact: Sequence[Message],
    *,
    max_content_tokens: int,
    model: str | None = None,
) -> list[list[ContentPart]]:
    """Split *to_compact* into contiguous flattened chunks fitting a budget.

    Chunking is only used when a single summarization request of the whole
    region would exceed the context window (typically overflow recovery); the
    legacy flattened transport is intentionally used because a chunk boundary
    would otherwise risk splitting a tool-call/result pair.
    """
    if max_content_tokens <= 0:
        raise CompactionInputTooLarge(
            "context window leaves no room to summarize the compacted region"
        )
    chunks: list[list[ContentPart]] = []
    current: list[ContentPart] = []
    current_tokens = 0
    for index, message in enumerate(to_compact):
        parts = _flatten_message_parts(
            message,
            index,
            include_extras=False,
            max_tool_text_chars=2000,
        )
        cost = _parts_token_count(parts, model)
        if current and current_tokens + cost > max_content_tokens:
            chunks.append(current)
            current = []
            current_tokens = 0
        if cost > max_content_tokens:
            parts = _clip_parts_to_token_budget(parts, max_content_tokens, model)
            cost = _parts_token_count(parts, model)
        current.extend(parts)
        current_tokens += cost
    if current:
        chunks.append(current)
    return chunks


def _visible_summary_parts(
    parts: Sequence[ContentPart], summary_cap: int, *, model: str | None = None
) -> list[ContentPart]:
    """Drop reasoning parts and deterministically bound the visible summary."""
    visible = [part for part in parts if not isinstance(part, ThinkPart)]
    if summary_cap > 0:
        visible = _truncate_summary_parts(visible, summary_cap, model=model)
    return visible


def _has_visible_summary(parts: Sequence[ContentPart]) -> bool:
    return any(
        isinstance(part, TextPart) and bool(part.text.strip()) for part in parts
    )


def estimate_compaction_input_tokens(
    llm: LLM,
    *,
    shadowed_tokens: int,
    compact_message: Message | None,
    aligned: bool,
    instruction_message: Message | None,
    system_prompt: str | None,
    tools: Sequence[Tool],
    aligned_messages: Sequence[Message] | None = None,
) -> int:
    """Estimate the compaction LLM request's input tokens (history + overhead)."""
    try:
        raw_model_name = getattr(llm, "model_name", None)
        model_name = raw_model_name if isinstance(raw_model_name, str) else None
    except Exception:  # noqa: BLE001 — estimation must never break compaction
        model_name = None
    try:
        if aligned:
            if aligned_messages is not None:
                total = count_message_tokens(list(aligned_messages), model=model_name)
            else:
                total = shadowed_tokens
            if instruction_message is not None:
                total += count_message_tokens([instruction_message], model=model_name)
            return total + estimate_request_overhead(
                system_prompt, tools, model=model_name
            )
        if compact_message is not None:
            total = count_message_tokens([compact_message], model=model_name)
        else:
            total = shadowed_tokens
        return total + count_tokens(LEGACY_COMPACTION_SYSTEM_PROMPT, model=model_name)
    except Exception:  # noqa: BLE001 — fall back to the region estimate
        return shadowed_tokens


def compaction_provider_output_cap(
    llm: LLM,
    *,
    summary_cap: int,
    request_input_tokens: int,
    thinking_active: bool,
) -> int | None:
    """Return the output budget to put on the compaction request.

    Thinking models count reasoning against ``max_completion_tokens``; capping the
    request at the (small) visible-summary cap can exhaust the budget mid-reasoning
    and yield an empty response. They instead get whatever still fits after the
    request input, so an overflow-recovery compaction stays legal. Non-thinking
    models get the tighter ``min(summary_cap, available)``; the visible summary is
    bounded post-generation regardless.
    """
    if summary_cap <= 0:
        return None
    window = getattr(llm, "max_context_size", 0)
    if not isinstance(window, int) or window <= 0:
        return None if thinking_active else summary_cap
    try:
        live_cap = effective_max_output_tokens(llm.chat_provider)
    except Exception:  # noqa: BLE001
        live_cap = None
    model_config = getattr(llm, "model_config", None)
    model_cap = getattr(model_config, "max_tokens", None)
    if isinstance(model_cap, bool) or not isinstance(model_cap, int) or model_cap <= 0:
        model_cap = None
    if live_cap is None:
        live_cap = model_cap
    elif model_cap is not None and live_cap > model_cap:
        # The configured top-level max_tokens can exceed the model's advertised
        # maximum output; the provider capability is the real ceiling.
        live_cap = model_cap
    if isinstance(live_cap, bool) or not isinstance(live_cap, int) or live_cap <= 0:
        live_cap = None
    available = request_output_budget(
        window, request_input_tokens, max_tokens=live_cap
    )
    preferred = None if thinking_active else summary_cap
    if available is None:
        # A known window with no legal output headroom means the request
        # itself does not fit (input + margin >= window). Returning a cap here
        # would send an impossible request; the caller must chunk/shrink first.
        return None
    if preferred is None:
        return available
    return min(preferred, available)


def _truncate_summary_parts(
    parts: list[ContentPart],
    max_tokens: int,
    *,
    model: str | None = None,
) -> list[ContentPart]:
    """Deterministically bound compaction summary text parts to *max_tokens*."""
    if max_tokens <= 0:
        return parts
    total = sum(count_tokens(p.text, model=model) for p in parts if isinstance(p, TextPart))
    if total <= max_tokens:
        return parts

    marker = "\n\n[Summary truncated to stay within compaction token budget]"
    marker_tokens = count_tokens(marker, model=model)
    remaining_budget = max(16, max_tokens - marker_tokens)

    bounded: list[ContentPart] = []
    used = 0
    truncated = False
    for part in parts:
        if not isinstance(part, TextPart):
            bounded.append(part)
            continue
        if truncated:
            continue
        part_tokens = count_tokens(part.text, model=model)
        if used + part_tokens <= remaining_budget:
            bounded.append(part)
            used += part_tokens
        else:
            avail_tokens = max(0, remaining_budget - used)
            if avail_tokens > 0 and part.text:
                # Binary-search exact character cut so count_tokens <= avail_tokens
                lo, hi = 0, len(part.text)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if count_tokens(part.text[:mid], model=model) <= avail_tokens:
                        lo = mid
                    else:
                        hi = mid - 1
                clipped = part.text[:lo].rstrip()
                if clipped:
                    bounded.append(TextPart(text=clipped))
            truncated = True
    if truncated:
        bounded.append(TextPart(text=marker))
    return bounded


class CompactMode(str, Enum):
    """High-level compaction style presets."""

    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"
    RETENTIVE = "retentive"
    TECHNICAL = "technical"


_MODE_GUIDANCE: dict[CompactMode, str] = {
    CompactMode.BALANCED: (
        "**Compaction Style Guidance:** Be balanced. Preserve essential context "
        "while condensing redundant information. Keep current task state, errors "
        "and solutions, code state, design decisions, and TODO items."
    ),
    CompactMode.AGGRESSIVE: (
        "**Compaction Style Guidance:** Be aggressive. Prioritize brevity, drop "
        "intermediate attempts, exploratory paths that led nowhere, and low-priority details. "
        "Keep only the essential facts, decisions, and current state."
    ),
    CompactMode.RETENTIVE: (
        "**Compaction Style Guidance:** Be retentive. Preserve more verbatim detail, "
        "especially recent reasoning steps, exact values, file paths, and user "
        "preferences. Do not over-compress."
    ),
    CompactMode.TECHNICAL: (
        "**Compaction Style Guidance:** Focus on technical specifics. Prioritize "
        "code snippets, file paths, error messages, stack traces, architectural "
        "decisions, and current implementation state. Summarize conversational filler."
    ),
}


@dataclass(frozen=True, slots=True)
class CompactionOptions:
    """Per-compaction options that do not override session-level preserve config."""

    avoid_cascade: bool = False
    mode: CompactMode = CompactMode.BALANCED
    todos_max_items: int | None = None
    """Maximum unfinished todos re-injected into the compaction output.
    ``None`` uses :func:`format_todo_injection`'s default (20)."""
    preserve_depth_override: int | None = None
    """Override the preserve depth for this compaction (bypasses adaptive/normal
    depth). None uses the configured depth."""
    max_summary_tokens: int | None = None
    """Upper bound on compaction summary output tokens. When ``None``, defaults
    to ``min(0.2 * L_soft, 25_000)`` derived from ``llm.max_context_size``."""


class SurfaceChangedError(Exception):
    """The conversation surface changed while the compaction LLM call was in flight.

    Raised when the caller mutates ``messages`` (length, last-message text, or
    last-message tool calls) between the pre-call fingerprint snapshot and the
    post-call re-check, so a stale summary is never applied over a changed
    history.
    """


class CompactionShrinkError(Exception):
    """Deprecated: the compaction summary was not smaller than the content it replaced.

    Retained only for backwards compatibility of this module's public names.
    The shrink check (:meth:`SimpleCompaction.compact`) no longer raises: a
    summary that fails to shrink the region is now silently discarded and the
    compaction degrades to a no-op, because compaction is best-effort and a
    "did not help" outcome must never surface as an error to the caller.
    """


class ManualCompactionError(Exception):
    """Classified failure of a user-requested (manual) compaction.

    ``slash.py /compact`` wraps :meth:`KimiSoul.compact_context` and maps the
    codes to user-facing messages: ``changed`` → history changed during
    compaction; ``summary`` → (legacy, never raised any more: a summary that is
    not smaller than the compacted content is silently discarded);
    ``commit``/``persistence`` → compaction did not commit cleanly;
    ``busy`` → compaction already in progress; ``cancelled`` → aborted.
    """

    def __init__(
        self,
        code: Literal["busy", "cancelled", "changed", "summary", "commit", "persistence"],
        message: str | None = None,
    ) -> None:
        super().__init__(message or f"manual compaction failed: {code}")
        self.code = code


@dataclass(frozen=True, slots=True)
class SummarizationInput:
    """KV-cache-aligned input for the compaction LLM call.

    Replays the conversation's real system prompt, tools and the contiguous
    ``to_compact`` region verbatim, appending only the compaction instruction as
    the final user message — so the provider's cacheable request prefix is
    identical to the main loop's up to the compaction point.
    """

    system_prompt: str | None          # None → omit (generic fallback)
    tools: Sequence[Tool]              # real schemas, for prefix alignment
    messages: Sequence[Message]        # the contiguous to_compact region (original messages)
    instruction: Message               # final user message with the compaction prompt


@dataclass(frozen=True, slots=True)
class SurfaceFingerprint:
    """Cheap snapshot of the conversation surface for the stability check."""

    history_len: int
    token_count: int
    last_message_text: str | None     # cheap content fingerprint of last message
    last_message_tool_calls: tuple[tuple[str, str, str], ...] = ()


class CompactionResult(NamedTuple):
    messages: Sequence[Message]
    usage: TokenUsage | None
    compaction_id: str = ""
    """uuid4 hex identifying the compaction transaction (empty for no-op)."""
    shadowed_tokens: int = 0
    """Estimated tokens of the region replaced by the summary."""

    @property
    def estimated_token_count(self) -> int:
        """Estimate the token count of the stored compacted messages.

        Every message is estimated from its text, reasoning and tool-call
        content (all are sent back to the provider).  ``usage.output`` is
        deliberately NOT used for the summary size: provider usage includes
        reasoning tokens for thinking models, while the stored summary contains
        only the visible (ThinkPart-stripped, truncated) text.

        The estimate is intentionally conservative — it will be replaced by the
        real value on the next LLM call.
        """
        return self.estimated_token_count_for_model()

    def estimated_token_count_for_model(self, model: str | None = None) -> int:
        """Model-aware token count estimate of the stored messages.

        Args:
            model: Optional model name for tiktoken-based counting.
        """
        return count_message_tokens(self.messages, model=model)


def estimate_text_tokens(messages: Sequence[Message], model: str | None = None) -> int:
    """Estimate tokens from message content (visible text, reasoning and tool calls).

    Backwards-compatible wrapper around :func:`count_message_tokens`.
    """
    return count_message_tokens(messages, model=model)


def _surface_fingerprint(
    messages: Sequence[Message], *, model: str | None = None
) -> SurfaceFingerprint:
    """Snapshot the conversation surface for the post-call stability check."""
    last = messages[-1] if messages else None
    tool_calls_digest: list[tuple[str, str, str]] = []
    if last is not None:
        for tc in last.tool_calls or ():
            fn = getattr(tc, "function", None)
            tc_id = getattr(tc, "id", "") or ""
            name = getattr(fn, "name", "") or "" if fn is not None else ""
            args = getattr(fn, "arguments", "") or "" if fn is not None else ""
            tool_calls_digest.append(
                (
                    tc_id if isinstance(tc_id, str) else str(tc_id),
                    name if isinstance(name, str) else str(name),
                    args if isinstance(args, str) else str(args),
                )
            )
        for part in last.content:
            if isinstance(part, ToolCallPart):
                pid = getattr(part, "id", None) or ""
                pname = getattr(part, "name", None) or ""
                pargs = getattr(part, "arguments_part", None) or ""
                tool_calls_digest.append(
                    (
                        pid if isinstance(pid, str) else str(pid),
                        pname if isinstance(pname, str) else str(pname),
                        pargs if isinstance(pargs, str) else str(pargs),
                    )
                )
    return SurfaceFingerprint(
        history_len=len(messages),
        token_count=count_message_tokens(messages, model=model),
        last_message_text=last.extract_text(" ") if last is not None else None,
        last_message_tool_calls=tuple(tool_calls_digest),
    )


def _legacy_reconstruct_to_compact(
    messages: Sequence[Message], to_preserve: Sequence[Message]
) -> list[Message]:
    """Reconstruct the compacted region for the legacy flattened path.

    Preserved messages may be non-contiguous (e.g. a preserved first real user
    message at index 1 while a previous compaction summary at index 0 is being
    rewritten), so reconstruction matches each preserved message by object
    identity in order and returns every message whose index is not preserved.
    Falls back to the prefix/suffix split when identities cannot be matched.
    """
    if not messages:
        return []
    if not to_preserve:
        return list(messages)
    preserved_indices: list[int] = []
    search_from = 0
    for kept in to_preserve:
        found: int | None = None
        for i in range(search_from, len(messages)):
            if messages[i] is kept:
                found = i
                break
        if found is None:
            break
        preserved_indices.append(found)
        search_from = found + 1
    if len(preserved_indices) == len(to_preserve):
        preserved_set = set(preserved_indices)
        return [m for i, m in enumerate(messages) if i not in preserved_set]
    n_preserved = len(to_preserve)
    return list(messages[: max(0, len(messages) - n_preserved)])


_COMPACTION_GENERATION_RE = re.compile(
    r"(?:<!--\s*compaction_generation:\s*(\d+)\s*-->|\[compaction #([0-9]+)\])",
    re.IGNORECASE,
)


def _detect_cascade_depth(messages: Sequence[Message]) -> int:
    """Return cumulative compaction cascade depth for *messages*.

    Legacy summary messages (no generation tag) each count as 1. When any
    summary carries a persisted generation ``g`` (``<!-- compaction_generation: g -->``
    or ``[compaction #g]``), returns ``max(summary_message_count, max_generation_seen)``
    so repeated compactions that fold prior summaries into one summary still
    increase the cascade depth monotonically.
    """
    summary_count = 0
    max_generation = 0
    saw_generation = False
    for msg in messages:
        texts = [
            part.text
            for part in msg.content
            if isinstance(part, TextPart) and part.text
        ]
        if not any(COMPACTION_SUMMARY_MARKER in text for text in texts):
            continue
        summary_count += 1
        joined = "\n".join(texts)
        for match in _COMPACTION_GENERATION_RE.finditer(joined):
            raw = match.group(1) or match.group(2)
            try:
                gen = int(raw)
            except (TypeError, ValueError):
                continue
            if gen >= 1:
                saw_generation = True
                if gen > max_generation:
                    max_generation = gen
    if saw_generation:
        return max(summary_count, max_generation)
    return summary_count


def _separate_working_state_anchor(
    summary_parts: list[ContentPart], ws: Any | None
) -> tuple[list[ContentPart], str | None]:
    """Validate LLM summary against working state and split out the anchor.

    Returns ``(llm_summary_parts, anchor_block)`` so the ``## Working State Anchor``
    block can be budgeted and preserved independently of ``summary_parts``
    trimming. Never mutates *summary_parts* in place.
    """
    parts = list(summary_parts)
    summary_text = "\n".join(
        part.text for part in parts if isinstance(part, TextPart)
    )
    anchor_block: str | None = None
    if ws is not None:
        validation = validate_compaction_summary_detailed(summary_text, ws)
        if validation.appended_anchor:
            pos = validation.summary.rfind(WORKING_STATE_ANCHOR_HEADING)
            if pos >= 0:
                anchor_block = validation.summary[pos:].strip()
                # ``summary_parts`` already holds ONLY the LLM summary.
                return parts, (anchor_block or None)

    # Handle an anchor heading already present in the LLM summary text itself
    # (e.g. carried over from a prior summary), so it is not trimmed as prose.
    if WORKING_STATE_ANCHOR_HEADING in summary_text:
        idx = summary_text.rfind(WORKING_STATE_ANCHOR_HEADING)
        before = summary_text[:idx].rstrip()
        candidate = summary_text[idx:].strip()
        non_text = [part for part in parts if not isinstance(part, TextPart)]
        rebuilt: list[ContentPart] = list(non_text)
        if before:
            rebuilt.append(TextPart(text=before))
        if candidate:
            anchor_block = candidate
            parts = rebuilt
    return parts, anchor_block


def should_auto_compact(
    token_count: int,
    max_context_size: int,
    *,
    trigger_ratio: float,
    reserved_context_size: int,
    max_tokens: int | None = None,
    safety_margin_tokens: int | None = None,
    min_free_context_ratio: float = MIN_FREE_CONTEXT_RATIO,
    max_policy_free_ratio: float = MAX_POLICY_FREE_RATIO,
    soft_token_threshold: int | None = 0,
    large_window_cap: int | None = None,
) -> bool:
    """Determine whether auto-compaction should be triggered.

    Equivalent to ``token_count >= compaction_threshold(...)``; see
    :mod:`kimi_cli.soul.context_budget` for the policy. ``soft_token_threshold``
    of ``0`` or ``None`` disables the fixed soft ceiling. ``large_window_cap``
    of ``0`` or ``None`` disables the large-window (> 128K) cap.

    The threshold is ``min(max_context_size * trigger_ratio,
    max_context_size - reserve)``, where ``reserve`` is usage-independent:

    * the request's output budget (capped at a fraction of the window) plus a
      window-scaled safety margin,
    * the configured ``reserved_context_size`` clamped to a fraction of the
      window, and
    * a proportional free-space floor,

    never more than the window. Tool-result growth is *not* part of the
    reserve: it is bounded where it is produced (tool output is truncated to
    what still fits after the reserve) and re-checked at the next step, so the
    reservation cannot shrink as the context fills.
    """
    return token_count >= compaction_threshold(
        max_context_size,
        trigger_ratio=trigger_ratio,
        reserved_context_size=reserved_context_size,
        max_tokens=max_tokens,
        safety_margin_tokens=safety_margin_tokens,
        min_free_context_ratio=min_free_context_ratio,
        max_policy_free_ratio=max_policy_free_ratio,
        soft_token_threshold=soft_token_threshold or 0,
        large_window_cap=large_window_cap,
    )


def adaptive_preserve_depth(
    messages: Sequence[Message],
    *,
    min_preserved: int = 1,
    max_preserved: int = 10,
) -> int:
    """Heuristically determine how many recent turns to preserve verbatim.

    Signals examined (only the most recent turn is inspected for speed):
    - Contains ``error`` / ``exception`` / ``failed``           → +1
    - Tool call with >2 file edits                              → +1
    - Contains :class:`ThinkPart` (reasoning)                   → +1
    - Pure Q&A (no tools)                                       → baseline (no boost)

    The result is clamped to ``[min_preserved, max_preserved]``.
    """
    depth = min_preserved
    if not messages:
        return depth

    # Inspect only the most recent user/assistant turn for speed.
    last_turn: Message | None = None
    for msg in reversed(messages):
        if msg.role in {"user", "assistant"}:
            last_turn = msg
            break

    if last_turn is None:
        return depth

    text = ""
    has_think = False
    for part in last_turn.content:
        if isinstance(part, TextPart):
            text += part.text
        elif isinstance(part, ThinkPart):
            has_think = True

    lowered = text.lower()
    if any(k in lowered for k in ("error", "exception", "failed")):
        depth += 1
    if has_think:
        depth += 1
    # Heuristic for "tool call with >2 file edits" – look for multiple file paths
    # in tool results (common pattern: ``file:`` or ``.py``, ``.md``, etc.).
    file_refs = lowered.count("file:") + lowered.count(".py") + lowered.count(".md")
    if file_refs > 2:
        depth += 1

    return min(max(depth, min_preserved), max_preserved)


@runtime_checkable
class Compaction(Protocol):
    async def compact(
        self,
        messages: Sequence[Message],
        llm: LLM,
        *,
        custom_instruction: str = "",
        options: CompactionOptions | None = None,
    ) -> CompactionResult:
        """
        Compact a sequence of messages into a new sequence of messages.

        Args:
            messages (Sequence[Message]): The messages to compact.
            llm (LLM): The LLM to use for compaction.
            custom_instruction: Optional user instruction to guide compaction focus.

        Returns:
            CompactionResult: The compacted messages and token usage from the compaction LLM call.

        Raises:
            ChatProviderError: When the chat provider returns an error.
        """
        ...


if TYPE_CHECKING:

    def type_check(simple: SimpleCompaction):
        _: Compaction = simple


_DECISION_SECTION_GUIDANCE = (
    "\n\n**Required Summary Sections:**\n"
    "Your summary MUST include these two sections with exact headings. "
    "Every decision and verification claim MUST carry an evidence anchor — "
    "a `path:line` reference, a `cmd -> exit N` result, or an `art_...` / "
    "`turn_id` reference:\n"
    "## Decisions & Conclusions\n"
    "- Decisions already made and their rationale; approaches already "
    "evaluated and rejected (with the rejection reason); assumptions "
    "currently treated as valid. Include evidence anchors such as "
    "`path/to/file.py:42`, `pytest -q -> exit 0`, or `art_...` / `turn_id`.\n"
    "## Verification Status\n"
    "- What has been verified to work (and how it was verified); what "
    "remains unverified. Cite each check as `cmd -> exit N` (with "
    "`path:line` and `art_...` / `turn_id` when available)."
)


class SimpleCompaction:
    def __init__(
        self,
        max_preserved_messages: int = 2,
        *,
        preserve_depth: int | Callable[[Sequence[Message]], int] | None = None,
        decision_section_enabled: bool = False,
        balanced_cuts: bool = True,
    ) -> None:
        self.max_preserved_messages = max_preserved_messages
        self.preserve_depth = preserve_depth
        self.decision_section_enabled = decision_section_enabled
        self.balanced_cuts = balanced_cuts

    def _build_prompt_text(
        self,
        to_compact: Sequence[Message],
        options: CompactionOptions,
        custom_instruction: str,
        *,
        min_cascade_depth: int = 0,
    ) -> tuple[str, int]:
        """Build the compaction instruction text shared by both transports.

        Returns ``(prompt_text, cascade_depth)``. The legacy flattened path
        appends ``prompt_text`` as the final ``TextPart`` of ``compact_message``;
        the KV-aligned path wraps the *same* text in the instruction user
        message — keeping both paths byte-identical is what makes the aligned
        transport a drop-in replacement.
        """
        cascade_depth = max(_detect_cascade_depth(to_compact), max(0, min_cascade_depth))
        if options.avoid_cascade:
            prompt_text = "\n" + prompts.COMPACT
        elif cascade_depth >= 3:
            prompt_text = "\n" + prompts.COMPACT_CASCADE
        else:
            prompt_text = "\n" + prompts.COMPACT

        mode_guidance = _MODE_GUIDANCE.get(options.mode)
        if mode_guidance:
            prompt_text += "\n\n" + mode_guidance

        if self.decision_section_enabled:
            prompt_text += _DECISION_SECTION_GUIDANCE

        if options.max_summary_tokens is not None and options.max_summary_tokens > 0:
            prompt_text += (
                "\n\n**Summary Length Budget:**\n"
                f"Keep your summary concise and strictly within ~{options.max_summary_tokens:,} tokens."
            )

        if custom_instruction:
            prompt_text += (
                "\n\n**User's Custom Compaction Instruction:**\n"
                "Prioritize this user focus over the default priorities and style guidance:\n"
                f"{custom_instruction}"
            )
        return prompt_text, cascade_depth

    def _resolve_preserve_depth(
        self,
        messages: Sequence[Message],
        *,
        preserve_depth_override: int | None = None,
    ) -> int:
        if preserve_depth_override is not None:
            return preserve_depth_override
        if self.preserve_depth is None:
            return self.max_preserved_messages
        if callable(self.preserve_depth):
            return self.preserve_depth(messages)
        return self.preserve_depth

    @staticmethod
    def _discard_summary(
        ledger: CompactionLedger | None,
        compaction_id: str,
        messages: Sequence[Message],
        usage: TokenUsage | None,
        *,
        summary_tokens: int,
        shadowed_tokens: int,
        final_tokens: int,
        reason: str,
    ) -> CompactionResult:
        logger.debug(
            "Compaction summary discarded ({reason}; visible={summary} tokens, "
            "final={final}, shadowed={shadowed}); leaving the context unchanged",
            reason=reason,
            summary=summary_tokens,
            final=final_tokens,
            shadowed=shadowed_tokens,
        )
        if ledger is not None:
            try:
                ledger.record_end(
                    compaction_id,
                    summary_tokens=summary_tokens,
                    shrank=False,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to finalize compaction {cid} in ledger: {err}",
                    cid=compaction_id,
                    err=exc,
                )
        return CompactionResult(
            messages=list(messages),
            usage=usage,
            compaction_id="",
            shadowed_tokens=0,
        )

    async def compact(
        self,
        messages: Sequence[Message],
        llm: LLM,
        *,
        custom_instruction: str = "",
        options: CompactionOptions | None = None,
        recorder: LLMRequestRecorder | None = None,
        todos_loader: Callable[[], Sequence[TodoItemState]] | None = None,
        todos_stack_loader: Callable[[], Sequence[str]] | None = None,
        constraints_loader: Callable[[], str | None] | None = None,
        aligned_system_prompt: str | None = None,
        aligned_tools: Sequence[Tool] | None = None,
        ledger: CompactionLedger | None = None,
        trigger: Literal["auto", "manual", "overflow"] = "auto",
        working_state: Any | None = None,
        working_state_loader: Callable[[], Any] | None = None,
    ) -> CompactionResult:
        """Compact *messages* into a summary + preserved tail.

        When ``aligned_system_prompt`` is provided (and ``prepare``
        built a :class:`SummarizationInput`), the compaction LLM call replays the
        real system prompt / tools / history prefix via ``kosong.generate`` so
        the provider KV cache stays aligned. Otherwise the legacy flattened path
        (``kosong.step`` + ``EmptyToolset``) is used unchanged.

    Every LLM-backed compaction is a transaction — a ``compaction_id``
    is generated up front, a pre-call :class:`SurfaceFingerprint` snapshot is
    taken, and after the call the surface is re-checked (stability). When a
    ``ledger`` is provided the transaction is persisted; ledger I/O failures
    never propagate (they degrade to warnings).

    Shrink is not a hard requirement: when the generated summary is not smaller
    than the shadowed region, the summary is discarded and the compaction
    returns the original *messages* unchanged (an empty ``compaction_id`` and
    ``shadowed_tokens=0`` mark the no-op) instead of raising.
    """
        options = options if options is not None else CompactionOptions()
        compaction_id = uuid.uuid4().hex
        raw_model_name = getattr(llm, "model_name", None)
        model_name = raw_model_name if isinstance(raw_model_name, str) else None

        # Read cumulative compaction depth from the durable ledger before
        # prepare() so COMPACT_CASCADE can still activate when prior summaries
        # were pruned or lacked generation tags. Failure-isolated.
        ledger_depth = 0
        if ledger is not None:
            for method_name in ("max_generation", "completed_count"):
                try:
                    method = getattr(ledger, method_name, None)
                    value = method() if callable(method) else 0
                except Exception as exc:  # noqa: BLE001 — ledger must never break compaction
                    logger.warning(
                        "Failed to read compaction {method} from ledger: {err}",
                        method=method_name,
                        err=exc,
                    )
                    value = 0
                if (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value > ledger_depth
                ):
                    ledger_depth = value

        prepare_kwargs: dict[str, Any] = {
            "custom_instruction": custom_instruction,
            "options": options,
            "aligned_system_prompt": aligned_system_prompt,
            "aligned_tools": aligned_tools,
        }
        if ledger_depth > 0:
            prepare_kwargs["min_cascade_depth"] = ledger_depth
        prepare_result = self.prepare(messages, **prepare_kwargs)
        compact_message = prepare_result.compact_message
        to_preserve = prepare_result.to_preserve
        if compact_message is None:
            # No compaction LLM call — skip the whole transactional envelope.
            return CompactionResult(messages=to_preserve, usage=None)

        if prepare_result.to_compact_indices:
            to_compact = [
                messages[i]
                for i in prepare_result.to_compact_indices
                if 0 <= i < len(messages)
            ]
        else:
            to_compact = _legacy_reconstruct_to_compact(messages, to_preserve)
        shadowed_tokens = count_message_tokens(to_compact, model=model_name)

        # Call kosong.generate/step to get the compacted context with a bounded
        # summary output budget: min(0.2 * L_soft, 25_000) unless explicitly set.
        summary_cap = (
            options.max_summary_tokens
            if options.max_summary_tokens is not None and options.max_summary_tokens > 0
            else compute_summary_token_cap(getattr(llm, "max_context_size", 0))
        )
        if prepare_result.cascade_depth >= 3 and not options.avoid_cascade:
            logger.debug(
                "Compacting context with cascade prompt (depth={depth})...",
                depth=prepare_result.cascade_depth,
            )
        else:
            logger.debug("Compacting context...")

        # Cumulative compaction generation: persisted in the summary header and
        # transaction ledger so folding repeated summaries into one summary still
        # advances cascade depth.
        previous_depth = max(
            _detect_cascade_depth(messages),
            prepare_result.cascade_depth,
            ledger_depth,
        )
        generation = previous_depth + 1

        # Persist the transaction start before the LLM call. The real
        # summary_tokens / shrank are unknown here and finalized by record_end.
        ledger_started = False
        if ledger is not None:
            try:
                if prepare_result.to_compact_indices:
                    shadow_start = prepare_result.to_compact_indices[0]
                elif (
                    messages
                    and to_preserve
                    and len(to_preserve) + len(to_compact) == len(messages)
                    and to_preserve[0] is messages[0]
                ):
                    shadow_start = 1
                else:
                    shadow_start = 0
                # ``shadowed_range`` is a contiguous accounting approximation;
                # when the preserved first real user message sits inside the
                # compacted prefix (e.g. a rewritten summary at index 0 + the
                # preserved user message at index 1) the exact ``to_compact``
                # list is non-contiguous.  ``shadowed_tokens`` is always
                # computed from the actual ``to_compact`` messages.
                ledger.record_start(
                    CompactionRecord(
                        compaction_id=compaction_id,
                        trigger=trigger,
                        started_at=time.time(),
                        shadowed_range=(
                            shadow_start,
                            shadow_start + len(to_compact),
                        ),
                        shadowed_tokens=shadowed_tokens,
                        summary_tokens=0,
                        preserved_tokens=count_message_tokens(to_preserve, model=model_name),
                        shrank=False,
                        generation=generation,
                    )
                )
                ledger_started = True
            except Exception as exc:  # noqa: BLE001 — ledger must never mask compaction
                logger.warning(
                    "Failed to record compaction start for {cid}: {err}",
                    cid=compaction_id,
                    err=exc,
                )

        surface_before = _surface_fingerprint(messages, model=model_name)
        # Filter empty content blocks (empty reasoning/text/tool-call-arg
        # deltas some OpenAI-compatible backends interleave mid-stream) out
        # of the compaction LLM stream before kosong merges it — the same
        # defense as the main agent step (see kimi_cli.soul.stream_filter).
        # Without it, a single empty delta splits the summary into fragments
        # or drops content entirely.
        base_provider = llm.chat_provider
        thinking_active = getattr(base_provider, "thinking_effort", None) not in (None, "off")
        aligned = (
            aligned_system_prompt is not None
            and prepare_result.summarization_input is not None
        )
        instruction_message = (
            prepare_result.summarization_input.instruction
            if prepare_result.summarization_input is not None
            else None
        )
        aligned_messages = (
            list(prepare_result.summarization_input.messages)
            if prepare_result.summarization_input is not None
            else None
        )
        request_input_tokens = estimate_compaction_input_tokens(
            llm,
            shadowed_tokens=shadowed_tokens,
            compact_message=compact_message,
            aligned=aligned,
            instruction_message=instruction_message,
            system_prompt=aligned_system_prompt,
            tools=list(aligned_tools or []),
            aligned_messages=aligned_messages,
        )
        window = getattr(llm, "max_context_size", 0)
        if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
            window = 0
        provider_cap = compaction_provider_output_cap(
            llm,
            summary_cap=summary_cap,
            request_input_tokens=request_input_tokens,
            thinking_active=thinking_active,
        )
        # A known window whose single-request input has no legal output budget
        # must never be sent as-is: fall back to chunked summarization, where
        # every chunk request is guaranteed to fit the window.
        needs_chunking = window > 0 and (provider_cap is None or provider_cap <= 0)

        async def _run_chunked_compaction() -> SimpleNamespace:
            """Summarize *to_compact* in window-sized legacy flattened chunks."""
            model_name = getattr(llm, "model_name", None)
            if not isinstance(model_name, str):
                model_name = None
            prompt_text, _ = self._build_prompt_text(
                to_compact,
                options,
                custom_instruction,
                min_cascade_depth=ledger_depth,
            )
            margin = safety_margin_for_window(window)
            system_tokens = count_tokens(
                LEGACY_COMPACTION_SYSTEM_PROMPT, model=model_name
            )
            prompt_tokens = count_tokens(prompt_text, model=model_name)
            max_content_tokens = (
                window - margin - summary_cap - system_tokens - prompt_tokens
            )
            if max_content_tokens <= 0:
                raise CompactionInputTooLarge(
                    "context window is too small to fit a compaction request"
                )
            chunks = _build_chunk_message_parts(
                to_compact,
                max_content_tokens=max_content_tokens,
                model=model_name,
            )
            combined_parts: list[ContentPart] = []
            total_usage: TokenUsage | None = None
            had_fallback_excerpt = False
            # Leave room for headings and per-chunk truncation markers so the
            # concatenated summaries all survive the final summary_cap check.
            heading_reserve = 48 * max(1, len(chunks))
            per_chunk_cap = max(16, (summary_cap - heading_reserve) // max(1, len(chunks)))
            for chunk_index, chunk_parts in enumerate(chunks):
                chunk_message = Message(
                    role="user", content=[*chunk_parts, TextPart(text=prompt_text)]
                )
                chunk_input_tokens = (
                    count_message_tokens([chunk_message], model=model_name)
                    + system_tokens
                )
                chunk_cap = compaction_provider_output_cap(
                    llm,
                    summary_cap=summary_cap,
                    request_input_tokens=chunk_input_tokens,
                    thinking_active=thinking_active,
                )
                if chunk_cap is None or chunk_cap <= 0:
                    raise CompactionInputTooLarge(
                        "a compaction chunk does not fit the context window"
                    )
                chunk_provider = with_output_budget_cap(base_provider, chunk_cap)
                chunk_filtered = _EmptyPartFilteredChatProvider(chunk_provider)
                toolset = EmptyToolset()
                if recorder is not None:
                    recorder.record(
                        llm.chat_provider,
                        LEGACY_COMPACTION_SYSTEM_PROMPT,
                        toolset.tools,
                        [chunk_message],
                        kind="compaction",
                        dropped_count=len(messages) - len(to_preserve),
                    )
                chunk_result = await kosong.step(
                    chat_provider=chunk_filtered,
                    system_prompt=LEGACY_COMPACTION_SYSTEM_PROMPT,
                    toolset=toolset,
                    history=[chunk_message],
                )
                if chunk_result.usage:
                    logger.debug(
                        "Compaction chunk {index}/{total} used {input} input tokens "
                        "and {output} output tokens",
                        index=chunk_index + 1,
                        total=len(chunks),
                        input=chunk_result.usage.input,
                        output=chunk_result.usage.output,
                    )
                    total_usage = _sum_token_usage(total_usage, chunk_result.usage)
                visible_chunk = [
                    part
                    for part in chunk_result.message.content
                    if isinstance(part, TextPart) and part.text.strip()
                ]
                if visible_chunk:
                    visible_chunk = _truncate_summary_parts(
                        visible_chunk, per_chunk_cap, model=model_name
                    )
                    if combined_parts:
                        combined_parts.append(
                            TextPart(
                                text=(
                                    f"\n\n## Summary part {chunk_index + 1}"
                                    f"/{len(chunks)}\n"
                                )
                            )
                        )
                    combined_parts.extend(visible_chunk)
                else:
                    # Never silently drop an entire chunk of conversation
                    # history when the model returns empty visible text (e.g.
                    # exhausted output budget on reasoning or emitted a tool
                    # call). Fall back to a bounded raw excerpt.
                    had_fallback_excerpt = True
                    logger.warning(
                        "Compaction chunk {index}/{total} produced empty visible "
                        "text; inserting bounded fallback excerpt",
                        index=chunk_index + 1,
                        total=len(chunks),
                    )
                    fallback_parts = _clip_parts_to_token_budget(
                        chunk_parts, max(16, per_chunk_cap), model=model_name
                    )
                    if fallback_parts:
                        if combined_parts:
                            combined_parts.append(
                                TextPart(
                                    text=(
                                        f"\n\n## Summary part {chunk_index + 1}"
                                        f"/{len(chunks)} (fallback excerpt)\n"
                                    )
                                )
                            )
                        else:
                            combined_parts.append(
                                TextPart(
                                    text=(
                                        f"## Summary part {chunk_index + 1}"
                                        f"/{len(chunks)} (fallback excerpt)\n"
                                    )
                                )
                            )
                        combined_parts.extend(fallback_parts)

            output_parts: list[ContentPart] = combined_parts
            # Phase 2 (Reduce): merge and deduplicate partial summaries when they
            # fit comfortably in the window. Raw fallback excerpts are kept verbatim
            # (never routed through another lossy LLM pass that could drop them).
            if len(chunks) >= 2 and combined_parts and had_fallback_excerpt:
                logger.debug(
                    "Skipping compaction Reduce pass because raw fallback excerpts "
                    "must be preserved verbatim"
                )
            if (
                len(chunks) >= 2
                and combined_parts
                and not had_fallback_excerpt
                and summary_cap > 0
            ):
                reduce_prompt = (
                    "\n\n**Two-Phase Reduce (Merge + Deduplicate Partial Summaries):**\n"
                    "The sections above are sequential partial summaries of ONE conversation "
                    "(part 1 is earliest, later parts are more recent). Merge overlapping "
                    "facts across all parts into one coherent, deduplicated summary. Resolve "
                    "superseded states using the latest verified evidence: when an error, "
                    "failure, or open issue in an earlier part was fixed or completed in a "
                    "later part, record the final working state and verified result rather "
                    "than repeating the stale failure as still open. Preserve every "
                    "non-redundant fact, exact file path with line numbers, exact verified "
                    "commands with exit statuses, and any still-unresolved verbatim error "
                    "messages.\n\n"
                    + prompts.COMPACT_CASCADE
                )
                reduce_mode_guidance = _MODE_GUIDANCE.get(options.mode)
                if reduce_mode_guidance:
                    reduce_prompt += "\n\n" + reduce_mode_guidance
                if options.max_summary_tokens is not None and options.max_summary_tokens > 0:
                    reduce_prompt += (
                        "\n\n**Summary Length Budget:**\n"
                        "Keep your summary concise and strictly within "
                        f"~{options.max_summary_tokens:,} tokens."
                    )
                if custom_instruction:
                    reduce_prompt += (
                        "\n\n**User's Custom Compaction Instruction:**\n"
                        "Prioritize this user focus over the default priorities and style guidance:\n"
                        f"{custom_instruction}"
                    )
                reduce_message = Message(
                    role="user",
                    content=[*combined_parts, TextPart(text=reduce_prompt)],
                )
                reduce_input_tokens = (
                    count_message_tokens([reduce_message], model=model_name)
                    + system_tokens
                )
                reduce_cap = compaction_provider_output_cap(
                    llm,
                    summary_cap=summary_cap,
                    request_input_tokens=reduce_input_tokens,
                    thinking_active=thinking_active,
                )
                if (
                    window > 0
                    and reduce_input_tokens + margin + summary_cap < window
                    and reduce_cap is not None
                    and reduce_cap > 0
                ):
                    try:
                        reduce_provider = with_output_budget_cap(
                            base_provider, reduce_cap
                        )
                        reduce_filtered = _EmptyPartFilteredChatProvider(
                            reduce_provider
                        )
                        reduce_toolset = EmptyToolset()
                        if recorder is not None:
                            recorder.record(
                                llm.chat_provider,
                                LEGACY_COMPACTION_SYSTEM_PROMPT,
                                reduce_toolset.tools,
                                [reduce_message],
                                kind="compaction",
                                dropped_count=len(messages) - len(to_preserve),
                            )
                        reduce_result = await kosong.step(
                            chat_provider=reduce_filtered,
                            system_prompt=LEGACY_COMPACTION_SYSTEM_PROMPT,
                            toolset=reduce_toolset,
                            history=[reduce_message],
                        )
                        if reduce_result.usage:
                            total_usage = _sum_token_usage(
                                total_usage, reduce_result.usage
                            )
                        reduced_visible = [
                            part
                            for part in reduce_result.message.content
                            if isinstance(part, TextPart) and part.text.strip()
                        ]
                        if reduced_visible:
                            output_parts = _truncate_summary_parts(
                                reduced_visible, summary_cap, model=model_name
                            )
                        else:
                            logger.warning(
                                "Compaction Reduce pass returned empty visible text; "
                                "falling back to ordered concatenated chunk summaries"
                            )
                    except Exception as exc:  # noqa: BLE001 — Reduce is best-effort
                        logger.warning(
                            "Compaction Reduce pass failed ({err}); falling back to "
                            "ordered concatenated chunk summaries",
                            err=exc,
                        )
                else:
                    logger.debug(
                        "Skipping compaction Reduce pass: input={input} + margin={margin} "
                        "+ summary_cap={cap} does not fit window={window} "
                        "(reduce_cap={reduce_cap})",
                        input=reduce_input_tokens,
                        margin=margin,
                        cap=summary_cap,
                        window=window,
                        reduce_cap=reduce_cap,
                    )
            return SimpleNamespace(
                message=Message(role="assistant", content=output_parts),
                usage=total_usage,
            )

        if (
            not needs_chunking
            and provider_cap is not None
            and callable(getattr(base_provider, "with_generation_kwargs", None))
        ):
            try:
                # Tighten every output-budget alias the provider stores (only the
                # active key is normally present) and preserve loop detection on the
                # copy.
                base_provider = with_output_budget_cap(base_provider, provider_cap)
            except Exception:  # noqa: BLE001 — fallback to post-generation cap
                base_provider = llm.chat_provider
        filtered_provider = _EmptyPartFilteredChatProvider(base_provider)
        try:
            if needs_chunking:
                result = await _run_chunked_compaction()
            elif (
                aligned_system_prompt is not None
                and prepare_result.summarization_input is not None
            ):
                # KV-cache-aligned path: replay system + tools + region verbatim
                # and append only the instruction (generate, not step — the
                # instruction forbids tool calls and nothing is dispatched).
                summarization_input = prepare_result.summarization_input
                instruction = summarization_input.instruction
                tools_list = list(aligned_tools or [])
                extra_instruction_parts: list[ContentPart] = []
                if tools_list:
                    extra_instruction_parts.append(
                        TextPart(
                            text=(
                                "\n\n**Output Constraint:**\n"
                                "Do NOT call any tools. Respond with plain text summary output only."
                            )
                        )
                    )
                if prepare_result.preserved_first_user:
                    extra_instruction_parts.append(
                        TextPart(
                            text=(
                                "\n\nNote: The initial user goal message is preserved verbatim "
                                "separately; reference its constraints briefly without restating "
                                "it verbatim."
                            )
                        )
                    )
                if extra_instruction_parts:
                    instruction = Message(
                        role=instruction.role,
                        content=[*instruction.content, *extra_instruction_parts],
                    )
                history: list[Message] = [
                    *summarization_input.messages,
                    instruction,
                ]
                if recorder is not None:
                    recorder.record(
                        llm.chat_provider,
                        aligned_system_prompt,
                        tools_list,
                        history,
                        kind="compaction",
                        dropped_count=len(messages) - len(to_preserve),
                    )
                result = await kosong.generate(
                    chat_provider=filtered_provider,
                    system_prompt=aligned_system_prompt,
                    tools=tools_list,
                    history=history,
                )
            else:
                # Legacy flattened path (kept for tests/back-compat).
                system_prompt = LEGACY_COMPACTION_SYSTEM_PROMPT
                toolset = EmptyToolset()
                if recorder is not None:
                    recorder.record(
                        llm.chat_provider,
                        system_prompt,
                        toolset.tools,
                        [compact_message],
                        kind="compaction",
                        dropped_count=len(messages) - len(to_preserve),
                    )
                result = await kosong.step(
                    chat_provider=filtered_provider,
                    system_prompt=system_prompt,
                    toolset=toolset,
                    history=[compact_message],
                )
            if result.usage:
                logger.debug(
                    "Compaction used {input} input tokens and {output} output tokens",
                    input=result.usage.input,
                    output=result.usage.output,
                )

            # Stability check: the caller must not have
            # mutated the conversation while the summary was being generated.
            # history_len, last_message_text and last_message_tool_calls are the
            # authoritative signals; token_count is compared too but never raises
            # on its own (it is noisy under concurrent edits) — logged only.
            surface_after = _surface_fingerprint(messages, model=model_name)
            if (
                surface_after.history_len != surface_before.history_len
                or surface_after.last_message_text != surface_before.last_message_text
                or surface_after.last_message_tool_calls
                != surface_before.last_message_tool_calls
            ):
                raise SurfaceChangedError("conversation changed during compaction")
            if surface_after.token_count != surface_before.token_count:
                logger.debug(
                    "Compaction surface token count drifted ({before} -> {after}); "
                    "history length and tail unchanged",
                    before=surface_before.token_count,
                    after=surface_after.token_count,
                )

            # Visible summary only: ThinkParts are stripped before the summary is
            # stored, and provider usage.output INCLUDES reasoning tokens for
            # thinking models.  The shrink check and the size accounting must use
            # the visible text that actually enters the context, otherwise a
            # verbose reasoning block would discard a perfectly small summary.
            summary_parts: list[ContentPart] = _visible_summary_parts(
                result.message.content, summary_cap, model=model_name
            )
            # Evidence-linked summary validation.  Deterministic,
            # zero extra LLM calls, failure-isolated; if the summary omitted
            # changed files / latest check status / acceptance criteria from the
            # structured working state, a `## Working State Anchor` block is
            # separated from the LLM ``summary_parts`` so budget trimming can
            # account for it independently instead of cutting it off the tail.
            anchor_block: str | None = None
            try:
                ws = working_state
                if ws is None and working_state_loader is not None:
                    ws = working_state_loader()
                summary_parts, anchor_block = _separate_working_state_anchor(
                    summary_parts, ws
                )
            except Exception as exc:  # noqa: BLE001 — never break compaction
                logger.warning(
                    "Compaction summary working-state validation failed: {err}",
                    err=exc,
                )
                anchor_block = None
            summary_tokens = count_message_tokens(
                [Message(role="assistant", content=summary_parts)], model=model_name
            )
            if not _has_visible_summary(summary_parts) or summary_tokens <= 0:
                return self._discard_summary(
                    ledger,
                    compaction_id,
                    messages,
                    result.usage,
                    summary_tokens=summary_tokens,
                    shadowed_tokens=shadowed_tokens,
                    final_tokens=0,
                    reason="empty visible summary",
                )

            base_header = system(
                "Previous context has been compacted. Here is the compaction output:"
            )
            base_header_text = (
                base_header.text
                if isinstance(base_header, TextPart)
                else (
                    "<system>Previous context has been compacted. "
                    "Here is the compaction output:</system>"
                )
            )
            header_part = TextPart(
                text=f"{base_header_text}\n<!-- compaction_generation: {generation} -->"
            )
            header_tokens = count_message_tokens(
                [Message(role="assistant", content=[header_part])], model=model_name
            )

            # Live working-state constraint ledger re-injection (plain TextPart,
            # NEVER <system-reminder>, so strip_system_reminders cannot drop it).
            constraints_block: str | None = None
            if constraints_loader is not None:
                try:
                    constraints_block = constraints_loader()
                except Exception:  # noqa: BLE001 — failure-isolated
                    constraints_block = None
            constraint_tokens = (
                count_tokens("\n\n" + constraints_block, model=model_name)
                if constraints_block
                else 0
            )

            # Hermes-style re-injection: deterministically append the active
            # (unfinished) todo list so the plan survives context compression.
            # Failure-isolated — a broken loader must never break compaction.
            injection: str | None = None
            if todos_loader is not None:
                try:
                    stack = (
                        todos_stack_loader() if todos_stack_loader is not None else None
                    )
                    injection = format_todo_injection(
                        todos_loader(),
                        max_items=options.todos_max_items or 20,
                        stack=stack,
                    )
                except Exception:
                    injection = None
            todo_tokens = (
                count_tokens("\n\n" + injection, model=model_name) if injection else 0
            )

            anchor_tokens = (
                count_tokens("\n\n" + anchor_block, model=model_name)
                if anchor_block
                else 0
            )
            total_tokens = (
                summary_tokens
                + header_tokens
                + constraint_tokens
                + anchor_tokens
                + todo_tokens
            )
            if summary_tokens >= shadowed_tokens:
                return self._discard_summary(
                    ledger,
                    compaction_id,
                    messages,
                    result.usage,
                    summary_tokens=summary_tokens,
                    shadowed_tokens=shadowed_tokens,
                    final_tokens=total_tokens,
                    reason="visible summary is not smaller than the shadowed region",
                )

            # Priority when space is tight:
            # constraints + Working State Anchor > summary (trimmed) > todos.
            # Small compactions (< 64 shadowed tokens) keep the old behavior.
            if shadowed_tokens >= 64:
                if total_tokens >= shadowed_tokens and todo_tokens:
                    logger.warning(
                        "Omitted compaction todo injection: it would grow the "
                        "compacted context ({todo} todo tokens, {shadowed} shadowed)",
                        todo=todo_tokens,
                        shadowed=shadowed_tokens,
                    )
                    injection = None
                    total_tokens -= todo_tokens
                    todo_tokens = 0
                if total_tokens >= shadowed_tokens:
                    room = (
                        shadowed_tokens
                        - header_tokens
                        - constraint_tokens
                        - anchor_tokens
                        - 16
                    )
                    if room <= 0 and anchor_block:
                        # Last resort: only when the anchor cannot fit alongside
                        # header + constraints + summary reserve, try shrinking
                        # the anchor, then dropping it before discarding summary.
                        anchor_total_budget = (
                            shadowed_tokens - header_tokens - constraint_tokens - 16
                        )
                        max_anchor_budget = anchor_total_budget - 32
                        shrunk_anchor: str | None = None
                        if max_anchor_budget >= 16:
                            clipped = _clip_parts_to_token_budget(
                                [TextPart(text=anchor_block)],
                                max_anchor_budget,
                                model=model_name,
                            )
                            candidate = "".join(
                                p.text for p in clipped if isinstance(p, TextPart)
                            ).strip()
                            if WORKING_STATE_ANCHOR_HEADING in candidate:
                                cand_tokens = count_tokens(
                                    "\n\n" + candidate, model=model_name
                                )
                                cand_room = (
                                    shadowed_tokens
                                    - header_tokens
                                    - constraint_tokens
                                    - cand_tokens
                                    - 16
                                )
                                if cand_room > 0:
                                    shrunk_anchor = candidate
                        if shrunk_anchor is not None:
                            anchor_block = shrunk_anchor
                            anchor_tokens = count_tokens(
                                "\n\n" + anchor_block, model=model_name
                            )
                        else:
                            anchor_block = None
                            anchor_tokens = 0
                        room = (
                            shadowed_tokens
                            - header_tokens
                            - constraint_tokens
                            - anchor_tokens
                            - 16
                        )
                    if room <= 0:
                        return self._discard_summary(
                            ledger,
                            compaction_id,
                            messages,
                            result.usage,
                            summary_tokens=summary_tokens,
                            shadowed_tokens=shadowed_tokens,
                            final_tokens=total_tokens,
                            reason="constraints do not fit in the shadowed region",
                        )
                    trimmed = _truncate_summary_parts(
                        list(summary_parts), room, model=model_name
                    )
                    if not _has_visible_summary(trimmed):
                        return self._discard_summary(
                            ledger,
                            compaction_id,
                            messages,
                            result.usage,
                            summary_tokens=summary_tokens,
                            shadowed_tokens=shadowed_tokens,
                            final_tokens=total_tokens,
                            reason="summary could not be trimmed to keep constraints and anchor",
                        )
                    summary_parts = trimmed
                    summary_tokens = count_message_tokens(
                        [Message(role="assistant", content=summary_parts)],
                        model=model_name,
                    )
                    total_tokens = (
                        summary_tokens
                        + header_tokens
                        + constraint_tokens
                        + anchor_tokens
                        + todo_tokens
                    )
                if total_tokens >= shadowed_tokens:
                    return self._discard_summary(
                        ledger,
                        compaction_id,
                        messages,
                        result.usage,
                        summary_tokens=summary_tokens,
                        shadowed_tokens=shadowed_tokens,
                        final_tokens=total_tokens,
                        reason="summary plus injected context did not shrink the region",
                    )

            content: list[ContentPart] = [header_part]
            content.extend(summary_parts)
            if anchor_block:
                content.append(TextPart(text="\n\n" + anchor_block))
            if constraints_block:
                content.append(TextPart(text="\n\n" + constraints_block))
            if injection:
                content.append(TextPart(text="\n\n" + injection))
            final_message = Message(role="user", content=content)
            final_tokens = count_message_tokens([final_message], model=model_name)
            if shadowed_tokens >= 64 and final_tokens >= shadowed_tokens:
                return self._discard_summary(
                    ledger,
                    compaction_id,
                    messages,
                    result.usage,
                    summary_tokens=summary_tokens,
                    shadowed_tokens=shadowed_tokens,
                    final_tokens=final_tokens,
                    reason="summary plus injected context did not shrink the region",
                )
            compacted_messages: list[Message] = [final_message]
            compacted_messages.extend(to_preserve)

            if ledger is not None:
                try:
                    ledger.record_end(
                        compaction_id,
                        summary_tokens=summary_tokens,
                        shrank=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to finalize compaction {cid} in ledger: {err}",
                        cid=compaction_id,
                        err=exc,
                    )
            return CompactionResult(
                messages=compacted_messages,
                usage=result.usage,
                compaction_id=compaction_id,
                shadowed_tokens=shadowed_tokens,
            )
        except BaseException as exc:
            if ledger is not None and ledger_started:
                try:
                    ledger.record_end(
                        compaction_id, error=str(exc) or type(exc).__name__
                    )
                except Exception as ledger_exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to record compaction failure {cid} in ledger: {err}",
                        cid=compaction_id,
                        err=ledger_exc,
                    )
            raise

    class PrepareResult(NamedTuple):
        compact_message: Message | None
        to_preserve: Sequence[Message]
        cascade_depth: int = 0
        summarization_input: SummarizationInput | None = None
        to_compact_indices: tuple[int, ...] = ()
        preserved_first_user: bool = False

    def prepare(
        self,
        messages: Sequence[Message],
        *,
        custom_instruction: str = "",
        options: CompactionOptions | None = None,
        aligned_system_prompt: str | None = None,
        aligned_tools: Sequence[Tool] | None = None,
        min_cascade_depth: int = 0,
    ) -> PrepareResult:
        """Prepare a compaction: split the history into a compacted region and a
        preserved tail, and build the legacy flattened ``compact_message``.

        When ``aligned_system_prompt`` is provided and there is a non-empty
        ``to_compact`` region, also build a :class:`SummarizationInput` carrying
        the original region messages plus an instruction user message whose text
        is byte-identical to the legacy ``compact_message`` tail — the KV-aligned
        transport replays this prefix verbatim.
        """
        options = options if options is not None else CompactionOptions()
        preserve_depth = self._resolve_preserve_depth(
            messages, preserve_depth_override=options.preserve_depth_override
        )
        if not messages or preserve_depth <= 0:
            return self.PrepareResult(compact_message=None, to_preserve=messages)

        history = list(messages)
        preserve_start_index = len(history)
        n_preserved = 0
        for index in range(len(history) - 1, -1, -1):
            if history[index].role in {"user", "assistant"}:
                n_preserved += 1
                if n_preserved == preserve_depth:
                    preserve_start_index = index
                    break

        if n_preserved < preserve_depth:
            return self.PrepareResult(compact_message=None, to_preserve=messages)

        # Balanced tool-pairing cuts: snap the boundary left to the nearest
        # balanced cut so the preserved tail never starts mid call/result pair.
        if self.balanced_cuts:
            try:
                preserve_start_index = nearest_balanced_cut_before(
                    history, preserve_start_index
                )
            except ValueError as exc:
                logger.warning(
                    "Unbalanced tool history during compaction prepare ({err}); "
                    "falling back to raw cut index {idx}",
                    err=exc,
                    idx=preserve_start_index,
                )

        # When the only candidate is the very first message, primacy
        # preservation leaves nothing to compact (also tolerates corrupt/
        # orphan-first histories without summarizing a lone tool result).
        if preserve_start_index <= 1:
            return self.PrepareResult(compact_message=None, to_preserve=list(messages))

        # First-message preservation by index (structural equality can collide
        # on duplicate content). A summary at history[0] is rewritten into the
        # new summary; the first real user message is preserved instead.
        first = history[0]
        first_user_index: int | None = None
        if not is_compaction_summary_message(first):
            if first.role != "tool" and message_tool_call_delta(first) == 0:
                first_user_index = 0
        else:
            for i in range(1, preserve_start_index):
                msg = history[i]
                if is_compaction_summary_message(msg):
                    continue
                if msg.role == "user" and not is_system_reminder_message(msg):
                    first_user_index = i
                    break

        preserved_first_user = False
        if first_user_index is not None and first_user_index < preserve_start_index:
            preserved_first_user = (
                history[first_user_index].role == "user"
                and not is_compaction_summary_message(history[first_user_index])
                and not is_system_reminder_message(history[first_user_index])
            )
            to_preserve = [history[first_user_index], *history[preserve_start_index:]]
            to_compact_indices = tuple(
                i for i in range(preserve_start_index) if i != first_user_index
            )
            to_compact = [history[i] for i in to_compact_indices]
        else:
            # No preservable first message: compact the prefix as-is, or snap a
            # tool-call-bearing first message onto a balanced cut.
            if self.balanced_cuts:
                if first.role == "tool" or message_tool_call_delta(first) != 0:
                    try:
                        if preserve_start_index not in balanced_cut_indices(history):
                            preserve_start_index = nearest_balanced_cut_before(
                                history, preserve_start_index
                            )
                    except ValueError:
                        pass
            to_compact_indices = tuple(range(preserve_start_index))
            to_compact = [history[i] for i in to_compact_indices]
            to_preserve = list(history[preserve_start_index:])

        if not to_compact:
            # Let's hope this won't exceed the context size limit
            return self.PrepareResult(compact_message=None, to_preserve=to_preserve)

        # Create input message for compaction
        compact_message = Message(role="user", content=[])
        for i, msg in enumerate(to_compact):
            compact_message.content.extend(
                _flatten_message_parts(
                    msg,
                    i,
                    include_extras=False,
                    max_tool_text_chars=2000,
                )
            )
        prompt_text, cascade_depth = self._build_prompt_text(
            to_compact,
            options,
            custom_instruction,
            min_cascade_depth=min_cascade_depth,
        )
        compact_message.content.append(TextPart(text=prompt_text))

        # KV-cache-aligned input. The instruction message reuses the
        # exact ``prompt_text`` appended to ``compact_message`` so both transports
        # produce identical instruction text.
        summarization_input: SummarizationInput | None = None
        if aligned_system_prompt is not None:
            # Replay the *real contiguous request prefix* (including the preserved
            # first real user message and any previous summary) so the provider's
            # cached prefix matches the main loop.  The preserved first message
            # is intentionally still part of the replayed prefix.
            aligned_history = (
                history[:preserve_start_index] if preserve_start_index > 0 else to_compact
            )
            summarization_input = SummarizationInput(
                system_prompt=aligned_system_prompt,
                tools=tuple(aligned_tools or ()),
                messages=tuple(aligned_history),
                instruction=Message(role="user", content=[TextPart(text=prompt_text)]),
            )
        return self.PrepareResult(
            compact_message=compact_message,
            to_preserve=to_preserve,
            cascade_depth=cascade_depth,
            summarization_input=summarization_input,
            to_compact_indices=to_compact_indices,
            preserved_first_user=preserved_first_user,
        )
