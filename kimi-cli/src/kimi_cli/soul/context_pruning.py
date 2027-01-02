from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson
import regex as re
import xxhash
from rapidfuzz import fuzz

from kosong.message import Message

from kimi_cli.notifications.llm import is_notification_message
from kimi_cli.soul.message import (
    coalesce_tool_metadata,
    is_system_reminder_message,
)
from kimi_cli.tools.file.micro_compress import (
    MicroCompressConfig,
    compress as _mc_compress,
    looks_like_readfile_output,
)
from kimi_cli.utils.tokens import count_message_tokens, count_tokens
from kimi_cli.wire.types import ContentPart, TextPart, ThinkPart


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


def _join_text_parts(parts: Sequence[Any]) -> str:
    """Concatenate the ``TextPart`` texts of *parts* with minimal copying.

    ``"".join(...)`` always materialises a fresh string, which duplicates the
    (often multi-KB) tool output that an elision record keeps alive for the rest
    of the pass.  The overwhelmingly common single-part case therefore returns
    that exact ``str`` object — the record *shares* the message's string instead
    of copying it.  Multi-part content is joined once, linearly (never the
    quadratic ``+=`` loop this replaced on the record-building sites; the
    read-only detectors keep the in-place ``+=`` loop because CPython resizes
    that buffer in place, which is faster than a fresh join).
    """
    texts: list[str] = []
    for part in parts:
        if isinstance(part, TextPart):
            texts.append(part.text)
    if not texts:
        return ""
    if len(texts) == 1:
        return texts[0]
    if len(texts) == 2:
        return texts[0] + texts[1]
    return "".join(texts)


# ---------------------------------------------------------------------------
# Tier B elision stub preview (D-02)
# ---------------------------------------------------------------------------

_ELISION_PREVIEW_MAX_CHARS = 640
_ELISION_ERROR_LINE_MAX_CHARS = 240
_ELISION_MAX_ERROR_LINES = 6
_MIN_ELISION_ORIGINAL_CHARS = 300
"""Below this, the mandatory stub header/footer cannot be smaller than the original."""
_MIN_THINK_ELISION_CHARS = 256
"""Minimum length of an unencrypted ThinkPart before it is eligible for elision."""
_THINK_ELISION_MARKER = "[thinking-elided:"
"""Prefix of elided ThinkPart stubs (also guarantees idempotency)."""
_MIN_NEAR_DUP_CHARS = 1024
"""Minimum character length for a tool blob to be considered near-duplicate."""
_NEAR_DUP_RATIO_THRESHOLD = 85.0
"""rapidfuzz ``fuzz.ratio`` percentage threshold for near-duplicate blobs."""
_ELISION_ERROR_MARKERS = (
    "error",
    "exception",
    "failed",
    "failure",
    "traceback",
    "assert",
    "fatal",
    "panic",
    "segmentation fault",
)
_EXIT_CODE_RE = re.compile(r"exit code [1-9]", re.IGNORECASE)


def _clip_elision_line(line: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(line) <= limit:
        return line
    if limit == 1:
        return "…"
    return line[: limit - 1] + "…"


def _is_error_like_line(line: str) -> bool:
    lower = line.lower()
    if any(marker in lower for marker in _ELISION_ERROR_MARKERS):
        return True
    return bool(_EXIT_CODE_RE.search(line))


def _slice_head_tail_preview(text: str, budget: int) -> tuple[str, str]:
    """Split *budget* chars roughly 50/50 into head and tail slices.

    Cuts are nudged to nearby newline boundaries when one exists close to the
    split point so a preview rarely starts or ends mid-line.
    """
    if budget <= 0 or not text:
        return "", ""
    head_budget = budget // 2
    tail_budget = budget - head_budget
    head = text[:head_budget] if head_budget > 0 else ""
    if head_budget > 1:
        newline = head.rfind("\n")
        if newline >= max(1, head_budget // 2):
            head = head[:newline]
    tail = text[-tail_budget:] if tail_budget > 0 else ""
    if tail_budget > 1:
        newline = tail.find("\n")
        if 0 <= newline <= tail_budget // 2:
            tail = tail[newline + 1 :]
    return head, tail


def _build_elision_preview(
    original_text: str,
    max_chars: int = _ELISION_PREVIEW_MAX_CHARS,
) -> str:
    """Build a bounded preview biased toward error lines, then head/tail text."""
    if max_chars <= 0:
        return ""
    safe = original_text.replace("</system>", "</system >")
    if len(safe) <= max_chars:
        return safe
    if max_chars < 32:
        return _clip_elision_line(safe, max_chars)

    lines = safe.splitlines()
    error_lines: list[str] = []
    seen: set[str] = set()

    def _add_error_line(raw: str) -> None:
        clipped = _clip_elision_line(raw.strip(), _ELISION_ERROR_LINE_MAX_CHARS)
        if not clipped or clipped in seen:
            return
        seen.add(clipped)
        error_lines.append(clipped)

    # Error bias: a tool result carrying a ``<system>ERROR:`` metadata marker
    # keeps its first two lines verbatim before generic extraction.
    if safe.startswith("<system>ERROR:"):
        for raw in lines[:2]:
            _add_error_line(raw)

    if len(error_lines) < _ELISION_MAX_ERROR_LINES:
        for raw in lines:
            if len(error_lines) >= _ELISION_MAX_ERROR_LINES:
                break
            stripped = raw.strip()
            if not stripped:
                continue
            if _is_error_like_line(stripped):
                _add_error_line(stripped)

    # Cap the error section to roughly half the budget so head/tail evidence
    # plus the omitted-count marker still fit.
    error_budget = max(16, max_chars // 2)
    selected_errors: list[str] = []
    used = 0
    for line in error_lines:
        needed = len(line) + (1 if selected_errors else 0)
        if used + needed > error_budget:
            if not selected_errors:
                clipped = _clip_elision_line(line, error_budget)
                if clipped:
                    selected_errors.append(clipped)
                    used = len(clipped)
            break
        selected_errors.append(line)
        used += needed
    errors_text = "\n".join(selected_errors)

    remaining = max_chars - len(errors_text) - (1 if errors_text else 0)
    if remaining <= 0:
        return errors_text[:max_chars]

    head_tail_budget = max(0, remaining - 96)
    preview = errors_text
    for _ in range(8):
        head, tail = _slice_head_tail_preview(safe, head_tail_budget)
        omitted_start = len(head)
        omitted_end = len(safe) - len(tail) if tail else len(safe)
        omitted = safe[omitted_start:omitted_end] if omitted_end > omitted_start else ""
        omitted_chars = len(omitted)
        omitted_lines = omitted.count("\n") + 1 if omitted else 0
        marker = (
            f"… ({omitted_chars} chars / {omitted_lines} lines omitted) …"
            if omitted_chars
            else ""
        )
        segments = [s for s in (errors_text, head, marker, tail) if s]
        candidate = "\n".join(segments)
        if len(candidate) <= max_chars:
            return candidate
        excess = len(candidate) - max_chars
        next_budget = max(0, head_tail_budget - excess - 2)
        if next_budget == head_tail_budget:
            head_tail_budget = max(0, head_tail_budget - 32)
        else:
            head_tail_budget = next_budget
        preview = candidate
    return _clip_elision_line(preview, max_chars)


def _build_elision_stub(
    kind: str,
    ref: str,
    savings: int,
    original_text: str,
    dump_path: str | None = None,
) -> str:
    """Build the bounded Tier B elision stub with a preview and restore hints.

    When ``dump_path`` is provided (raw text saved under the session tool_output
    directory), the stub points to it for direct ``read`` access without needing
    deferred ``recall`` to be unlocked. ``ref`` and ``prune_ref`` stay intact.
    """
    header = (
        f"[context-elided: {kind} — content elided (ref={ref}). "
        f"~{savings} tokens freed."
    )
    if dump_path:
        footer = (
            f"Full text saved to {dump_path} — use read on that file if needed. "
            f"Original is also archived (recall(prune_ref='{ref}') if unlocked)."
        )
    else:
        footer = (
            "Original is archived in conversation history; "
            f"use `recall(prune_ref='{ref}')` to restore it."
        )

    def _compose(preview: str) -> str:
        if preview:
            return f"<system>{header}\n{preview}\n{footer}</system>"
        return f"<system>{header} {footer}</system>"

    token_limit = min(160, max(32, savings // 2))
    max_preview_chars = _ELISION_PREVIEW_MAX_CHARS
    stub = _compose(_build_elision_preview(original_text, max_preview_chars))
    for _ in range(16):
        fits_tokens = count_tokens(stub) <= token_limit
        fits_original = len(stub) < len(original_text)
        if fits_tokens and fits_original:
            return stub
        if max_preview_chars <= 0:
            break
        if not fits_tokens and fits_original:
            measured = max(1, count_tokens(stub))
            shrink = max(32, int(max_preview_chars * (measured - token_limit) / measured))
            max_preview_chars = max(0, max_preview_chars - shrink)
        else:
            overflow = max(1, len(stub) - len(original_text) + 1)
            max_preview_chars = max(0, max_preview_chars - max(32, overflow + 16))
        if max_preview_chars <= 0:
            break
        stub = _compose(_build_elision_preview(original_text, max_preview_chars))
    return _compose("")


@dataclass
class ElidedRecord:
    """A record of a Tier B elision for archival/retrieval indexing.

    The original content is stored so it can be re-indexed for retrieval.
    """

    index: int
    """Index in the original (unpruned) history."""
    role: str
    """Message role ('assistant', 'tool', etc.)."""
    kind: str
    """Elision category, e.g. 'superseded_read', 'oversized_output'."""
    summary: str
    """Short human-readable summary of the elided content."""
    original_text: str
    """The original text content that was elided."""
    ref: str
    """Stable reference ID (aligned with HistoryIndex turn_id concept)."""


@dataclass
class PruningResult:
    """Result of a prune pass."""

    messages: list[Message]
    """New LLM-visible message list (Tier A dropped, Tier B stubbed)."""
    elided: list[ElidedRecord]
    """Tier B originals for archiving/indexing (Tier A needs none)."""
    freed_tokens: int
    """Estimated number of tokens freed by this prune pass."""
    earliest_removed_index: int | None
    """The earliest (smallest) index at which a change was made.
    ``None`` if nothing was removed/elided. Used for cache-depth logging."""


# ---------------------------------------------------------------------------
# Tier A — Ephemeral message detectors
# ---------------------------------------------------------------------------


def _is_active_task_snapshot_message(message: Message) -> bool:
    """Check if *message* is a post-compaction active-task snapshot."""
    if message.role != "user":
        return False
    text = ""
    for part in message.content:
        if isinstance(part, TextPart):
            text += part.text
    return "<active-background-tasks>" in text or "active background tasks" in text.lower()


def _is_dmail_notice_message(message: Message) -> bool:
    """Check if *message* is a D-Mail notice from the future self."""
    if message.role != "user":
        return False
    text = ""
    for part in message.content:
        if isinstance(part, TextPart):
            text += part.text
    return "D-Mail from your future self" in text


def _is_checkpoint_marker_message(message: Message) -> bool:
    """Check if *message* is a CHECKPOINT marker."""
    if message.role not in ("user", "system"):
        return False
    text = ""
    for part in message.content:
        if isinstance(part, TextPart):
            text += part.text
    text_stripped = text.strip()
    return "CHECKPOINT" in text and (text_stripped.startswith("<system>CHECKPOINT") or "<system>CHECKPOINT" in text_stripped)


def _is_ephemeral_message(
    message: Message,
    *,
    check_notifications: bool = True,
    check_task_snapshots: bool = True,
    check_dmail: bool = True,
    check_checkpoints: bool = False,
) -> bool:
    """Check if *message* is any kind of ephemeral injected message.

    This generalizes ``is_system_reminder_message`` to cover all
    auto-injected accumulating ephemera.
    """
    if is_system_reminder_message(message):
        return True
    if check_notifications and is_notification_message(message):
        return True
    if check_task_snapshots and _is_active_task_snapshot_message(message):
        return True
    if check_dmail and _is_dmail_notice_message(message):
        return True
    if check_checkpoints and _is_checkpoint_marker_message(message):
        return True
    return False


# ---------------------------------------------------------------------------
# Protected set helpers
# ---------------------------------------------------------------------------


def _protect_tool_pair_indices(
    history: Sequence[Message],
    protected: set[int],
) -> set[int]:
    """Extend *protected* so every tool-call pair in it is kept as a unit.

    For any protected assistant message with ``tool_calls``, the matching
    ``role="tool"`` result messages (by ``tool_call_id``) are also protected.
    This preserves provider invariants (OpenAI, Anthropic, Kimi) that require
    every assistant tool call to have a corresponding tool result.
    """
    protected = set(protected)
    n = len(history)
    assistant_tool_ids: dict[int, set[str]] = {}

    for idx in protected:
        msg = history[idx]
        if msg.role == "assistant" and msg.tool_calls:
            assistant_tool_ids[idx] = {tc.id for tc in msg.tool_calls}

    for idx, tool_ids in assistant_tool_ids.items():
        # Tool results normally follow immediately after the assistant call,
        # but scan the whole history to be robust to reordering/normalization.
        for j in range(n):
            if j in protected:
                continue
            candidate = history[j]
            if candidate.role == "tool" and candidate.tool_call_id in tool_ids:
                protected.add(j)

    return protected


def _compute_protected_indices(
    history: Sequence[Message],
    *,
    stable_prefix_messages: int = 4,
    recent_messages_protected: int = 6,
    current_turn_index: int | None = None,
    min_cache_prefix_depth: int | None = None,
    protected_refs: set[str] | frozenset[str] | None = None,
) -> set[int]:
    """Compute the set of protected indices that must never be pruned.

    Includes:
    - First ``stable_prefix_messages`` messages (head stability).
    - A cache-depth floor (``min_cache_prefix_depth``) protecting the whole
      cached head: ``min(history_len, max(stable_prefix, floor))`` messages
      (cache-03). ``None`` keeps the legacy head protection only.
    - Last ``recent_messages_protected`` user/assistant turns + their tool
      messages (recency window).
    - Current turn's user message and anything appended this turn.
    - Any assistant-with-tool_calls whose tool responses lie in the
      protected tail (protected as a unit).
    """
    protected: set[int] = set()
    n = len(history)

    # Head protection (cache-03): the cache-depth floor never shrinks below
    # the legacy stable prefix, and never exceeds the history length.
    head_floor = min(n, max(stable_prefix_messages, min_cache_prefix_depth or 0))
    for i in range(head_floor):
        protected.add(i)

    # Tail protection — find last K user/assistant turns
    tail_turn_indices: list[int] = []
    for i in range(n - 1, -1, -1):
        if len(tail_turn_indices) >= recent_messages_protected:
            break
        if history[i].role in ("user", "assistant"):
            tail_turn_indices.append(i)

    # Add tail turn indices
    for idx in tail_turn_indices:
        protected.add(idx)

    # Protect tool-call pairs for any protected assistant message
    protected = _protect_tool_pair_indices(history, protected)

    # Current turn protection
    if current_turn_index is not None:
        for i in range(current_turn_index, n):
            protected.add(i)

    # Restored-ref protection: never immediately re-prune messages carrying
    # content restored via recall(prune_ref=...) or matching a protected ref.
    if protected_refs:
        for i, msg in enumerate(history):
            if i in protected:
                continue
            if msg.tool_call_id and msg.tool_call_id in protected_refs:
                protected.add(i)
                continue
            text = _join_text_parts(msg.content)
            if text and any(ref in text for ref in protected_refs):
                protected.add(i)
        protected = _protect_tool_pair_indices(history, protected)

    return protected


# ---------------------------------------------------------------------------
# Tier A — Ephemeral candidate selection
# ---------------------------------------------------------------------------


def _tier_a_candidates(
    history: Sequence[Message],
    protected: set[int],
    *,
    drop_notifications: bool = True,
    drop_task_snapshots: bool = True,
    drop_dmail: bool = True,
    drop_checkpoints: bool = False,
) -> list[tuple[int, int]]:
    """Find Tier A (ephemeral) drop candidates, returning ``(index, savings)``.

    Only messages *outside* the protected set are considered.
    For task snapshots, only the most recent one is kept.
    """
    candidates: list[tuple[int, int]] = []

    # First pass: collect all ephemeral messages outside protected
    ephemeral_indices: list[int] = []
    for i in range(len(history)):
        if i in protected:
            continue
        if _is_ephemeral_message(
            history[i],
            check_notifications=drop_notifications,
            check_task_snapshots=drop_task_snapshots,
            check_dmail=drop_dmail,
            check_checkpoints=drop_checkpoints,
        ):
            ephemeral_indices.append(i)

    if not ephemeral_indices:
        return []

    # For task snapshots: keep only the most recent one
    if drop_task_snapshots:
        snapshot_indices = [
            i for i in ephemeral_indices if _is_active_task_snapshot_message(history[i])
        ]
        if len(snapshot_indices) > 1:
            # Keep the latest (highest index), drop the rest
            latest_snapshot = max(snapshot_indices)
            for idx in snapshot_indices:
                if idx != latest_snapshot:
                    tokens = count_message_tokens([history[idx]])
                    candidates.append((idx, max(tokens, 1)))

    # Add all other ephemeral messages (notifications, dmail, etc.)
    for idx in ephemeral_indices:
        if _is_active_task_snapshot_message(history[idx]):
            continue  # handled above
        # Estimate token savings
        tokens = count_message_tokens([history[idx]])
        candidates.append((idx, max(tokens, 1)))

    return candidates


# ---------------------------------------------------------------------------
# Tier B — Substantive elision detectors
# ---------------------------------------------------------------------------


def _tool_call_info(
    history: Sequence[Message], index: int
) -> tuple[str, str, str | None] | None:
    """Return (tool_name, arguments, target_path) for a tool result message."""
    msg = history[index]
    if msg.role != "tool" or not msg.tool_call_id:
        return None
    for prior in reversed(history[:index]):
        if prior.role != "assistant" or not prior.tool_calls:
            continue
        for call in prior.tool_calls:
            if call.id != msg.tool_call_id:
                continue
            function = getattr(call, "function", None)
            name = str(getattr(function, "name", "") or "")
            arguments = str(getattr(function, "arguments", "") or "")
            target: str | None = None
            try:
                parsed = orjson.loads(arguments) if arguments.strip() else {}
            except Exception:
                parsed = {}
            if isinstance(parsed, dict):
                for key in ("file_path", "path", "filename"):
                    value = parsed.get(key)
                    if isinstance(value, str) and value:
                        target = value
                        break
            return name, arguments, target
    return None


def _history_has_tool_calls(history: Sequence[Message]) -> bool:
    return any(
        msg.role == "assistant" and bool(msg.tool_calls) for msg in history
    )


def _same_tool_operation(
    history: Sequence[Message],
    first_index: int,
    second_index: int,
) -> bool:
    first = _tool_call_info(history, first_index)
    second = _tool_call_info(history, second_index)
    if first is None or second is None:
        # Legacy synthetic histories without assistant call records retain the
        # old unit-testable behavior only when the whole history has no calls.
        return not _history_has_tool_calls(history)
    first_name, first_args, first_path = first
    second_name, second_args, second_path = second
    if first_name != second_name:
        return False
    if first_path != second_path:
        return False
    return _canonical_tool_arguments(first_args) == _canonical_tool_arguments(
        second_args
    )


def _canonical_tool_arguments(arguments: str) -> str:
    try:
        parsed = orjson.loads(arguments) if arguments.strip() else {}
    except Exception:
        return arguments
    if isinstance(parsed, dict):
        try:
            return orjson.dumps(parsed, option=orjson.OPT_SORT_KEYS).decode("utf-8")
        except Exception:
            return arguments
    return arguments


def _norm_overlap_path(path: str) -> str:
    import os as _os

    try:
        return _os.path.normcase(_os.path.realpath(str(path)))
    except (OSError, ValueError):
        return _os.path.normcase(str(path))


def _read_range(arguments: str) -> tuple[int, int] | None:
    """Parse ``(offset, limit)`` from read-tool arguments (defaults 1/2000)."""
    try:
        parsed = orjson.loads(arguments) if arguments and arguments.strip() else {}
    except Exception:
        parsed = {}
    if not isinstance(parsed, dict):
        return None
    offset = parsed.get("offset", parsed.get("line_offset", 1))
    limit = parsed.get("limit", parsed.get("n_lines", 2000))
    if not isinstance(offset, int) or not isinstance(limit, int):
        return None
    if offset <= 0 or limit <= 0:
        return None
    return offset, limit


def _ranges_overlap(first: tuple[int, int], second: tuple[int, int]) -> bool:
    first_start, first_len = first
    second_start, second_len = second
    first_end = first_start + first_len - 1
    second_end = second_start + second_len - 1
    return first_start <= second_end and second_start <= first_end


def _is_superseded_test_output(
    history: Sequence[Message], index: int
) -> tuple[bool, str, int]:
    """A later run of the exact same shell/test command supersedes this output."""
    info = _tool_call_info(history, index)
    if info is None:
        return (False, "", 0)
    name = info[0].lower()
    if name not in ("bash", "pwsh", "run", "python"):
        return (False, "", 0)
    msg = history[index]
    text = "".join(
        part.text for part in msg.content if isinstance(part, TextPart)
    )
    if not text.strip():
        return (False, "", 0)
    for j in range(index + 1, len(history)):
        if history[j].role != "tool":
            continue
        if not _same_tool_operation(history, index, j):
            continue
        later_text = "".join(
            part.text for part in history[j].content if isinstance(part, TextPart)
        )
        if later_text.strip():
            return (True, "superseded_test_output", max(len(text) // 4, 1))
    return (False, "", 0)


def _is_superseded_read(
    history: Sequence[Message],
    index: int,
) -> tuple[bool, str, int]:
    """Check if a tool result at *index* is a superseded read operation.

    Returns ``(is_superseded, kind, savings)``.
    """
    msg = history[index]
    if msg.role != "tool":
        return (False, "", 0)
    text = ""
    for part in msg.content:
        if isinstance(part, TextPart):
            text += part.text
    if not text.strip():
        return (False, "", 0)
    # Rough estimate of savings
    savings = max(len(text) // 4, 1)
    tool_info = _tool_call_info(history, index)
    tool_name = (tool_info[0] if tool_info else "").lower()
    read_tools = ("read", "readfile", "read_file")
    is_read_tool = bool(tool_name) and tool_name in read_tools
    target_path = tool_info[2] if tool_info else None
    first_range = _read_range(tool_info[1]) if tool_info else None
    intervening_edit = False
    for j in range(index + 1, len(history)):
        if history[j].role != "tool":
            continue
        later_info = _tool_call_info(history, j)
        later_name = (later_info[0] if later_info else "").lower()
        if (
            target_path
            and later_info is not None
            and later_name
            in ("edit", "write", "apply_patch", "hasedit", "replace", "strreplace")
        ):
            later_path = later_info[2]
            if later_path and _norm_overlap_path(later_path) == _norm_overlap_path(
                target_path
            ):
                intervening_edit = True
            continue
        later_text = ""
        for part in history[j].content:
            if isinstance(part, TextPart):
                later_text += part.text
        if not _same_tool_operation(history, index, j):
            same_path_later_read = (
                is_read_tool
                and later_info is not None
                and later_name in read_tools
                and target_path
                and later_info[2]
                and _norm_overlap_path(later_info[2])
                == _norm_overlap_path(target_path)
                and bool(later_text.strip())
            )
            # Same-file later read after an intervening edit: older read is stale.
            if same_path_later_read and intervening_edit:
                return (True, "superseded_read", savings)
            # Overlapping sub-range/identical read of the same unchanged file.
            if same_path_later_read:
                second_range = _read_range(later_info[1]) if later_info else None
                if (
                    first_range is None
                    or second_range is None
                    or _ranges_overlap(first_range, second_range)
                ):
                    return (True, "superseded_read", savings)
            continue
        if later_text and "Tool output is empty" in later_text:
            return (True, "superseded_read", savings)
        if later_text and len(later_text) < len(text) // 2:
            return (True, "superseded_read", savings)
        # Equal-length / overlapping reread of the same range is superseded too.
        if is_read_tool and later_text.strip():
            second_range = _read_range(later_info[1]) if later_info else None
            if (
                first_range is None
                or second_range is None
                or _ranges_overlap(first_range, second_range)
            ):
                return (True, "superseded_read", savings)
    return (False, "", 0)


def _is_oversized_output(
    history: Sequence[Message],
    index: int,
    min_tokens: int = 512,
) -> tuple[bool, str, int]:
    """Check if a tool result at *index* is oversized.

    Returns ``(is_oversized, kind, savings)``.
    """
    msg = history[index]
    if msg.role != "tool":
        return (False, "", 0)

    text = ""
    for part in msg.content:
        if isinstance(part, TextPart):
            text += part.text

    token_count = max(len(text) // 4, 1)
    if token_count >= min_tokens:
        return (True, "oversized_output", token_count)

    return (False, "", 0)


def _is_resolved_error(
    history: Sequence[Message],
    index: int,
) -> tuple[bool, str, int]:
    """Check if a tool result at *index* is an error that was later resolved.

    Returns ``(is_resolved, kind, savings)``.
    """
    msg = history[index]
    if msg.role != "tool":
        return (False, "", 0)

    text = ""
    for part in msg.content:
        if isinstance(part, TextPart):
            text += part.text

    if "<system>ERROR:" not in text:
        return (False, "", 0)

    savings = max(len(text) // 4, 1)

    # Check if a later same-tool success exists
    for j in range(index + 1, len(history)):
        if history[j].role != "tool":
            continue
        if not _same_tool_operation(history, index, j):
            continue
        later_text = ""
        for part in history[j].content:
            if isinstance(part, TextPart):
                later_text += part.text
        if later_text and "<system>ERROR:" not in later_text:
            return (True, "resolved_error", savings)

    return (False, "", 0)


def _is_near_duplicate_blob(
    history: Sequence[Message],
    index: int,
) -> tuple[bool, str, int]:
    """Check if a large tool output at *index* is superseded by a near-duplicate later on.

    Compares the head (first 4096 chars) with ``rapidfuzz.fuzz.ratio`` after a
    fast length-ratio prefilter; when the blob is longer than 4096 chars, also
    checks the last 1024 chars so distinct files sharing only an identical
    header are not falsely flagged. Error outputs never supersede a valid one.
    """
    if index < 0 or index >= len(history):
        return (False, "", 0)
    msg = history[index]
    if msg.role != "tool":
        return (False, "", 0)
    text = _join_text_parts(msg.content)
    if len(text) < _MIN_NEAR_DUP_CHARS or "[context-elided:" in text:
        return (False, "", 0)

    head = text[:4096]
    tail = text[-1024:] if len(text) > 4096 else ""
    for j in range(index + 1, len(history)):
        later_msg = history[j]
        if later_msg.role != "tool":
            continue
        later_text = _join_text_parts(later_msg.content)
        if (
            len(later_text) < _MIN_NEAR_DUP_CHARS
            or "<system>ERROR:" in later_text
            or "[context-elided:" in later_text
        ):
            continue
        ratio_len = len(text) / len(later_text)
        if ratio_len < 0.7 or ratio_len > 1.43:
            continue
        similarity = fuzz.ratio(head, later_text[:4096])
        if similarity < _NEAR_DUP_RATIO_THRESHOLD:
            continue
        if tail and fuzz.ratio(tail, later_text[-1024:]) < 80.0:
            continue
        return (True, "near_duplicate", max(len(text) // 4, 1))
    return (False, "", 0)


def _tier_b_candidates(
    history: Sequence[Message],
    protected: set[int],
    *,
    min_output_tokens: int = 512,
    dedupe_near_duplicates: bool = True,
) -> list[tuple[int, int, str]]:
    """Find Tier B (substantive elision) candidates.

    Returns ``(index, savings, kind)`` tuples.
    """
    candidates: list[tuple[int, int, str]] = []

    for i in range(len(history)):
        if i in protected:
            continue
        # Refuse to elide messages carrying media/other non-text parts: the
        # archived text-only record would irreversibly lose them.
        if any(not isinstance(part, TextPart) for part in history[i].content):
            continue

        # Superseded reads
        is_sup, kind, savings = _is_superseded_read(history, i)
        if is_sup:
            candidates.append((i, savings, kind))
            continue

        # Near-duplicate large blobs
        if dedupe_near_duplicates:
            is_dup, kind, savings = _is_near_duplicate_blob(history, i)
            if is_dup:
                candidates.append((i, savings, kind))
                continue

        # Oversized outputs
        is_oversized, kind, savings = _is_oversized_output(history, i, min_tokens=min_output_tokens)
        if is_oversized:
            candidates.append((i, savings, kind))
            continue

        # Resolved errors
        is_resolved, kind, savings = _is_resolved_error(history, i)
        if is_resolved:
            candidates.append((i, savings, kind))

    return candidates


# ---------------------------------------------------------------------------
# Tier C — Micro-compress in place
# ---------------------------------------------------------------------------


# Markers emitted by the *annotated* micro-compress stages (3-A3, 4, 6, 7,
# 8, 9).  Tier C emits an ElidedRecord only when one of these appears in the
# compressed text; pure-lossless stages (1, 2, 3-A1/A2/A4, 5) are applied
# silently because they are reversible with no information loss.
_ANNOTATED_MARKERS = (
    "[common-indent:",
    "[prefix:",
    "[ts-prefix folded",
    "banner lines dropped",
    "near-dup",
    "chars elided]",
    "license lines elided",
    "comment lines elided",
    "lines of generated content",
)


def _looks_like_readfile_output(text: str) -> bool:
    """True when *text* is ReadFile-style (every substantial line is ``N\t…``)."""
    return looks_like_readfile_output(text)


def _output_text(message: Message) -> str:
    """Concatenate the non-``<system>`` TextPart text of *message*.

    The ``<system>…</system>`` metadata parts are preserved untouched — they
    are Layer-1 boilerplate handled by ``coalesce_tool_metadata`` instead.
    """
    parts: list[str] = []
    for p in message.content:
        if isinstance(p, TextPart) and not p.text.strip().startswith("<system>"):
            parts.append(p.text)
    return "".join(parts)


def _has_annotated_marker(text: str) -> bool:
    """True when *text* contains a marker from an annotated compression stage."""
    return any(marker in text for marker in _ANNOTATED_MARKERS)


def _text_length(message: Message) -> int:
    """Total TextPart character length of *message* (for delta accounting)."""
    return sum(len(p.text) for p in message.content if isinstance(p, TextPart))


def _tier_c_candidates(
    history: Sequence[Message],
    excluded: set[int],
    *,
    min_saved_chars: int = 64,
) -> list[tuple[int, int, str]]:
    """Find Tier C (micro-compress in place) candidates.

    For stale ``role="tool"`` messages outside *excluded*, re-runs
    ``micro_compress.compress`` on the output ``TextPart`` text (system
    metadata parts are preserved) and keeps messages whose compressed form
    saves at least *min_saved_chars* characters.

    Because the transform is deterministic and idempotent, re-running on
    already-compressed text yields zero delta and is skipped automatically —
    safe to run on every prune pass.

    Returns ``(index, savings_tokens, content_kind)`` tuples.
    """
    candidates: list[tuple[int, int, str]] = []
    for i in range(len(history)):
        if i in excluded:
            continue
        msg = history[i]
        if msg.role != "tool":
            continue
        out_text = _output_text(msg)
        if not out_text.strip():
            continue
        # ReadFile-style content is treated as code: line numbers survive and
        # the destructive whitespace/prefix stages stay disabled.
        kind = "code" if _looks_like_readfile_output(out_text) else "log"
        compressed = _mc_compress(out_text, kind=kind, config=MicroCompressConfig())
        saved_chars = len(out_text) - len(compressed)
        if saved_chars >= min_saved_chars:
            candidates.append((i, max(saved_chars // 4, 1), kind))
    return candidates


def _apply_tier_c(
    history: Sequence[Message],
    excluded: set[int],
    *,
    min_saved_chars: int = 64,
    ref_counter: int = 0,
) -> tuple[list[Message], list[ElidedRecord], int, set[int], int]:
    """Micro-compress stale tool messages in place.

    Every ``role="tool"`` message outside *excluded* whose output text
    compresses by at least *min_saved_chars* characters is replaced by a
    shallow copy carrying the compacted text (its ``content`` list is
    rebuilt; part objects stay shared with the caller's history).  The
    message role, ``tool_call_id``
    and non-text parts (images, thinking) are preserved; only the output
    ``TextPart``(s) are rewritten.

    An :class:`ElidedRecord` with ``kind="micro_compress"`` is emitted only
    when an *annotated* stage actually fired (Stages 4/6/7/8 — markers such as
    ``[prefix: …]``, ``[N banner lines dropped]``, ``[×k near-dup …]``);
    lossless-only changes (Stages 1-3/5) are applied silently.  The original
    text is archived on the record so ``HistoryIndex`` retrieval stays lossless.

    Returns ``(work_history, records, freed_tokens, changed_indices, next_ref)``.
    The caller's *history* is never mutated (changed messages are copies).
    """
    candidates = _tier_c_candidates(
        history, excluded, min_saved_chars=min_saved_chars
    )
    if not candidates:
        return list(history), [], 0, set(), ref_counter

    by_index = {i: kind for i, _, kind in candidates}
    work: list[Message] = []
    records: list[ElidedRecord] = []
    freed = 0
    changed: set[int] = set()

    for i, msg in enumerate(history):
        if i not in by_index:
            work.append(msg)
            continue

        sys_parts = [
            p
            for p in msg.content
            if isinstance(p, TextPart) and p.text.strip().startswith("<system>")
        ]
        out_parts = [
            p
            for p in msg.content
            if isinstance(p, TextPart) and not p.text.strip().startswith("<system>")
        ]
        non_text = [p for p in msg.content if not isinstance(p, TextPart)]
        text = _join_text_parts(out_parts)

        compressed = _mc_compress(
            text, kind=by_index[i], config=MicroCompressConfig()
        )
        saved_chars = len(text) - len(compressed)
        if saved_chars <= 0 or compressed == text:
            work.append(msg)
            continue

        new_content: list[ContentPart] = [*sys_parts]
        if compressed:
            new_content.append(TextPart(text=compressed))
        new_content.extend(non_text)

        # Shallow copy: ``content`` is replaced wholesale, so deep-copying the
        # old parts (images / thinking blocks included) would only raise peak
        # memory without changing the result.
        new_msg = msg.model_copy(deep=False)
        new_msg.content = new_content
        work.append(new_msg)
        freed += max(saved_chars // 4, 1)
        changed.add(i)

        if _has_annotated_marker(compressed):
            ref = f"prune_{ref_counter}"
            ref_counter += 1
            records.append(
                ElidedRecord(
                    index=i,
                    role=msg.role,
                    kind="micro_compress",
                    summary=f"micro-compressed {saved_chars} chars at index {i}",
                    original_text=text,
                    ref=ref,
                )
            )

    return work, records, freed, changed, ref_counter


# ---------------------------------------------------------------------------
# Main pruner class
# ---------------------------------------------------------------------------


class ContextPruner:
    """Smart context history removal system.

    Runs inside `_step`, right where ``strip_system_reminders`` already runs,
    so pruning and the existing reminder churn share **one** cache-break event.

    **Three tiers:**

    * **Tier A — Ephemeral injected messages** (primary, safest, default).
      Drops consumed/superseded accumulating ephemera (notifications, task
      snapshots, D-Mail notices) from the LLM-visible history. No tool pairing,
      negligible long-term value → dropped outright.
    * **Tier C — Micro-compress in place**. Re-runs
      the deterministic, idempotent ``micro_compress`` pipeline on *stale*
      surviving tool messages, shrinking redundant whitespace, prefixes,
      banners and repetition *inside* text that is otherwise kept verbatim.
      Lossless-only changes are applied silently; annotated stages emit an
      ``ElidedRecord`` with ``kind="micro_compress"``. Cheapest tier — runs
      before Tier B and works with both the native and Python paths.
    * **Tier B — Stale/oversized substantive content** (escalation only).
      Elides (not deletes) superseded reads, oversized tool outputs, resolved
      errors — replaces with a compact stub whose original stays archived.

    **Cache-conservative policy:**
    1. Protect the recent tail (hot cache + high value).
    2. Protect a stable head (long permanent-cached prefix).
    3. Prune only the middle band, tail-inward.
    4. Rare + batched (cooldown).
    5. Min-payoff gate.
    6. Deterministic + idempotent.
    7. Prefer Tier A over Tier B.
    8. Real cache economics: a prune pass invalidates the
       provider KV prefix from ``earliest_removed_index`` onward — NOT just
       the tail chunk like the per-step reminder churn. When
       ``cache_loss_penalty`` is set, a pass is only applied when
       ``freed_tokens * (1 + cache_loss_penalty) > cache_loss`` (tokens
       between the earliest change and the tail); otherwise the caller
       falls through to compaction (a single, larger break).
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        trigger_ratio: float = 0.0,
        target_ratio: float = 0.0,
        stable_prefix_messages: int = 4,
        recent_messages_protected: int = 6,
        min_free_tokens: int = 2_000,
        cooldown_steps: int = 4,
        min_usage_growth: float = 0.05,
        max_fraction_per_pass: float = 0.5,
        ephemeral_enabled: bool = True,
        ephemeral_notifications: bool = True,
        ephemeral_task_snapshots: bool = True,
        ephemeral_dmail_notices: bool = True,
        ephemeral_checkpoint_markers: bool = False,
        substantive_enabled: bool = True,
        tool_output_min_tokens: int = 512,
        micro_compress_enabled: bool = False,
        micro_compress_min_saved_chars: int = 64,
        min_cache_prefix_depth: int | None = None,
        cache_loss_penalty: float | None = None,
        soft_prune_token_threshold: int = 48_000,
        session: Any | None = None,
        elision_dump_dir: str | Path | None = None,
        work_dir: str | Path | None = None,
        elide_thinking: bool = True,
        think_recent_protected: int | None = None,
        think_min_chars: int = _MIN_THINK_ELISION_CHARS,
        soft_oversized_token_threshold: int | None = None,
        dedupe_near_duplicates: bool = True,
    ) -> None:
        self._session = session
        self._elision_dump_dir_override = (
            Path(elision_dump_dir) if elision_dump_dir is not None else None
        )
        self._work_dir_override = Path(work_dir) if work_dir is not None else None
        self._in_dry_run = False
        self._enabled = enabled
        self._soft_prune_token_threshold = max(0, int(soft_prune_token_threshold))
        self._soft_oversized_token_threshold = (
            max(0, int(soft_oversized_token_threshold))
            if soft_oversized_token_threshold is not None
            else None
        )
        self._trigger_ratio = trigger_ratio
        self._target_ratio = target_ratio
        self._stable_prefix_messages = stable_prefix_messages
        self._recent_messages_protected = recent_messages_protected
        self._min_free_tokens = min_free_tokens
        self._cooldown_steps = cooldown_steps
        self._min_usage_growth = min_usage_growth
        self._max_fraction_per_pass = max_fraction_per_pass

        # cache-03: cache-depth floor (protected head) and invalidation-cost
        # payoff gate. ``None`` keeps the legacy behavior.
        self._min_cache_prefix_depth = min_cache_prefix_depth
        self._cache_loss_penalty = cache_loss_penalty

        # Tier A toggles
        self._ephemeral_enabled = ephemeral_enabled
        self._ephemeral_notifications = ephemeral_notifications
        self._ephemeral_task_snapshots = ephemeral_task_snapshots
        self._ephemeral_dmail_notices = ephemeral_dmail_notices
        self._ephemeral_checkpoint_markers = ephemeral_checkpoint_markers

        # Tier B toggles
        self._substantive_enabled = substantive_enabled
        self._tool_output_min_tokens = tool_output_min_tokens
        self._elide_thinking = bool(elide_thinking)
        self._think_recent_protected = (
            max(0, int(think_recent_protected))
            if think_recent_protected is not None
            else None
        )
        self._think_min_chars = max(64, int(think_min_chars))
        self._dedupe_near_duplicates = bool(dedupe_near_duplicates)

        # Tier C toggles
        self._micro_compress_enabled = micro_compress_enabled
        self._micro_compress_min_saved_chars = micro_compress_min_saved_chars

        # Hysteresis state
        self._last_prune_step: int = -1
        self._last_prune_usage: float = 0.0
        self._last_prune_tokens: int = 0
        self._last_prune_post_tokens: int = 0
        self._ref_counter: int = 0
        self._content_refs: dict[tuple[str, str], str] = {}
        # Sticky Layer-1 elision cache: maps original content xxh64 -> (ref, stub)
        # so requests during cooldown keep the exact pruned prefix instead of
        # reverting to unpruned history (preserving KV cache & bounding replay).
        self._sticky_tool_stubs: dict[str, tuple[str, str]] = {}
        self._sticky_think_stubs: dict[str, tuple[str, str]] = {}

    @staticmethod
    def _coerce_fs_path(obj: Any) -> str | None:
        """Extract a path string from str/Path/KaosPath (reject MagicMock doubles)."""
        if isinstance(obj, (str, Path)):
            s = str(obj)
            return s or None
        if obj is not None and type(obj).__name__ == "KaosPath":
            s = str(obj)
            return s or None
        return None

    def _elision_dump_info(self, ref: str) -> tuple[Path | None, str | None]:
        """Pure path computation for `<session_dir>/tool_output/elided_<ref>.txt`.

        Performs NO filesystem I/O so dry-run estimation computes identical stubs.
        """
        dump_dir = self._elision_dump_dir_override
        work_dir_str = (
            self._coerce_fs_path(self._work_dir_override)
            if self._work_dir_override is not None
            else None
        )
        if dump_dir is None:
            sess = self._session
            if sess is None:
                return None, None
            try:
                sess_dir_raw = getattr(sess, "dir", None)
            except Exception:
                sess_dir_raw = None
            sess_dir_str = self._coerce_fs_path(sess_dir_raw)
            if work_dir_str is None:
                work_dir_str = self._coerce_fs_path(getattr(sess, "work_dir", None))
            if not sess_dir_str:
                return None, None
            dump_dir = Path(sess_dir_str) / "tool_output"

        safe_ref = re.sub(r"[^A-Za-z0-9_.-]", "_", str(ref)) or "ref"
        target = dump_dir / f"elided_{safe_ref}.txt"
        if work_dir_str:
            try:
                t_abs = os.path.abspath(str(target))
                wd_abs = os.path.abspath(work_dir_str)
                wd_norm = os.path.normcase(wd_abs)
                common = os.path.commonpath([os.path.normcase(t_abs), wd_norm])
                if common == wd_norm:
                    return target, os.path.relpath(t_abs, wd_abs).replace("\\", "/")
            except Exception:
                pass
        return target, str(target).replace("\\", "/")

    def _write_elision_text(self, target: Path, text: str) -> bool:
        """Best-effort write of elided raw text to *target* (never raises)."""
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.encode("utf-8", errors="replace"))
            return True
        except Exception:
            return False

    def seed_ref_counter(self, value: int) -> None:
        """Advance the prune_ref counter past refs loaded from a prior run."""
        self._ref_counter = max(self._ref_counter, int(value))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prune(
        self,
        history: Sequence[Message],
        *,
        current_step: int = 0,
        context_usage: float = 0.0,
        max_context_size: int = 128_000,
        current_turn_index: int | None = None,
        min_cache_prefix_depth: int | None = None,
        protected_refs: set[str] | frozenset[str] | None = None,
        model: str | None = None,
    ) -> PruningResult:
        """Run a prune pass on *history*.

        Args:
            history: The full message history.
            current_step: Current step number (for cooldown check).
            context_usage: Current context usage ratio (0.0 to 1.0).
            max_context_size: Maximum context size in tokens.
            current_turn_index: Index of the current turn's first message.
            min_cache_prefix_depth: Cache-depth floor for the protected head
                (cache-03). ``None`` falls back to the value configured on
                the instance (itself ``None`` = legacy behavior).
            model: Model name for token estimation.

        Returns:
            A ``PruningResult`` with the modified message list.
        """
        if min_cache_prefix_depth is None:
            min_cache_prefix_depth = self._min_cache_prefix_depth

        if not self._enabled:
            return PruningResult(
                messages=list(history),
                elided=[],
                freed_tokens=0,
                earliest_removed_index=None,
            )

        # Policy: Trigger check (+ absolute-token soft trigger for large windows).
        # Compute soft_tokens up front so the cooldown check can compare absolute
        # token growth instead of percentage growth on very large windows.
        soft_tokens: int | None = None
        soft_only = False
        if context_usage < self._trigger_ratio:
            if self._soft_prune_token_threshold > 0:
                soft_tokens = count_message_tokens(history, model=model)
                if soft_tokens > self._soft_prune_token_threshold:
                    soft_only = True

        # Policy #4: Cooldown check
        has_aged_thinking = (
            soft_only
            and self._elide_thinking
            and self._last_prune_step >= 0
            and (current_step - self._last_prune_step) >= self._cooldown_steps
            and self._has_large_unprotected_thinking(
                history,
                current_turn_index=current_turn_index,
                min_cache_prefix_depth=min_cache_prefix_depth,
                protected_refs=protected_refs,
            )
        )
        if not has_aged_thinking and self._in_cooldown(
            current_step,
            context_usage,
            current_tokens=soft_tokens,
            post_sticky=(
                self._history_contains_committed_stubs(history)
                if soft_tokens is not None
                else False
            ),
        ):
            return PruningResult(
                messages=list(history),
                elided=[],
                freed_tokens=0,
                earliest_removed_index=None,
            )

        if context_usage < self._trigger_ratio and not soft_only:
            return PruningResult(
                messages=list(history),
                elided=[],
                freed_tokens=0,
                earliest_removed_index=None,
            )
        if soft_only:
            soft_base = self._soft_prune_pass(
                history,
                current_turn_index=current_turn_index,
                min_cache_prefix_depth=min_cache_prefix_depth,
                protected_refs=protected_refs,
                model=model,
                soft_tokens=soft_tokens,
            )
            return self._finalize_prune_result(
                history,
                soft_base,
                tier_c_records=[],
                tier_c_freed=0,
                tier_c_changes=set(),
                current_step=current_step,
                context_usage=context_usage,
                model=model,
            )

        target_tokens = int(max_context_size * self._target_ratio)
        current_tokens = count_message_tokens(history, model=model)
        budget = current_tokens - target_tokens

        if budget <= 0 and not self._elide_thinking:
            return PruningResult(
                messages=list(history),
                elided=[],
                freed_tokens=0,
                earliest_removed_index=None,
            )

        # ── Tier C — micro-compress stale tool messages in place ──
        # Cheapest tier: deterministic, idempotent character-level compression
        # applied *before* any drop/elide decisions, so the A/B tiers operate
        # on already-compressed history.  Tier B candidates are excluded so
        # their stubs archive the true (uncompressed) original text.
        work_history: Sequence[Message] = history
        tier_c_records: list[ElidedRecord] = []
        tier_c_freed = 0
        tier_c_changes: set[int] = set()
        if self._micro_compress_enabled:
            protected = _compute_protected_indices(
                history,
                stable_prefix_messages=self._stable_prefix_messages,
                recent_messages_protected=self._recent_messages_protected,
                current_turn_index=current_turn_index,
                min_cache_prefix_depth=min_cache_prefix_depth,
                protected_refs=protected_refs,
            )
            excluded = set(protected)
            if self._substantive_enabled:
                excluded |= {
                    idx
                    for idx, _, _ in _tier_b_candidates(
                        history,
                        protected,
                        min_output_tokens=self._tool_output_min_tokens,
                        dedupe_near_duplicates=self._dedupe_near_duplicates,
                    )
                }
            work_history, tier_c_records, tier_c_freed, tier_c_changes, next_ref = (
                _apply_tier_c(
                    history,
                    excluded,
                    min_saved_chars=self._micro_compress_min_saved_chars,
                    ref_counter=self._ref_counter,
                )
            )
            self._ref_counter = next_ref

        # Pure-Python Tier A/B prune implementation (native SOUL kernel was
        # removed: measured <2x faster than Python, see NATIVE_BENCHMARK_REPORT.md).
        base = self._python_prune(
            work_history,
            max_context_size=max_context_size,
            current_turn_index=current_turn_index,
            min_cache_prefix_depth=min_cache_prefix_depth,
            protected_refs=protected_refs,
            model=model,
        )

        return self._finalize_prune_result(
            history,
            base,
            tier_c_records=tier_c_records,
            tier_c_freed=tier_c_freed,
            tier_c_changes=tier_c_changes,
            current_step=current_step,
            context_usage=context_usage,
            model=model,
        )

    def _compute_think_protected_indices(
        self,
        history: Sequence[Message],
        *,
        current_turn_index: int | None = None,
        min_cache_prefix_depth: int | None = None,
        protected_refs: set[str] | frozenset[str] | None = None,
    ) -> set[int]:
        """Compute protected indices specifically for ``ThinkPart`` elision.

        When ``think_recent_protected`` is configured (e.g. ``1`` for workers),
        only the latest ``think_recent_protected`` assistant/user turns keep
        their reasoning verbatim while tool outputs still honor the broader
        ``recent_messages_protected`` window.
        """
        keep = (
            self._think_recent_protected
            if self._think_recent_protected is not None
            else self._recent_messages_protected
        )
        effective_turn_index = current_turn_index
        pinned_turn_start: int | None = None
        if current_turn_index is not None and 0 <= current_turn_index < len(history):
            in_turn_assistants = sum(
                1 for m in history[current_turn_index:] if m.role == "assistant"
            )
            if in_turn_assistants > keep:
                effective_turn_index = None
                pinned_turn_start = current_turn_index
        protected = _compute_protected_indices(
            history,
            stable_prefix_messages=self._stable_prefix_messages,
            recent_messages_protected=keep,
            current_turn_index=effective_turn_index,
            min_cache_prefix_depth=min_cache_prefix_depth,
            protected_refs=protected_refs,
        )
        if pinned_turn_start is not None:
            protected.add(pinned_turn_start)
        # Ensure the latest ``keep`` assistant messages themselves stay
        # protected even when a trailing ``user`` message occupies the tail
        # slot in ``_compute_protected_indices``.
        if keep > 0:
            kept_asst = 0
            for idx in range(len(history) - 1, -1, -1):
                if history[idx].role == "assistant":
                    protected.add(idx)
                    kept_asst += 1
                    if kept_asst >= keep:
                        break
        return protected

    def _has_large_unprotected_thinking(
        self,
        history: Sequence[Message],
        *,
        current_turn_index: int | None = None,
        min_cache_prefix_depth: int | None = None,
        protected_refs: set[str] | frozenset[str] | None = None,
    ) -> bool:
        """Return True when aged unelided ThinkParts alone exceed ``min_free_tokens``."""
        protected = self._compute_think_protected_indices(
            history,
            current_turn_index=current_turn_index,
            min_cache_prefix_depth=min_cache_prefix_depth,
            protected_refs=protected_refs,
        )
        min_chars = self._think_min_chars
        eligible_chars = 0
        min_payoff_chars = max(self._min_free_tokens * 4, min_chars)
        for i, msg in enumerate(history):
            if i in protected or msg.role != "assistant":
                continue
            for part in msg.content:
                if (
                    isinstance(part, ThinkPart)
                    and part.encrypted is None
                    and isinstance(part.think, str)
                    and len(part.think) >= min_chars
                    and not part.think.startswith(_THINK_ELISION_MARKER)
                ):
                    if self._sticky_think_stubs:
                        think_key = xxhash.xxh64(
                            part.think.encode("utf-8", errors="replace")
                        ).hexdigest()
                        if think_key in self._sticky_think_stubs:
                            continue
                    eligible_chars += len(part.think)
                    if eligible_chars >= min_payoff_chars:
                        return True
        return False

    def _elide_thinking_in_history(
        self,
        history: Sequence[Message],
        protected: set[int],
        *,
        model: str | None = None,
    ) -> tuple[list[Message], list[ElidedRecord], int, set[int]]:
        """Replace old unencrypted ``ThinkPart`` blocks with compact non-empty stubs.

        Only ``role="assistant"`` messages outside *protected* are considered.
        Encrypted/signed thinking blocks (``part.encrypted is not None``) and
        already-elided stubs are never modified. Keeping the stub as a short,
        non-empty ``ThinkPart`` ensures Moonshot/DeepSeek/Kimi/OpenAI-legacy
        serializers still emit a non-empty ``reasoning_content`` string.
        """
        new_messages: list[Message] = []
        records: list[ElidedRecord] = []
        total_freed = 0
        changes: set[int] = set()
        min_chars = self._think_min_chars

        for i, msg in enumerate(history):
            if i in protected or msg.role != "assistant":
                new_messages.append(msg)
                continue

            new_content: list[ContentPart] = []
            msg_changed = False
            for part in msg.content:
                if (
                    isinstance(part, ThinkPart)
                    and part.encrypted is None
                    and isinstance(part.think, str)
                    and len(part.think) >= min_chars
                    and not part.think.startswith(_THINK_ELISION_MARKER)
                ):
                    orig_tokens = max(count_tokens(part.think, model=model), 1)
                    content_key = (
                        "assistant_think",
                        xxhash.xxh64(part.think.encode("utf-8", errors="replace")).hexdigest(),
                    )
                    ref = self._content_refs.get(content_key)
                    if ref is None:
                        ref = f"prune_{self._ref_counter}"
                        self._ref_counter += 1
                        self._content_refs[content_key] = ref
                    stub = f"{_THINK_ELISION_MARKER} {ref}, ~{orig_tokens} tokens]"
                    if len(stub) >= len(part.think):
                        new_content.append(part)
                        continue
                    stub_tokens = max(count_tokens(stub, model=model), 1)
                    savings = max(orig_tokens - stub_tokens, 1)
                    if not self._in_dry_run:
                        target, _dump_disp = self._elision_dump_info(ref)
                        if target is not None:
                            self._write_elision_text(target, part.think)
                    new_content.append(ThinkPart(think=stub))
                    records.append(
                        ElidedRecord(
                            index=i,
                            role="assistant",
                            kind="elided_thinking",
                            summary=f"elided_thinking at index {i}",
                            original_text=part.think,
                            ref=ref,
                        )
                    )
                    changes.add(i)
                    total_freed += savings
                    msg_changed = True
                else:
                    new_content.append(part)

            if msg_changed:
                new_msg = msg.model_copy(deep=False)
                new_msg.content = new_content
                new_messages.append(new_msg)
            else:
                new_messages.append(msg)

        return new_messages, records, total_freed, changes

    def _elide_tool_stubs(
        self,
        history: Sequence[Message],
        by_index: dict[int, tuple[int, str]],
    ) -> tuple[list[Message], list[ElidedRecord], int, set[int]]:
        """Replace selected tool messages with Tier B elision stubs and archive them."""
        result_messages: list[Message] = []
        elided_records: list[ElidedRecord] = []
        changes: set[int] = set()
        total_freed = 0
        for i, msg in enumerate(history):
            if i not in by_index or msg.role != "tool":
                result_messages.append(msg)
                continue
            savings, kind = by_index[i]
            text = _join_text_parts(msg.content)
            content_key = (
                msg.role,
                xxhash.xxh64(text.encode("utf-8", errors="replace")).hexdigest(),
            )
            ref = self._content_refs.get(content_key)
            if ref is None:
                ref = f"prune_{self._ref_counter}"
                self._ref_counter += 1
                self._content_refs[content_key] = ref
            target, dump_disp = self._elision_dump_info(ref)
            stub_text = _build_elision_stub(kind, ref, savings, text, dump_path=dump_disp)
            if len(stub_text) >= len(text):
                result_messages.append(msg)
                continue
            if (
                target is not None
                and not self._in_dry_run
                and not self._write_elision_text(target, text)
            ):
                stub_text = _build_elision_stub(kind, ref, savings, text)
            changes.add(i)
            total_freed += savings
            elided_records.append(
                ElidedRecord(
                    index=i,
                    role=msg.role,
                    kind=kind,
                    summary=f"{kind} at index {i}",
                    original_text=text,
                    ref=ref,
                )
            )
            result_messages.append(
                msg.model_copy(update={"content": [TextPart(text=stub_text)]})
            )
        return result_messages, elided_records, total_freed, changes

    def _soft_prune_pass(
        self,
        history: Sequence[Message],
        *,
        current_turn_index: int | None = None,
        min_cache_prefix_depth: int | None = None,
        protected_refs: set[str] | frozenset[str] | None = None,
        model: str | None = None,
        soft_tokens: int | None = None,
    ) -> PruningResult:
        """Soft absolute-token ceiling pass for large context windows.

        Runs (in order): old ``ThinkPart`` elision, safe Tier B pass (superseded
        reads, superseded test outputs, near-duplicate blobs), a bounded second
        Tier B pass (resolved errors + oversized stale outputs) if still above
        ``soft_target``, and Tier C micro-compression. The caller merges the
        result via :meth:`_finalize_prune_result` so min-payoff, cache-loss and
        hysteresis policies are applied uniformly.
        """
        # Single-turn long agent loops (e.g. non-interactive benchmark tasks with
        # one user prompt at index 0 followed by 10-50+ assistant/tool steps)
        # would otherwise have ``current_turn_index=0`` blanket-protect the entire
        # history. Once the current turn already spans more than
        # ``recent_messages_protected`` assistant steps, pin the turn's opening
        # user prompt while letting the recency window protect the live tail.
        effective_turn_index = current_turn_index
        pinned_turn_start: int | None = None
        if current_turn_index is not None and 0 <= current_turn_index < len(history):
            in_turn_assistants = sum(
                1 for m in history[current_turn_index:] if m.role == "assistant"
            )
            if in_turn_assistants > self._recent_messages_protected:
                effective_turn_index = None
                pinned_turn_start = current_turn_index

        protected = _compute_protected_indices(
            history,
            stable_prefix_messages=self._stable_prefix_messages,
            recent_messages_protected=self._recent_messages_protected,
            current_turn_index=effective_turn_index,
            min_cache_prefix_depth=min_cache_prefix_depth,
            protected_refs=protected_refs,
        )
        if pinned_turn_start is not None:
            protected.add(pinned_turn_start)
        if soft_tokens is None:
            soft_tokens = count_message_tokens(history, model=model)

        work_history: list[Message] = list(history)
        all_elided: list[ElidedRecord] = []
        all_freed = 0
        all_changes: set[int] = set()

        # 1. Old thinking elision (safe, preserves reasoning_content presence).
        if self._elide_thinking:
            think_protected = (
                self._compute_think_protected_indices(
                    work_history,
                    current_turn_index=current_turn_index,
                    min_cache_prefix_depth=min_cache_prefix_depth,
                    protected_refs=protected_refs,
                )
                if self._think_recent_protected is not None
                else protected
            )
            work_history, think_records, think_freed, think_changes = (
                self._elide_thinking_in_history(
                    work_history, think_protected, model=model
                )
            )
            all_elided.extend(think_records)
            all_freed += think_freed
            all_changes |= think_changes

        # 2. Substantive Tier B elision.
        if self._substantive_enabled:
            # First pass (always safe): superseded reads, superseded test outputs,
            # and near-duplicate large blobs.
            pass1: dict[int, tuple[int, str]] = {}
            for i, msg in enumerate(work_history):
                if i in protected or msg.role != "tool":
                    continue
                if any(not isinstance(part, TextPart) for part in msg.content):
                    continue
                text = _join_text_parts(msg.content)
                if len(text) < _MIN_ELISION_ORIGINAL_CHARS or "[context-elided:" in text:
                    continue
                is_hit, kind, savings = _is_superseded_read(work_history, i)
                if not is_hit:
                    is_hit, kind, savings = _is_superseded_test_output(work_history, i)
                if not is_hit and self._dedupe_near_duplicates:
                    is_hit, kind, savings = _is_near_duplicate_blob(work_history, i)
                if is_hit:
                    pass1[i] = (savings, kind)

            if pass1:
                work_history, p1_records, p1_freed, p1_changes = self._elide_tool_stubs(
                    work_history, pass1
                )
                all_elided.extend(p1_records)
                all_freed += p1_freed
                all_changes |= p1_changes

            # Second pass: resolved errors and oversized stale outputs only if
            # still above pass2_target after thinking + pass-1 savings.
            # When ``soft_oversized_token_threshold`` is set higher than
            # ``soft_prune_token_threshold`` (or 0 to disable), unique file
            # reads stay verbatim on medium contexts instead of forcing re-reads.
            pass2_threshold = (
                self._soft_oversized_token_threshold
                if self._soft_oversized_token_threshold is not None
                else self._soft_prune_token_threshold
            )
            soft_target = int(pass2_threshold * 0.75) if pass2_threshold > 0 else 0
            remaining_tokens = (
                max(0, soft_tokens - all_freed - soft_target)
                if pass2_threshold > 0
                else 0
            )
            max_pass_freed = int(soft_tokens * self._max_fraction_per_pass)
            if remaining_tokens > 0 and all_freed < max_pass_freed:
                pass2_pool: list[tuple[int, int, str]] = []
                for i, msg in enumerate(work_history):
                    if i in protected or i in all_changes or msg.role != "tool":
                        continue
                    if any(not isinstance(part, TextPart) for part in msg.content):
                        continue
                    text = _join_text_parts(msg.content)
                    if len(text) < _MIN_ELISION_ORIGINAL_CHARS or "[context-elided:" in text:
                        continue
                    is_err, err_kind, err_sav = _is_resolved_error(work_history, i)
                    if is_err:
                        pass2_pool.append((i, err_sav, err_kind))
                        continue
                    is_over, over_kind, over_sav = _is_oversized_output(
                        work_history, i, min_tokens=self._tool_output_min_tokens
                    )
                    if is_over:
                        pass2_pool.append((i, over_sav, over_kind))

                # Tail-inward: latest index first, then highest savings.
                pass2_pool.sort(key=lambda item: (-item[0], -item[1]))
                pass2: dict[int, tuple[int, str]] = {}
                planned = 0
                target_freed = soft_tokens - soft_target
                for idx, savings, kind in pass2_pool:
                    if all_freed + planned >= target_freed:
                        break
                    if all_freed + planned >= max_pass_freed:
                        break
                    pass2[idx] = (savings, kind)
                    planned += savings

                if pass2:
                    work_history, p2_records, p2_freed, p2_changes = self._elide_tool_stubs(
                        work_history, pass2
                    )
                    all_elided.extend(p2_records)
                    all_freed += p2_freed
                    all_changes |= p2_changes

        # 3. Tier C micro-compression on remaining non-protected, non-elided tools.
        if self._micro_compress_enabled:
            excluded = set(protected) | all_changes
            work_history, tc_records, tc_freed, tc_changes, next_ref = _apply_tier_c(
                work_history,
                excluded,
                min_saved_chars=self._micro_compress_min_saved_chars,
                ref_counter=self._ref_counter,
            )
            self._ref_counter = next_ref
            all_elided.extend(tc_records)
            all_freed += tc_freed
            all_changes |= tc_changes

        return PruningResult(
            messages=work_history,
            elided=all_elided,
            freed_tokens=all_freed,
            earliest_removed_index=min(all_changes) if all_changes else None,
        )

    def _soft_prune_superseded(
        self,
        history: Sequence[Message],
        *,
        current_turn_index: int | None = None,
        min_cache_prefix_depth: int | None = None,
        protected_refs: set[str] | frozenset[str] | None = None,
        model: str | None = None,
        min_savings_tokens: int = 4_000,
    ) -> PruningResult:
        """Soft absolute-token pass: prune ONLY superseded reads/test outputs."""
        if not self._substantive_enabled:
            return PruningResult(
                messages=list(history),
                elided=[],
                freed_tokens=0,
                earliest_removed_index=None,
            )
        protected = _compute_protected_indices(
            history,
            stable_prefix_messages=self._stable_prefix_messages,
            recent_messages_protected=self._recent_messages_protected,
            current_turn_index=current_turn_index,
            min_cache_prefix_depth=min_cache_prefix_depth,
            protected_refs=protected_refs,
        )
        candidates: list[tuple[int, int, str]] = []
        total_savings = 0
        for i in range(len(history)):
            if i in protected:
                continue
            msg = history[i]
            if msg.role != "tool":
                continue
            if any(not isinstance(part, TextPart) for part in msg.content):
                continue
            text = _join_text_parts(msg.content)
            if len(text) < _MIN_ELISION_ORIGINAL_CHARS:
                continue
            is_sup, kind, savings = _is_superseded_read(history, i)
            if not is_sup:
                is_sup, kind, savings = _is_superseded_test_output(history, i)
            if not is_sup:
                continue
            candidates.append((i, savings, kind))
            total_savings += savings
        if total_savings < min_savings_tokens or not candidates:
            return PruningResult(
                messages=list(history),
                elided=[],
                freed_tokens=0,
                earliest_removed_index=None,
            )
        by_index = {idx: (savings, kind) for idx, savings, kind in candidates}
        result_messages, elided_records, total_freed, changes = self._elide_tool_stubs(
            history, by_index
        )
        return PruningResult(
            messages=result_messages,
            elided=elided_records,
            freed_tokens=total_freed,
            earliest_removed_index=min(changes) if changes else None,
        )

    def _python_prune(
        self,
        history: Sequence[Message],
        *,
        max_context_size: int = 128_000,
        current_turn_index: int | None = None,
        min_cache_prefix_depth: int | None = None,
        protected_refs: set[str] | frozenset[str] | None = None,
        model: str | None = None,
    ) -> PruningResult:
        """Pure-Python Tier A/B prune implementation.

        Operates on *history* (which may already carry Tier C in-place
        compression).  Returns a ``PruningResult`` for the A/B tiers only —
        the min-payoff gate and hysteresis are applied by
        :meth:`_finalize_prune_result` so Tier C savings count towards the
        combined pass.
        """
        target_tokens = int(max_context_size * self._target_ratio)
        current_tokens = count_message_tokens(history, model=model)
        budget = current_tokens - target_tokens

        # Cap budget by max_fraction_per_pass
        max_prune = int(current_tokens * self._max_fraction_per_pass)
        budget = min(budget, max_prune)

        # Compute protected set
        protected = _compute_protected_indices(
            history,
            stable_prefix_messages=self._stable_prefix_messages,
            recent_messages_protected=self._recent_messages_protected,
            current_turn_index=current_turn_index,
            min_cache_prefix_depth=min_cache_prefix_depth,
            protected_refs=protected_refs,
        )

        # Elide old unencrypted ThinkPart blocks before substantive tool outputs.
        think_records: list[ElidedRecord] = []
        think_freed = 0
        think_changes: set[int] = set()
        if self._elide_thinking:
            work_history, think_records, think_freed, think_changes = (
                self._elide_thinking_in_history(history, protected, model=model)
            )
            history = work_history

        budget = max(0, budget - think_freed)
        if budget <= 0:
            return PruningResult(
                messages=list(history),
                elided=think_records,
                freed_tokens=think_freed,
                earliest_removed_index=min(think_changes) if think_changes else None,
            )

        # Collect candidates
        candidates: list[tuple[int, int, str, str]] = []  # (index, savings, tier, kind)

        # Tier A
        if self._ephemeral_enabled:
            tier_a = _tier_a_candidates(
                history,
                protected,
                drop_notifications=self._ephemeral_notifications,
                drop_task_snapshots=self._ephemeral_task_snapshots,
                drop_dmail=self._ephemeral_dmail_notices,
                drop_checkpoints=self._ephemeral_checkpoint_markers,
            )
            for idx, savings in tier_a:
                candidates.append((idx, savings, "A", "ephemeral"))

        # Tier B (only if Tier A alone is insufficient and we're near compaction)
        tier_a_savings = sum(
            savings for _idx, savings, tier, _kind in candidates if tier == "A"
        )
        need_more = budget - tier_a_savings
        if need_more > 0 and self._substantive_enabled:
            tier_b = _tier_b_candidates(
                history,
                protected,
                min_output_tokens=self._tool_output_min_tokens,
                dedupe_near_duplicates=self._dedupe_near_duplicates,
            )
            for idx, savings, kind in tier_b:
                # Avoid duplicates (already in Tier A)
                if any(c[0] == idx for c in candidates):
                    continue
                if len(_join_text_parts(history[idx].content)) < _MIN_ELISION_ORIGINAL_CHARS:
                    continue
                candidates.append((idx, savings, "B", kind))

        if not candidates:
            return PruningResult(
                messages=list(history),
                elided=think_records,
                freed_tokens=think_freed,
                earliest_removed_index=min(think_changes) if think_changes else None,
            )

        # Policy #3: Tail-inward selection — prefer latest-index first
        # Policy #7: Prefer Tier A over Tier B (Tier C already ran as a pre-pass)
        # Policy #8 (cache-03): prefer the tail band (last K messages, which the
        # provider re-computes for the next request regardless) before older
        # candidates, so drops shift the cache-cut as little as possible.
        tail_band = max(0, len(history) - self._recent_messages_protected - 2)

        def _cache_key(idx: int) -> int:
            return 1 if idx >= tail_band else 0  # prefer tail-band candidates

        candidates.sort(
            key=lambda x: (
                -_cache_key(x[0]),
                0 if x[2] == "A" else 1,
                -x[0],
                -x[1],
            )
        )

        # Greedy selection
        selected_indices: set[int] = set()
        selected_savings: dict[int, int] = {}
        total_freed = 0
        for idx, savings, tier, kind in candidates:
            if total_freed >= budget:
                break
            if idx in selected_indices:
                continue
            selected_indices.add(idx)
            selected_savings[idx] = savings
            total_freed += savings

        # Build result
        result_messages: list[Message] = []
        elided_records: list[ElidedRecord] = list(think_records)
        changes: set[int] = set(think_changes)

        for i, msg in enumerate(history):
            if i in selected_indices:
                # Check if Tier A (drop) or Tier B (elide)
                is_tier_a = _is_ephemeral_message(
                    history[i],
                    check_notifications=self._ephemeral_notifications,
                    check_task_snapshots=self._ephemeral_task_snapshots,
                    check_dmail=self._ephemeral_dmail_notices,
                    check_checkpoints=self._ephemeral_checkpoint_markers,
                )
                if is_tier_a:
                    # Tier A: drop the message entirely
                    changes.add(i)
                    continue
                if msg.role != "tool":
                    # Tier B replaces a message *in place* with a stub of the
                    # same role, which rewrites the content of a cached
                    # message. That is acceptable for ``role="tool"`` (index
                    # alignment preserved), but refuse to elide user/assistant
                    # messages — they must only be handled by Tier A drops or
                    # the compaction path (cache-02/03 band policy).
                    result_messages.append(msg)
                    continue
                # Tier B: elide — replace content with stub
                text = _join_text_parts(msg.content)

                kind = "elided"
                for _idx, _sav, _tier, _kind in candidates:
                    if _idx == i:
                        kind = _kind
                        break

                content_key = (
                    msg.role,
                    xxhash.xxh64(text.encode("utf-8", errors="replace")).hexdigest(),
                )
                ref = self._content_refs.get(content_key)
                if ref is None:
                    ref = f"prune_{self._ref_counter}"
                    self._ref_counter += 1
                    self._content_refs[content_key] = ref
                if ref.startswith("prune_") and ref[6:].isdigit():
                    self._ref_counter = max(self._ref_counter, int(ref[6:]) + 1)
                savings_for_msg = selected_savings.get(i, savings)

                target, dump_disp = self._elision_dump_info(ref)
                stub_text = _build_elision_stub(
                    kind, ref, savings_for_msg, text, dump_path=dump_disp
                )
                if len(stub_text) >= len(text):
                    total_freed = max(0, total_freed - savings_for_msg)
                    result_messages.append(msg)
                    continue
                if (
                    target is not None
                    and not self._in_dry_run
                    and not self._write_elision_text(target, text)
                ):
                    stub_text = _build_elision_stub(kind, ref, savings_for_msg, text)
                changes.add(i)

                elided_records.append(
                    ElidedRecord(
                        index=i,
                        role=msg.role,
                        kind=kind,
                        summary=f"{kind} at index {i}",
                        original_text=text,
                        ref=ref,
                    )
                )

                result_messages.append(
                    msg.model_copy(update={"content": [TextPart(text=stub_text)]})
                )
            else:
                result_messages.append(msg)

        earliest = min(changes) if changes else None

        return PruningResult(
            messages=result_messages,
            elided=elided_records,
            freed_tokens=think_freed + total_freed,
            earliest_removed_index=earliest,
        )

    def _finalize_prune_result(
        self,
        original_history: Sequence[Message],
        base: PruningResult,
        *,
        tier_c_records: list[ElidedRecord],
        tier_c_freed: int,
        tier_c_changes: set[int],
        current_step: int,
        context_usage: float,
        model: str | None = None,
    ) -> PruningResult:
        """Merge Tier C in-place compression and Layer 1 metadata coalescing
        into the Tier A/B result, then apply the min-payoff gate (policy #5)
        and the cache-invalidation payoff gate (policy #8, cache-03).

        If the *combined* pass (Tier C + A/B + metadata coalescing) fails the
        gates, the original history is returned untouched — Tier C changes are
        rolled back with everything else.
        """
        messages = base.messages
        elided = [*tier_c_records, *base.elided]
        freed = tier_c_freed + base.freed_tokens
        changes = set(tier_c_changes)
        if base.earliest_removed_index is not None:
            changes.add(base.earliest_removed_index)

        if self._micro_compress_enabled:
            # Layer 1 — coalesce adjacent identical <system>
            # metadata (Class C3).  Operate on copies so the caller's history
            # list and its messages are never mutated (parts are shared).
            # Copy-on-write: ``coalesce_tool_metadata`` only replaces
            # ``content[0]`` and rebuilds ``content`` lists, never mutating a
            # part object, so a shallow model copy with its own content list
            # is enough.  This avoids deep-copying every part of the whole
            # history (measured ~1.6 MB peak and ~0.8 s per pass) that is
            # thrown away whenever the payoff gates reject the pass.
            coalesce_work = []
            for _msg in messages:
                _clone = _msg.model_copy(deep=False)
                _clone.content = list(_msg.content)
                coalesce_work.append(_clone)
            before = [_text_length(m) for m in coalesce_work]
            removed_parts = coalesce_tool_metadata(coalesce_work)
            after = [_text_length(m) for m in coalesce_work]
            coalesced_chars = 0
            coalesced_first: int | None = None
            for i, (b, a) in enumerate(zip(before, after)):
                if b > a:
                    coalesced_chars += b - a
                    if coalesced_first is None:
                        coalesced_first = i
            if removed_parts and coalesced_chars:
                messages = coalesce_work
                freed += max(coalesced_chars // 4, 1)
                if coalesced_first is not None:
                    changes.add(coalesced_first)

        # Policy #5: Min-payoff gate (whole pass, including Tier C)
        if not changes or freed < self._min_free_tokens:
            return PruningResult(
                messages=list(original_history),
                elided=[],
                freed_tokens=0,
                earliest_removed_index=None,
            )

        # Policy #8 (cache-03): cache-invalidation cost gate. A prune pass
        # invalidates the provider KV prefix from the earliest changed index
        # to the tail; only apply it when the freed space exceeds that loss
        # (scaled by the configurable penalty). When disabled (None), legacy
        # behavior is kept. The head floor itself is enforced earlier in
        # ``_compute_protected_indices``.
        if self._cache_loss_penalty is not None:
            earliest = min(changes)
            cache_loss = count_message_tokens(
                original_history[earliest:], model=model
            )
            if freed * (1.0 + self._cache_loss_penalty) < cache_loss:
                return PruningResult(
                    messages=list(original_history),
                    elided=[],
                    freed_tokens=0,
                    earliest_removed_index=None,
                )

        # Update hysteresis
        self._last_prune_step = current_step
        self._last_prune_usage = context_usage
        self._last_prune_tokens = count_message_tokens(original_history, model=model)
        self._last_prune_post_tokens = count_message_tokens(messages, model=model)
        if not self._in_dry_run:
            self._record_sticky_elisions(elided, messages)

        return PruningResult(
            messages=messages,
            elided=elided,
            freed_tokens=freed,
            earliest_removed_index=min(changes),
        )

    def _record_sticky_elisions(
        self,
        elided: Sequence[ElidedRecord],
        messages: Sequence[Message],
    ) -> None:
        """Record committed Tier-B / thinking stubs for sticky Layer-1 replay."""
        for rec in elided:
            if not (0 <= rec.index < len(messages)):
                continue
            msg = messages[rec.index]
            if rec.kind == "elided_thinking" and rec.role == "assistant":
                stub_think: str | None = None
                for part in msg.content:
                    if (
                        isinstance(part, ThinkPart)
                        and part.encrypted is None
                        and isinstance(part.think, str)
                        and rec.ref in part.think
                        and part.think.startswith(_THINK_ELISION_MARKER)
                    ):
                        stub_think = part.think
                        break
                if stub_think is not None:
                    key = xxhash.xxh64(
                        rec.original_text.encode("utf-8", errors="replace")
                    ).hexdigest()
                    self._sticky_think_stubs[key] = (rec.ref, stub_think)
            elif rec.role == "tool" and rec.kind != "micro_compress":
                stub_text = _join_text_parts(msg.content)
                if "[context-elided:" in stub_text:
                    key = xxhash.xxh64(
                        rec.original_text.encode("utf-8", errors="replace")
                    ).hexdigest()
                    self._sticky_tool_stubs[key] = (rec.ref, stub_text)

    def apply_sticky_elisions(
        self,
        history: Sequence[Message],
        *,
        protected_refs: set[str] | frozenset[str] | None = None,
    ) -> list[Message]:
        """Re-apply previously committed Layer-1 elision stubs to *history*.

        Keeps the pruned prefix byte-stable across cooldown steps when the
        underlying stored history is unmutated, preserving the provider KV
        cache and preventing already-pruned content from bouncing back.
        Honors ``protected_refs`` so recalled refs become visible immediately.
        """
        if not self._sticky_tool_stubs and not self._sticky_think_stubs:
            return list(history)
        result: list[Message] = []
        for msg in history:
            if (
                msg.role == "tool"
                and self._sticky_tool_stubs
                and all(isinstance(part, TextPart) for part in msg.content)
            ):
                text = _join_text_parts(msg.content)
                if (
                    len(text) >= _MIN_ELISION_ORIGINAL_CHARS
                    and "[context-elided:" not in text
                ):
                    key = xxhash.xxh64(text.encode("utf-8", errors="replace")).hexdigest()
                    entry = self._sticky_tool_stubs.get(key)
                    if entry is not None and (
                        not protected_refs or entry[0] not in protected_refs
                    ):
                        result.append(
                            msg.model_copy(update={"content": [TextPart(text=entry[1])]})
                        )
                        continue
            elif msg.role == "assistant" and self._sticky_think_stubs:
                new_content: list[ContentPart] = []
                changed = False
                for part in msg.content:
                    if (
                        isinstance(part, ThinkPart)
                        and part.encrypted is None
                        and isinstance(part.think, str)
                        and len(part.think) >= self._think_min_chars
                        and not part.think.startswith(_THINK_ELISION_MARKER)
                    ):
                        key = xxhash.xxh64(
                            part.think.encode("utf-8", errors="replace")
                        ).hexdigest()
                        entry = self._sticky_think_stubs.get(key)
                        if entry is not None and (
                            not protected_refs or entry[0] not in protected_refs
                        ):
                            new_content.append(ThinkPart(think=entry[1]))
                            changed = True
                            continue
                    new_content.append(part)
                if changed:
                    cloned = msg.model_copy(deep=False)
                    cloned.content = new_content
                    result.append(cloned)
                    continue
            result.append(msg)
        return result

    def _history_contains_committed_stubs(self, history: Sequence[Message]) -> bool:
        """True when *history* already carries stubs from a prior prune pass."""
        if not self._sticky_tool_stubs and not self._sticky_think_stubs:
            return False
        for msg in history:
            if msg.role == "assistant" and self._sticky_think_stubs:
                for part in msg.content:
                    if (
                        isinstance(part, ThinkPart)
                        and isinstance(part.think, str)
                        and part.think.startswith(_THINK_ELISION_MARKER)
                    ):
                        return True
            elif msg.role == "tool" and self._sticky_tool_stubs:
                for part in msg.content:
                    if isinstance(part, TextPart) and "[context-elided:" in part.text:
                        return True
        return False

    def estimate_after_prune(
        self,
        history: Sequence[Message],
        *,
        context_usage: float = 0.0,
        max_context_size: int = 128_000,
        current_step: int = 0,
        current_turn_index: int | None = None,
        min_cache_prefix_depth: int | None = None,
        protected_refs: set[str] | frozenset[str] | None = None,
        model: str | None = None,
    ) -> int:
        """Estimate token count after a prune pass without actually pruning.

        This is a pure dry run: the pruner's hysteresis state (cooldown step /
        usage) and ref counter are left untouched, so a real :meth:`prune` at
        the same step still applies afterwards. Callers may safely base a
        decision on the estimate (e.g. skipping context compaction) knowing the
        LLM-visible history will actually be pruned to that size.

        Returns the estimated token count of the pruned history.
        """
        saved_step = self._last_prune_step
        saved_usage = self._last_prune_usage
        saved_tokens = self._last_prune_tokens
        saved_post_tokens = self._last_prune_post_tokens
        saved_ref_counter = self._ref_counter
        saved_content_refs = dict(self._content_refs)
        saved_sticky_tools = dict(self._sticky_tool_stubs)
        saved_sticky_think = dict(self._sticky_think_stubs)
        saved_dry_run = self._in_dry_run
        self._in_dry_run = True
        try:
            sticky_history = self.apply_sticky_elisions(
                history, protected_refs=protected_refs
            )
            result = self.prune(
                sticky_history,
                current_step=current_step,
                context_usage=context_usage,
                max_context_size=max_context_size,
                current_turn_index=current_turn_index,
                min_cache_prefix_depth=min_cache_prefix_depth,
                protected_refs=protected_refs,
                model=model,
            )
        finally:
            self._last_prune_step = saved_step
            self._last_prune_usage = saved_usage
            self._last_prune_tokens = saved_tokens
            self._last_prune_post_tokens = saved_post_tokens
            self._ref_counter = saved_ref_counter
            self._content_refs = saved_content_refs
            self._sticky_tool_stubs = saved_sticky_tools
            self._sticky_think_stubs = saved_sticky_think
            self._in_dry_run = saved_dry_run
        if result.earliest_removed_index is None:
            return count_message_tokens(sticky_history, model=model)
        return count_message_tokens(result.messages, model=model)

    def prune_with_policy(
        self,
        history: Sequence[Message],
        *,
        remove_reasoning: bool = True,
        remove_tool_results: bool = True,
        keep_recent_turns: int = 6,
        target_token_count: int | None = None,
        max_context_size: int = 128_000,
        current_step: int = 0,
        current_turn_index: int | None = None,
        min_cache_prefix_depth: int | None = None,
        protected_refs: set[str] | frozenset[str] | None = None,
        model: str | None = None,
    ) -> PruningResult:
        """Run a policy-driven prune pass suitable for manual invocation.

        This method configures a fresh :class:`ContextPruner` instance from
        the high-level parameters and runs ``prune()``.  It bypasses hysteresis so
        that a manual prune invocation always acts when content is
        available to drop/elide.

        Args:
            history: The full message history.
            remove_reasoning: When ``True`` (and ``prune_elide_thinking`` is
                enabled on this pruner), elide old unencrypted ``ThinkPart``
                blocks outside the recency window. When ``False``, preserve
                reasoning verbatim.
            remove_tool_results: When ``False``, disable Tier-B substantive
                elision entirely (only ephemeral Tier-A drops are performed).
            keep_recent_turns: Number of recent user/assistant turns to protect.
            target_token_count: Optional explicit token target.  When supplied,
                the pruner's ``target_ratio`` is derived as
                ``target_token_count / max_context_size``.
            max_context_size: Maximum context size in tokens.
            current_step: Current step number (passed through for logging).
            model: Model name for token estimation.

        Returns:
            A ``PruningResult`` with the modified message list.
        """
        if target_token_count is not None:
            target_ratio = max(0.0, min(1.0, target_token_count / max_context_size))
        else:
            target_ratio = self._target_ratio if self._target_ratio > 0 else 0.5

        ephemeral_enabled = self._ephemeral_enabled
        substantive_enabled = self._substantive_enabled and remove_tool_results

        # Build a fresh pruner so manual invocation does not disturb the soul's
        # hysteresis state (cooldowns, last usage, etc.).
        pruner = ContextPruner(
            enabled=True,
            trigger_ratio=0.0,  # manual invocation always runs
            target_ratio=target_ratio,
            stable_prefix_messages=self._stable_prefix_messages,
            recent_messages_protected=keep_recent_turns,
            min_free_tokens=1,  # manual invocation bypasses min-payoff gate
            cooldown_steps=0,  # manual invocation bypasses cooldown
            min_usage_growth=0.0,
            max_fraction_per_pass=self._max_fraction_per_pass,
            ephemeral_enabled=ephemeral_enabled,
            ephemeral_notifications=self._ephemeral_notifications,
            ephemeral_task_snapshots=self._ephemeral_task_snapshots,
            ephemeral_dmail_notices=self._ephemeral_dmail_notices,
            ephemeral_checkpoint_markers=self._ephemeral_checkpoint_markers,
            substantive_enabled=substantive_enabled,
            tool_output_min_tokens=self._tool_output_min_tokens,
            micro_compress_enabled=self._micro_compress_enabled,
            micro_compress_min_saved_chars=self._micro_compress_min_saved_chars,
            min_cache_prefix_depth=self._min_cache_prefix_depth,
            cache_loss_penalty=self._cache_loss_penalty,
            session=self._session,
            elision_dump_dir=self._elision_dump_dir_override,
            work_dir=self._work_dir_override,
            elide_thinking=bool(remove_reasoning and self._elide_thinking),
            think_recent_protected=self._think_recent_protected,
            think_min_chars=self._think_min_chars,
            soft_oversized_token_threshold=self._soft_oversized_token_threshold,
            dedupe_near_duplicates=self._dedupe_near_duplicates,
        )
        pruner._ref_counter = self._ref_counter
        pruner._content_refs = dict(self._content_refs)

        result = pruner.prune(
            history,
            current_step=current_step,
            context_usage=1.0 if target_ratio > 0 else 0.0,
            max_context_size=max_context_size,
            current_turn_index=current_turn_index,
            min_cache_prefix_depth=min_cache_prefix_depth,
            protected_refs=protected_refs,
            model=model,
        )

        # Propagate the ref counter back so elided IDs stay unique across calls.
        self._ref_counter = pruner._ref_counter
        self._content_refs.update(pruner._content_refs)

        # Guard: if remove_reasoning is False we restore any assistant
        # reasoning that might have been elided (e.g. future detectors),
        # keeping assistant TextPart/tool_calls and message structure intact.
        if not remove_reasoning and result.elided:
            thinking_by_index: dict[int, list[ElidedRecord]] = {}
            full_restore: dict[int, ElidedRecord] = {}
            for rec in result.elided:
                if rec.role != "assistant":
                    continue
                if rec.kind == "elided_thinking":
                    thinking_by_index.setdefault(rec.index, []).append(rec)
                else:
                    full_restore[rec.index] = rec
            if thinking_by_index or full_restore:
                restored_ids: set[int] = set()
                restored_messages: list[Message] = []
                for i, msg in enumerate(history):
                    if i in full_restore:
                        rec = full_restore[i]
                        restored_ids.add(id(rec))
                        restored_messages.append(
                            msg.model_copy(
                                update={"content": [TextPart(text=rec.original_text)]}
                            )
                        )
                    elif i in thinking_by_index:
                        recs = thinking_by_index[i]
                        restored_ids.update(id(r) for r in recs)
                        new_content: list[ContentPart] = []
                        for part in msg.content:
                            if isinstance(part, ThinkPart):
                                matched = next(
                                    (r for r in recs if r.ref in part.think), None
                                )
                                if matched is not None:
                                    new_content.append(ThinkPart(think=matched.original_text))
                                    continue
                            new_content.append(part)
                        restored_messages.append(
                            msg.model_copy(update={"content": new_content})
                        )
                    else:
                        restored_messages.append(msg)
                kept_elided = [rec for rec in result.elided if id(rec) not in restored_ids]
                freed = sum(max(count_tokens(rec.original_text), 1) for rec in kept_elided)
                earliest = min({rec.index for rec in kept_elided}) if kept_elided else None
                return PruningResult(
                    messages=restored_messages,
                    elided=kept_elided,
                    freed_tokens=freed,
                    earliest_removed_index=earliest,
                )

        return result

    # ------------------------------------------------------------------
    # Hysteresis helpers
    # ------------------------------------------------------------------

    def _in_cooldown(
        self,
        current_step: int,
        current_usage: float,
        *,
        current_tokens: int | None = None,
        post_sticky: bool = False,
    ) -> bool:
        """Check whether the pruner is in a cooldown period."""
        if self._last_prune_step < 0:
            return False

        # Step cooldown
        if current_step - self._last_prune_step < self._cooldown_steps:
            return True

        # Token-growth cooldown for absolute-threshold soft prunes on large
        # windows, where min_usage_growth * window would be tens of thousands
        # of tokens (e.g. 0.05 * 1M = 50k tokens).
        if (
            self._soft_prune_token_threshold > 0
            and current_usage < self._trigger_ratio
            and current_tokens is not None
        ):
            min_token_growth = max(
                self._min_free_tokens,
                int(self._soft_prune_token_threshold * self._min_usage_growth),
            )
            baseline = (
                self._last_prune_post_tokens if post_sticky else self._last_prune_tokens
            )
            if current_tokens - baseline < min_token_growth:
                return True
            return False

        # Usage growth cooldown (normal percentage path)
        usage_growth = current_usage - self._last_prune_usage
        if usage_growth < self._min_usage_growth:
            return True

        return False

    def reset_cooldown(self) -> None:
        """Reset hysteresis state (e.g., after compaction)."""
        self._last_prune_step = -1
        self._last_prune_usage = 0.0
        self._last_prune_tokens = 0
        self._last_prune_post_tokens = 0
        self._sticky_tool_stubs.clear()
        self._sticky_think_stubs.clear()


def is_pruned_stub(message: Message) -> bool:
    """Check if *message* is a Tier B elision stub."""
    for part in message.content:
        if isinstance(part, TextPart) and "[context-elided:" in part.text:
            return True
    return False
