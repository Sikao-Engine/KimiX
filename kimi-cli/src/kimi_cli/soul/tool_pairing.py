from __future__ import annotations

from collections.abc import Sequence

from kosong.message import Message, ToolCall, ToolCallPart


def is_tool_call_part(part: object) -> bool:
    """True for ToolCall or ToolCallPart instances (both are call markers)."""
    return isinstance(part, (ToolCall, ToolCallPart))


def message_tool_call_delta(msg: Message) -> int:
    """+N for an assistant message with N tool-call parts; -1 for a tool result; 0 otherwise.

    Assistant messages persist completed :class:`ToolCall` objects in
    ``msg.tool_calls`` (see ``kosong._generate._message_append``), but other
    flows may carry streamed :class:`ToolCallPart` instances inside
    ``msg.content`` — both are counted.
    """
    if msg.role == "assistant":
        n = len(msg.tool_calls) if msg.tool_calls else 0
        n += sum(1 for part in msg.content if isinstance(part, ToolCallPart))
        return n
    if msg.role == "tool":
        return -1
    return 0


def _verify_ids_cuts(
    messages: Sequence[Message], *, strict: bool
) -> tuple[set[int], bool]:
    """Compute balanced cuts using ``tool_call_id`` matching.

    Returns ``(cuts, clean)`` where ``clean`` is True when no orphan, duplicate,
    or out-of-order id anomalies were encountered. Cuts (other than ``0`` and
    ``len(messages)``) are added only where the pending id set is empty.
    """
    cuts: set[int] = {0}
    pending_ids: set[str] = set()
    known_order: list[str] = []  # FIFO of pending real call ids (order check)
    seen_call_ids: set[str] = set()
    resolved_call_ids: set[str] = set()
    clean = True

    def report_error(message: str) -> None:
        nonlocal clean
        clean = False
        if strict:
            raise ValueError(message)

    def register_call(call_id: str, index: int) -> None:
        if call_id in seen_call_ids:
            report_error(
                f"unbalanced tool history: duplicate tool_call_id {call_id!r} "
                f"at index {index}"
            )
        seen_call_ids.add(call_id)
        if call_id not in pending_ids:
            pending_ids.add(call_id)
            known_order.append(call_id)

    for index, msg in enumerate(messages):
        if msg.role == "assistant":
            for tc in msg.tool_calls or ():
                raw_id = getattr(tc, "id", None)
                if isinstance(raw_id, str) and raw_id:
                    register_call(raw_id, index)
                else:
                    # Unidentified call marker: still holds cuts open.
                    pending_ids.add(f"__anon_tool_call_{index}_{len(pending_ids)}")
            part_idx = 0
            for part in msg.content:
                if not isinstance(part, ToolCallPart):
                    continue
                part_idx += 1
                part_id = getattr(part, "id", None)
                if isinstance(part_id, str) and part_id:
                    register_call(part_id, index)
                else:
                    pending_ids.add(f"__tool_call_part_{index}_{part_idx}")
        elif msg.role == "tool":
            raw_tcid = getattr(msg, "tool_call_id", None)
            tcid = raw_tcid if isinstance(raw_tcid, str) and raw_tcid else None
            if tcid is None or tcid not in pending_ids:
                if tcid is not None and tcid in resolved_call_ids:
                    report_error(
                        "unbalanced tool history: duplicate tool result for "
                        f"tool_call_id {tcid!r} at index {index}"
                    )
                elif tcid is None:
                    report_error(
                        f"unbalanced tool history: missing/orphan tool_call_id "
                        f"with no matching call at index {index}"
                    )
                else:
                    report_error(
                        f"unbalanced tool history: orphan or mismatched tool_call_id "
                        f"{tcid!r} with no pending call at index {index}"
                    )
                # Lenient mode: ignore unmatched ids without crashing or
                # disturbing the pending id set.
            else:
                if known_order and known_order[0] != tcid:
                    report_error(
                        f"unbalanced tool history: out-of-order tool_call_id "
                        f"{tcid!r} at index {index} (expected {known_order[0]!r} first)"
                    )
                pending_ids.discard(tcid)
                if tcid in known_order:
                    known_order.remove(tcid)
                resolved_call_ids.add(tcid)

        if not pending_ids:
            cuts.add(index + 1)

    # The cut after the last message is always balanced (nothing crosses it).
    cuts.add(len(messages))
    return cuts, clean


def balanced_cut_indices(
    messages: Sequence[Message],
    verify_ids: bool = False,
    strict: bool = True,
) -> set[int]:
    """Return the set of *cut indices* (0..len) where no unanswered tool call
    crosses the cut.

    ``cut i`` is the boundary between ``messages[i - 1]`` and ``messages[i]``.
    A fold over the history maintains ``in_progress`` (the number of assistant
    tool calls not yet answered by a ``tool`` result); a cut is balanced iff
    ``in_progress == 0`` after processing ``messages[:i]``. Cut ``0`` (start)
    and cut ``len`` (after the last message) are always balanced.

    When ``verify_ids=True``, pending ``tool_call_id``s are tracked explicitly
    (from ``msg.tool_calls`` and ``ToolCallPart``s) and matched against
    ``msg.tool_call_id`` on ``role == "tool"`` messages. Orphan, duplicate, and
    out-of-order ids raise :class:`ValueError` in ``strict=True`` mode and are
    tolerated (ignored without corrupting the pending id set) in ``strict=False``
    mode. Intermediate cuts are marked balanced only when the pending id set is
    empty.

    Args:
        messages: Conversation messages to inspect.
        verify_ids: Enable explicit ``tool_call_id`` matching (default False
            preserves the legacy counter-based behavior exactly).
        strict: Only used with ``verify_ids=True``; raise on id anomalies.

    Raises:
        ValueError: On unbalanced tool history (negative counter in default
            mode, or orphan/duplicate/out-of-order ids in strict ``verify_ids``
            mode). Trailing unanswered tool calls are tolerated leniently.
    """
    if verify_ids:
        cuts, _clean = _verify_ids_cuts(messages, strict=strict)
        return cuts

    cuts = {0}
    in_progress = 0
    for i, msg in enumerate(messages, start=1):
        in_progress += message_tool_call_delta(msg)
        if in_progress < 0:
            raise ValueError(
                "unbalanced tool history: tool result with no matching call at index "
                f"{i - 1}"
            )
        if in_progress == 0:
            cuts.add(i)
    # The cut after the last message is always balanced (nothing crosses it).
    cuts.add(len(messages))
    return cuts


def nearest_balanced_cut_before(
    messages: Sequence[Message],
    index: int,
    verify_ids: bool = False,
    strict: bool = True,
) -> int:
    """Largest balanced cut <= index (never splits a call/result pair).

    ``index == len`` means "after the last message". Out-of-range indices are
    clamped: ``index < 0`` → ``0``, ``index > len`` → ``len``. ``verify_ids`` and
    ``strict`` are forwarded to :func:`balanced_cut_indices`.
    """
    if index < 0:
        return 0
    if index > len(messages):
        return len(messages)
    cuts = balanced_cut_indices(messages, verify_ids=verify_ids, strict=strict)
    return max(c for c in cuts if c <= index)


def validate_tool_call_pairing(
    messages: Sequence[Message], *, strict: bool = True
) -> bool:
    """Validate ``tool_call_id`` pairing across *messages*.

    With ``strict=True`` (default), raises :class:`ValueError` on the first
    orphan, duplicate, or out-of-order ``tool_call_id`` and returns ``True``
    otherwise. With ``strict=False``, never raises for id mismatches and returns
    ``True`` only if no anomalies were encountered (``False`` otherwise).
    """
    _cuts, clean = _verify_ids_cuts(messages, strict=strict)
    return clean
