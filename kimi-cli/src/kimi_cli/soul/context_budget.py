"""Context-budget policy: how much of the window may be used before compaction.

One concern per knob:

* the **output reserve** is the space kept for the model's completion.  A model's
  advertised max output (e.g. 384K on a 1M window) is an upper bound, not a fixed
  per-request reservation: the budget is capped at ``MAX_OUTPUT_RESERVE_RATIO``
  of the window, and every request clamps its actual output budget to what still
  fits (``input + max_output + margin <= window``, see
  :func:`request_output_budget`).  Reserving the full capability number used to
  push a 1M window's compaction trigger to ~60%, making
  ``compaction_trigger_ratio`` inert.
* the **safety margin** absorbs estimation error (the count is provider usage
  plus a ``tiktoken``/heuristic estimate of what was appended since), so it
  scales with the window: a fixed 4K is 2 % of 200K but 0.4 % of 1M.
* the **free-space floor** keeps a proportional slice of the window unused
  (``MIN_FREE_CONTEXT_RATIO``): running a session on fumes makes every step a
  coin flip on tokenizer drift.
* ``reserved_context_size`` is a *policy* request for free space. It is an
  absolute number, so it is clamped to ``MAX_POLICY_FREE_RATIO`` of the window
  — 75K is 37 % of a 200K window but 7 % of a 1M one, and an unclamped floor
  silently makes the ratio threshold inert on large windows.
* ``compaction_trigger_ratio`` is the policy ceiling on usage.

The trigger is ``min(ratio * window, window - reserve)`` and the reserve is
**usage-independent**: a reserve computed from the remaining window (the old
per-tool buffer term) shrinks as the context fills, so it can never act as a
guard. Growth is bounded at the source instead — tool output is truncated to
what fits after the reserve (see ``KimiToolset``), and any request is checked
again at the next step.
"""

from __future__ import annotations

import math

SAFETY_MARGIN_TOKENS: int = 4096
"""Absolute floor for the safety margin (tokens)."""

SAFETY_MARGIN_RATIO: float = 0.02
"""Safety margin as a fraction of the window (tokenizer/estimate drift scales)."""

MIN_FREE_CONTEXT_RATIO: float = 0.05
"""Never plan to run with less than this fraction of the window free."""

MAX_POLICY_FREE_RATIO: float = 0.25
"""A configured ``reserved_context_size`` cannot claim more than this fraction."""

LARGE_WINDOW_CUTOFF_TOKENS: int = 128_000
"""Context-window size above which ``large_window_cap`` applies (tokens)."""

MAX_OUTPUT_RESERVE_RATIO: float = 0.15
"""Cap on the output portion of the compaction reserve, as a fraction of the window.

A model's max output capability (for example 384K on a 1M window) is not a
mandatory per-request reservation: the request path clamps the actual
``max_tokens`` / ``max_completion_tokens`` to the remaining window
(:func:`request_output_budget`).  Without this cap the 384K capability alone
would reserve 38% of a 1M window and trigger compaction at ~60%, ignoring
``compaction_trigger_ratio``.
"""


def safety_margin_for_window(max_context_size: int) -> int:
    """Return the safety margin for *max_context_size* (absolute floor or ratio).

    The absolute 4096-token floor is also capped at 1/8 of the window so small
    local-model windows (2K/4K/8K) still have legal output headroom.
    """
    window = max(0, max_context_size)
    if window <= 0:
        return SAFETY_MARGIN_TOKENS
    normal = max(SAFETY_MARGIN_TOKENS, math.ceil(SAFETY_MARGIN_RATIO * window))
    return min(normal, max(64, window // 8))


def resolve_max_output_tokens(max_tokens: int | None, max_context_size: int) -> int:
    """Resolve the output budget used by the context reservation.

    ``None`` means "no budget configured, use the provider default". A provider
    default is *not* zero, so this falls back to the same convention
    :class:`LLMModel` uses when deriving an unset output budget: a quarter of
    the context window. Callers that can read the live provider budget should
    pass it instead of ``None`` (see
    :func:`kimi_cli.llm.effective_max_output_tokens`).

    An explicit ``0`` is preserved: it means "no output reservation" and is
    only useful for diagnostics/tests that pin the rest of the formula.
    """
    if max_tokens is not None:
        return max(0, max_tokens)
    return max(0, max_context_size // 4)


def output_reserve_for_window(
    max_tokens: int | None,
    max_context_size: int,
    *,
    max_output_reserve_ratio: float = MAX_OUTPUT_RESERVE_RATIO,
) -> int:
    """Return the output portion of the compaction reserve.

    The configured output budget is bounded by *max_output_reserve_ratio* of the
    window: a capability cap must not starve the conversation of context.  The
    request path still guarantees legality by clamping the request's actual
    output budget to what fits (:func:`request_output_budget`).
    """
    window = max(0, max_context_size)
    if window <= 0:
        return 0
    configured = resolve_max_output_tokens(max_tokens, window)
    if configured <= 0:
        return 0
    ratio = (
        float(max_output_reserve_ratio)
        if isinstance(max_output_reserve_ratio, (int, float))
        and not isinstance(max_output_reserve_ratio, bool)
        else MAX_OUTPUT_RESERVE_RATIO
    )
    cap = math.ceil(max(0.0, ratio) * window)
    return min(configured, cap)


def context_reserve(
    max_context_size: int,
    *,
    reserved_context_size: int,
    max_tokens: int | None = None,
    safety_margin_tokens: int | None = None,
    min_free_context_ratio: float = MIN_FREE_CONTEXT_RATIO,
    max_policy_free_ratio: float = MAX_POLICY_FREE_RATIO,
) -> int:
    """Return how many tokens must stay free before the next request.

    ``max(output reserve, clamped policy floor, free-space floor)``, never more
    than the window.

    ``safety_margin_tokens=None`` derives the margin from the window via
    :func:`safety_margin_for_window`; pass a number to pin it (tests).
    """
    window = max(0, max_context_size)
    if window <= 0:
        return 0
    margin = (
        safety_margin_tokens
        if safety_margin_tokens is not None
        else safety_margin_for_window(window)
    )
    output_reserve = output_reserve_for_window(max_tokens, window) + margin
    min_free = math.ceil(max(0.0, min_free_context_ratio) * window)
    policy_free = min(
        max(0, reserved_context_size),
        math.ceil(max(0.0, max_policy_free_ratio) * window),
    )
    if output_reserve <= window:
        return min(window, max(output_reserve, policy_free, min_free))
    # The configured output budget cannot fit the window at all: no reservation
    # can make such a request legal, and reserving the whole window would
    # compact on every single step. Keep the input floor instead.
    return min(window, max(min_free, min(policy_free, window - min_free)))


def compaction_threshold(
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
) -> int:
    """Return the smallest token count at which compaction must run.

    ``min(ratio * window, window - reserve, soft_token_threshold)`` where a
    positive ``soft_token_threshold`` is an absolute ceiling that applies even
    on a large window whose percentage threshold is far away.  ``0`` or ``None``
    disables the absolute ceiling.  When ``window > LARGE_WINDOW_CUTOFF_TOKENS``
    and ``large_window_cap`` is positive, it applies an additional absolute cap
    for large windows only.  The ratio is the policy ceiling, the reserve is
    the hard constraint, and whichever is earlier wins.
    """
    window = max(0, max_context_size)
    if window <= 0:
        return 0
    reserve = context_reserve(
        window,
        reserved_context_size=reserved_context_size,
        max_tokens=max_tokens,
        safety_margin_tokens=safety_margin_tokens,
        min_free_context_ratio=min_free_context_ratio,
        max_policy_free_ratio=max_policy_free_ratio,
    )
    threshold = math.floor(min(window * trigger_ratio, window - reserve))
    soft = soft_token_threshold or 0
    if soft > 0:
        threshold = min(threshold, soft)
    if window > LARGE_WINDOW_CUTOFF_TOKENS and (large_window_cap or 0) > 0:
        threshold = min(threshold, int(large_window_cap))
    return threshold


def output_headroom(
    max_context_size: int,
    input_tokens: int,
    *,
    safety_margin_tokens: int | None = None,
) -> int:
    """Return how many tokens remain for completion after accounting for input.

    ``max(0, window - input - margin)``.  A result of ``0`` means the request's
    *input alone* no longer fits the window (with the estimation margin): no
    output cap can make such a request legal, so callers must deterministically
    shrink the history before calling the provider instead of sending it.
    """
    window = max(0, max_context_size)
    if window <= 0:
        return 0
    margin = (
        safety_margin_tokens
        if safety_margin_tokens is not None
        else safety_margin_for_window(window)
    )
    return max(0, window - max(0, input_tokens) - max(0, margin))


def request_output_budget(
    max_context_size: int,
    input_tokens: int,
    *,
    max_tokens: int | None = None,
    safety_margin_tokens: int | None = None,
) -> int | None:
    """Return the largest legal output-token budget for one request.

    Providers validate ``input + max_output <= window``; the configured
    ``max_tokens`` is a capability ceiling, not a promise that every request
    reserves it.  The returned budget is ``min(configured, window - input -
    margin)``, where an unset ``max_tokens`` resolves conservatively to
    ``window // 4`` (see :func:`resolve_max_output_tokens`).

    ``None`` means no legal budget exists: the window is unknown/zero, the
    configured output budget is explicitly ``0``, or the input already consumes
    the whole window after the safety margin (``available <= 0``).  In that case
    callers must **not** send an unclamped request: shrink the history
    deterministically first (see :func:`output_headroom`).
    """
    window = max(0, max_context_size)
    if window <= 0:
        return None
    configured = resolve_max_output_tokens(max_tokens, window)
    if configured <= 0:
        return None
    available = output_headroom(
        window,
        input_tokens,
        safety_margin_tokens=safety_margin_tokens,
    )
    if available <= 0:
        return None
    return min(configured, available)


def output_budget_is_wasteful(max_tokens: int | None, max_context_size: int) -> bool:
    """True when the configured output budget exceeds half of the window.

    The request path clamps the actual budget to what fits, so this is only an
    informational signal about a very large configured capability (the model's
    completion budget will be halved for most of the conversation)."""
    window = max(0, max_context_size)
    if window <= 0:
        return False
    return resolve_max_output_tokens(max_tokens, window) * 2 > window
