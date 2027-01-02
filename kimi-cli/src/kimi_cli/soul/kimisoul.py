from __future__ import annotations

import asyncio
import os
import random
import sys
import regex as re
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import anyio
import kosong
import tenacity
from kosong import StepResult
from kosong.chat_provider import (
    APIConnectionError,
    APIEmptyResponseError,
    APIStatusError,
    APITimeoutError,
    RetryableChatProvider,
    StreamedMessagePart,
)
from kosong.message import Message, ThinkPart
from kosong.tooling import Tool
from tenacity import RetryCallState, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_base

from kimi_cli.background import build_active_task_snapshot
from kimi_cli.config import (
    cli_goal_mode,
    current_goal_tier,
    goal_strict_enabled,
    verification_enabled,
)
from kimi_cli.hooks.engine import HookEngine
from kimi_cli.llm import (
    LoopDetectedError,
    ModelCapability,
    effective_max_output_tokens,
    stream_loop_guard,
    with_output_budget_cap,
    with_raised_output_budget,
    with_thinking_effort,
)
from kimi_cli.notifications import (
    NotificationView,
    build_notification_message,
    extract_notification_ids,
)
from kimi_cli.soul import (
    ContextWindowExhausted,
    LLMNotSet,
    LLMNotSupported,
    MaxStepsReached,
    SessionRestartRequired,
    Soul,
    StatusSnapshot,
    _user_input_is_empty,
    wire_send,
)
from kimi_cli.session_state import TodoItemState
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.compaction import (
    CompactionInputTooLarge,
    CompactionOptions,
    CompactionResult,
    CompactMode,
    ManualCompactionError,
    SimpleCompaction,
    SurfaceChangedError,
    adaptive_preserve_depth,
    compute_summary_token_cap,
    estimate_text_tokens,
)
from kimi_cli.soul.context_budget import (
    compaction_threshold,
    output_budget_is_wasteful,
    request_output_budget,
    resolve_max_output_tokens,
    safety_margin_for_window,
)
from kimi_cli.soul.context_shrink import shrink_messages_to_budget
from kimi_cli.soul.compaction_ledger import CompactionLedger
from kimi_cli.soul.stream_filter import (
    # The empty-content-block stream filter lives in a shared module so every
    # LLM call site (agent step, compaction, /btw side questions) is protected
    # against backends that interleave empty reasoning/text/tool-call-arg
    # deltas.  Re-exported here for backward compatibility (existing imports
    # and tests reference ``kimisoul._...``).
    _EmptyPartFilteredChatProvider,
    _is_empty_content_block,
    _make_empty_part_filtering_callback,
)
from kimi_cli.soul.context_overflow import (
    OverflowRecoveryState,
    is_context_overflow_error,
)
from kimi_cli.soul.async_compaction import AsyncCompactionManager
from kimi_cli.soul.budget_forecast import classify_task_complexity
from kimi_cli.soul.budget_guard import (
    BUDGET_EXHAUSTED_MARKER,
    BUDGET_WARNING_MARKER,
    BudgetExceededError,
    BudgetGuard,
)
from kimi_cli.soul.token_ledger import TaskTokenLedger
from kimi_cli.soul.compaction_llm import resolve_compaction_llm
from kimi_cli.soul.constraint_ledger import ConstraintLedger
from kimi_cli.soul.context_pruning import ContextPruner
from kimi_cli.soul.context import Context
from kimi_cli.soul.request_gate import LLMRequestGate
from kimi_cli.soul.prefix_freeze import PrefixFreezeWindow
from kimi_cli.soul.failure_analysis import analyze_failure
from kimi_cli.soul.retry_policy import (
    RetryDecision,
    RetryPolicy,
    compute_repo_state_hash,
)
from kimi_cli.soul.task_plan import AcceptanceCriteriaStore
from kimi_cli.soul import model_router as _model_router
from kimi_cli.soul import reasoning_budget as _reasoning_budget
from kimi_cli.soul import specialist_review as _specialist_review
from kimi_cli.soul.tool_taxonomy import COMMAND_PARAM_KEYS, EDIT_TOOLS, EXECUTION_TOOLS
from kimi_cli.soul.working_state import (
    WorkingStateStore,
    reset_active_working_state,
    set_active_working_state,
)
from kimi_cli.soul.verification_classifier import (
    analyze_turn_verification,
    classify_execution,
    edit_paths_from_args,
    explicit_check_targets,
    parse_tool_arguments,
    summarize_turn_checks,
)
from kimi_cli.soul.verification_gate import VerificationGate
from kimi_cli.soul.convergence_gate import (
    ConvergenceGate,
    exploration_directive,
    is_shell_source_write,
    verification_nudge_directive,
)
from kimi_cli.soul.error_log import (
    PHASE_OVERFLOW_RECOVERY_FAILED,
    PHASE_STEP_RETRIES_EXHAUSTED,
    record_session_error,
)
from kimi_cli.soul.llm_request_recorder import LLMRequestRecorder
from kimi_cli.soul.message import (
    check_message,
    is_system_reminder_message,
    normalize_history,
    system,
    tool_result_to_message,
)
from kimi_cli.soul import slash as soul_slash
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools.broadcast.bus import (
    BroadcastBus,
    BroadcastError,
    is_local_publish,
    now_ms,
)
from kimi_cli.tools.broadcast.format import format_broadcast_batch
from kimi_cli.tools.broadcast.hub import (
    subscribe_agent as subscribe_broadcast_agent,
    unsubscribe_agent as unsubscribe_broadcast_agent,
)
from kimi_cli.tools.todo import Todo, TodoList
from kimi_cli.tools.utils import ToolRejectedError
from kimi_cli.utils.export import perform_export
from kimi_cli.utils.logging import logger
from kimi_cli.utils.tokens import (
    count_message_tokens,
    count_tokens,
    estimate_output_tokens,
    estimate_request_overhead,
)
from kimi_cli.wire.file import WireFile
from kimi_cli.wire.types import (
    BudgetExhausted,
    CompactionBegin,
    CompactionEnd,
    ContentPart,
    MCPLoadingBegin,
    MCPLoadingEnd,
    ReasoningBegin,
    StatusUpdate,
    SteerInput,
    StepBegin,
    StepInterrupted,
    StepRetry,
    TextPart,
    ToolResult,
    TurnBegin,
    TurnEnd,
)

if TYPE_CHECKING:

    def type_check(soul: KimiSoul):
        _: Soul = soul


# Bounded recovery budget for repeated-tool-call force-stops.  When the
# toolset's identical-call cycle / streak detectors fire, we do NOT
# end the turn silently (that would drop the user's request).  Instead we
# feed the model up to this many plain-user recovery prompts that restate
# the top-level requirement and demand either a different action or a
# text-only progress summary.
_MAX_LOOP_RECOVERY_ROUNDS = 3
_LOOP_RECOVERY_TEXT_MARKER = "[loop-recovery]"
_VERIFICATION_GATE_MARKER = "[verification-gate]"
#: Appended to a request (and to the stored context) when the history would
#: otherwise end on an assistant turn. Some strict backends reject such a
#: request outright — Gemini answers ``Requests ending with a model turn are
#: not supported.`` — so a lost in-turn continuation (see
#: ``_make_verification_gate_prompt``) must never surface as a provider error.
_MODEL_TAIL_CONTINUATION = (
    "[continuation] Continue the current task. The previous turn ended without a"
    " pending user request. Reply with a plain-text summary of what is done, or"
    " continue the remaining work — do not repeat a completed action."
)


def _make_verification_gate_prompt(gate_text: str) -> str:
    """Wrap verification-gate findings in a real user message.

    The result is a plain-text user message (never ``<system-reminder>``) so
    ``strip_system_reminders`` cannot remove it before the next LLM step — the
    same rule the loop-recovery prompt follows. Reminder-wrapped nudges were
    dropped in ``_step``, which made the gate a no-op and left the request
    ending on the assistant turn (rejected with 400 by strict providers).
    """
    return f"{_VERIFICATION_GATE_MARKER} {gate_text}"


def _make_loop_recovery_prompt(
    user_requirement: str,
    attempt: int,
    max_attempts: int,
    *,
    loop_reason: str | None = None,
    loop_tool: str | None = None,
) -> str:
    """Build a concise recovery prompt for a repeated-tool-call stop.

    Returns a real user message (never ``<system-reminder>``) so
    ``strip_system_reminders`` cannot remove it before the next LLM step.
    """
    lines = [
        f"{_LOOP_RECOVERY_TEXT_MARKER} Stop repeating tool calls.",
        f"Original task: {user_requirement}",
        "Next: do something different, or stop tools and summarize progress/blockers.",
        f"(recovery {attempt}/{max_attempts})",
    ]
    if loop_reason:
        lines.insert(1, f"Loop detector: {loop_reason}.")
    if loop_tool:
        lines.insert(2, f"Repeated tool: {loop_tool}.")
    return "\n".join(lines)


def _make_stream_loop_recovery_prompt(
    user_requirement: str,
    attempt: int,
    max_attempts: int,
) -> str:
    """Build a plain-user recovery prompt after an LLM output repetition loop.

    Returned as a real user message (never ``<system-reminder>``) so
    ``strip_system_reminders`` cannot remove it before the next LLM step.
    """
    return "\n".join(
        [
            f"{_LOOP_RECOVERY_TEXT_MARKER} Your previous response was interrupted "
            "because the output entered an infinite repetition loop (a provider-side "
            "bug). The repeated output was discarded.",
            f"Original task: {user_requirement}",
            "Next: do not repeat earlier text. Continue the task with a different "
            "approach, or stop and give a concise plain-text summary/answer now.",
            f"(recovery {attempt}/{max_attempts})",
        ]
    )


def _synthesize_loop_recovery_text(user_requirement: str) -> str:
    """Return a concise plain-text fallback when the model keeps looping.

    Guarantees the turn ends on a text block that answers the top-level user
    requirement instead of silently stopping after a tool call.
    """
    return (
        "I could not complete the task without repeating tool calls.\n\n"
        f"Original request: {user_requirement}\n\n"
        "Progress is preserved above. Rephrase, narrow the scope, or add context "
        "so I can continue."
    )


def _is_final_text_block(message: Message | None) -> bool:
    """Return ``True`` when *message* ends the turn on a plain text block.

    A valid final answer must have visible text content and must not end
    with tool calls or reasoning. Empty messages and messages whose last
    meaningful part is a ``ThinkPart`` or ``ToolCall`` are rejected so the
    soul can force a continuation.

    Trailing *empty* content blocks (empty ``ThinkPart``/``TextPart``, see
    :func:`_is_empty_content_block`) are ignored: some OpenAI-compatible
    backends interleave empty ``reasoning_content``/text deltas with real
    deltas (see :func:`_EmptyPartFilteredChatProvider`), and the stream-merge
    logic can leave a zero-length part after the final text block. Such a
    part carries no content and must not trip the text-block gate.
    """
    if message is None:
        return False
    parts = message.content or []
    if message.tool_calls:
        return False
    if not parts:
        return False
    # Skip trailing empty content blocks when locating the last meaningful part.
    last_part = None
    for part in reversed(parts):
        if _is_empty_content_block(part):
            continue
        last_part = part
        break
    if isinstance(last_part, TextPart) and last_part.text.strip():
        return True
    return False


def _message_has_reasoning(message: Message | None) -> bool:
    """True when the assistant message contains any non-empty ThinkPart.

    Reasoning-enabled providers emit thinking blocks as ``ThinkPart``(s)
    inside ``message.content``.  A step that produced such a block is
    "reasoned": the infinity-loop detectors in ``KimiToolset`` must reset
    because the model is making progress by thinking between tool calls.
    """
    if message is None:
        return False
    # Local import: keep the module-level import surface minimal (mirrors how
    # the other *Part helpers in this file already rely on wire types).
    from kosong.message import ThinkPart

    return any(
        isinstance(part, ThinkPart) and bool(part.think)
        for part in (message.content or [])
    )


_RATE_LIMIT_MESSAGE_MARKERS: tuple[str, ...] = (
    "too many requests",
    "rate limit",
    "rate-limit",
    "rate_limit",
    "ratelimit",
    "throttl",  # throttle / throttled / throttling
    "quota exceeded",
    "quota_exceeded",
    "requests per minute",
    "reqs per minute",
    "rpm limit",
    "qps limit",
    "overloaded",
)
"""Case-insensitive payload markers that identify a rate-limit / throttling
response, independently of the transport that reported it.

Backends disagree on how they report "slow down": a gateway may answer with an
HTTP status other than 429 (400/403/500) and a body such as
``{"request_id": "...", "code": "Throttling", "message": "An error occurred in
model serving, error message is: [Too many requests.]"}``, while a streaming
backend delivers the same payload as an in-stream SSE error event that
``kosong`` surfaces as a plain ``ChatProviderError``.  Neither carries status
429, so both used to escape :meth:`KimiSoul._is_retryable_error` and killed the
whole turn on the first occurrence.  Matching the payload text keeps the retry
decision correct no matter which layer produced the error.
"""

_MAX_ERROR_CHAIN_DEPTH = 5
"""How many ``__cause__``/``__context__`` links to inspect when classifying."""


def _error_chain(error: BaseException | None) -> list[BaseException]:
    """Return *error* plus its ``__cause__`` / ``__context__`` chain.

    Cycle-safe and depth-bounded: provider errors are frequently re-raised
    (``raise ChatProviderError(...) from exc``), so the original status code or
    payload often lives one or two links down.
    """
    chain: list[BaseException] = []
    seen: set[int] = set()
    current = error
    while current is not None and len(chain) < _MAX_ERROR_CHAIN_DEPTH:
        if id(current) in seen:
            break
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _status_code_of(error: BaseException) -> int | None:
    """Best-effort HTTP status code of *error* (``None`` when absent)."""
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "status", None)
    if status is None:
        return None
    try:
        return int(status)
    except (TypeError, ValueError):
        return None


def _retry_after_seconds(error: BaseException | None) -> float | None:
    """Return the ``Retry-After`` hint carried anywhere in *error*'s chain."""
    for candidate in _error_chain(error):
        value = getattr(candidate, "retry_after", None)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def is_rate_limit_error(error: BaseException | None) -> bool:
    """Return ``True`` when *error* is (or wraps) a rate-limit response.

    A rate limit is recognized either by the canonical ``429`` status code or
    by a throttling marker in the message (see
    :data:`_RATE_LIMIT_MESSAGE_MARKERS`).  The exception chain is inspected so
    a wrapper such as ``ChatProviderError("Error: ...")`` raised ``from`` an
    ``APIStatusError(429, ...)`` is still classified correctly.
    """
    if error is None:
        return False
    for candidate in _error_chain(error):
        if _status_code_of(candidate) == 429:
            return True
        message = str(candidate).lower()
        if any(marker in message for marker in _RATE_LIMIT_MESSAGE_MARKERS):
            return True
    return False


class _RateLimitAwareWait(wait_base):
    """Tenacity wait callable that honors ``Retry-After`` for rate limits.

    Rate-limit (429 / throttling payload) retries use a longer, independent
    backoff budget than ordinary transient errors, because a provider that is
    rejecting requests needs time to drain rather than a fast retry.
    """

    def __init__(
        self,
        *,
        default_initial: float = 0.3,
        default_max: float = 5.0,
        default_jitter: float = 0.5,
        rate_limit_initial: float = 1.0,
        rate_limit_max: float = 30.0,
        rate_limit_jitter: float = 1.0,
        max_retry_after: float = 60.0,
    ) -> None:
        self.default_initial = default_initial
        self.default_max = default_max
        self.default_jitter = default_jitter
        self.rate_limit_initial = rate_limit_initial
        self.rate_limit_max = rate_limit_max
        self.rate_limit_jitter = rate_limit_jitter
        self.max_retry_after = max_retry_after

    def __call__(self, retry_state: RetryCallState) -> float:
        attempt = retry_state.attempt_number
        exception = retry_state.outcome.exception() if retry_state.outcome else None
        if is_rate_limit_error(exception):
            retry_after = _retry_after_seconds(exception)
            if retry_after is not None:
                return float(min(retry_after, self.max_retry_after))
            return min(
                self.rate_limit_initial * (2 ** (attempt - 1))
                + random.uniform(0, self.rate_limit_jitter),
                self.rate_limit_max,
            )
        return min(
            self.default_initial * (2 ** (attempt - 1))
            + random.uniform(0, self.default_jitter),
            self.default_max,
        )


_RETRY_WAIT = _RateLimitAwareWait()


def classify_api_error(e: Exception) -> tuple[str, int | None]:
    """Classify an LLM API exception into (error_type, status_code).

    Returns:
        (error_type, status_code) where status_code is None for non-HTTP errors.
    """
    status_code: int | None = None
    if isinstance(e, APIStatusError):
        status = getattr(e, "status_code", getattr(e, "status", 0))
        status_code = int(status) if status else None
        if status == 429:
            return "rate_limit", status_code
        if status in (401, 403):
            return "auth", status_code
        if is_rate_limit_error(e):
            # Non-429 status carrying a throttling payload (see
            # ``is_rate_limit_error``): the step retry loop treats it as a
            # transient rate limit, so reports/snapshots must agree.
            return "rate_limit", status_code
        if status >= 500:
            return "5xx_server", status_code
        if 400 <= status < 500:
            # Delegate marker matching to context_overflow so the marker list
            # lives in exactly one place.
            if is_context_overflow_error(e):
                return "context_overflow", status_code
            return "4xx_client", status_code
        return "api", status_code
    if isinstance(e, APIConnectionError):
        return "network", None
    if isinstance(e, (APITimeoutError, TimeoutError)):
        return "timeout", None
    if isinstance(e, APIEmptyResponseError):
        return "empty_response", None
    if is_rate_limit_error(e):
        # Throttling delivered as a plain ``ChatProviderError`` (e.g. an
        # in-stream error event with no HTTP status attached).
        return "rate_limit", None
    return "other", None


type StepStopReason = Literal["no_tool_calls", "tool_rejected", "tool_call_repeat"]



_STEER_QUEUE_MAX = 32
"""Upper bound on queued steer messages.

Steers are best-effort operator nudges consumed between steps; if the consumer
is not draining (long tool call, paused UI) an unbounded queue would retain one
string/ContentPart list per keystroke batch for the whole process lifetime.
Dropping the *oldest* entry keeps the freshest intent, which matches the UI
semantics of "the newest steer wins".
"""

_BROADCAST_POLL_INTERVAL_S = 1.0
"""Seconds between two broadcast-bus reads of a running soul.

This is the *upper* bound on delivery latency for a message published by another
process, and only while this soul's poller runs: a publish by a session of the
same process wakes the poller immediately (``tools/broadcast/hub.py``), and a
backlog is read the moment a turn starts.  One indexed range scan per second per
running agent is negligible (microseconds on an idle bus), so the interval stays
short enough that a peer's coordination note lands before the model's next step.
"""

_BROADCAST_SAFETY_TOKENS = 2048
"""Context headroom kept free when sizing one broadcast injection."""

_BROADCAST_BUDGET_DIVISOR = 4
"""A broadcast injection may never claim more than 1/N of the context window."""

_BROADCAST_MAX_BUDGET_TOKENS = 8000
"""Absolute cap on the token budget of one broadcast injection."""


@dataclass(frozen=True, slots=True)
class StepOutcome:
    stop_reason: StepStopReason
    assistant_message: Message


type TurnStopReason = StepStopReason


@dataclass(frozen=True, slots=True)
class TurnOutcome:
    stop_reason: TurnStopReason
    final_message: Message | None
    step_count: int
    # Structured completion report (criteria -> changed files
    # -> verification outcomes -> risks -> tokens), when available.
    completion_report: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class StreamThroughput:
    """Measured completion throughput of one step's LLM response."""

    stream_seconds: float | None = None
    """How long the response kept arriving (first streamed part → last one)."""
    tokens_per_second: float | None = None
    """Completion tokens per second over :attr:`stream_seconds`."""
    time_to_first_token: float | None = None
    """Seconds from sending the request to receiving its first part."""


_NO_THROUGHPUT = StreamThroughput()


def _stream_throughput(result: StepResult) -> StreamThroughput:
    """Measure the throughput of the LLM response *result* carries.

    ``StreamTiming`` is taken inside :func:`kosong.generate`'s receive loop, so
    its window is the network stream itself: the first part that reached this
    client → the last part it received. Neither the provider's
    time-to-first-token nor however long this process took to render or merge
    the parts is part of it — which is exactly what a "tokens per second"
    number has to mean to be comparable across providers.

    The token count is the provider-reported ``usage.output`` (reasoning,
    text and tool-call arguments). Gateways that never send a usage chunk get
    an estimate from the generated message instead, so the rate stays
    available.
    """
    timing = result.timing
    if timing is None:
        return _NO_THROUGHPUT
    if timing.output_tokens is None:
        timing = timing.with_output_tokens(estimate_output_tokens(result.message))
    return StreamThroughput(
        stream_seconds=timing.seconds,
        tokens_per_second=timing.tokens_per_second,
        time_to_first_token=timing.time_to_first_token,
    )


_INTERNAL_UPSTREAM_USER_MARKERS = (
    "[verification-gate]",
    "[loop-recovery]",
    "[continuation]",
    "[retry-policy]",
    "[blocker-report]",
)


def _is_internal_recovery_user_message(message: Message) -> bool:
    """True for injected internal recovery/continuation prompts."""
    if message.role != "user":
        return False
    text = message.extract_text(" ")
    return any(marker in text for marker in _INTERNAL_UPSTREAM_USER_MARKERS)


def _current_turn_start_index(history: Sequence[Message]) -> int | None:
    """Return the index of the current turn's first *real* user message.

    Scans backwards from the end and stops at the most recent user message
    that is neither an injected ``<system-reminder>`` nor an internal recovery
    prompt (verification gate / loop recovery / continuation).
    """
    for idx in range(len(history) - 1, -1, -1):
        msg = history[idx]
        if msg.role != "user" or is_system_reminder_message(msg):
            continue
        if _is_internal_recovery_user_message(msg):
            continue
        return idx
    return None


def _normalized_user_message_text(message: Message) -> str | None:
    """Whitespace-normalized text of a user message, or None when it has no text.

    Embedded ``<system-reminder>``, ``<git-context>``, and ``<repo-map>`` blocks
    (startup orientation, auto-retrieved memories, prefix notices) are stripped
    so a resumed interrupted turn matches its persisted user message even when
    first-turn startup context or reminders differ across restarts.
    """
    raw = re.sub(
        r"<(?:system-reminder|git-context|repo-map)>[\s\S]*?</(?:system-reminder|git-context|repo-map)>",
        " ",
        message.extract_text(" "),
    )
    text = " ".join(raw.split())
    return text or None


def _find_resumable_turn_user_message(
    history: Sequence[Message], user_message: Message
) -> tuple[int, Message] | None:
    """Find an unanswered turn in *history* started by the same user prompt.

    Used after an auto-restart / context restore: the interrupted turn's user
    message is already persisted in the context, so re-appending it would
    Returns ``(index, message)`` when the last real
    user message matches *user_message* and no final assistant answer (an
    assistant message without tool calls) follows it — only partial completed
    assistant tool-call steps and tool results may trail it.
    """
    target = _normalized_user_message_text(user_message)
    index = _current_turn_start_index(history)
    if index is None:
        return None
    candidate = history[index]
    if target is not None:
        if _normalized_user_message_text(candidate) != target:
            return None
    elif candidate.content != user_message.content:
        # Media-only prompts have no text; compare their content parts instead.
        return None
    for msg in history[index + 1 :]:
        if msg.role == "assistant":
            if not msg.tool_calls:
                # A final assistant answer is already present: the turn
                # completed, so an identical new prompt is a fresh turn.
                return None
            continue
        if msg.role == "user" and not is_system_reminder_message(msg):
            if _is_internal_recovery_user_message(msg):
                continue
            # Another real user message (e.g. a steer) moved the turn on.
            return None
        # Tool results and system reminders are partial-turn artifacts.
    return index, candidate


def _compaction_export_missing(prompt: str, work_dir: Any) -> bool:
    """Return True when *prompt* references a compaction export file that no
    longer exists.

    Compaction prompts embed the pre-compaction export path (relative to the
    work dir). Anonymous sessions delete those files on close, so a resumed
    session must not adopt a persisted prompt pointing at a deleted file.
    """
    if ".kimix_cache" not in prompt:
        return False
    for match in re.finditer(
        r"\.kimix_cache[/\\](?:context_compacted|context_[0-9a-f]+)\.md",
        prompt,
    ):
        candidate = Path(str(work_dir)) / match.group(0).replace("\\", "/")
        if not candidate.exists():
            return True
    return False


_COMPACTION_MIN_PROGRESS_RATIO: float = 0.10
"""Minimum relative reduction for a compaction to count as progress.

A compaction that leaves the context at or above 85% of the threshold *and*
cuts less than this fraction is treated as "no progress": the next attempt
escalates and the auto path is eventually suppressed instead of repeating the
same call.
"""


class _FrozenToolsetView:
    """Thin Toolset proxy exposing frozen tool declarations while delegating dispatch."""

    def __init__(self, inner: Any, frozen_tools: list[Any]) -> None:
        self._inner = inner
        self._frozen_tools = frozen_tools

    @property
    def tools(self) -> list[Any]:
        return self._frozen_tools

    def handle(self, tool_call: Any) -> Any:
        return self._inner.handle(tool_call)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _looks_like_git_repo(work_dir: Any) -> bool:
    """Cheap upward ``.git`` marker check (avoids spawning git in temp dirs)."""
    try:
        current = Path(str(work_dir))
        for _ in range(12):
            if (current / ".git").exists():
                return True
            parent = current.parent
            if parent == current:
                break
            current = parent
    except Exception:
        return False
    return False


class KimiSoul:
    """The soul of Kimi Code CLI."""

    def __init__(
        self,
        agent: Agent,
        *,
        context: Context,
        anonymous: bool = False,
    ):
        """
        Initialize the soul.

        Args:
            agent (Agent): The agent to run.
            context (Context): The context of the agent.
            anonymous (bool): Whether the session is anonymous. When True,
                history files are deleted on close.
        """
        self._agent = agent
        self._runtime = agent.runtime
        # Tools (e.g. the subagent ``ask`` bridge) may need the owning soul to
        # answer a question from the main agent while its turn is suspended in
        # a tool call.  The runtime is passed to tool constructors; attach the
        # back-reference here, at the single point both are paired.
        self._runtime.soul = self
        self._anonymous = anonymous
        self._approval = agent.runtime.approval
        self._loop_control = agent.runtime.config.loop_control

        # Task token ledger: restored from <session.dir>/token_ledger.jsonl
        # for root sessions and shared with subagents / kimix child sessions.
        ledger = getattr(agent.runtime, "token_ledger", None)
        if not isinstance(ledger, TaskTokenLedger):
            ledger = TaskTokenLedger(None, root_session_id=agent.runtime.session.id)
            agent.runtime.token_ledger = ledger
        self._token_ledger: TaskTokenLedger = ledger
        if isinstance(getattr(agent.runtime.session, "custom_data", None), dict):
            agent.runtime.session.custom_data["_token_ledger"] = ledger
        self._budget_guard = BudgetGuard(ledger, self._loop_control)

        # Each root, subagent and temporary context owns a sibling history log.
        from kimi_cli.soul.history_index import HistoryIndex

        context_dir = context.file_backend.parent
        session_dir = agent.runtime.session.dir
        is_root_context = context_dir == session_dir
        legacy_json_path = (
            session_dir / "history_index" / f"{agent.runtime.session.id}.json"
            if is_root_context
            else context_dir / "history_index" / f"{agent.runtime.subagent_id or 'temporary'}.json"
        )
        self._history_index = HistoryIndex(
            jsonl_path=context_dir / "history.jsonl",
            legacy_json_path=legacy_json_path,
        )
        self._history_index.load()
        if is_root_context:
            # Root lifecycle operations close this retained JSONL handle before
            # moving or deleting the session directory on Windows.
            agent.runtime.session._history_index = self._history_index
        self._runtime.history_index = self._history_index

        # Wire context appends into the history indexer
        def _on_append(msgs: Sequence[Message]) -> None:
            self._history_index.index_messages(msgs)

        context._on_append = _on_append
        context._on_replace = lambda msgs: self._history_index.index_messages(
            msgs, dedupe_existing=True
        )
        self._context = context
        self._context.model_name = self.model_name
        if isinstance(self._agent.toolset, KimiToolset) and getattr(
            self._agent.toolset, "_context_token_provider", None
        ) is None:
            self._agent.toolset.set_context_token_provider(
                lambda: self._context.token_count_with_pending
            )

        # On resume, adopt the exact system
        # prompt persisted with the context so the first request after resume
        # reuses the previous process's prompt string (provider prefix-cache
        # continuity). Skip adoption when the persisted prompt references a
        # compaction export file that no longer exists (e.g. anonymous session
        # cleanup) — re-render normally in that case.
        restored_prompt = self._context.system_prompt
        if restored_prompt and not _compaction_export_missing(
            restored_prompt, agent.runtime.session.work_dir
        ):
            agent.system_prompt_cached = restored_prompt

        # Durable compaction transaction ledger. Failure-isolated —
        # a broken session dir or ledger path must never break soul init.
        # ``CompactionLedger.for_session`` already degrades to a no-op ledger on
        # disabled config or I/O errors; this extra guard treats any other
        # construction failure as ``None`` (compaction then simply skips the
        # ledger) with a warning.
        try:
            self._compaction_ledger = CompactionLedger.for_session(
                agent.runtime.session.dir,
                enabled=self._loop_control.compaction_ledger_enabled,
            )
        except Exception as exc:  # noqa: BLE001 — ledger must never break soul init
            logger.warning(
                "Failed to initialize compaction ledger for session {sid}: {err}; "
                "compaction transactions will not be persisted",
                sid=agent.runtime.session.id,
                err=exc,
            )
            self._compaction_ledger = None

        if self._loop_control.adaptive_preserve_enabled:
            self._compaction = SimpleCompaction(
                max_preserved_messages=self._loop_control.max_preserved_messages,
                preserve_depth=lambda msgs: adaptive_preserve_depth(
                    msgs,
                    min_preserved=self._loop_control.min_preserved_messages,
                    max_preserved=self._loop_control.max_preserved_messages,
                ),
                decision_section_enabled=self._loop_control.compaction_decision_section_enabled,
            )
        else:
            self._compaction = SimpleCompaction(
                max_preserved_messages=self._loop_control.max_preserved_messages,
                decision_section_enabled=self._loop_control.compaction_decision_section_enabled,
            )

        self._llm_request_recorder = LLMRequestRecorder()
        self._recorder_restored = False
        self._steer_queue: asyncio.Queue[str | list[ContentPart]] = asyncio.Queue(
            maxsize=_STEER_QUEUE_MAX
        )
        # Wake event set by ``request_steer`` so a steer can interrupt the
        # currently streaming step (see ``_agent_loop`` step race).
        self._steer_wake_event = asyncio.Event()
        self._current_step_task: asyncio.Task[Any] | None = None
        self._run_active = False
        # The event loop the soul runs on (set by ``run``). Used by ``Steer``
        # to marshal thread-safe enqueues from other loops/threads.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_tool_calls: list[tuple[str, str]] = []
        self._current_turn_id: str = ""
        self._current_step_no: int = 0
        self._current_turn_user_text: str = ""
        self._current_turn_user_message: Message | None = None
        self._current_turn_start_history_index: int = 0
        self._global_step_no: int = 0
        # ``time.monotonic()`` when the latest interactive LLM request was
        # issued (see ``last_request_started_at``). Display-only telemetry: the
        # collapsed ``thinking...`` indicator measures a reasoning block's rate
        # from this instant, so the reported tokens/second includes the
        # provider's time-to-first-token (prefill) instead of starting only once
        # the first reasoning chunk has already arrived.
        self._request_started_at: float | None = None
        self._hook_engine: HookEngine = HookEngine()
        self._init_verification_gates()
        self._last_verification_evidence: dict[str, Any] | None = None
        # Cost nudges driven by the convergence gate's step observation:
        # the pre-edit exploration budget and the "edited, not verified yet" note.
        self._last_convergence_outcome: Any | None = None
        self._exploration_nudge_fired: bool = False
        self._verify_nudged_for_edit: bool = False
        # Acceptance criteria store (failure-isolated), adaptive
        # retry policy and the completion report for the current turn.
        self._acceptance_criteria_store: AcceptanceCriteriaStore | None = None
        try:
            self._acceptance_criteria_store = AcceptanceCriteriaStore(
                session_dir=agent.runtime.session.dir
            )
        except Exception:
            self._acceptance_criteria_store = None
        # Structured working state + durable artifact store
        # (failure-isolated; subagent runtimes carry their own scoped store).
        self._working_state_store: WorkingStateStore | None = None
        try:
            existing_ws = getattr(agent.runtime, "working_state_store", None)
            if isinstance(existing_ws, WorkingStateStore):
                self._working_state_store = existing_ws
            else:
                self._working_state_store = WorkingStateStore.for_session(
                    agent.runtime.session
                )
                if self._working_state_store is not None:
                    self._runtime.working_state_store = self._working_state_store
            if (
                self._working_state_store is not None
                and getattr(self._runtime, "role", "root") == "root"
                and isinstance(
                    getattr(self._runtime.session, "custom_data", None), dict
                )
            ):
                self._runtime.session.custom_data["_working_state_store"] = (
                    self._working_state_store
                )
            if self._working_state_store is not None:
                with suppress(Exception):
                    if not self._working_state_store.session_id:
                        self._working_state_store.set_session_id(
                            str(getattr(self._runtime.session, "id", "") or "")
                        )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Working state init failed: {err}", err=exc)
            self._working_state_store = None
        self._artifact_store: Any = getattr(agent.runtime, "artifact_store", None)
        if self._artifact_store is None:
            try:
                from kimi_cli.soul.artifact_store import configure_artifact_store

                self._artifact_store = configure_artifact_store(
                    agent.runtime.session,
                    retention_days=getattr(
                        self._loop_control, "artifact_retention_days", 14
                    ),
                    max_session_bytes=getattr(
                        self._loop_control,
                        "artifact_max_session_bytes",
                        100 * 1024 * 1024,
                    ),
                )
                if self._artifact_store is not None:
                    self._runtime.artifact_store = self._artifact_store
            except Exception:  # noqa: BLE001
                self._artifact_store = None
        # Trace-driven orchestration state (per turn).
        self._task_profile: Any | None = None
        self._route_decision: Any | None = None
        self._routing_context_cache: Any | None = None
        self._routing_original_llm: Any | None = None
        self._ephemeral_llms: list[Any] = []
        self._capability_escalations_used: int = 0
        self._capability_escalation_active: bool = False
        self._capability_escalated_role: str = ""
        self._pending_escalation_message: str | None = None
        self._last_reasoning_budget: Any | None = None
        self._active_step_effort: str | None = None
        self._specialist_review_result: Any | None = None
        self._last_specialist_review: dict[str, Any] | None = None
        self._specialist_review_nudged: bool = False
        self._prior_review_edits: set[tuple[str, str]] = set()
        self._turn_command_history: list[dict[str, Any]] = []
        self._pending_failure_recovery: tuple[RetryDecision, Any] | None = None
        self._failure_recovery_messages_used = 0
        self._blocker_report_injected = False
        self._last_blocker_report: dict[str, Any] | None = None
        self._last_completion_report: dict[str, Any] | None = None
        # /goal tier + independent verifier state (Option D/F).
        self._last_goal_mode: str = ""
        self._last_guard_findings: list[dict[str, Any]] = []
        self._last_verifier_result: dict[str, Any] | None = None
        self._last_recommended_mode: str = ""
        self._verification_gate_exhausted: bool = False
        self._goal_verifier_rounds: int = 0
        if self.is_root:
            self._runtime.notifications.ack_ids("llm", extract_notification_ids(context.history))


        # Track rotated compaction export files for cleanup on close.
        # We keep an explicit list of exported pre-compact markdown files so
        # anonymous sessions can remove each file individually instead of
        # wiping a whole directory (which could affect unrelated files).
        # Context pruner for smart history removal
        self._pruner = ContextPruner(
            enabled=self._loop_control.context_pruning_enabled,
            trigger_ratio=self._loop_control.prune_trigger_ratio,
            target_ratio=self._loop_control.prune_target_ratio,
            stable_prefix_messages=self._loop_control.prune_stable_prefix_messages,
            recent_messages_protected=self._loop_control.prune_recent_messages_protected,
            min_free_tokens=self._loop_control.prune_min_free_tokens,
            soft_prune_token_threshold=self._loop_control.prune_soft_token_threshold,
            cooldown_steps=self._loop_control.prune_cooldown_steps,
            min_usage_growth=self._loop_control.prune_min_usage_growth,
            max_fraction_per_pass=self._loop_control.prune_max_fraction_per_pass,
            ephemeral_enabled=self._loop_control.prune_ephemeral_enabled,
            ephemeral_notifications=self._loop_control.prune_ephemeral_notifications,
            ephemeral_task_snapshots=self._loop_control.prune_ephemeral_task_snapshots,
            ephemeral_dmail_notices=self._loop_control.prune_ephemeral_dmail_notices,
            ephemeral_checkpoint_markers=self._loop_control.prune_ephemeral_checkpoint_markers,
            substantive_enabled=self._loop_control.prune_substantive_enabled,
            tool_output_min_tokens=self._loop_control.prune_tool_output_min_tokens,
            micro_compress_enabled=self._loop_control.prune_micro_compress_enabled,
            micro_compress_min_saved_chars=self._loop_control.prune_micro_compress_min_saved_chars,
            min_cache_prefix_depth=self._loop_control.prune_min_cache_prefix_depth,
            cache_loss_penalty=self._loop_control.prune_cache_loss_penalty,
            session=self._runtime.session,
            elide_thinking=self._loop_control.prune_elide_thinking,
            think_recent_protected=self._loop_control.prune_think_recent_protected,
            think_min_chars=self._loop_control.prune_think_min_chars,
            soft_oversized_token_threshold=self._loop_control.prune_soft_oversized_token_threshold,
            dedupe_near_duplicates=self._loop_control.prune_dedupe_near_duplicates,
        )
        with suppress(Exception):
            self._pruner.seed_ref_counter(self._history_index.max_prune_ref_index())
        self._recently_restored_refs: set[str] = set()
        self._runtime.on_recall_ref = self._recently_restored_refs.add

        # Live working-state constraint ledger (survives compaction, shared with subagents)
        existing_constraint_ledger = getattr(self._runtime, "constraint_ledger", None)
        if isinstance(existing_constraint_ledger, ConstraintLedger):
            self._constraint_ledger = existing_constraint_ledger
        else:
            self._constraint_ledger = ConstraintLedger.for_session(
                agent.runtime.session.dir,
                enabled=self._loop_control.constraint_ledger_enabled,
            )
            self._runtime.constraint_ledger = self._constraint_ledger
            if is_root_context:
                with suppress(Exception):
                    setattr(agent.runtime.session, "constraint_ledger", self._constraint_ledger)

        # Interactive/background request coordination: a background compaction
        # request may never delay (or queue in front of) a user turn.
        existing_gate = getattr(self._runtime, "llm_request_gate", None)
        if isinstance(existing_gate, LLMRequestGate):
            self._llm_gate = existing_gate
        else:
            self._llm_gate = LLMRequestGate()
            self._runtime.llm_request_gate = self._llm_gate

        # Asynchronous background compaction manager.
        # Started at turn end only (never in the step prologue) so the bulk
        # summarization can never race the request that renders the turn.
        self._async_compaction = AsyncCompactionManager(
            self._compaction,
            enabled=self._loop_control.async_compaction_enabled,
            soft_trigger_ratio=self._loop_control.async_compaction_soft_ratio,
            hard_summary_token_cap=self._loop_control.compaction_max_summary_tokens,
            gate=self._llm_gate,
            request_timeout_s=self._loop_control.async_compaction_request_timeout_s,
            preempt_cooldown_s=self._loop_control.async_compaction_preempt_cooldown_s,
            token_ledger=self._token_ledger,
            turn_id_getter=lambda: getattr(self, "_current_turn_id", None) or None,
        )

        # KV-cache prefix freeze window
        self._prefix_freeze = PrefixFreezeWindow(
            enabled=self._loop_control.prefix_freeze_enabled,
        )
        if isinstance(self._agent.toolset, KimiToolset):
            self._agent.toolset.add_mutation_callback(self._prefix_freeze.record_tool_mutation)
        self._skill_catalog_dirty = False
        self._runtime.on_skills_changed = self._on_skills_changed

        # Lazy cross-session memory extractor (initialized on first PostCompact/SessionEnd)
        self._memory_extractor: Any = None
        self._memory_store_owned: bool = False
        # Automatic memory retrieval bookkeeping (per-turn guard,
        # last injected reminder stats for /context).
        self._memory_retrieval_turn_id: str = ""
        self._last_memory_injection: dict[str, Any] | None = None
        # RepoMem Git-anchored memory convergence (all best-effort, off-loop).
        from kimi_cli.memory.lifecycle import MemoryProvider

        self._memory_provider: MemoryProvider = MemoryProvider()
        self._repomem_session_snapshot: str | None = None
        self._repomem_session_snapshot_computed: bool = False
        self._repomem_hooks_scheduled: bool = False
        self._repomem_hooks_task: asyncio.Task[Any] | None = None
        self._repomem_demote_tasks: set[asyncio.Task[Any]] = set()
        # Cumulative pruning/compaction stats for /context.
        self._prune_stats: dict[str, int] = {
            "dropped": 0,
            "elided": 0,
            "freed_tokens": 0,
            "compactions": 0,
        }
        # Task-level filesystem checkpoints (failure-isolated).
        self._fs_checkpoints: Any = None
        self._fs_checkpoint_id: str | None = None
        try:
            from kimi_cli.soul.fs_checkpoint import FsCheckpointStore

            session_dir = agent.runtime.session.dir
            work_dir = getattr(agent.runtime.session, "work_dir", None)
            self._fs_checkpoints = FsCheckpointStore(
                session_dir,
                work_dir=str(work_dir) if work_dir is not None else None,
            )
        except Exception as exc:  # noqa: BLE001 — checkpoints must never break init
            logger.debug("FS checkpoint store init failed: {err}", err=exc)
            self._fs_checkpoints = None

        # Cross-process broadcast bus (``broadcast`` tool).  Every agent process
        # in this work directory shares ``.kimix_cache/_broadcast.db``;
        # ``_broadcast_last_time`` is *this session's* read cursor and starts at
        # session-creation time so a fresh session only receives what other
        # agents publish from now on.  The cursor is a millisecond epoch key and
        # the bus keys are strictly increasing, so ``time >= cursor`` never
        # misses a message and only needs one rowid range scan per poll.
        # Root and subagent sessions own a cursor each: every session must be
        # woken and must inject the message into its own context.
        self._broadcast_bus = BroadcastBus(work_dir=agent.runtime.session.work_dir)
        self._broadcast_last_time: int = now_ms()
        self._broadcast_poll_interval: float = _BROADCAST_POLL_INTERVAL_S
        self._broadcast_task: asyncio.Task[None] | None = None
        # Identity of this session on the bus (``Runtime.broadcast_endpoint``): it
        # tags our own publishes (so we never read them back) and keys this
        # session in the in-process wake-up registry.  The ``broadcast`` tool of
        # the same runtime reuses the value, so publishing and reading agree.
        self._broadcast_endpoint: str = agent.runtime.broadcast_endpoint
        # Woken by ``hub.notify_local`` when a sibling session of this process
        # publishes: the poll loop then ticks now instead of waiting out the
        # interval.  Re-created per run, because an ``asyncio.Event`` binds to the
        # loop that first awaits it and a soul may run each prompt on a new loop.
        self._broadcast_wake_event = asyncio.Event()
        self._broadcast_loop: asyncio.AbstractEventLoop | None = None
        # A publish happened while this session was idle (no poller running), so
        # the next turn must poll immediately instead of honouring the throttle.
        self._broadcast_pending_kick: bool = False
        # Cursor value from before the first steered-but-not-yet-consumed batch,
        # used to rewind instead of losing messages when a turn ends early.
        self._broadcast_cursor_backup: int | None = None
        # Monotonic timestamp of the last poll cycle; the interval throttle is
        # anchored to it, so a turn starting after an idle stretch reads the
        # backlog right away (see ``_broadcast_poll_loop``).
        self._broadcast_last_poll_at: float = 0.0
        self._broadcast_delivered: int = 0
        self._broadcast_polls: int = 0
        self._broadcast_pruned: int = self._prune_broadcast_history()

        self._compact_cache_dir: list[Path] = []
        # Auto-compaction hysteresis: a compaction that does not bring the
        # context below 85% of the threshold (or cut it by at least
        # ``_COMPACTION_MIN_PROGRESS_RATIO``) must not be retried blindly.
        self._compaction_no_progress: int = 0
        self._compaction_in_progress: bool = False
        self._last_auto_compaction_step: int = -1
        self._compaction_suppressed_logged: bool = False
        self._output_budget_warned: bool = False
        # Overhead baseline for provider-usage-based input estimates: provider
        # usage includes the system prompt + tool schemas of the request it
        # measured, so overhead changes since then must be added explicitly.
        self._last_request_overhead_tokens: int | None = None
        self._pending_request_overhead_tokens: int | None = None
        self._finalizer = weakref.finalize(
            self,
            KimiSoul._sync_cleanup,
            self._compact_cache_dir,
            self._context.file_backend,
            self._anonymous,
        )

    # ── Task token ledger helpers ─────────────────────────────────────────

    def _ledger_call_kind(self, step_attempt: int = 1) -> str:
        if getattr(self._runtime, "role", "root") == "subagent":
            return "subagent"
        if getattr(self, "_capability_escalation_active", False):
            return "escalated"
        override = getattr(self._runtime, "token_ledger_call_kind", None)
        if isinstance(override, str) and override:
            return override
        return "retry" if step_attempt > 1 else "main"

    def _ledger_agent_id(self) -> str | None:
        subagent_id = getattr(self._runtime, "subagent_id", None)
        if isinstance(subagent_id, str) and subagent_id:
            return subagent_id
        tagged = getattr(self._runtime, "token_ledger_agent_id", None)
        return tagged if isinstance(tagged, str) and tagged else None

    def _record_usage(
        self,
        usage: Any | None,
        *,
        call_kind: str,
        model: str | None = None,
        elapsed_s: float | None = None,
        step_no: int | None = None,
        attempt: int | None = None,
        status: str = "ok",
        error_type: str | None = None,
        message_id: str | None = None,
        success: bool = True,
    ) -> Any | None:
        try:
            ledger = getattr(self, "_token_ledger", None)
            if ledger is None:
                return None
            return ledger.record_usage(
                usage,
                call_kind=call_kind,
                model=model if isinstance(model, str) else self.model_name,
                turn_id=getattr(self, "_current_turn_id", "") or None,
                agent_id=self._ledger_agent_id(),
                elapsed_s=elapsed_s,
                step_no=step_no,
                attempt=attempt,
                status=status,
                error_type=error_type,
                message_id=message_id,
                success=success,
            )
        except Exception as exc:  # noqa: BLE001 — accounting must never break a step
            logger.debug("Failed to record ledger usage: {err}", err=exc)
            return None

    def _resolve_provider_dict(self) -> dict[str, Any] | None:
        """Current kimix provider_dict, when this session runs under a configured provider."""
        try:
            session = self._runtime.session
            custom_data = getattr(session, "custom_data", None)
            if isinstance(custom_data, dict):
                active = custom_data.get("_active_provider_dict")
                if isinstance(active, dict):
                    return active
            custom_config = getattr(session, "custom_config", None)
            if isinstance(custom_config, dict):
                configured = custom_config.get("provider_dict")
                if isinstance(configured, dict):
                    return configured
            config = getattr(self._runtime, "config", None)
            provider = getattr(config, "provider", None)
            raw = getattr(provider, "_kimix_provider_dict", None)
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
        return None

    def _record_api_key_usage(
        self,
        usage: Any,
        *,
        stream_seconds: float | None = None,
        tokens_per_second: float | None = None,
        message_id: str | None = None,
    ) -> bool:
        """Record one step's usage in the per-api-key ledger (failure-isolated).

        Returns True when the ledger was updated so the emitted ``StatusUpdate``
        can mark ``usage_recorded=True`` and consumers (CLI/server hooks) skip
        the same step instead of double-counting it.
        """
        try:
            provider_dict = self._resolve_provider_dict()
            if not isinstance(provider_dict, dict):
                return False
            from kimix.utils.api_usage import record_token_usage

            record = record_token_usage(
                provider_dict,
                token_usage=usage,
                stream_seconds=stream_seconds,
                tokens_per_second=tokens_per_second,
                dedup_key=message_id,
            )
            return record is not None
        except Exception:  # noqa: BLE001 — usage accounting is observability
            return False

    # ------------------------------------------------------------------
    # Trace-driven orchestration (routing / escalation /
    # adaptive reasoning / specialist review)
    # ------------------------------------------------------------------

    def _routing_context(self) -> Any:
        """Cached routing context (configured roles + repo routing policy)."""
        ctx = getattr(self, "_routing_context_cache", None)
        if ctx is not None:
            return ctx
        work_dir: str | None = None
        with suppress(Exception):
            work_dir = str(self._runtime.builtin_args.KIMI_WORK_DIR)
        ctx = _model_router.routing_context_for(work_dir)
        self._routing_context_cache = ctx
        return ctx

    def _effective_route_role(self) -> str:
        escalated = getattr(self, "_capability_escalated_role", "")
        if isinstance(escalated, str) and escalated:
            return escalated
        decision = getattr(self, "_route_decision", None)
        if decision is not None:
            role = getattr(decision, "selected_role", "") or ""
            if role:
                return role
        return "primary"

    def _swap_turn_llm(self, new_llm: Any) -> bool:
        """Swap the runtime LLM for the rest of this turn (restored in _turn)."""
        try:
            if new_llm is None:
                return False
            current = getattr(self._runtime, "llm", None)
            if new_llm is current:
                return False
            if getattr(self, "_routing_original_llm", None) is None:
                self._routing_original_llm = current
            if not isinstance(getattr(self, "_ephemeral_llms", None), list):
                self._ephemeral_llms = []
            self._ephemeral_llms.append(new_llm)
            self._runtime.llm = new_llm
            with suppress(Exception):
                self._context.model_name = new_llm.model_name
            return True
        except Exception:
            return False

    async def _restore_turn_llm(self) -> None:
        """Restore the original runtime LLM after a routed/escalated turn."""
        original = getattr(self, "_routing_original_llm", None)
        self._routing_original_llm = None
        ephemeral = getattr(self, "_ephemeral_llms", None) or []
        self._ephemeral_llms = []
        if original is not None:
            with suppress(Exception):
                self._runtime.llm = original
                self._context.model_name = original.model_name
        for llm in ephemeral:
            if llm is original or llm is None:
                continue
            with suppress(Exception):
                provider = getattr(llm, "chat_provider", None)
                aclose = getattr(provider, "aclose", None)
                if callable(aclose):
                    await aclose()

    def _maybe_apply_turn_routing(self) -> None:
        """Classify the turn, record the routing decision, and apply the role.

        Failure-isolated.  Single-provider sessions (or sessions without a
        configured provider context, e.g. embedded mocks) stay on primary.
        """
        try:
            if not self.is_root:
                return
            if not getattr(self._loop_control, "routing_enabled", False):
                return
            # Only route when a configured provider context exists; embedded
            # runtimes / tests without session provider config pass through.
            if self._resolve_provider_dict() is None:
                return
            work_dir: str | None = None
            with suppress(Exception):
                work_dir = str(self._runtime.builtin_args.KIMI_WORK_DIR)
            profile: Any | None = None
            try:
                from kimi_cli.soul.task_plan import classify_task_profile

                profile = classify_task_profile(
                    self._current_turn_user_text or "", work_dir
                )
                self._task_profile = profile
            except Exception:
                profile = None
            ctx = self._routing_context()
            decision = _model_router.select_model_role(
                profile,
                prompt=self._current_turn_user_text or None,
                work_dir=work_dir,
                preferred_models=getattr(ctx, "preferred_models", None),
                configured_roles=getattr(ctx, "configured_roles", None),
                role_models=getattr(ctx, "role_models", None),
                provider_count=getattr(ctx, "provider_count", 1),
                enabled=True,
            )
            self._route_decision = decision
            _model_router.maybe_record_routing_decision(
                self._token_ledger,
                decision,
                turn_id=self._current_turn_id or None,
                prompt=self._current_turn_user_text or "",
            )
            if decision.pass_through or decision.selected_role in ("", "primary"):
                return
            new_llm = _model_router.build_role_llm(
                decision.selected_role, self._runtime
            )
            if new_llm is None:
                logger.debug(
                    "Routing selected role '{role}' but no LLM could be built; "
                    "staying on primary",
                    role=decision.selected_role,
                )
                return
            if self._swap_turn_llm(new_llm):
                logger.info(
                    "Routed turn to role '{role}' (tier={tier}, risk={risk}): {reason}",
                    role=decision.selected_role,
                    tier=decision.tier,
                    risk=decision.risk_level,
                    reason=decision.reason,
                )
        except Exception as exc:  # noqa: BLE001 — routing must never break a turn
            logger.debug("Turn routing failed: {err}", err=exc)

    def _maybe_escalate_capability(self, failure: Any) -> None:
        """Evidence-based capability escalation (strictly max once per turn)."""
        try:
            if not self.is_root:
                return
            if not self._retry_policy.capability_escalation_enabled:
                return
            if getattr(self, "_capability_escalations_used", 0) >= 1:
                return
            profile = getattr(self, "_task_profile", None)
            risk = (
                str(getattr(profile, "risk_level", "low"))
                if profile is not None
                else "low"
            )
            ctx = self._routing_context()
            current_role = self._effective_route_role()
            decision = self._retry_policy.evaluate_capability_escalation(
                current_role=current_role,
                risk_level=risk,
                configured_roles=getattr(ctx, "configured_roles", None),
                preferred_models=getattr(ctx, "preferred_models", None),
                role_models=getattr(ctx, "role_models", None),
                working_state_store=self._working_state_store,
                failure_analysis=failure,
                record=False,
            )
            if decision is None or not getattr(decision, "escalate", False):
                return
            target_llm = _model_router.build_role_llm(
                decision.to_role, self._runtime
            )
            if target_llm is None:
                logger.debug(
                    "Capability escalation target role '{role}' could not be built; "
                    "staying on '{current}'",
                    role=decision.to_role,
                    current=current_role,
                )
                return
            if not self._swap_turn_llm(target_llm):
                return
            if not self._retry_policy.note_capability_escalation(decision.to_role):
                return
            self._capability_escalations_used = (
                self._retry_policy.capability_escalations_used
            )
            self._capability_escalation_active = True
            self._capability_escalated_role = decision.to_role
            _model_router.maybe_record_capability_escalation(
                self._token_ledger,
                decision,
                turn_id=self._current_turn_id or None,
                applied=True,
            )
            self._pending_escalation_message = _model_router.render_escalation_context(
                decision, decision.preserved_context
            )
            logger.warning(
                "Capability escalation {current} -> {target} ({reason})",
                current=decision.from_role,
                target=decision.to_role,
                reason=decision.reason,
            )
            with suppress(Exception):
                wire_send(
                    TextPart(
                        text=(
                            f"\n[Capability escalation: {decision.from_role} -> "
                            f"{decision.to_role}]\n"
                        )
                    )
                )
        except Exception as exc:  # noqa: BLE001 — escalation must never break the loop
            logger.debug("Capability escalation failed: {err}", err=exc)

    def _apply_adaptive_reasoning(self, chat_provider: Any) -> Any:
        """Clamp per-step thinking_effort when adaptive reasoning is enabled."""
        try:
            if not getattr(self._loop_control, "adaptive_reasoning_enabled", False):
                return chat_provider
            llm = getattr(self._runtime, "llm", None)
            if llm is None:
                return chat_provider
            supported = _reasoning_budget.resolve_supported_efforts(llm)
            profile = getattr(self, "_task_profile", None)
            complexity = (
                str(getattr(profile, "complexity", "standard"))
                if profile is not None
                else "standard"
            )
            risk = (
                str(getattr(profile, "risk_level", "low"))
                if profile is not None
                else "low"
            )
            failure_classes = [
                attempt.failure_class
                for attempt in getattr(self._retry_policy, "attempts", [])[-4:]
                if attempt.failure_class in ("implementation_bug", "verification")
            ]
            decision = _reasoning_budget.compute_reasoning_effort(
                complexity=complexity,
                risk_level=risk,
                repeated_test_failure=len(failure_classes) >= 2,
                consecutive_failures=len(failure_classes),
                post_escalation=bool(
                    getattr(self, "_capability_escalation_active", False)
                ),
                default_effort=getattr(
                    self._loop_control, "adaptive_reasoning_default_effort", "medium"
                ),
                max_effort=getattr(
                    self._loop_control, "adaptive_reasoning_max_effort", "high"
                ),
                supported_efforts=supported,
                enabled=True,
            )
            self._last_reasoning_budget = decision
            selected = decision.selected_effort
            if not selected:
                return chat_provider
            self._active_step_effort = selected
            current = getattr(chat_provider, "thinking_effort", None)
            if current == selected or current == "off":
                return chat_provider
            new_provider = with_thinking_effort(chat_provider, selected)
            return new_provider if new_provider is not None else chat_provider
        except Exception as exc:  # noqa: BLE001 — advisory only
            logger.debug("Adaptive reasoning selection failed: {err}", err=exc)
            return chat_provider

    async def _maybe_specialist_review_gate(self) -> str | None:
        """Pre-completion risk-triggered specialist review (opt-in)."""
        try:
            if not verification_enabled(self._loop_control.specialist_review_enabled):
                return None
            if self._runtime.read_only:
                return None
            if getattr(self, "_specialist_review_nudged", False):
                return None
            artifacts: list[dict[str, Any]] = []
            with suppress(Exception):
                from kimi_cli.tools.file.scope_guard import get_edit_artifacts

                artifacts = [
                    artifact.to_dict()
                    for artifact in get_edit_artifacts(self._runtime.session)
                    if (artifact.patch_id, artifact.ts) not in self._prior_review_edits
                ]
            changed_paths: list[str] = []
            store = self._working_state_store
            if store is not None:
                with suppress(Exception):
                    changed_paths = [
                        path for path, state in store.changed_files.items()
                        if state.get("turn_id") == store.current_turn_id
                    ]
            work_dir: str | None = None
            with suppress(Exception):
                work_dir = str(self._runtime.builtin_args.KIMI_WORK_DIR)
            if artifacts:
                result = _specialist_review.analyze_specialist_review(
                    artifacts, work_dir=work_dir
                )
            elif changed_paths:
                result = _specialist_review.analyze_specialist_review(
                    changed_paths, work_dir=work_dir
                )
            else:
                return None
            if (
                getattr(
                    self._loop_control, "specialist_review_agent_enabled", False
                )
                and result.reviewers
            ):
                parent_session = self._runtime.session
                extra = await _specialist_review.run_readonly_specialist_agent(
                    result,
                    parent_session=parent_session,
                    work_dir=work_dir,
                )
                if extra:
                    result.findings.extend(extra)
            if not result.findings and not result.reviewers:
                return None
            self._specialist_review_result = result
            self._last_specialist_review = result.to_dict()
            if result.high_risk_findings:
                self._specialist_review_nudged = True
                return (
                    "Pre-completion specialist review flagged high-severity findings. "
                    "Address them or explain why they are intentional before finishing:\n"
                    + _specialist_review.render_findings(result)
                )
            return None
        except Exception as exc:  # noqa: BLE001 — specialist review is advisory
            logger.debug("Specialist review gate failed: {err}", err=exc)
            return None

    # ------------------------------------------------------------------
    # Independent read-only goal verifier (/goal:strict, Option D)
    # ------------------------------------------------------------------

    def _goal_verifier_work_dir(self) -> str | None:
        """Resolve the workspace directory for the read-only verifier."""
        try:
            raw = getattr(
                getattr(self._runtime, "builtin_args", None),
                "KIMI_WORK_DIR",
                None,
            )
            if raw is None:
                raw = getattr(
                    getattr(self._runtime, "session", None), "work_dir", None
                )
            if raw is None:
                return None
            text = str(raw).strip()
            if not text or text.startswith("<"):
                return None
            return text
        except Exception:
            return None

    @staticmethod
    def _artifact_field(artifact: Any, name: str) -> Any:
        if isinstance(artifact, dict):
            return artifact.get(name)
        return getattr(artifact, name, None)

    def _goal_verifier_git_inputs(
        self, work_dir: str | None
    ) -> tuple[list[str], str]:
        """Collect changed files + unified diff for the verifier.

        Prefers the git working tree (``git status``/``git diff HEAD``); when
        git yields nothing (not a repo, or no uncommitted changes), falls back
        to this turn's recorded edit artifacts so the verifier still sees what
        changed.
        """
        changed_files: list[str] = []
        diffs: dict[str, str] = {}
        if work_dir:
            with suppress(Exception):
                from kimi_cli.soul.specialist_review import collect_git_review_inputs

                collected_files, collected_diffs = collect_git_review_inputs(
                    work_dir
                )
                changed_files = [
                    str(item).strip()
                    for item in collected_files
                    if str(item).strip()
                ]
                if isinstance(collected_diffs, dict):
                    diffs = {
                        str(path): str(diff)
                        for path, diff in collected_diffs.items()
                        if str(diff or "").strip()
                    }
        git_diff = "\n\n".join(
            f"### {rel}\n{diff}" for rel, diff in diffs.items()
        )
        if not changed_files and not git_diff.strip():
            fallback_paths: list[str] = []
            fallback_diffs: list[str] = []
            with suppress(Exception):
                from kimi_cli.tools.file.scope_guard import get_edit_artifacts

                artifacts = list(get_edit_artifacts(self._runtime.session))
                current_turn = [
                    artifact
                    for artifact in artifacts
                    if (
                        self._artifact_field(artifact, "patch_id"),
                        self._artifact_field(artifact, "ts"),
                    )
                    not in self._prior_review_edits
                ]
                selected = current_turn or artifacts
                for artifact in selected:
                    path = str(
                        self._artifact_field(artifact, "path") or ""
                    ).strip()
                    if path and path not in fallback_paths:
                        fallback_paths.append(path)
                    diff_text = str(
                        self._artifact_field(artifact, "unified_diff") or ""
                    ).strip()
                    if diff_text:
                        fallback_diffs.append(
                            f"### {path or 'file'}\n{diff_text}"
                        )
            changed_files = fallback_paths
            git_diff = "\n\n".join(fallback_diffs)
        return changed_files, git_diff

    def _build_goal_verifier_evidence_summary(self) -> str:
        """Compact objective evidence summary passed to the verifier."""
        lines: list[str] = []
        try:
            evidence = self._last_verification_evidence
            if isinstance(evidence, dict):
                lines.append(
                    "Code edits recorded: "
                    + ("yes" if evidence.get("has_code_edits") else "no")
                )
                lines.append(
                    "Passing verification after last edit: "
                    + ("yes" if evidence.get("verified") else "no")
                )
                edited_paths = evidence.get("edited_paths") or []
                if edited_paths:
                    lines.append(
                        "Edited paths: "
                        + ", ".join(str(path) for path in list(edited_paths)[:20])
                    )
                for label, key in (
                    ("PASSING", "passing_checks"),
                    ("FAILING", "failing_checks"),
                ):
                    checks = evidence.get(key) or []
                    for check in list(checks)[-10:]:
                        if not isinstance(check, dict):
                            continue
                        command = str(
                            check.get("command") or check.get("tool") or "?"
                        )[:200]
                        lines.append(
                            f"- {label} verification: `{command}` "
                            f"(exit {check.get('exit_code')})"
                        )
            findings = self._last_guard_findings or []
            if findings:
                lines.append(
                    "Deterministic anti-hallucination/diff guard findings "
                    f"({len(findings)}):"
                )
                for finding in list(findings)[:12]:
                    if not isinstance(finding, dict):
                        continue
                    severity = str(finding.get("severity") or "info")
                    kind = str(
                        finding.get("kind") or finding.get("guard") or "guard"
                    )
                    message = str(
                        finding.get("message") or finding.get("detail") or ""
                    ).strip()
                    location = ""
                    path = str(finding.get("path") or "").strip()
                    if path:
                        line_no = finding.get("line")
                        location = (
                            f" ({path}:{line_no})"
                            if line_no is not None
                            else f" ({path})"
                        )
                    lines.append(
                        f"- [{severity}] {kind}: {message}{location}".rstrip()
                    )
            try:
                todos = self._load_todo_states_for_reminder()
            except Exception:
                todos = []
            unfinished = [
                todo
                for todo in todos
                if getattr(todo, "status", "") != "done"
            ]
            if unfinished:
                lines.append("Unfinished todos:")
                for todo in unfinished[:12]:
                    lines.append(
                        f"- [{getattr(todo, 'status', '')}] "
                        f"{getattr(todo, 'title', '')}"
                    )
            if self._verification_gate_exhausted:
                lines.append(
                    "Verification gate nudge budget was exhausted with "
                    "unresolved findings."
                )
        except Exception:
            pass
        return "\n".join(lines) or "No objective tool evidence recorded."

    def _last_assistant_text_for_verifier(self) -> str:
        """Return the latest non-empty assistant text in the conversation."""
        try:
            history = list(self._context.history)
        except Exception:
            return ""
        for msg in reversed(history):
            if getattr(msg, "role", None) != "assistant":
                continue
            text = ""
            extract = getattr(msg, "extract_text", None)
            if callable(extract):
                try:
                    raw = extract(" ")
                    if isinstance(raw, str):
                        text = raw
                except Exception:
                    text = ""
            if not text.strip():
                parts: list[str] = []
                for part in getattr(msg, "content", None) or []:
                    part_text = getattr(part, "text", None)
                    if isinstance(part_text, str) and part_text.strip():
                        parts.append(part_text)
                text = "\n".join(parts)
            if text.strip():
                return text.strip()
        return ""

    def _refresh_goal_report_after_verifier(self) -> dict[str, Any] | None:
        """Recompute completion-report status after a verifier verdict.

        Failure-isolated: never raises, and persists the updated report via
        ``persist_goal_report`` when a session directory is available.
        """
        try:
            from kimi_cli.soul.task_plan import CompletionReport

            verifier = self._last_verifier_result
            if not isinstance(verifier, dict) or not verifier:
                return self._last_completion_report
            existing: Any = self._last_completion_report
            if not isinstance(existing, dict) or not existing:
                gate_report = getattr(
                    getattr(self, "_verification_gate", None),
                    "last_completion_report",
                    None,
                )
                existing = (
                    gate_report.to_dict()
                    if gate_report is not None
                    and hasattr(gate_report, "to_dict")
                    else None
                )
            if isinstance(existing, dict) and existing:
                report: dict[str, Any] = dict(existing)
            else:
                from kimi_cli.soul.context_inspector import (
                    build_soul_completion_report,
                )

                report = build_soul_completion_report(self)
                if not isinstance(report, dict) or not report:
                    return None
            report["verifier_result"] = dict(verifier)
            if not report.get("goal_mode"):
                report["goal_mode"] = (
                    self._last_goal_mode or current_goal_tier() or ""
                )
            raw_risks = report.get("unverified_risks")
            risks = (
                [str(item) for item in raw_risks]
                if isinstance(raw_risks, (list, tuple))
                else []
            )
            risks = [
                risk
                for risk in risks
                if not str(risk).startswith("verifier verdict:")
            ]
            verdict = str(verifier.get("verdict") or "").upper()
            if verdict in ("NEEDS_FIX", "INSUFFICIENT_EVIDENCE"):
                risk_line = f"verifier verdict: {verdict}"
                if risk_line not in risks:
                    risks.append(risk_line)
            report["unverified_risks"] = risks
            try:
                candidate = CompletionReport(
                    turn_id=str(report.get("turn_id") or ""),
                    criteria=list(report.get("criteria") or []),
                    criteria_summary=dict(report.get("criteria_summary") or {}),
                    changed_files=list(report.get("changed_files") or []),
                    verification_commands=list(
                        report.get("verification_commands") or []
                    ),
                    unverified_risks=risks,
                    pre_existing_failures=list(
                        report.get("pre_existing_failures") or []
                    ),
                    token_totals=(
                        dict(report["token_totals"])
                        if isinstance(report.get("token_totals"), dict)
                        else None
                    ),
                    total_tokens=int(report.get("total_tokens") or 0),
                    blocker_report=(
                        dict(report["blocker_report"])
                        if isinstance(report.get("blocker_report"), dict)
                        else None
                    ),
                    status="",
                    goal_mode=str(report.get("goal_mode") or ""),
                    gate_exhausted=bool(report.get("gate_exhausted")),
                    unfinished_todos=list(report.get("unfinished_todos") or []),
                    guard_findings=list(report.get("guard_findings") or []),
                    verifier_result=dict(verifier),
                    recommended_mode=str(report.get("recommended_mode") or ""),
                )
                status = candidate.resolved_status
            except Exception:
                status = (
                    "UNVERIFIED"
                    if verdict != "PASS"
                    else str(report.get("status") or "UNVERIFIED")
                )
            report["status"] = status
            report["verified_success"] = status == "VERIFIED"
            self._last_completion_report = report
            session = getattr(self._runtime, "session", None)
            session_dir = (
                getattr(session, "dir", None) if session is not None else None
            )
            if isinstance(session_dir, (str, Path)) and str(session_dir).strip():
                from kimi_cli.soul.verification_gate import persist_goal_report

                persist_goal_report(Path(session_dir), report)
            return report
        except Exception as exc:  # noqa: BLE001 — reporting is advisory
            logger.debug("Failed to refresh goal completion report: {err}", err=exc)
            return self._last_completion_report

    async def _maybe_goal_verifier_gate(self) -> str | None:
        """Independent read-only goal verifier gate (/goal:strict, Option D)."""
        try:
            if not goal_strict_enabled():
                return None
            if self._runtime.read_only:
                return None
            from kimi_cli.soul.goal_verifier import (
                MAX_VERIFIER_ROUNDS,
                format_verifier_feedback,
                run_readonly_goal_verifier,
            )

            if self._goal_verifier_rounds >= MAX_VERIFIER_ROUNDS:
                return None
            goal_text = self._current_turn_user_text
            work_dir = self._goal_verifier_work_dir()
            changed_files, git_diff = self._goal_verifier_git_inputs(work_dir)
            evidence_summary = self._build_goal_verifier_evidence_summary()
            final_answer_claims = ""
            if not changed_files and not git_diff.strip():
                # Non-code/research/Q&A tasks: let the verifier check the
                # assistant's claims against the workspace.
                final_answer_claims = self._last_assistant_text_for_verifier()[
                    :4000
                ]
            # Count the round before awaiting so a failure/timeout still
            # consumes budget and cannot loop forever.
            self._goal_verifier_rounds += 1
            result = await run_readonly_goal_verifier(
                goal_text,
                parent_session=self._runtime.session,
                work_dir=work_dir,
                git_diff=git_diff,
                changed_files=changed_files,
                evidence_summary=evidence_summary,
                final_answer_claims=final_answer_claims,
                timeout_s=120.0,
            )
            result.rounds_used = self._goal_verifier_rounds
            self._last_verifier_result = result.to_dict()
            self._refresh_goal_report_after_verifier()
            if result.verdict == "PASS":
                return None
            if result.verdict in ("NEEDS_FIX", "INSUFFICIENT_EVIDENCE"):
                if self._goal_verifier_rounds >= MAX_VERIFIER_ROUNDS:
                    return None
                if (
                    result.verdict == "NEEDS_FIX"
                    and result.gaps
                    and not result.substantive_gaps
                ):
                    # All cited gaps failed host-side citation verification —
                    # do not force pointless rework.
                    return None
                return format_verifier_feedback(
                    result,
                    round_num=self._goal_verifier_rounds,
                    max_rounds=MAX_VERIFIER_ROUNDS,
                )
            return None
        except Exception as exc:  # noqa: BLE001 — verifier gate is failure-isolated
            logger.debug("Goal verifier gate failed: {err}", err=exc)
            if self._last_verifier_result is None:
                self._last_verifier_result = {
                    "verdict": "INSUFFICIENT_EVIDENCE",
                    "summary": f"Verifier gate failed: {exc}",
                    "gaps": [],
                    "raw_output": "",
                    "rounds_used": self._goal_verifier_rounds,
                    "unverified_citations": 0,
                    "error": type(exc).__name__,
                }
                with suppress(Exception):
                    self._refresh_goal_report_after_verifier()
            return None

    # ------------------------------------------------------------------
    # Adaptive failure classification / evidence-gated retry
    # ------------------------------------------------------------------

    def _repo_state_hash(self, changed_files: list[str]) -> str:
        """Deterministic repo-state hash for flaky detection (cheap)."""
        try:
            artifacts: list[Any] = []
            session = getattr(self._runtime, "session", None)
            if session is not None:
                try:
                    from kimi_cli.tools.file.scope_guard import get_edit_artifacts

                    artifacts = get_edit_artifacts(session)
                except Exception:
                    artifacts = []
            work_dir: str | None = None
            try:
                work_dir = str(self._runtime.builtin_args.KIMI_WORK_DIR)
            except Exception:
                work_dir = None
            return compute_repo_state_hash(work_dir, changed_files, artifacts)
        except Exception:
            return ""

    def _configured_verification_commands(self) -> list[str]:
        try:
            return VerificationGate._configured_verify_commands(self)  # pyright: ignore[reportPrivateUsage]
        except Exception:
            return []

    def _observe_step_failures(
        self, results: Any, assistant_message: Message | None
    ) -> None:
        """Classify failing execution/verification results for the retry policy."""
        try:
            if not (
                self._retry_policy.enabled
                or self._retry_policy.capability_escalation_enabled
            ) or not results:
                return
            calls: dict[str, tuple[str, str, dict[str, Any]]] = {}
            has_edit = False
            tool_calls = getattr(assistant_message, "tool_calls", None) or []
            for tool_call in tool_calls:
                name = tool_call.function.name
                args = parse_tool_arguments(tool_call.function.arguments)
                command = ""
                for key in COMMAND_PARAM_KEYS:
                    value = args.get(key)
                    if isinstance(value, str) and value.strip():
                        command = value
                        break
                calls[tool_call.id] = (name, command, args)
                if name in EDIT_TOOLS:
                    has_edit = True

            try:
                history = list(self._context.history)
            except Exception:
                history = []
            analysis = analyze_turn_verification(history)
            changed_files = [
                str(path)
                for path in (analysis.code_edited_paths or analysis.edited_paths)
                if str(path).strip()
            ]
            repo_hash = self._repo_state_hash(changed_files)
            if has_edit:
                self._retry_policy.note_edit(
                    changed_files=changed_files or None,
                    edit_fingerprint=repo_hash or None,
                )
            work_dir: str | None = None
            try:
                work_dir = str(self._runtime.builtin_args.KIMI_WORK_DIR)
            except Exception:
                work_dir = None
            env_recon = None
            if work_dir:
                try:
                    from kimi_cli.repo.env_recon import load_cached_env_recon

                    env_recon = load_cached_env_recon(work_dir)
                except Exception:
                    env_recon = None
            configured_commands = self._configured_verification_commands()

            for tool_result in results:
                try:
                    return_value = tool_result.return_value
                    tool_name, command, _args = calls.get(
                        tool_result.tool_call_id, ("", "", {})
                    )
                    is_execution = tool_name in EXECUTION_TOOLS
                    is_structured = bool(
                        re.search(
                            r"(?i)(diagnos|lsp|lint|type_?check|check_errors|static_check|verify)",
                            str(tool_name or ""),
                        )
                    )
                    if not (is_execution or is_structured):
                        continue
                    output = return_value.output
                    if isinstance(output, str):
                        output_text = output
                    elif isinstance(output, list):
                        output_text = "\n".join(
                            str(getattr(part, "text", "") or "") for part in output
                        )
                    else:
                        output_text = ""
                    message_text = getattr(return_value, "message", "") or ""
                    combined = (
                        f"{message_text}\n{output_text}" if message_text else output_text
                    ).strip()
                    receipt = classify_execution(
                        tool_name, command, combined, return_value,
                        configured_commands=configured_commands, changed_files=changed_files,
                    )
                    if receipt.result.inconclusive:
                        continue
                    failed = not receipt.result.passed
                    is_verify_cmd = receipt.verification
                    if command and (is_execution or is_verify_cmd):
                        self._turn_command_history.append(
                            {
                                "command": command,
                                "passed": not failed,
                                "repo_hash": repo_hash,
                                "timestamp": time.time(),
                            }
                        )
                    if not failed:
                        continue
                    if is_execution and not is_verify_cmd:
                        # Arbitrary shell commands exit non-zero as ordinary
                        # control flow (`grep` with no match, `git diff
                        # --quiet`, `test -f`, ...). Feeding those to the retry
                        # policy counted unrelated commands as "failed
                        # strategies" and escalated in normal sessions, so only
                        # real verification failures (plus structured
                        # diagnostics tools) are recorded as evidence.
                        continue
                    failure = analyze_failure(
                        combined,
                        changed_files=changed_files,
                        env_recon=env_recon,
                        command_history=self._turn_command_history,
                        command=command or tool_name,
                        repo_hash=repo_hash or None,
                        work_dir=work_dir,
                    )
                    decision = self._retry_policy.record_failure(
                        failure,
                        command=command or tool_name,
                        repo_hash=repo_hash,
                        step_no=self._current_step_no,
                        edit_fingerprint=repo_hash or None,
                    )
                    if decision.action != "none":
                        self._pending_failure_recovery = (decision, failure)
                    self._maybe_escalate_capability(failure)
                except Exception:
                    continue
        except Exception as exc:  # noqa: BLE001 — analysis is advisory
            logger.debug("Adaptive failure observation failed: {err}", err=exc)

    async def _maybe_inject_failure_recovery(self) -> bool:
        """Inject a pending retry-policy directive or blocker report.

        Runs at a clean step boundary (between steps), after the assistant
        tool-call message and all paired tool results are appended, so it can
        neither split a tool pair nor mutate the frozen system prompt.
        """
        pending = self._pending_failure_recovery
        escalation_text = getattr(self, "_pending_escalation_message", None)
        if pending is None and not escalation_text:
            return False
        self._pending_failure_recovery = None
        self._pending_escalation_message = None
        try:
            text: str | None = None
            marker = "[retry-policy]"
            decision_action = "escalation"
            if pending is not None:
                decision, _failure = pending
                decision_action = decision.action
                if (
                    decision.action == "escalate_blocker"
                    and decision.blocker_report is not None
                ):
                    report = decision.blocker_report
                    if getattr(self._loop_control, "non_interactive", False):
                        # No human to fix the environment: record telemetry only,
                        # never inject a [blocker-report] user message.
                        self._last_blocker_report = report.to_dict()
                        decision_action = "none"
                    elif self._blocker_report_injected:
                        decision_action = "none"
                    else:
                        self._blocker_report_injected = True
                        self._last_blocker_report = report.to_dict()
                        text = report.render()
                        if not text.startswith("[blocker-report]"):
                            text = "[blocker-report] " + text
                        marker = "[blocker-report]"
                elif decision.action == "recovery_directive" and decision.directive:
                    max_messages = max(
                        1,
                        min(3, int(self._loop_control.failure_retry_max_strategies or 3)),
                    )
                    if self._failure_recovery_messages_used >= max_messages:
                        decision_action = "none"
                    else:
                        self._failure_recovery_messages_used += 1
                        text = decision.directive
                        if not text.startswith(marker):
                            text = f"{marker} {text}"
            if escalation_text:
                if text:
                    text = f"{text}\n\n{escalation_text}"
                else:
                    text = escalation_text
                    marker = "[capability-escalation]"
                if decision_action == "none":
                    decision_action = "escalation"
            if not text:
                return False
            await self._context.append_message(
                Message(role="user", content=[TextPart(text=text)])
            )
            # This message is internal guidance for the model, not user-facing
            # output: never emit it — nor an internal token such as
            # "escalate_blocker" — on the wire. Keep a debug trace instead.
            logger.debug(
                "Injected internal failure-recovery message: {action}",
                action=decision_action,
            )
            return True
        except Exception as exc:  # noqa: BLE001 — never break the agent loop
            logger.debug("Failed to inject retry recovery message: {err}", err=exc)
            return False

    async def _maybe_inject_convergence_nudges(self) -> bool:
        """One-shot cost nudges at a clean step boundary (between steps).

        * ``[exploration-budget]`` — after ``loop_control.exploration_nudge_steps``
          consecutive read-only steps without any edit, tell the model to stop
          exploring and make the change (T30: 24 exploratory steps / 516K tokens
          before its first edit).
        * ``[verify]`` — an edit is in but no verification command ran since;
          tell the model to run the check instead of piling up more edits or
          reads (T30 never ran the visible jest at all).

        Both require an active convergence gate. Only the exploration
        directive also requires a positive ``exploration_nudge_steps`` limit.
        """
        outcome = getattr(self, "_last_convergence_outcome", None)
        if outcome is None:
            return False
        injected = False
        try:
            threshold = int(
                getattr(self._loop_control, "exploration_nudge_steps", 0) or 0
            )
            streak = int(getattr(outcome, "exploration_streak", 0) or 0)
            if streak == 0:
                self._exploration_nudge_fired = False
            elif (
                threshold > 0
                and streak >= threshold
                and not self._exploration_nudge_fired
            ):
                self._exploration_nudge_fired = True
                await self._context.append_message(
                    Message(
                        role="user",
                        content=[
                            TextPart(
                                text=exploration_directive(streak, threshold).strip()
                            )
                        ],
                    )
                )
                injected = True

            if getattr(outcome, "edited_here", False):
                # A fresh edit re-arms the "verify your change" nudge.
                self._verify_nudged_for_edit = False
            if not getattr(outcome, "needs_verification", False):
                self._verify_nudged_for_edit = False
            elif not self._verify_nudged_for_edit:
                self._verify_nudged_for_edit = True
                await self._context.append_message(
                    Message(
                        role="user",
                        content=[
                            TextPart(
                                text=verification_nudge_directive().strip()
                            )
                        ],
                    )
                )
                injected = True
        except Exception as exc:  # noqa: BLE001 — a nudge must never break the loop
            logger.debug("Failed to inject convergence nudge: {err}", err=exc)
        return injected

    def _record_task_outcome(
        self,
        *,
        criteria_summary: dict[str, Any] | None = None,
    ) -> None:
        try:
            prompt = self._current_turn_user_text or ""
            tier = classify_task_complexity(prompt) if prompt else None
            summary = dict(criteria_summary or {})
            # The interactive gate can be disabled, skipped or out of nudges.
            # Always use the same read-only receipt snapshot for this verdict.
            state = self._working_state_store
            try:
                self_check = summarize_turn_checks(
                    state.snapshot() if state is not None else {}, self._current_turn_id
                )
            except Exception as exc:
                logger.debug("Could not read self-check evidence: {err}", err=exc)
                self_check = {"status": "insufficient_evidence", "checks": []}
            edited = self_check.get("edited_files", {})
            if edited:
                with suppress(Exception):
                    from kimi_cli.tools.file.scope_guard import get_edit_artifacts

                    for artifact in get_edit_artifacts(self._runtime.session):
                        path = artifact.path
                        if state is not None and state.work_dir and Path(path).is_absolute():
                            path = Path(path).relative_to(state.work_dir).as_posix()
                        if path in edited:
                            edited[path]["after_hash"] = artifact.after_hash
            summary["self_check"] = self_check
            evidence = self._verification_gate.evidence()
            if evidence is not None:
                summary.setdefault("verification", evidence)
            completion_report: dict[str, Any] | None = None
            report = self._verification_gate.last_completion_report
            if report is not None:
                completion_report = report.to_dict()
                summary.setdefault("completion_report", completion_report)
                summary.setdefault("criteria_summary", report.criteria_summary)
            cached_report = getattr(self, "_last_completion_report", None)
            if (
                isinstance(cached_report, dict)
                and cached_report
                and isinstance(cached_report.get("verifier_result"), dict)
                and cached_report["verifier_result"]
            ):
                # The independent verifier gate refreshed the report after the
                # last VerificationGate check; record the verifier-aware status.
                completion_report = dict(cached_report)
                summary["completion_report"] = completion_report
            if self._last_blocker_report is not None:
                summary.setdefault("blocker_report", self._last_blocker_report)
            if getattr(self, "_route_decision", None) is not None:
                with suppress(Exception):
                    route_data = (
                        self._route_decision.to_dict()
                        if hasattr(self._route_decision, "to_dict")
                        else dict(self._route_decision)
                    )
                    summary.setdefault("routing_decision", route_data)
            if getattr(self, "_capability_escalation_active", False):
                summary.setdefault(
                    "capability_escalation",
                    {
                        "to_role": self._capability_escalated_role,
                        "escalations_used": self._capability_escalations_used,
                    },
                )
            if getattr(self, "_last_specialist_review", None) is not None:
                summary.setdefault("specialist_review", self._last_specialist_review)
            self._token_ledger.record_task_outcome(
                turn_id=self._current_turn_id or "",
                verification_status=self_check["status"],
                verified_success=(
                    summary.get("stop_reason") == "no_tool_calls"
                    and self_check["status"] == "passed"
                ),
                criteria_summary=summary,
                task_tier=tier,
                completion_report=completion_report,
            )
        except Exception as exc:  # noqa: BLE001 — failure-isolated
            logger.debug("Failed to record task outcome: {err}", err=exc)

    def budget_dispatch_block_reason(self) -> str | None:
        """Return a block message when the hard budget is exhausted (for tool spawns)."""
        try:
            status = self._budget_guard.compute_status()
        except Exception:
            return None
        if not status.has_budget:
            return None
        if self._budget_guard.hard_stop_enabled and status.ratio >= 1.0:
            return (
                f"{BUDGET_EXHAUSTED_MARKER} Task budget exhausted "
                f"({status.tokens_used:,} tokens); refusing to spawn more "
                "subagents. Raise the budget with /budget first."
            )
        return None

    async def _check_budget_before_step(self) -> None:
        """Enforce the soft warning / hard stop at a step boundary."""
        try:
            decision = self._budget_guard.check(self._current_turn_id or None)
        except Exception as exc:  # noqa: BLE001 — budget check must never break the loop
            logger.debug("Budget check failed: {err}", err=exc)
            return
        if decision.kind in ("soft", "wrap_up"):
            message_text = decision.message or (
                f"{BUDGET_WARNING_MARKER} Task budget is at "
                f"{decision.status.ratio * 100:.0f}% of the configured limit; wrap up soon."
            )
            wire_send(TextPart(text="\n" + message_text + "\n"))
            try:
                await self._context.append_message(
                    Message(role="user", content=[TextPart(text=message_text)])
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed to inject budget warning: {err}", err=exc)
            return
        if decision.kind == "hard":
            error, checkpoint_path = await self._budget_guard.checkpoint_and_stop(
                self, status=decision.status
            )
            status = decision.status
            wire_send(
                BudgetExhausted(
                    kind="tokens",
                    used=float(status.tokens_used or 0),
                    limit=float(status.token_budget or 0),
                    tokens_used=status.tokens_used,
                    checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
                    message=str(error),
                )
            )
            wire_send(TextPart(text="\n" + str(error) + "\n"))
            raise error

    def _compaction_threshold(self) -> int:
        """Return the token count at which auto-compaction must run.

        The threshold is usage-independent (output reserve + free-space floors
        vs. the policy ratio), so it can be computed once per step and reused
        for the pruning comparison and the post-compaction progress check.
        Without an LLM, or with an unknown/invalid context window, there is no
        trustworthy window to fill: never trigger.
        """
        llm = self._runtime.llm
        if (
            llm is None
            or not isinstance(llm.max_context_size, int)
            or isinstance(llm.max_context_size, bool)
            or llm.max_context_size <= 0
        ):
            return sys.maxsize
        return compaction_threshold(
            llm.max_context_size,
            trigger_ratio=self._loop_control.compaction_trigger_ratio,
            reserved_context_size=self._loop_control.reserved_context_size,
            max_tokens=self._effective_max_output_tokens(),
            soft_token_threshold=self._loop_control.compaction_soft_token_threshold,
            large_window_cap=getattr(self._loop_control, "compaction_large_window_cap", 0),
        )

    def _maybe_warn_output_budget(self) -> None:
        """Warn once when ``max_tokens`` reserves more than half the window."""
        if self._output_budget_warned:
            return
        self._output_budget_warned = True
        llm = self._runtime.llm
        if llm is None:
            return
        max_tokens = self._effective_max_output_tokens()
        if not output_budget_is_wasteful(max_tokens, llm.max_context_size):
            return
        logger.warning(
            "max_tokens ({max_tokens}) exceeds half of the {window}-token context "
            "window; requests will clamp the output budget to what fits so compaction "
            "is governed by compaction_trigger_ratio",
            max_tokens=resolve_max_output_tokens(max_tokens, llm.max_context_size),
            window=llm.max_context_size,
        )

    def _reset_compaction_progress(self) -> None:
        """Re-arm auto-compaction (the context fell below the threshold)."""
        self._compaction_no_progress = 0
        self._compaction_suppressed_logged = False

    def _auto_compaction_allowed(self, step_no: int) -> bool:
        """Whether auto-compaction may run now (no-progress hysteresis)."""
        streak = self._compaction_no_progress
        if streak == 0:
            return True
        if streak >= self._loop_control.compaction_max_attempts_without_progress:
            return False
        return (
            step_no - self._last_auto_compaction_step
            >= self._loop_control.compaction_cooldown_steps
        )

    def _auto_compaction_options(self) -> CompactionOptions:
        """Options for the next auto-compaction; escalates after no progress."""
        if self._compaction_no_progress == 0:
            return CompactionOptions()
        # A previous attempt did not free enough context: summarise harder and
        # keep less of the tail verbatim instead of repeating the same call.
        return CompactionOptions(
            avoid_cascade=True,
            mode=CompactMode.AGGRESSIVE,
            preserve_depth_override=1,
        )

    def _record_auto_compaction(
        self, step_no: int, before: int, after: int, threshold: int
    ) -> None:
        """Update the no-progress streak after an auto-compaction."""
        self._last_auto_compaction_step = step_no
        relieved = after < threshold * 0.85
        reduced = before > 0 and after <= before * (1 - _COMPACTION_MIN_PROGRESS_RATIO)
        if relieved or reduced:
            self._compaction_no_progress = 0
            self._compaction_suppressed_logged = False
            logger.debug(
                "Auto-compaction progress: {before} -> {after} tokens (threshold {threshold})",
                before=before,
                after=after,
                threshold=threshold,
            )
            return
        self._compaction_no_progress += 1
        logger.warning(
            "Auto-compaction made no progress ({before} -> {after} tokens, "
            "threshold {threshold}, streak {streak})",
            before=before,
            after=after,
            threshold=threshold,
            streak=self._compaction_no_progress,
        )

    def _record_auto_compaction_failure(self, step_no: int) -> None:
        """Count a failed auto-compaction as a no-progress attempt.

        The failure must not turn into a fatal turn error: the caller falls back
        to deterministic history shrink and the hysteresis suppresses blind
        retries.
        """
        self._last_auto_compaction_step = step_no
        self._compaction_no_progress += 1

    def _clamp_provider_for_request(
        self,
        chat_provider: Any,
        input_tokens: int,
        *,
        max_output_tokens: int | None = None,
    ) -> Any:
        """Return a provider copy whose output budget fits the remaining window.

        The configured ``max_tokens`` is a capability ceiling (for example 384K on
        a 1M-window model), not a promise that every request must reserve it.
        Clamping here keeps ``input + max_output + safety_margin <= window``
        without compacting at 60% of the window.  The cap is read from
        *chat_provider* when given (so a per-step retry clone is respected) and
        bounded by the model's advertised max output.
        """
        llm = self._runtime.llm
        if llm is None:
            return chat_provider
        if max_output_tokens is None:
            max_output_tokens = self._effective_max_output_tokens(chat_provider)
        budget = request_output_budget(
            llm.max_context_size,
            input_tokens,
            max_tokens=max_output_tokens,
        )
        return with_output_budget_cap(chat_provider, budget)

    def _estimate_request_input_tokens(
        self,
        effective_history: Any,
        system_prompt: str,
        tools: Any,
        *,
        extra_pending_tokens: int = 0,
        pruned_view: bool = False,
    ) -> int:
        """Best available estimate of the next request's input tokens.

        Provider usage already reports the full input of the previous request
        (history + system prompt + tool schemas).  When the system prompt or
        tool schemas changed since that request (MCP tools loaded at turn start,
        skill mutations, ...), the delta is added explicitly; otherwise the
        compaction trigger and output clamp would under-count the overhead.
        """
        tokens = self._context.token_count_with_pending
        model = self.model_name
        overhead_now = estimate_request_overhead(system_prompt, tools, model=model)
        self._pending_request_overhead_tokens = overhead_now
        if pruned_view:
            # The effective request history has been pruned in-memory; provider
            # usage for the stored unpruned history is the wrong basis.
            return estimate_text_tokens(list(effective_history), model=model) + overhead_now
        last_overhead = getattr(self, "_last_request_overhead_tokens", None)
        if self._context.token_count > 0 and last_overhead is not None:
            overhead_delta = max(0, overhead_now - last_overhead)
            return max(0, tokens + overhead_delta + max(0, extra_pending_tokens))
        # New/cleared session: provider usage has not reported the non-history
        # overhead yet, so count it explicitly for an accurate output clamp.
        estimated = estimate_text_tokens(effective_history, model=model) + overhead_now
        return max(tokens + max(0, extra_pending_tokens), estimated)

    def _effective_max_output_tokens(self, chat_provider: Any | None = None) -> int | None:
        """Return the completion-token cap the next request will actually use.

        ``config.max_tokens`` is only the configured budget: providers inject
        their own default when it is unset.  The per-step retry boost lives on a
        clone (see ``_before_step_retry_sleep``), so a supplied *chat_provider*
        is consulted first.  The model's advertised max output is a hard ceiling
        for a top-level override.
        """
        llm = self._runtime.llm
        if llm is None:
            return None
        provider = chat_provider if chat_provider is not None else llm.chat_provider
        live = effective_max_output_tokens(provider)
        if live is not None:
            cap: int | None = live
        else:
            cap = getattr(getattr(self, "_runtime", None), "config", None)
            cap = getattr(cap, "max_tokens", None)
            if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
                cap = None
        model_cap = getattr(
            getattr(llm, "model_config", None), "max_tokens", None
        )
        if (
            isinstance(model_cap, int)
            and not isinstance(model_cap, bool)
            and model_cap > 0
            and cap is not None
            and cap > model_cap
        ):
            cap = model_cap
        return cap

    def _think_retry_output_ceiling(self) -> int | None:
        """Hard upper bound for think-only retry escalation.

        Bounded by the model's advertised max output and by the window minus the
        safety margin.  Per-request clamping still tightens it to the actual
        remaining headroom.
        """
        llm = self._runtime.llm
        if llm is None:
            return None
        caps: list[int] = []
        model_cap = getattr(getattr(llm, "model_config", None), "max_tokens", None)
        if isinstance(model_cap, int) and not isinstance(model_cap, bool) and model_cap > 0:
            caps.append(model_cap)
        window = getattr(llm, "max_context_size", 0)
        if isinstance(window, int) and not isinstance(window, bool) and window > 0:
            caps.append(max(1, window - safety_margin_for_window(window)))
        return min(caps) if caps else None

    def _record_estimated_overhead_baseline(self, system_prompt: str | None) -> None:
        """Record the overhead of the estimate written into ``context.token_count``."""
        overhead = estimate_request_overhead(
            system_prompt,
            getattr(self._agent.toolset, "tools", []),
            model=self.model_name,
        )
        self._last_request_overhead_tokens = overhead
        self._pending_request_overhead_tokens = overhead

    async def _force_shrink_context(
        self, *, reason: str, target_tokens: int | None = None
    ) -> bool:
        """Deterministically shrink the stored history when no LLM path works.

        Last-resort enforcement of the context-window invariant: used by the
        overflow-recovery fallback, failed auto-compaction, and the pre-request
        guard (``input + margin >= window``).  Drops the oldest middle history at
        balanced tool-pair cuts, keeps the first message and the newest complete
        tail that fits, and persists the reduced view.  Returns ``True`` only
        when the history actually changed.
        """
        llm = self._runtime.llm
        if llm is None:
            return False
        window = getattr(llm, "max_context_size", 0)
        if not isinstance(window, int) or window <= 0:
            return False
        if target_tokens is None:
            threshold = self._compaction_threshold()
            target_tokens = (
                threshold
                if threshold < sys.maxsize
                else window - safety_margin_for_window(window)
            )
        target = max(1, int(target_tokens) - 1)
        history = list(self._context.history)
        if not history:
            return False
        try:
            live_builder = getattr(self, "_build_live_system_prompt", None)
            system_prompt = (
                live_builder()
                if callable(live_builder)
                else self._agent.get_system_prompt()
            )
        except Exception:  # noqa: BLE001 — shrink must never fail on prompt render
            system_prompt = ""
        toolset = self._agent.toolset
        if isinstance(toolset, KimiToolset):
            tools = list(toolset.sorted_tools)
        else:
            tools = list(getattr(toolset, "tools", []) or [])
        model = self.model_name
        overhead = estimate_request_overhead(system_prompt, tools, model=model)
        message_budget = max(0, target - overhead)
        if message_budget <= 0:
            # Even an empty history cannot fit the overhead alone: keep a
            # minimal clipped tail so the request has a chance instead of
            # refusing outright.
            message_budget = 1
        before_tokens = self._context.token_count_with_pending
        new_history = shrink_messages_to_budget(
            history, token_budget=message_budget, model=model
        )
        if new_history == history:
            return False
        await self._context.replace_history(new_history)
        self._refresh_current_turn_start_index()
        estimated = self._estimate_context_tokens(system_prompt)
        await self._context.update_token_count(estimated)
        self._last_request_overhead_tokens = overhead
        self._pending_request_overhead_tokens = overhead
        with suppress(Exception):
            history_index = getattr(self, "_history_index", None)
            if history_index is not None:
                history_index.mark_compacted()
                history_index.save()
        with suppress(Exception):
            prefix_freeze = getattr(self, "_prefix_freeze", None)
            if prefix_freeze is not None:
                prefix_freeze.reset(reason=f"force_shrink:{reason}")
            self._clear_context_caches()
        with suppress(Exception):
            async_compaction = getattr(self, "_async_compaction", None)
            if async_compaction is not None:
                async_compaction.reset_watermark()
        with suppress(Exception):
            self._pruner.reset_cooldown()
        logger.warning(
            "Deterministic history shrink ({reason}): {before_count} -> {after_count} "
            "messages, {before_tokens} -> {after_tokens} tokens (target {target})",
            reason=reason,
            before_count=len(history),
            after_count=len(new_history),
            before_tokens=before_tokens,
            after_tokens=estimated,
            target=target,
        )
        return True

    def _estimate_context_tokens(self, system_prompt: str | None) -> int:
        """Estimate the rebuilt context as the provider will bill it.

        The message history plus the non-history part of every request
        (system prompt and tool schemas) — tool schemas live outside the
        history, so counting only messages would under-report usage and
        delay the next auto-compaction.
        """
        return estimate_text_tokens(
            self._context.history, model=self.model_name
        ) + estimate_request_overhead(
            system_prompt,
            getattr(self._agent.toolset, "tools", []),
            model=self.model_name,
        )

    @property
    def name(self) -> str:
        return self._agent.name

    @property
    def model_name(self) -> str:
        return self._runtime.llm.chat_provider.model_name if self._runtime.llm else ""

    @property
    def model_capabilities(self) -> set[ModelCapability] | None:
        if self._runtime.llm is None:
            return None
        return self._runtime.llm.capabilities

    @property
    def last_request_started_at(self) -> float | None:
        """``time.monotonic()`` when the latest interactive LLM request went out.

        Stamped in ``_run_step_once`` immediately before :func:`kosong.step`
        hands the request to the chat provider — i.e. *after* the interactive
        ``LLMRequestGate`` was acquired, so a request that had to wait behind a
        background compaction is not charged to the model, and every retry
        attempt re-stamps it.

        This is the anchor a *display* consumer needs to report an honest
        tokens/second for a reasoning block: measuring from the request (instead
        of from the block's first streamed chunk) keeps the provider's
        time-to-first-token — the prefill of the whole prompt, seconds wide on a
        long context — inside the window, so the rate describes the whole request
        rather than only the part after the model had already started talking.

        ``None`` until the first request of the process. Display-only: nothing
        in the request path reads it.
        """
        return getattr(self, "_request_started_at", None)

    @property
    def is_yolo(self) -> bool:
        """Whether explicit yolo mode is active."""
        return self._approval.is_yolo()

    @property
    def is_auto_approve(self) -> bool:
        """Whether tool approvals are bypassed (explicit yolo, or implied by afk)."""
        return self._approval.is_auto_approve()

    @property
    def is_afk(self) -> bool:
        """Whether no user is present (away-from-keyboard)."""
        return self._approval.is_afk()

    @property
    def is_afk_flag(self) -> bool:
        """Whether persisted afk mode is active."""
        return self._approval.is_afk_flag()

    @property
    def is_root(self) -> bool:
        """Whether this soul is the root session rather than a subagent."""
        return self._runtime.role == "root"

    @property
    def is_subagent(self) -> bool:
        """Whether this soul is running as a subagent rather than the root session."""
        return self._runtime.role == "subagent"

    @property
    def hook_engine(self) -> HookEngine:
        return self._hook_engine

    def set_hook_engine(self, engine: HookEngine) -> None:
        self._hook_engine = engine
        if isinstance(self._agent.toolset, KimiToolset):
            self._agent.toolset.set_hook_engine(engine)

    def _load_todo_states_for_reminder(self) -> list[TodoItemState]:
        """Load current todo states (root or subagent scope) for the todo reminder.

        Reuses the TodoList tool's loading logic so the reminder always agrees
        with what the tool would report. Never raises — a broken state file
        must not break the agent loop.
        """

        def convert(todo: Todo) -> TodoItemState:
            return TodoItemState(
                title=todo.title,
                status=todo.status,
                children=[convert(child) for child in todo.children],
            )

        try:
            todos = TodoList(self._runtime)._load_todos()
            return [convert(todo) for todo in todos]
        except Exception:
            logger.debug("Failed to load todos for reminder", exc_info=True)
            return []

    @property
    def thinking(self) -> bool | None:
        """Whether thinking mode is enabled."""
        if self._runtime.llm is None:
            return None
        if thinking_effort := self._runtime.llm.chat_provider.thinking_effort:
            return thinking_effort != "off"
        return None

    @property
    def status(self) -> StatusSnapshot:
        token_count = self._context.token_count
        max_size = self._runtime.llm.max_context_size if self._runtime.llm is not None else 0
        return StatusSnapshot(
            context_usage=self._context_usage,
            yolo_enabled=self._approval.is_yolo_flag(),
            afk_enabled=self._approval.is_afk(),
            context_tokens=token_count,
            max_context_tokens=max_size,
            mcp_status=self._mcp_status_snapshot(),
        )

    @property
    def agent(self) -> Agent:
        return self._agent

    @property
    def runtime(self) -> Runtime:
        return self._runtime

    @property
    def context(self) -> Context:
        return self._context

    @property
    def pruner(self) -> ContextPruner:
        """The context pruner for this soul."""
        return self._pruner

    @property
    def prefix_freeze(self) -> PrefixFreezeWindow:
        """The KV-cache prefix freeze window for this soul."""
        return self._prefix_freeze

    @property
    def async_compaction(self) -> AsyncCompactionManager:
        """The asynchronous background compaction manager for this soul."""
        return self._async_compaction

    @property
    def constraint_ledger(self) -> ConstraintLedger:
        """The live working-state constraint ledger for this soul."""
        return self._constraint_ledger

    @property
    def history_index(self) -> Any:
        """The append-only BM25 history index for this soul."""
        return self._history_index

    def _clear_context_caches(self) -> None:
        """Clear per-context read/skill/result-dedup caches at compaction or reset boundaries."""
        with suppress(Exception):
            from kimi_cli.tools.file.read_cache import clear_read_cache
            from kimi_cli.tools.result_dedup_cache import clear_result_dedup_cache
            from kimi_cli.tools.skill_load_cache import clear_skill_load_cache

            clear_read_cache(self._runtime.session)
            clear_skill_load_cache(self._runtime.session)
            clear_result_dedup_cache(self._runtime.session)

    def on_context_cleared(self) -> None:
        """Reset prefix-freeze, async compaction, and restored refs after ``/clear``."""
        self._prefix_freeze.reset(reason="clear")
        self._repomem_session_snapshot = None
        self._repomem_session_snapshot_computed = False
        self._async_compaction.reset_watermark()
        self._recently_restored_refs.clear()
        self._clear_context_caches()
        self._current_turn_user_message = None
        self._current_turn_start_history_index = 0
        self._last_request_overhead_tokens = None
        self._pending_request_overhead_tokens = None
        self._compaction_no_progress = 0
        self._last_auto_compaction_step = -1
        self._compaction_suppressed_logged = False
        with suppress(Exception):
            self._history_index.clear()
        with suppress(Exception):
            self._pruner.reset_cooldown()
        with suppress(Exception):
            self._constraint_ledger.clear()
        # `/clear` drops the `tool_search` results from the context, so a
        # second-class tool must be discovered again before it can be called.
        toolset = getattr(self._agent, "toolset", None)
        if isinstance(toolset, KimiToolset):
            toolset.reset_activation()

    def _render_constraints_for_compaction(self) -> str | None:
        ledger = getattr(self, "_constraint_ledger", None)
        if ledger is None or not self._loop_control.constraint_ledger_enabled:
            return None
        rendered = ledger.render_for_prompt(
            max_tokens=self._loop_control.constraint_ledger_max_tokens
        )
        return rendered or None

    # ── Structured working state (deterministic, zero-LLM) ──

    def _sync_working_state_sources(self) -> None:
        """Deterministically refresh working-state mirrors from live sources."""
        store = getattr(self, "_working_state_store", None)
        if store is None:
            return
        try:
            store.sync_acceptance_criteria(self._acceptance_criteria_store)
            store.sync_constraints(getattr(self, "_constraint_ledger", None))
            try:
                todos = self._load_todo_states_for_reminder()
            except Exception:
                todos = None
            if todos is not None:
                store.sync_next_action(todos)
            store.sync_blocker_report(getattr(self, "_last_blocker_report", None))
            store.save()
        except Exception as exc:  # noqa: BLE001 — state sync must never break a turn
            logger.debug("Working state source sync failed: {err}", err=exc)

    def _sync_working_state_turn_start(self, turn_id: str, user_text: str) -> None:
        store = getattr(self, "_working_state_store", None)
        if store is None:
            return
        try:
            store.begin_turn(turn_id, goal=(user_text or "").strip() or None)
            store.sync_acceptance_criteria(self._acceptance_criteria_store)
            store.sync_constraints(getattr(self, "_constraint_ledger", None))
            try:
                todos = self._load_todo_states_for_reminder()
            except Exception:
                todos = None
            if todos is not None:
                store.sync_next_action(todos)
            store.save()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Working state turn-start sync failed: {err}", err=exc)

    def _sync_working_state_turn_end(self) -> None:
        store = getattr(self, "_working_state_store", None)
        if store is None:
            return
        try:
            if self._acceptance_criteria_store is not None:
                self._acceptance_criteria_store.reload()
        except Exception:
            pass
        self._sync_working_state_sources()

    def _working_state_for_compaction(self) -> Any | None:
        """Loader handed to compaction so the summary validator sees fresh state."""
        if not self._loop_control.working_state_injection_enabled:
            return None
        store = getattr(self, "_working_state_store", None)
        if store is None:
            return None
        try:
            store.sync_acceptance_criteria(self._acceptance_criteria_store)
            store.sync_constraints(getattr(self, "_constraint_ledger", None))
        except Exception:  # noqa: BLE001
            pass
        return store

    @staticmethod
    def _working_state_edit_paths(tool_name: str, args: dict[str, Any]) -> list[str]:
        return edit_paths_from_args(args, tool_name)

    def _working_state_edit_artifact_id(self, path: str) -> str | None:
        store = getattr(self, "_artifact_store", None)
        if store is None:
            return None
        try:
            meta = store.latest_for_source(kind="edit_diff", source_path=path)
            if meta is not None:
                return meta.artifact_id
            try:
                artifacts = getattr(store, "list_meta", lambda: [])()
            except Exception:
                artifacts = []
            # Fallback: suffix-match source paths recorded by scope_guard.
            norm = str(path).replace("\\", "/")
            matches = [
                m
                for m in artifacts
                if m.kind == "edit_diff"
                and m.source_path
                and (
                    m.source_path.endswith(norm)
                    or norm.endswith(m.source_path)
                    or m.source_path.endswith(norm.split("/")[-1])
                )
            ]
            if matches:
                matches.sort(key=lambda m: (m.created_at, m.artifact_id))
                return matches[-1].artifact_id
        except Exception:  # noqa: BLE001
            return None
        return None

    def _observe_convergence(
        self, results: Any, assistant_message: Message | None
    ) -> bool:
        """Feed one step into the convergence gate; return True when converged.

        The boolean only escalates the directive wording ("stop all tool calls
        and return a text-only summary"); it must NEVER be turned into a
        :class:`StepOutcome` by the caller — see the note in ``_step``.

        Mirrors :meth:`_observe_working_state` but runs *before* context growth
        so the redundant-verification directive is carried by the tool message
        the model reads in this same turn.  Never raises: a bookkeeping failure
        must not break the step.
        """
        gate = getattr(self, "_convergence_gate", None)
        if gate is None or not gate.enabled:
            return False
        try:
            configured_commands = self._configured_verification_commands()
            store = getattr(self, "_working_state_store", None)
            changed_files = list(store.changed_files.keys()) if store is not None else []
            for tool_call in getattr(assistant_message, "tool_calls", None) or []:
                try:
                    name = tool_call.function.name
                    args = parse_tool_arguments(tool_call.function.arguments)
                except Exception:
                    continue
                if not isinstance(args, dict):
                    continue
                if name in EDIT_TOOLS or name.lower() in ("write", "edit", "apply_patch"):
                    for path in self._working_state_edit_paths(name, args):
                        if path not in changed_files:
                            changed_files.append(path)
            outcome = gate.observe_step(
                assistant_message,
                results,
                step_no=int(getattr(self, "_current_step_no", 0) or 0),
                configured_commands=configured_commands,
                changed_files=changed_files,
            )
            self._last_convergence_outcome = outcome
            return bool(outcome.force_stop)
        except Exception:  # noqa: BLE001 — convergence bookkeeping must never break a step
            logger.debug("Convergence gate observation failed", exc_info=True)
            return False

    def _observe_working_state(
        self, results: Any, assistant_message: Message | None,
        *, check_inputs: tuple[int, dict[str, int]] | None = None,
    ) -> None:
        """Deterministically update working state from a step's tool results."""
        store = getattr(self, "_working_state_store", None)
        if store is None or not results:
            return
        try:
            calls: dict[str, tuple[str, dict[str, Any]]] = {}
            for tool_call in getattr(assistant_message, "tool_calls", None) or []:
                try:
                    name = tool_call.function.name
                    args = parse_tool_arguments(tool_call.function.arguments)
                except Exception:
                    continue
                calls[tool_call.id] = (name, args if isinstance(args, dict) else {})
            if not calls:
                return
            configured_commands = self._configured_verification_commands()
            # Parallel edits and checks in a single model response have no
            # guaranteed order. Do not bless a version first seen on return.
            revision, versions = check_inputs or (store.edit_revision, store.file_versions())
            todo_touched = False
            for tool_result in results:
                pair = calls.get(getattr(tool_result, "tool_call_id", ""))
                if pair is None:
                    continue
                tool_name, args = pair
                if tool_name.lower() in ("todo_list", "todo", "todolist", "todo_" + "write"):
                    todo_touched = True
                return_value = getattr(tool_result, "return_value", None)
                if return_value is None:
                    continue
                is_error = bool(getattr(return_value, "is_error", False))
                output = getattr(return_value, "output", "")
                if isinstance(output, str):
                    output_text = output
                elif isinstance(output, list):
                    output_text = "\n".join(
                        str(getattr(part, "text", "") or "") for part in output
                    )
                else:
                    output_text = ""
                message_text = getattr(return_value, "message", "") or ""
                combined = (
                    f"{message_text}\n{output_text}" if message_text else output_text
                )
                lowered = tool_name.lower()
                if tool_name in EDIT_TOOLS or lowered in (
                    "write",
                    "write_file",
                    "edit",
                    "edit_file",
                    "apply_patch",
                ):
                    if is_error:
                        continue
                    paths = self._working_state_edit_paths(tool_name, args)
                    if not paths:
                        store.note_unscoped_edit()
                    reason_raw = args.get("justification") or args.get("reason") or ""
                    reason = reason_raw if isinstance(reason_raw, str) else ""
                    for path in paths:
                        store.record_edit(
                            path,
                            edits=1,
                            reason=reason,
                            diff_artifact_id=self._working_state_edit_artifact_id(
                                path
                            ),
                        )
                    continue
                if tool_name not in EXECUTION_TOOLS:
                    continue
                command = ""
                for key in COMMAND_PARAM_KEYS:
                    value = args.get(key)
                    if isinstance(value, str) and value.strip():
                        command = value.strip()
                        break
                if not command:
                    continue
                if not is_error and is_shell_source_write(lowered, command):
                    store.note_unscoped_edit()
                    continue
                receipt = classify_execution(
                    tool_name, command, combined, return_value,
                    configured_commands=configured_commands, changed_files=list(versions),
                )
                check = receipt.result
                verification = receipt.verification
                if not verification and check.passed:
                    continue
                expectation = receipt.match_expectation
                exit_code = receipt.exit_code
                targets = []
                if verification and lowered != "python" and not (
                    args.get("cwd") or args.get("workdir")
                ):
                    targets = explicit_check_targets(command)
                artifact_match = re.search(r"art_[0-9a-f]{16}", combined)
                artifact_id = artifact_match.group(0) if artifact_match else None
                display_cmd = f"[expect {expectation}] {command}" if expectation else command
                store.record_check(
                    display_cmd,
                    exit_code,
                    passed=check.passed,
                    artifact_id=artifact_id,
                    tool=tool_name,
                    verification=verification,
                    covered_files=targets,
                    scope_source="explicit_target" if targets else "",
                    file_versions=versions,
                    edit_revision=revision,
                    inconclusive=check.inconclusive,
                    test_count=check.test_count,
                )
                if verification and not check.passed and not check.inconclusive:
                    with suppress(Exception):
                        demote_paths = list(dict.fromkeys([*targets, *versions.keys()]))[:20]
                        self._schedule_repomem_demotion(
                            demote_paths,
                            signal="test_failed",
                            note=f"Verification check failed: {display_cmd[:160]}",
                        )
                if verification and check.passed and store.edit_revision == revision:
                    store.record_fact(
                        f"Verification passed: {display_cmd[:120]}",
                        f"turn:{self._current_turn_id}",
                    )
            if todo_touched:
                try:
                    store.sync_next_action(self._load_todo_states_for_reminder())
                except Exception:
                    pass
        except Exception as exc:  # noqa: BLE001 — observation must never break a step
            logger.debug("Working state observation failed: {err}", err=exc)

    def _apply_extension_deferral_if_needed(self) -> None:
        if not self._loop_control.tool_search_deferral_enabled:
            return
        if not isinstance(self._agent.toolset, KimiToolset):
            return
        max_ctx = self._runtime.llm.max_context_size if self._runtime.llm else 128_000
        self._agent.toolset.apply_extension_deferral(
            max_context_size=max_ctx,
            enabled=self._loop_control.tool_search_deferral_enabled,
            count_threshold=self._loop_control.tool_search_deferral_min_tools,
            token_cap=self._loop_control.tool_search_deferral_max_schema_tokens,
            window_ratio=self._loop_control.tool_search_deferral_max_schema_ratio,
        )

    def _on_skills_changed(self, detail: str) -> None:
        """Mark the live skill catalog dirty and record a prefix notice."""
        self._skill_catalog_dirty = True
        self._prefix_freeze.record_skill_change(detail)

    def _refresh_skill_catalog_if_dirty(self) -> None:
        """Re-render ``KIMI_SKILLS`` and invalidate the prompt cache once."""
        if not getattr(self, "_skill_catalog_dirty", False):
            return
        self._skill_catalog_dirty = False
        try:
            from kimi_cli.soul.agent import refresh_runtime_skill_catalog

            refresh_runtime_skill_catalog(self._runtime)
            self._agent.system_prompt_cached = None
        except Exception:  # noqa: BLE001 — refresh must never break a step
            logger.debug("Failed to refresh skill catalog for live prompt", exc_info=True)

    def _build_live_system_prompt(self) -> str:
        def _append_block(text: str, block: str) -> str:
            # Keep a trailing <env> footer as the very last block so volatile
            # OS/WORK_DIR/PID lines never break cross-task prefix caching.
            if "\n\n<env>" in text:
                head, tail = text.rsplit("\n\n<env>", 1)
                return f"{head}\n\n{block}\n\n<env>{tail}"
            return f"{text}\n\n{block}"

        self._refresh_skill_catalog_if_dirty()
        prompt = self._agent.get_system_prompt()
        if isinstance(self._agent.toolset, KimiToolset) and self._agent.toolset.deferred_tools:
            ext_only = bool(getattr(self._loop_control, "deferred_catalog_extensions_only", False))
            should_render_catalog = (
                bool(self._agent.toolset.extension_deferred_tools)
                if ext_only
                else True
            )
            if should_render_catalog and "<deferred-tools-catalog>" not in prompt:
                catalog = self._agent.toolset.render_deferred_catalog(
                    max_tokens=self._loop_control.tool_search_catalog_max_tokens
                )
                if catalog:
                    prompt = _append_block(prompt, catalog)
        # Session-start RepoMem snapshot is computed at most once per session
        # (before prefix freeze) so the frozen system prompt is byte-stable.
        snapshot = self._get_repomem_session_snapshot_for_prompt()
        if snapshot and snapshot not in prompt:
            prompt = _append_block(prompt, snapshot)
        return prompt

    # ── RepoMem convergence helpers (off-loop, failure-isolated) ──────────

    def _get_memory_provider(self) -> Any:
        provider = getattr(self, "_memory_provider", None)
        if provider is None:
            from kimi_cli.memory.lifecycle import MemoryProvider

            provider = MemoryProvider()
            self._memory_provider = provider
        return provider

    def _repomem_work_dir(self) -> Any | None:
        try:
            return getattr(getattr(self._runtime, "session", None), "work_dir", None)
        except Exception:
            return None

    @staticmethod
    def _consume_background_task_result(task: asyncio.Task[Any]) -> None:
        with suppress(Exception):
            if not task.cancelled():
                task.exception()

    def _compute_repomem_session_snapshot_sync(self) -> str | None:
        try:
            lc = getattr(self, "_loop_control", None)
            if not bool(getattr(lc, "repomem_session_snapshot_enabled", True)):
                return None
            work_dir = self._repomem_work_dir()
            if self._get_memory_provider().repomem_db_path(work_dir) is None:
                return None
            max_tokens = int(
                getattr(lc, "repomem_session_snapshot_max_tokens", 400) or 400
            )
            from kimix.memory.worker import build_session_start_snapshot

            return build_session_start_snapshot(
                work_dir,
                max_items=6,
                max_tokens=max_tokens,
                drain=True,
            )
        except Exception as exc:  # noqa: BLE001 — snapshot is best-effort
            logger.debug("RepoMem session snapshot failed: {err}", err=exc)
            return None

    def _run_repomem_auto_hooks_sync(self) -> None:
        try:
            work_dir = self._repomem_work_dir()
            if work_dir is None or not _looks_like_git_repo(work_dir):
                return
            from kimix.memory.git_env import probe_git_repo
            from kimix.memory.hooks import ensure_auto_hooks

            info = probe_git_repo(work_dir)
            ensure_auto_hooks(info, enabled=True)
        except Exception as exc:  # noqa: BLE001 — hooks never break sessions
            logger.debug("RepoMem auto-hooks install skipped: {err}", err=exc)

    async def _run_repomem_auto_hooks_async(self) -> None:
        try:
            work_dir = self._repomem_work_dir()
            if work_dir is None:
                return

            def _install() -> list[str]:
                from kimix.memory.git_env import probe_git_repo
                from kimix.memory.hooks import ensure_auto_hooks

                info = probe_git_repo(work_dir)
                return ensure_auto_hooks(info, enabled=True)

            await asyncio.wait_for(asyncio.to_thread(_install), timeout=8.0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — hooks never break sessions
            logger.debug("RepoMem auto-hooks task skipped: {err}", err=exc)

    def _maybe_schedule_repomem_auto_hooks(self) -> None:
        lc = getattr(self, "_loop_control", None)
        if not bool(getattr(lc, "repomem_auto_hooks", False)):
            return
        if getattr(self, "_repomem_hooks_scheduled", False):
            return
        work_dir = self._repomem_work_dir()
        if work_dir is None or not _looks_like_git_repo(work_dir):
            return
        self._repomem_hooks_scheduled = True
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self._run_repomem_auto_hooks_sync()
            return
        try:
            task = asyncio.create_task(self._run_repomem_auto_hooks_async())
            self._repomem_hooks_task = task
            task.add_done_callback(self._consume_background_task_result)
        except Exception:
            pass

    def _get_repomem_session_snapshot_for_prompt(self) -> str | None:
        if getattr(self, "_repomem_session_snapshot_computed", False):
            return getattr(self, "_repomem_session_snapshot", None)
        lc = getattr(self, "_loop_control", None)
        if not bool(getattr(lc, "repomem_session_snapshot_enabled", True)):
            return None
        work_dir = self._repomem_work_dir()
        try:
            db_path = self._get_memory_provider().repomem_db_path(work_dir)
        except Exception:
            db_path = None
        if db_path is None:
            # Pure filesystem pre-check (zero git/SQLite I/O): safe to cache the
            # negative result until an explicit reset.
            self._repomem_session_snapshot = None
            self._repomem_session_snapshot_computed = True
            return None
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self._maybe_schedule_repomem_auto_hooks()
            snap = self._compute_repomem_session_snapshot_sync()
            self._repomem_session_snapshot = snap
            self._repomem_session_snapshot_computed = True
            return snap
        # Running event loop and DB exists: never perform git/SQLite I/O inline.
        # ``_ensure_repomem_session_snapshot`` is awaited before prefix freeze;
        # kick a non-blocking background prewarm for direct callers too.
        if not bool(getattr(getattr(self, "_prefix_freeze", None), "is_frozen", False)):
            try:
                task = asyncio.create_task(self._ensure_repomem_session_snapshot())
                self._repomem_snapshot_prewarm_task = task
                task.add_done_callback(self._consume_background_task_result)
            except Exception:
                pass
        return getattr(self, "_repomem_session_snapshot", None)

    async def _ensure_repomem_session_snapshot(self) -> None:
        try:
            self._maybe_schedule_repomem_auto_hooks()
            if getattr(self, "_repomem_session_snapshot_computed", False):
                return
            lc = getattr(self, "_loop_control", None)
            if not bool(getattr(lc, "repomem_session_snapshot_enabled", True)):
                return
            work_dir = self._repomem_work_dir()
            if self._get_memory_provider().repomem_db_path(work_dir) is None:
                self._repomem_session_snapshot = None
                self._repomem_session_snapshot_computed = True
                return
            try:
                snap = await asyncio.wait_for(
                    asyncio.to_thread(self._compute_repomem_session_snapshot_sync),
                    timeout=4.0,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — timeout/failure still freezes cleanly
                logger.debug("RepoMem snapshot pre-freeze load failed: {err}", err=exc)
                snap = None
            self._repomem_session_snapshot = snap
            self._repomem_session_snapshot_computed = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — never break a turn over snapshot
            logger.debug("RepoMem snapshot ensure failed: {err}", err=exc)

    def _recent_repomem_files(self, limit: int = 12) -> list[str]:
        out: list[str] = []
        try:
            ws = getattr(self, "_working_state_store", None)
            if ws is None:
                return []
            cf = getattr(ws, "changed_files", None)
            candidates: list[Any] = []
            if isinstance(cf, dict):
                candidates.extend(cf.keys())
            elif isinstance(cf, (list, tuple)):
                for item in cf:
                    if isinstance(item, dict):
                        candidates.append(item.get("path"))
                    else:
                        candidates.append(item)
            checks = getattr(ws, "checks", None)
            if isinstance(checks, list):
                for chk in reversed(checks[-8:]):
                    if isinstance(chk, dict):
                        cov = chk.get("covered_files") or []
                        if isinstance(cov, (list, tuple)):
                            candidates.extend(cov)
            for c in candidates:
                s = str(c or "").strip()
                if s and s not in out:
                    out.append(s)
        except Exception:
            pass
        return out[: max(0, int(limit))]

    async def demote_repomem_memories_for_paths(
        self,
        paths: Sequence[str],
        *,
        signal: str = "test_failed",
        note: str = "",
    ) -> int:
        """Failure-isolated auto-demotion feedback for failing/corrected paths.

        Offloads to a worker thread with a short timeout via ``MemoryProvider``.
        Never creates a RepoMem DB and never raises.
        """
        try:
            return int(
                await self._get_memory_provider().record_negative_feedback(
                    self._repomem_work_dir(),
                    paths,
                    signal=signal,
                    note=note,
                    timeout=3.0,
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — feedback is best-effort
            logger.debug("RepoMem demote helper failed: {err}", err=exc)
            return 0

    def _schedule_repomem_demotion(
        self, paths: Sequence[str], *, signal: str, note: str
    ) -> None:
        if not paths:
            return
        if self._get_memory_provider().repomem_db_path(self._repomem_work_dir()) is None:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        tasks = getattr(self, "_repomem_demote_tasks", None)
        if tasks is None:
            tasks = set()
            self._repomem_demote_tasks = tasks

        async def _run() -> None:
            await self.demote_repomem_memories_for_paths(
                paths, signal=signal, note=note
            )

        task = asyncio.create_task(_run())
        tasks.add(task)

        def _done(t: asyncio.Task[Any]) -> None:
            tasks.discard(t)
            self._consume_background_task_result(t)

        task.add_done_callback(_done)

    def _resolve_memory_store(self) -> Any | None:
        """Return the runtime memory store, lazily creating one when needed."""
        try:
            from kimi_cli.memory.store import MemoryStore

            store = getattr(self._runtime, "memory_store", None)
            if store is None:
                store = MemoryStore()
                self._runtime.memory_store = store
                self._memory_store_owned = True
            return store
        except Exception as exc:  # noqa: BLE001 — memory is best-effort
            logger.debug("Failed to resolve memory store: {err}", err=exc)
            return None

    def _get_memory_extractor(self) -> Any:
        if not self._loop_control.memory_extraction_enabled:
            return None
        existing_extractor = getattr(self, "_memory_extractor", None)
        if existing_extractor is not None:
            return existing_extractor
        try:
            from kimi_cli.memory.extractor import MemoryExtractor
            from kimi_cli.memory.store import normalize_project_key

            store = self._resolve_memory_store()
            if store is None:
                return None
            proj_key = normalize_project_key(str(self._runtime.session.work_dir))
            self._memory_extractor = MemoryExtractor(
                store,
                project_key=proj_key,
                session_id=self._runtime.session.id,
            )
            return self._memory_extractor
        except Exception as exc:  # noqa: BLE001 — failure-isolated
            logger.warning("Failed to initialize cross-session memory extractor: {err}", err=exc)
            return None

    def _schedule_memory_extraction(self, messages: Sequence[Message]) -> None:
        extractor = self._get_memory_extractor()
        if extractor is None or not messages:
            return
        with suppress(Exception):
            extractor.schedule_background_extraction(messages)

    async def extract_session_memories(self) -> int:
        """Extract durable cross-session memories from current session history (SessionEnd)."""
        if not self._loop_control.memory_extraction_enabled:
            return 0
        extractor = self._get_memory_extractor()
        if extractor is None:
            return 0
        try:
            items = await asyncio.to_thread(
                extractor.extract_from_messages, list(self._context.history)
            )
            await extractor.flush(timeout=2.0)
            return len(items)
        except Exception as exc:  # noqa: BLE001 — never block shutdown
            logger.warning("SessionEnd memory extraction failed: {err}", err=exc)
            return 0

    # ── Automatic memory / archive retrieval ────────────

    def _auto_memory_retrieval_enabled(self) -> bool:
        return bool(getattr(self._loop_control, "auto_memory_retrieval_enabled", False))

    @staticmethod
    def _trim_to_token_budget(text: str, max_tokens: int, model: str | None) -> str:
        """Trim *text* to at most *max_tokens* (heuristic-safe, never raises)."""
        try:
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
        except Exception:
            return text[: max(1, max_tokens * 4)]

    async def _retrieve_memory_reminder(
        self,
        query: str,
        *,
        include_archive: bool = False,
        kind: str = "turn",
    ) -> str | None:
        """Build a <=auto_memory_max_tokens ``<system-reminder>`` memory block.

        Unifies ``MemoryStore`` (project/global notes & archive; only when
        ``auto_memory_retrieval_enabled`` is True and a runtime store exists)
        with RepoMem (Git-anchored anti-rot knowledge when
        ``repomem_auto_inject != 'off'`` and a RepoMem DB already exists).
        All DB/git I/O runs off the event loop with short timeouts and full
        failure isolation.  Never creates a default DB and never raises.
        """
        try:
            if not query or not query.strip():
                return None
            auto_enabled = self._auto_memory_retrieval_enabled()
            lc = self._loop_control
            repomem_mode = str(
                getattr(lc, "repomem_auto_inject", "fresh_only") or "off"
            )
            work_dir = getattr(self._runtime.session, "work_dir", None)
            provider = self._get_memory_provider()
            repomem_db = None
            if repomem_mode != "off":
                try:
                    repomem_db = provider.repomem_db_path(work_dir)
                except Exception:
                    repomem_db = None
            if not auto_enabled and repomem_db is None:
                return None

            store = getattr(self._runtime, "memory_store", None)
            model = self.model_name or None
            max_tokens = max(
                32, int(getattr(lc, "auto_memory_max_tokens", 350) or 350)
            )
            top_k = max(1, int(getattr(lc, "auto_memory_top_k", 5) or 5))

            ms_reminder: str | None = None
            ms_invalidated = 0
            ms_mem_hits_count = 0
            ms_archive_hits_count = 0
            ms_kept_count = 0

            if auto_enabled and store is not None:
                from kimi_cli.memory.store import normalize_project_key

                work_dir_str = str(work_dir) if work_dir is not None else None
                project_key = normalize_project_key(work_dir_str)
                min_score = float(getattr(lc, "auto_memory_min_score", 1.0) or 0.0)
                history_index = getattr(self, "_history_index", None)

                def _query() -> tuple[int, list[Any], list[dict[str, Any]]]:
                    invalidated = 0
                    try:
                        invalidated = int(store.invalidate_stale(work_dir_str) or 0)
                    except Exception:
                        invalidated = 0
                    memory_hits: list[Any] = []
                    try:
                        memory_hits = list(
                            store.search(
                                query,
                                project_key=project_key or None,
                                top_k=top_k,
                            )
                        )
                    except Exception:
                        memory_hits = []
                    memory_hits = [
                        item
                        for item in memory_hits
                        if float(getattr(item, "score", 0.0) or 0.0) >= min_score
                    ]
                    archive_hits: list[dict[str, Any]] = []
                    if include_archive and history_index is not None:
                        try:
                            archive_hits = list(
                                history_index.search(query, top_k=3, compacted_only=True)
                            )
                        except Exception:
                            archive_hits = []
                    return invalidated, memory_hits, archive_hits

                try:
                    invalidated, memory_hits, archive_hits = await asyncio.wait_for(
                        asyncio.to_thread(_query), timeout=1.5
                    )
                except Exception as exc:  # noqa: BLE001 — retrieval is best-effort
                    logger.debug("Auto memory retrieval failed/timed out: {err}", err=exc)
                    if repomem_db is None:
                        return None
                    invalidated, memory_hits, archive_hits = 0, [], []

                ms_invalidated = invalidated
                ms_mem_hits_count = len(memory_hits)
                ms_archive_hits_count = len(archive_hits)
                if memory_hits or archive_hits:
                    header = (
                        "[auto-memory] Relevant project memories re-surfaced automatically "
                        "(verify before relying; stale facts are invalidated automatically)."
                    )
                    lines: list[str] = []
                    for item in memory_hits[:top_k]:
                        content = " ".join(str(getattr(item, "content", "")).split())
                        if len(content) > 220:
                            content = content[:219] + "…"
                        tags = getattr(item, "tags", ()) or ()
                        kind_tag = getattr(item, "kind", "note")
                        stale_note = " [stale?]" if getattr(item, "invalidation_reason", "") else ""
                        lines.append(
                            f"- [{kind_tag}] {content} (score={float(getattr(item, 'score', 0.0)):.2f}"
                            f"{', tags=' + ','.join(str(t) for t in tags[:3]) if tags else ''}{stale_note})"
                        )
                    for hit in archive_hits[:2]:
                        text = " ".join(str(hit.get("text", "")).split())
                        if len(text) > 160:
                            text = text[:159] + "…"
                        if text:
                            lines.append(f"- [archived turn {hit.get('turn_id')}] {text}")

                    def _compose(entries: list[str]) -> str:
                        body = "\n".join([header, *entries])
                        return f"<system-reminder>\n{body}\n</system-reminder>"

                    kept: list[str] = []
                    for line in lines:
                        candidate = _compose([*kept, line])
                        if count_tokens(candidate, model=model) <= max_tokens:
                            kept.append(line)
                            continue
                        if not kept:
                            trimmed = self._trim_to_token_budget(
                                _compose([line]), max_tokens, model
                            )
                            if trimmed:
                                kept.append(line[: max(20, len(line) // 2)])
                        break
                    if kept:
                        ms_reminder = _compose(kept)
                        if count_tokens(ms_reminder, model=model) > max_tokens:
                            ms_reminder = self._trim_to_token_budget(
                                ms_reminder, max_tokens, model
                            )
                        ms_kept_count = len(kept)

            if repomem_db is None:
                if not ms_reminder:
                    return None
                with suppress(Exception):
                    self._last_memory_injection = {
                        "kind": kind,
                        "turn_id": getattr(self, "_current_turn_id", "") or "",
                        "tokens": count_tokens(ms_reminder, model=model),
                        "count": ms_kept_count,
                        "memory_hits": ms_mem_hits_count,
                        "archive_hits": ms_archive_hits_count,
                        "invalidated": ms_invalidated,
                    }
                return ms_reminder

            rm_reminder: str | None = None
            try:
                rm_budget = min(350, max_tokens)
                rm_reminder = await provider.retrieve_repomem(
                    work_dir,
                    query,
                    recent_files=self._recent_repomem_files(),
                    mode=repomem_mode,
                    top_k=top_k,
                    max_tokens=rm_budget,
                    timeout=2.0,
                )
            except Exception as exc:  # noqa: BLE001 — RepoMem is best-effort
                logger.debug("RepoMem reminder retrieval failed: {err}", err=exc)
                rm_reminder = None

            def _record_stats(
                text: str, *, hits: int, mem_hits: int, arch_hits: int, inval: int, rp_hits: int
            ) -> None:
                with suppress(Exception):
                    self._last_memory_injection = {
                        "kind": kind,
                        "turn_id": getattr(self, "_current_turn_id", "") or "",
                        "tokens": count_tokens(text, model=model),
                        "count": hits,
                        "memory_hits": mem_hits,
                        "archive_hits": arch_hits,
                        "invalidated": inval,
                        "repomem_hits": rp_hits,
                    }

            if ms_reminder and rm_reminder:
                def _unwrap(tag_text: str) -> str:
                    s = tag_text.strip()
                    open_t, close_t = "<system-reminder>", "</system-reminder>"
                    if s.startswith(open_t) and s.endswith(close_t):
                        return s[len(open_t) : -len(close_t)].strip()
                    return s

                combined = (
                    "<system-reminder>\n"
                    + _unwrap(ms_reminder)
                    + "\n\n"
                    + _unwrap(rm_reminder)
                    + "\n</system-reminder>"
                )
                if count_tokens(combined, model=model) <= max_tokens:
                    _record_stats(
                        combined,
                        hits=ms_kept_count + max(1, rm_reminder.count("\n- ")),
                        mem_hits=ms_mem_hits_count,
                        arch_hits=ms_archive_hits_count,
                        inval=ms_invalidated,
                        rp_hits=max(1, rm_reminder.count("\n- ")),
                    )
                    return combined
                # Budget cannot fit both -> preserve explicit MemoryStore block.
                _record_stats(
                    ms_reminder,
                    hits=ms_kept_count,
                    mem_hits=ms_mem_hits_count,
                    arch_hits=ms_archive_hits_count,
                    inval=ms_invalidated,
                    rp_hits=0,
                )
                return ms_reminder
            if rm_reminder:
                _record_stats(
                    rm_reminder,
                    hits=max(1, rm_reminder.count("\n- ")),
                    mem_hits=max(1, rm_reminder.count("\n- ")),
                    arch_hits=0,
                    inval=0,
                    rp_hits=max(1, rm_reminder.count("\n- ")),
                )
                return rm_reminder
            if ms_reminder:
                _record_stats(
                    ms_reminder,
                    hits=ms_kept_count,
                    mem_hits=ms_mem_hits_count,
                    arch_hits=ms_archive_hits_count,
                    inval=ms_invalidated,
                    rp_hits=0,
                )
                return ms_reminder
            return None
        except Exception as exc:  # noqa: BLE001 — never break a turn
            logger.debug("Auto memory reminder build failed: {err}", err=exc)
            return None

    async def _maybe_attach_auto_memories(self, user_message: Message) -> Message:
        """Append a trailing ``<system-reminder>`` memory block to the user turn.

        Appending it as an extra ``TextPart`` on the user message (rather than
        a standalone reminder user message) guarantees it is NOT stripped by
        ``strip_system_reminders`` in ``_step`` and keeps the frozen system
        prompt (PrefixFreezeWindow) byte-identical.
        """
        try:
            turn_id = getattr(self, "_current_turn_id", "")
            if getattr(self, "_memory_retrieval_turn_id", "") == turn_id and turn_id:
                return user_message
            if turn_id:
                self._memory_retrieval_turn_id = turn_id
            query = (self._current_turn_user_text or "").strip() or (
                user_message.extract_text(" ").strip()
            )
            reminder = await self._retrieve_memory_reminder(
                query, include_archive=False, kind="turn"
            )
            if not reminder:
                return user_message
            content = [*list(user_message.content), TextPart(text=reminder)]
            return user_message.model_copy(update={"content": content})
        except Exception as exc:  # noqa: BLE001
            logger.debug("Auto memory attachment failed: {err}", err=exc)
            return user_message

    async def _inject_post_compaction_memories(self) -> None:
        """Re-surface memories + archived turns once right after compaction."""
        try:
            repomem_mode = str(
                getattr(self._loop_control, "repomem_auto_inject", "fresh_only") or "off"
            )
            repomem_ready = (
                repomem_mode != "off"
                and self._get_memory_provider().repomem_db_path(self._repomem_work_dir())
                is not None
            )
            if not self._auto_memory_retrieval_enabled() and not repomem_ready:
                return
            query = (self._current_turn_user_text or "").strip()
            if not query:
                for msg in reversed(self._context.history):
                    if msg.role == "user":
                        text = msg.extract_text(" ").strip()
                        if text:
                            query = text[:500]
                            break
            if not query:
                return
            reminder = await self._retrieve_memory_reminder(
                query, include_archive=True, kind="post_compaction"
            )
            if not reminder:
                return
            # ``[memory]`` prefix keeps this a real user message so
            # ``strip_system_reminders`` never drops it before the next step.
            await self._context.append_message(
                Message(role="user", content=[TextPart(text=f"[memory] {reminder}")])
            )
        except Exception as exc:  # noqa: BLE001 — never break compaction
            logger.debug("Post-compaction memory injection failed: {err}", err=exc)

    # ── Filesystem checkpoints & D-Mail revert ───────────────

    @property
    def fs_checkpoint_store(self) -> Any:
        """The session filesystem checkpoint store (``None`` when unavailable)."""
        return getattr(self, "_fs_checkpoints", None)

    def _create_turn_fs_checkpoint(self) -> str | None:
        """Create a copy-on-write checkpoint at turn start (root only)."""
        store = getattr(self, "_fs_checkpoints", None)
        if store is None:
            return None
        try:
            if getattr(self._runtime, "role", "root") != "root":
                return None
            cid = store.create_checkpoint(
                label=f"turn:{getattr(self, '_current_turn_id', '')}"
            )
            self._fs_checkpoint_id = cid
            return cid
        except Exception as exc:  # noqa: BLE001 — checkpoint creation is best-effort
            logger.debug("Failed to create turn filesystem checkpoint: {err}", err=exc)
            return None

    async def restore_checkpoint(self, checkpoint_id: Any = None) -> Any:
        """Restore the workspace filesystem to a checkpoint (``RollbackReport``)."""
        store = getattr(self, "_fs_checkpoints", None)
        if store is None:
            return None
        return await store.restore_checkpoint(checkpoint_id)

    async def create_checkpoint(
        self,
        *,
        add_user_message: bool = False,
        label: str = "",
    ) -> int:
        """Create a conversation checkpoint linked to a filesystem checkpoint.

        Returns the context checkpoint id (usable in a :class:`DMail`); the
        matching filesystem checkpoint id is recorded in the store's context
        map so ``restore_filesystem=True`` resolves it across restarts.
        """
        await self._context.checkpoint(add_user_message=add_user_message)
        context_id = max(0, int(self._context.n_checkpoints) - 1)
        try:
            denwa = getattr(self._runtime, "denwa_renji", None)
            if denwa is not None:
                denwa.set_n_checkpoints(self._context.n_checkpoints)
        except Exception:
            pass
        store = getattr(self, "_fs_checkpoints", None)
        if store is not None:
            try:
                fs_id = store.create_checkpoint(
                    label=label or f"context:{context_id}"
                )
                store.link_context_checkpoint(context_id, fs_id)
                self._fs_checkpoint_id = fs_id
            except Exception as exc:  # noqa: BLE001
                logger.debug("Linked filesystem checkpoint failed: {err}", err=exc)
        return context_id

    async def handle_pending_dmail(self, dmail: Any | None = None) -> Any:
        """Apply a pending D-Mail: context revert + optional FS checkpoint restore.

        When ``dmail.restore_filesystem`` is true the workspace files are
        restored with :meth:`FsCheckpointStore.restore_checkpoint` alongside
        ``Context.revert_to(dmail.checkpoint_id)``.  Returns the
        ``RollbackReport`` when a filesystem restore ran, else ``None``.
        """
        if dmail is None:
            denwa = getattr(self._runtime, "denwa_renji", None)
            if denwa is None:
                return None
            try:
                dmail = denwa.fetch_pending_dmail()
            except Exception:
                dmail = None
        if dmail is None:
            return None
        checkpoint_id = int(getattr(dmail, "checkpoint_id", 0) or 0)
        report: Any = None
        if bool(getattr(dmail, "restore_filesystem", False)):
            store = getattr(self, "_fs_checkpoints", None)
            if store is not None:
                try:
                    report = await store.restore_checkpoint(checkpoint_id)
                except Exception as exc:  # noqa: BLE001 — log and still revert context
                    logger.warning("D-Mail filesystem restore failed: {err}", err=exc)
                    report = None
        try:
            revert = getattr(self._context, "revert_to", None)
            if not callable(revert):
                revert = getattr(self._context, "revert_to_checkpoint", None)
            if callable(revert):
                await revert(checkpoint_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("D-Mail context revert failed: {err}", err=exc)
        try:
            message_text = str(getattr(dmail, "message", "") or "").strip()
            notice = (
                f"D-Mail from your future self — reverted to checkpoint {checkpoint_id}"
            )
            if message_text:
                notice += f": {message_text}"
            if report is not None:
                notice += (
                    f" (filesystem: {len(report.restored)} restored, "
                    f"{len(report.removed)} removed)"
                )
            await self._context.append_message(
                Message(role="user", content=[TextPart(text=notice)])
            )
        except Exception:
            pass
        return report

    def _record_prune_stats(
        self,
        *,
        dropped: int = 0,
        elided: int = 0,
        freed_tokens: int = 0,
        compactions: int = 0,
    ) -> None:
        stats = getattr(self, "_prune_stats", None)
        if stats is None:
            stats = {"dropped": 0, "elided": 0, "freed_tokens": 0, "compactions": 0}
            self._prune_stats = stats
        stats["dropped"] = stats.get("dropped", 0) + max(0, int(dropped))
        stats["elided"] = stats.get("elided", 0) + max(0, int(elided))
        stats["freed_tokens"] = stats.get("freed_tokens", 0) + max(0, int(freed_tokens))
        stats["compactions"] = stats.get("compactions", 0) + max(0, int(compactions))

    @property
    def _request_gate(self) -> LLMRequestGate:
        """The shared foreground/background request gate (lazily repaired).

        ``object.__new__(KimiSoul)`` instances built by unit tests bypass
        ``__init__``; they must still get a working gate instead of an
        ``AttributeError`` on the request path.
        """
        gate = getattr(self, "_llm_gate", None)
        if not isinstance(gate, LLMRequestGate):
            gate = LLMRequestGate()
            self._llm_gate = gate
        return gate

    def _resolve_background_compaction_llm(self) -> Any | None:
        """Return the dedicated compaction LLM, if the embedder declared one.

        ``None`` means "use the interactive LLM" — the cache-window alignment
        arguments stay valid either way, and the gate still guarantees the
        interactive request wins the provider slot.
        """
        role = self._loop_control.async_compaction_provider_role
        try:
            return resolve_compaction_llm(role)
        except Exception as exc:  # noqa: BLE001 — never break a turn over this
            logger.debug("Compaction provider resolution failed: {err}", err=exc)
            return None

    def _maybe_start_async_compaction(self) -> bool:
        """Start background compaction at a turn boundary (never mid-step).

        Called only when a turn has fully resolved (the assistant stopped, no
        tool call pending). At that point the provider is idle and the next
        request is at least one user think-time away, so the bulk request can
        run without ever competing with the turn that produced the answer. If
        the user types before it finishes, ``LLMRequestGate`` cancels it.
        """
        if not self._loop_control.async_compaction_enabled:
            return False
        manager = getattr(self, "_async_compaction", None)
        if manager is None:
            return False
        llm = self._runtime.llm
        if llm is None:
            return False
        window = llm.max_context_size
        token_count = self._context.token_count_with_pending
        history = self._context.history
        hard_threshold = self._compaction_threshold()
        if not manager.should_start(
            token_count, window, len(history), hard_threshold=hard_threshold
        ):
            return False
        compaction_llm = self._resolve_background_compaction_llm() or llm
        aligned_prompt: str | None = None
        aligned_tools: list[Tool] | None = None
        if isinstance(self._agent.toolset, KimiToolset):
            live_prompt = self._build_live_system_prompt()
            live_tools = list(self._agent.toolset.sorted_tools)
            aligned_prompt, frozen_tools = self._prefix_freeze.get_frozen(
                live_prompt, live_tools
            )
            aligned_tools = list(frozen_tools)
        started = manager.maybe_start(
            history=history,
            token_count=token_count,
            llm=compaction_llm,
            max_context_size=window,
            hard_threshold=hard_threshold,
            options=self._auto_compaction_options(),
            aligned_system_prompt=aligned_prompt,
            aligned_tools=aligned_tools,
            todos_loader=(
                self._load_todo_states_for_reminder
                if self._loop_control.todo_compact_injection_enabled
                else None
            ),
            constraints_loader=self._render_constraints_for_compaction,
            working_state_loader=self._working_state_for_compaction,
            ledger=self._compaction_ledger,
            recorder=self._llm_request_recorder,
        )
        if started:
            logger.debug(
                "Started background async compaction at turn end "
                "(tokens={tokens}, window={window}, dedicated={dedicated})",
                tokens=token_count,
                window=window,
                dedicated=compaction_llm is not llm,
            )
        return started

    async def _apply_ready_async_compaction(self) -> bool:
        """Atomically swap in a completed background compaction if compatible."""
        live_history = list(self._context.history)
        swapped = self._async_compaction.consume_if_compatible(live_history)
        if swapped is None:
            return False
        merged_messages, pending = swapped
        pre_compact_snapshot = live_history[: pending.snapshot_len]

        with suppress(Exception):
            await self._ensure_repomem_session_snapshot()
        system_prompt_text = self._build_live_system_prompt()
        self._history_index.mark_compacted()
        self._history_index.save()
        await self._context.replace_view(
            merged_messages,
            system_prompt=system_prompt_text,
        )
        self._refresh_current_turn_start_index()
        self._pruner.reset_cooldown()

        estimated_token_count = self._estimate_context_tokens(system_prompt_text)
        await self._context.update_token_count(estimated_token_count)
        self._record_estimated_overhead_baseline(system_prompt_text)

        # Deliberate cache-window reset boundary after compaction swap
        self._prefix_freeze.reset(reason="async_compaction")
        self._clear_context_caches()
        self._schedule_memory_extraction(pre_compact_snapshot)

        logger.info(
            "Swapped async compaction {cid}: {before} -> {after} messages (~{tokens} tokens)",
            cid=pending.compaction_id,
            before=len(live_history),
            after=len(merged_messages),
            tokens=estimated_token_count,
        )
        return True

    @property
    def current_step_no(self) -> int:
        """Current step number in the agent loop (turn-local)."""
        return self._current_step_no

    @property
    def global_step_no(self) -> int:
        """Monotonic step counter across turns (for hysteresis/cooldowns)."""
        return getattr(self, "_global_step_no", self._current_step_no)

    def _current_turn_index_for(self, history: Sequence[Message]) -> int | None:
        message = getattr(self, "_current_turn_user_message", None)
        if message is not None:
            for index, candidate in enumerate(history):
                if candidate is message:
                    return index
        return _current_turn_start_index(history)

    def _refresh_current_turn_start_index(self) -> None:
        """Re-locate the current turn's starting user message after a view swap."""
        message = getattr(self, "_current_turn_user_message", None)
        history = list(self._context.history)
        if message is None:
            return
        for index, candidate in enumerate(history):
            if candidate is message:
                self._current_turn_start_history_index = index
                return
        self._current_turn_start_history_index = len(history)

    @property
    def _context_usage(self) -> float:
        if self._runtime.llm is not None:
            return self._context.token_count / self._runtime.llm.max_context_size
        return 0.0

    @property
    def wire_file(self) -> WireFile:
        return self._runtime.session.wire_file

    async def _ensure_recorder_restored(self) -> None:
        """One-shot scan of the existing wire.jsonl to seed request-trace dedup state."""
        if self._recorder_restored:
            return
        self._recorder_restored = True
        await self._llm_request_recorder.restore_from(self.wire_file)

    def _drain_mcp_discoveries(self) -> None:
        """Feed parked MCP tool discoveries into the request-trace recorder."""
        if not isinstance(self._agent.toolset, KimiToolset):
            return
        for discovery in self._agent.toolset.drain_pending_mcp_discoveries():
            self._llm_request_recorder.record_mcp_discovery(
                discovery.server_name,
                discovery.tools,
                discovery.enabled_names,
                discovery.collisions,
            )

    def _mcp_status_snapshot(self):
        if not isinstance(self._agent.toolset, KimiToolset):
            return None
        return self._agent.toolset.mcp_status_snapshot()

    async def start_background_mcp_loading(self) -> bool:
        """Start deferred MCP loading, if any, without exposing toolset internals."""
        if not isinstance(self._agent.toolset, KimiToolset):
            return False
        return await self._agent.toolset.start_deferred_mcp_tool_loading()

    async def wait_for_background_mcp_loading(self) -> None:
        """Wait for any in-flight MCP startup to finish."""
        if not isinstance(self._agent.toolset, KimiToolset):
            return
        await self._agent.toolset.wait_for_mcp_tools()

    def _enqueue_steer(self, content: str | list[ContentPart]) -> None:
        """Append a steer, dropping the oldest one when the ring is full.

        The steer queue is a best-effort nudge channel: when the agent is stuck
        in a long step the queue must not grow without bound, and the freshest
        steer is the one the operator actually wants applied.
        """
        while True:
            try:
                self._steer_queue.put_nowait(content)
                return
            except asyncio.QueueFull:
                try:
                    dropped = self._steer_queue.get_nowait()
                except asyncio.QueueEmpty:  # pragma: no cover - race, retry put
                    continue
                logger.warning(
                    "Steer queue full ({maxsize}); dropped the oldest queued steer",
                    maxsize=_STEER_QUEUE_MAX,
                )
                del dropped

    def steer(self, content: str | list[ContentPart]) -> None:
        """Queue a steer message for injection into the current turn.

        Step-boundary steering only: the message is consumed between steps (or
        before turn end), never mid-stream. Use :meth:`request_steer` for a
        mid-stream interrupt.

        Empty steers are ignored: an empty steer would otherwise be injected
        as an empty ``user`` message (an "empty message to session").
        """
        if _user_input_is_empty(content):
            logger.debug("Ignoring empty steer message")
            return
        self._enqueue_steer(content)

    async def request_steer(self, content: str | list[ContentPart]) -> None:
        """Enqueue a steer and wake the agent loop so the currently streaming
        step is interrupted and the steer injected as a follow-up user
        message."""
        if _user_input_is_empty(content):
            logger.debug("Ignoring empty steer message")
            return
        self._enqueue_steer(content)
        self._steer_wake_event.set()

    def is_running(self) -> bool:
        """Whether the soul is currently running a turn."""
        return self._run_active

    async def _consume_pending_steers(self) -> bool:
        """Drain the steer queue and inject as follow-up user messages.

        Returns True if any steers were consumed.

        Note: /btw is intercepted at the UI layer (``classify_input``) before
        reaching the steer queue, so it never appears here.
        """
        consumed = False
        while not self._steer_queue.empty():
            content = self._steer_queue.get_nowait()
            await self._inject_steer(content)
            wire_send(SteerInput(user_input=content))
            consumed = True
        return consumed

    async def _inject_steer(self, content: str | list[ContentPart]) -> None:
        """Inject a single steer as a regular follow-up user message."""
        parts = cast(
            list[ContentPart],
            [TextPart(text=content)] if isinstance(content, str) else list(content),
        )
        message = Message(role="user", content=parts)
        if self._runtime.llm is None:
            raise LLMNotSet()
        if missing_caps := check_message(message, self._runtime.llm.capabilities):
            raise LLMNotSupported(self._runtime.llm, list(missing_caps))
        await self._context.append_message(message)

    # ------------------------------------------------------------------
    # Cross-process broadcast bus (``broadcast`` tool)
    # ------------------------------------------------------------------
    # The tool only writes; a running soul polls the shared database and steers
    # what other *processes* published into its own context.  Everything here is
    # failure-isolated: a broken/locked/deleted bus must never break a turn.
    def _prune_broadcast_history(self) -> int:
        """Drop broadcast messages older than the retention window.

        Called once per session start so the shared file cannot grow forever.
        """
        try:
            removed = self._broadcast_bus.prune()
        except Exception as exc:  # noqa: BLE001 — pruning must never break init
            logger.warning(
                "Failed to prune broadcast history at {path}: {err}",
                path=self._broadcast_bus.path,
                err=exc,
            )
            return 0
        if removed:
            logger.debug(
                "Pruned {count} broadcast message(s) older than {days} day(s)",
                count=removed,
                days=self._broadcast_bus.retention_ms // 86_400_000,
            )
        return removed

    def _broadcast_token_budget(self) -> int:
        """Tokens one broadcast injection may use without risking an overflow."""
        llm = self._runtime.llm
        if llm is None:
            return 0
        max_context = int(llm.max_context_size or 0)
        if max_context <= 0:
            return 0
        headroom = (
            max_context
            - self._context.token_count_with_pending
            - max(_BROADCAST_SAFETY_TOKENS, max_context // 20)
        )
        return max(
            0,
            min(headroom, max_context // _BROADCAST_BUDGET_DIVISOR, _BROADCAST_MAX_BUDGET_TOKENS),
        )

    async def _broadcast_poll_once(self) -> int:
        """Read new broadcast messages and steer them into this session.

        One tick = read the database, re-format the batch (bounded by the token
        budget) and hand it to the steer queue.  The read cursor only advances
        once the batch was handed over, so a failed or deferred tick is simply
        retried.

        Returns:
            The number of messages consumed from the bus.  Messages that did not
            fit the token budget are counted too: the block summarises them as
            omitted (see :func:`~kimi_cli.tools.broadcast.format.format_broadcast_batch`)
            and the cursor moves past them.
        """
        self._broadcast_polls += 1
        # A kick that triggered this tick is satisfied by the read below: any row
        # published before the read is in the result set.
        self._broadcast_pending_kick = False
        cursor = self._broadcast_last_time
        try:
            # SQLite may wait on another process' write lock; keep that off the
            # event loop so a busy database cannot stall a streaming step.
            messages = await anyio.to_thread.run_sync(
                self._broadcast_bus.read_since, cursor
            )
        except BroadcastError as exc:
            logger.warning("Broadcast poll skipped: {err}", err=exc)
            return 0
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — the bus must never break a turn
            logger.exception("Broadcast poll failed unexpectedly")
            return 0
        if not messages:
            return 0

        next_cursor = messages[-1].time + 1
        # Skip only *this session's* own publishes: an agent must not read its own
        # broadcast back (that would also loop: publish -> steer -> reply ->
        # publish -> ...), while a sibling session in the same process (the root
        # vs. a subagent) has its own context and must still receive it.
        foreign = [
            message
            for message in messages
            if not is_local_publish(
                message.time, self._broadcast_bus.path, consumer=self._broadcast_endpoint
            )
        ]
        if not foreign:
            self._broadcast_last_time = next_cursor
            return 0

        budget = self._broadcast_token_budget()
        text = format_broadcast_batch(
            foreign, token_budget=budget, count_tokens=count_tokens
        )
        if text is None:
            # No room in the context right now (or not even the header fits):
            # leave the cursor alone so the batch is retried after compaction
            # frees space, and let retention prune it if it never does.
            logger.debug(
                "Broadcast batch of {count} message(s) deferred (token budget {budget})",
                count=len(foreign),
                budget=budget,
            )
            return 0

        # ``_enqueue_steer`` drops the *oldest* queued steer when the ring is
        # full, and the cursor would already be past this batch — so defer
        # instead of risking a silently lost broadcast.
        if self._steer_queue.full():
            logger.debug(
                "Broadcast batch of {count} message(s) deferred (steer queue full)",
                count=len(foreign),
            )
            return 0

        # Remember the cursor of the oldest undelivered batch so a turn that
        # ends before the loop consumes the steer can rewind instead of losing
        # the messages (``_restore_broadcast_cursor_if_unconsumed``).
        if self._steer_queue.empty():
            self._broadcast_cursor_backup = None
        if self._broadcast_cursor_backup is None:
            self._broadcast_cursor_backup = cursor
        self.steer(text)
        self._broadcast_last_time = next_cursor
        self._broadcast_delivered += len(foreign)
        logger.debug(
            "Steered {count} broadcast message(s) into the session",
            count=len(foreign),
        )
        return len(foreign)

    def _start_broadcast_poller(self) -> None:
        """Start the background poller for this run (no-op when already running).

        Every live session consumes the bus for itself: the root soul **and** each
        subagent soul owns its own context, its own read cursor and its own
        poller, so a peer's broadcast is injected into every other session instead
        of only into whichever session happens to be the root of the process.
        Sessions of one process are additionally woken by
        :func:`~kimi_cli.tools.broadcast.hub.notify_local` the moment a sibling
        publishes, so they tick at once instead of waiting out the interval.
        """
        if self._broadcast_poll_interval <= 0 or self._runtime.llm is None:
            return
        task = self._broadcast_task
        if task is not None and not task.done():
            return
        self._broadcast_loop = asyncio.get_running_loop()
        # Fresh per run: an ``asyncio.Event`` binds to the loop of its first await.
        self._broadcast_wake_event = asyncio.Event()
        if self._broadcast_pending_kick:
            # A message landed while this session sat idle between turns: read it
            # now instead of after the remains of the throttle window.
            self._broadcast_last_poll_at = 0.0
        subscribe_broadcast_agent(
            endpoint=self._broadcast_endpoint,
            db_path=self._broadcast_bus.path,
            wake=self._on_broadcast_kick,
        )
        self._broadcast_task = asyncio.create_task(
            self._broadcast_poll_loop(), name="kimi-broadcast-poller"
        )

    def _on_broadcast_kick(self) -> None:
        """Ask the poller to read the bus now (thread-safe, never raises).

        Called by :func:`~kimi_cli.tools.broadcast.hub.notify_local` from the
        publishing session.  When no poller runs (this session is idle between
        turns, or runs on a loop that already ended) the kick is only *recorded*:
        the next turn then polls immediately instead of waiting out the interval.
        """
        self._broadcast_pending_kick = True
        loop = self._broadcast_loop
        if loop is None or loop.is_closed():
            return
        with suppress(RuntimeError):
            # Only fails when the loop shut down between the checks above.
            loop.call_soon_threadsafe(self._broadcast_wake_event.set)

    async def _wait_for_broadcast_kick(self, timeout: float) -> None:
        """Sleep up to *timeout* seconds, returning at once after a kick."""
        wake = self._broadcast_wake_event
        if not wake.is_set():
            with suppress(TimeoutError):
                await asyncio.wait_for(wake.wait(), timeout)
        wake.clear()

    async def _broadcast_poll_loop(self) -> None:
        """Poll the shared bus at least once per ``_broadcast_poll_interval``.

        The wait is anchored to the *previous* poll, not to the loop start: a
        turn that begins after an idle stretch reads the backlog immediately
        (so the model sees it in its first request of the turn) while a rapid
        sequence of turns still cannot poll the database more often than the
        configured interval.  A wake-up from a sibling publish cuts the wait
        short (see ``_on_broadcast_kick``), so an in-process message is read
        within one loop iteration of being published.
        """
        interval = self._broadcast_poll_interval
        try:
            while True:
                remaining = interval - (time.monotonic() - self._broadcast_last_poll_at)
                if remaining > 0:
                    await self._wait_for_broadcast_kick(remaining)
                # Stamp before the work so a failing database is not hammered.
                self._broadcast_last_poll_at = time.monotonic()
                try:
                    await self._broadcast_poll_once()
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 — the poller outlives failures
                    logger.exception("Broadcast poll tick failed")
        except asyncio.CancelledError:
            raise

    async def _stop_broadcast_poller(self) -> None:
        """Cancel the background poller, drop its wake hook and wait for it."""
        unsubscribe_broadcast_agent(self._broadcast_endpoint)
        self._broadcast_loop = None
        task, self._broadcast_task = self._broadcast_task, None
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    def _restore_broadcast_cursor_if_unconsumed(self) -> None:
        """Re-deliver broadcast messages the agent loop never consumed.

        ``_agent_loop`` discards stale steers on turn init, so a broadcast
        enqueued just before the turn ended would be dropped.  Rewinding the
        read cursor re-reads it on the next run; a duplicate is cheaper than a
        lost message.
        """
        backup = self._broadcast_cursor_backup
        self._broadcast_cursor_backup = None
        if backup is None or self._steer_queue.empty():
            return
        if backup < self._broadcast_last_time:
            logger.debug(
                "Broadcast steer was not consumed; rewinding read cursor "
                "{new_cursor} -> {backup}",
                new_cursor=self._broadcast_last_time,
                backup=backup,
            )
            self._broadcast_last_time = backup


    @property
    def available_slash_commands(self) -> list[soul_slash.SlashCommandInfo]:
        return soul_slash.list_command_infos()

    async def run(
        self,
        user_input: str | list[ContentPart],
    ):
        """Run one agent turn for *user_input*.

        This is the core turn entry point: it only frames the turn on the
        wire (``TurnBegin``/``TurnEnd``) and drives ``_turn``. Entry-point
        hygiene — slash-command dispatch, approval-source lifecycle, and
        session auto-titling — lives in :func:`kimi_cli.soul.run_soul`, the
        common funnel used by all clients. Callers invoking ``run`` directly
        must handle those concerns themselves.

        An empty-input guard also lives here (defense in depth, mirroring
        ``run_soul``): a blank prompt must never be appended to the session
        as an empty ``user`` message, or the LLM would answer with a
        spurious "the user sent an empty message" turn.
        """
        if _user_input_is_empty(user_input):
            logger.debug("Ignoring empty user input; no turn started")
            return
        turn_started = False
        turn_finished = False
        try:
            self._loop = asyncio.get_running_loop()
            # The soul persists across prompts, and each prompt may run in a
            # fresh event loop (e.g. ``kimix.utils.prompting.prompt`` wraps every
            # prompt in its own ``asyncio.run``). ``asyncio.Event``/``Queue``
            # bind to the loop on first use, so recreate them here — otherwise
            # the second prompt raises ``RuntimeError: <asyncio.locks.Event
            # ...> is bound to a different event loop`` on its first step.
            self._steer_wake_event = asyncio.Event()
            self._steer_queue = asyncio.Queue(maxsize=_STEER_QUEUE_MAX)
            self._run_active = True
            # Refresh OAuth tokens on each turn to avoid idle-time expirations.
            await self._runtime.oauth.ensure_fresh(self._runtime)

            # Set session_id ContextVar for toolset hooks
            from kimi_cli.soul.toolset import set_session_id

            set_session_id(self._runtime.session.id)

            wire_send(TurnBegin(user_input=user_input))
            turn_started = True

            user_message = Message(role="user", content=user_input)
            await self._turn(user_message)

            wire_send(TurnEnd())
            turn_finished = True
        finally:
            self._run_active = False
            await self._stop_broadcast_poller()
            self._restore_broadcast_cursor_if_unconsumed()
            if turn_started and not turn_finished:
                wire_send(TurnEnd())
            with suppress(Exception):
                from kimi_cli.repo.metrics import finalize_retrieval_turn

                finalize_retrieval_turn(
                    self._runtime.session,
                    getattr(self, "_current_turn_id", None),
                )

    def _init_verification_gates(self) -> None:
        """Resolve per-turn controls even when the CLI reuses a long-lived soul."""
        control = self._loop_control
        nudges = control.verification_gate_max_nudges
        self._verification_gate = (
            VerificationGate() if cli_goal_mode.get() and not nudges
            else VerificationGate(max_nudges=nudges)
        )
        self._convergence_gate = ConvergenceGate.from_loop_control(control)
        self._retry_policy = RetryPolicy(
            max_strategies=control.failure_retry_max_strategies,
            enabled=verification_enabled(control.adaptive_retry_enabled),
            capability_escalation_enabled=verification_enabled(control.capability_escalation_enabled),
            max_capability_escalations_per_turn=control.capability_escalation_max_per_turn,
        )

    async def _turn(self, user_message: Message) -> TurnOutcome:
        if self._runtime.llm is None:
            raise LLMNotSet()

        if missing_caps := check_message(user_message, self._runtime.llm.capabilities):
            raise LLMNotSupported(self._runtime.llm, list(missing_caps))

        self._current_turn_id = uuid.uuid4().hex
        self._current_turn_user_text = user_message.extract_text(" ").strip()
        self._last_tool_calls = []
        self._last_verification_evidence = None
        self._init_verification_gates()
        self._verification_gate.begin_turn(self._current_turn_id)
        self._retry_policy.begin_turn(self._current_turn_id)
        self._last_convergence_outcome = None
        self._exploration_nudge_fired = False
        self._verify_nudged_for_edit = False
        try:
            if self._acceptance_criteria_store is not None:
                self._acceptance_criteria_store.reload()
        except Exception:
            pass
        with suppress(Exception):
            self._sync_working_state_turn_start(
                self._current_turn_id, self._current_turn_user_text
            )
        self._task_profile = None
        self._route_decision = None
        self._routing_context_cache = None
        self._routing_original_llm = None
        self._ephemeral_llms = []
        self._capability_escalations_used = 0
        self._capability_escalation_active = False
        self._capability_escalated_role = ""
        self._pending_escalation_message = None
        self._last_reasoning_budget = None
        self._active_step_effort = None
        self._specialist_review_result = None
        self._last_specialist_review = None
        self._specialist_review_nudged = False
        # A queued goal shares the session's bounded edit history. Only review
        # changes committed during this turn, even if the history rolls over.
        self._prior_review_edits.clear()
        if verification_enabled(self._loop_control.specialist_review_enabled):
            with suppress(Exception):
                from kimi_cli.tools.file.scope_guard import get_edit_artifacts

                self._prior_review_edits = {
                    (edit.patch_id, edit.ts) for edit in get_edit_artifacts(self._runtime.session)
                }
        self._turn_command_history = []
        self._pending_failure_recovery = None
        self._failure_recovery_messages_used = 0
        self._blocker_report_injected = False
        self._last_blocker_report = None
        self._last_completion_report = None
        self._last_goal_mode = current_goal_tier() or ""
        self._last_guard_findings = []
        self._last_verifier_result = None
        self._last_recommended_mode = ""
        self._verification_gate_exhausted = False
        self._goal_verifier_rounds = 0
        with suppress(Exception):
            from kimi_cli.repo.metrics import get_retrieval_metrics

            tracker = get_retrieval_metrics(self._runtime.session)
            if tracker is not None:
                tracker.begin_turn(self._current_turn_id)
        with suppress(Exception):
            await self._ensure_repomem_session_snapshot()
        # Turn-boundary swap-in of completed background async compaction
        if self._async_compaction.has_ready:
            await self._apply_ready_async_compaction()
        # Task-level filesystem checkpoint at turn start (copy-on-
        # write manifest only; zero file copies on read-only turns).
        with suppress(Exception):
            self._create_turn_fs_checkpoint()
        # Startup orientation (git block / optional repo-map summary) is
        # prepended once to the fresh session's first user message, never
        # mutated into the frozen system prompt (preserves PrefixFreezeWindow).
        user_message = await self._maybe_prepend_startup_context(user_message)
        # Attach relevant project memories as a trailing
        # <system-reminder> on the user turn (never mutating the frozen prompt).
        user_message = await self._maybe_attach_auto_memories(user_message)
        await self._append_or_reuse_turn_user_message(user_message)
        self._budget_guard.begin_turn(self._current_turn_id)
        self._maybe_apply_turn_routing()
        ws_token = None
        if self._working_state_store is not None:
            with suppress(Exception):
                ws_token = set_active_working_state(self._working_state_store)
        loop_token = stream_loop_guard.set(self._loop_control.stream_loop_guard_enabled)
        try:
            outcome = await self._agent_loop()
        except BudgetExceededError as exc:
            self._record_task_outcome(
                criteria_summary={"stop_reason": "budget_exhausted", "error": str(exc)},
            )
            raise
        except BaseException as exc:
            self._record_task_outcome(
                criteria_summary={"stop_reason": "error", "error_type": type(exc).__name__},
            )
            raise
        finally:
            stream_loop_guard.reset(loop_token)
            if ws_token is not None:
                with suppress(Exception):
                    reset_active_working_state(ws_token)
            with suppress(Exception):
                self._sync_working_state_turn_end()
            with suppress(Exception):
                await self._restore_turn_llm()
        try:
            report = self._verification_gate.last_completion_report
            gate_dict = report.to_dict() if report is not None else None
            current = self._last_completion_report
            verifier_result = self._last_verifier_result
            if (
                isinstance(current, dict)
                and current
                and isinstance(current.get("verifier_result"), dict)
                and current["verifier_result"]
            ):
                # The independent verifier gate refreshed the report after the
                # last VerificationGate check. Preserve its verifier_result,
                # status and goal_mode instead of overwriting with the stale
                # gate report.
                merged = dict(gate_dict) if isinstance(gate_dict, dict) else {}
                merged.update(current)
                if not merged.get("goal_mode"):
                    merged["goal_mode"] = (
                        self._last_goal_mode or current_goal_tier() or ""
                    )
                outcome = replace(outcome, completion_report=merged)
                self._last_completion_report = merged
            elif gate_dict is not None:
                if isinstance(verifier_result, dict) and verifier_result:
                    gate_dict["verifier_result"] = dict(verifier_result)
                    verdict = str(verifier_result.get("verdict") or "").upper()
                    if verdict in ("NEEDS_FIX", "INSUFFICIENT_EVIDENCE"):
                        risks = list(gate_dict.get("unverified_risks") or [])
                        risk_line = f"verifier verdict: {verdict}"
                        if risk_line not in risks:
                            risks.append(risk_line)
                        gate_dict["unverified_risks"] = risks
                        if str(gate_dict.get("status") or "").upper() == "VERIFIED":
                            gate_dict["status"] = "UNVERIFIED"
                            gate_dict["verified_success"] = False
                outcome = replace(outcome, completion_report=gate_dict)
                self._last_completion_report = gate_dict
            elif isinstance(current, dict) and current:
                outcome = replace(outcome, completion_report=dict(current))
        except Exception:
            pass
        self._record_task_outcome(
            criteria_summary={
                "stop_reason": outcome.stop_reason,
                "steps": outcome.step_count,
            },
        )
        return outcome

    async def _maybe_prepend_startup_context(self, user_message: Message) -> Message:
        """Inject compact git orientation (and optional repo map) on fresh start.

        Failure-isolated; prepends to the first user message so the frozen
        system prompt (PrefixFreezeWindow) is never mutated mid-window and no
        consecutive-user-message provider quirk is triggered.
        """
        try:
            if self._context.history:
                return user_message
            if getattr(self._runtime, "role", "root") != "root":
                return user_message
            if getattr(self, "_startup_context_injected", False):
                return user_message
            self._startup_context_injected = True
            work_dir = self._runtime.builtin_args.KIMI_WORK_DIR
            blocks: list[str] = []
            lc = self._loop_control
            if getattr(lc, "git_context_enabled", True) and _looks_like_git_repo(work_dir):
                try:
                    from kimi_cli.utils.git_context import collect_git_context

                    git_ctx = await collect_git_context(work_dir)
                    if git_ctx:
                        blocks.append(git_ctx)
                except Exception:
                    pass
            if getattr(lc, "repo_map_enabled", False):
                try:
                    from kimi_cli.repo.repo_map import abuild_repo_map, render_repo_map

                    await abuild_repo_map(work_dir)
                    max_tokens = int(getattr(lc, "repo_map_max_tokens", 400) or 400)
                    rendered = await asyncio.to_thread(
                        render_repo_map, work_dir, max_tokens=max_tokens
                    )
                    if rendered:
                        blocks.append(f"<repo-map>\n{rendered}\n</repo-map>")
                except Exception:
                    pass
            if not blocks:
                return user_message
            prefix = "\n\n".join(blocks)
            content = list(user_message.content)
            return user_message.model_copy(
                update={"content": [TextPart(text=prefix), *content]}
            )
        except Exception:
            return user_message

    async def _append_or_reuse_turn_user_message(self, user_message: Message) -> bool:
        """Append *user_message* unless the restored context already holds it.

        On a session auto-restart (or any restore of an interrupted turn), the
        persisted user message is already present in the context, possibly
        followed by partial assistant tool-call steps / tool results.  Reuse
        that message and turn start index instead of appending the prompt a
        second time; ``context._pending_messages`` likewise keeps its restored
        state without double-counting.

        Returns ``True`` when an existing user message was reused, ``False``
        when a new message was appended.
        """
        resumable = _find_resumable_turn_user_message(
            self._context.history, user_message
        )
        if resumable is not None:
            index, existing = resumable
            self._current_turn_user_message = existing
            self._current_turn_start_history_index = index
            logger.info(
                "Resuming interrupted turn: reusing existing user message at history "
                "index {index} (no duplicate append)",
                index=index,
            )
            return True
        self._current_turn_user_message = user_message
        self._current_turn_start_history_index = len(self._context.history)

        # Live constraint ledger: conservatively capture explicit user
        # constraints/corrections only for a genuinely new user message.
        if self._loop_control.constraint_ledger_enabled and self._current_turn_user_text:
            with suppress(Exception):
                self._constraint_ledger.extract_from_user_message(
                    self._current_turn_user_text,
                    source_turn=len(self._context.history),
                )
            with suppress(Exception):
                self._sync_working_state_sources()

        await self._context.append_message(user_message)
        logger.debug("Appended user message to context")
        return False

    async def _agent_loop(self) -> TurnOutcome:
        """The main agent loop for one run.

        Lifecycle:
            1. Turn Initialization - clean up stale steers, load MCP tools.
            2. Step Loop - iterate until the turn stops or fails.
               a. Step Guard - enforce max-steps-per-turn limit.
               b. Step Begin - emit StepBegin wire event.
               c. Context Compaction - auto-compact if context exceeds trigger ratio.
               d. Step Execution - run _step() (LLM call + tool execution).
               e. Error Handling - fatal exception propagation.
               f. Outcome Resolution - steers / stop / continue.
            3. Turn Resolution - return TurnOutcome to the caller.
        """
        assert self._runtime.llm is not None

        # ═══════════════════════════════════════════════════════════════════════
        # 1. TURN INITIALIZATION
        # ═══════════════════════════════════════════════════════════════════════

        # The steer queue is recreated at run() start; any entry present here
        # belongs to this turn (including steers that arrived during turn
        # startup awaits), so it must not be discarded as stale.
        # Reset the wake event so a steer arriving later in this turn can
        # interrupt a streaming step.
        self._steer_wake_event.clear()

        # Cross-process broadcast: poll the shared bus while this turn runs
        # (at most once per ``_broadcast_poll_interval``, never per step/turn,
        # but immediately when a sibling session of this process publishes).
        # Started *after* the stale-steer drain on purpose: the poller's first
        # tick may fire immediately (a backlog is delivered with no extra wait),
        # and a steer queued before this point would be discarded as stale —
        # while the read cursor had already moved past it.
        #
        # Messages that landed while this session was idle are read *here*, inline,
        # and injected before the first request of the turn: the background poller
        # only hands a batch to the steer queue, which the loop drains at step
        # boundaries — a peer note would otherwise miss the model's first step.
        await self._broadcast_poll_once()
        await self._consume_pending_steers()
        self._start_broadcast_poller()

        # ── 1a. MCP deferred loading ──────────────────────────────────────────
        if isinstance(self._agent.toolset, KimiToolset):
            await self.start_background_mcp_loading()
            loading = bool((snapshot := self._mcp_status_snapshot()) and snapshot.loading)
            if loading:
                wire_send(StatusUpdate(mcp_status=snapshot))
                wire_send(MCPLoadingBegin())
            try:
                await self.wait_for_background_mcp_loading()
            finally:
                if loading:
                    wire_send(StatusUpdate(mcp_status=self._mcp_status_snapshot()))
                    wire_send(MCPLoadingEnd())

        # ── 1b. Request-trace bookkeeping & extension deferral ────────────────
        # Restore dedup cursors from the existing wire.jsonl (resumed sessions),
        # then drain any MCP discoveries parked by background connect tasks.
        await self._ensure_recorder_restored()
        self._drain_mcp_discoveries()
        self._apply_extension_deferral_if_needed()

        # ═══════════════════════════════════════════════════════════════════════
        # 2. STEP LOOP
        # ═══════════════════════════════════════════════════════════════════════
        step_no = 0
        self._current_step_no = 0
        loop_recovery_rounds = 0
        stream_loop_recovery_rounds = 0
        while True:
            step_no += 1
            self._global_step_no += 1

            # ── 2a. Step Guard ──────────────────────────────────────────────────
            if step_no > self._loop_control.max_steps_per_turn:
                raise MaxStepsReached(self._loop_control.max_steps_per_turn)

            self._current_step_no = step_no

            # ── 2a.5. Budget Guard (step boundary) ──────────────────────────────
            # Runs only at clean step boundaries (all previous tool results are
            # appended and paired): soft one-shot warning, or hard stop with a
            # structured checkpoint + BudgetExhausted event.
            await self._check_budget_before_step()

            # ── 2b. Step Begin ──────────────────────────────────────────────────
            wire_send(StepBegin(n=step_no))
            step_outcome: StepOutcome | None = None

            try:
                # ── 2c. Context Compaction ──────────────────────────────────────
                # Swap any completed background async compaction before checking limits.
                if self._async_compaction.has_ready:
                    await self._apply_ready_async_compaction()

                # ``compaction_threshold`` is usage-independent (output reserve +
                # free-space floors vs. the policy ratio), so it is computed once per
                # step and reused for the pruning comparison and the progress check.
                llm = self._runtime.llm
                compaction_limit = self._compaction_threshold()
                tokens_now = self._context.token_count_with_pending
                self._maybe_warn_output_budget()
                if tokens_now < compaction_limit:
                    # The context is comfortable again (compaction, pruning or /clear):
                    # re-arm the auto path so a future no-progress streak can escalate.
                    self._reset_compaction_progress()
                _should_compact = tokens_now >= compaction_limit
                if _should_compact and self._loop_control.context_pruning_enabled:
                    # Estimate tokens after pruning — skip compaction only when pruning
                    # brings the *full* next-request input below the compaction threshold
                    # (input + max output must fit the window; the ratio alone is not
                    # enough).
                    model_name = llm.chat_provider.model_name if llm else None
                    max_context = self._runtime.llm.max_context_size
                    prune_context_usage = (
                        tokens_now / max_context
                        if max_context > 0
                        else self.status.context_usage
                    )
                    estimated = self._pruner.estimate_after_prune(
                        self._context.history,
                        context_usage=prune_context_usage,
                        max_context_size=max_context,
                        current_step=self._global_step_no,
                        current_turn_index=self._current_turn_index_for(
                            list(self._context.history)
                        ),
                        min_cache_prefix_depth=self._cache_depth_floor(
                            len(self._context.history), current_tokens=tokens_now
                        ),
                        protected_refs=self._recently_restored_refs or None,
                        model=model_name,
                    )
                    # ``estimate_after_prune`` counts message content only, while
                    # requests also carry the system prompt and tool schemas. Compute
                    # that overhead directly from the live request view rather than
                    # subtracting two token bases that diverge after pruning.
                    tools_for_overhead = (
                        list(self._agent.toolset.sorted_tools)
                        if isinstance(self._agent.toolset, KimiToolset)
                        else list(getattr(self._agent.toolset, "tools", []) or [])
                    )
                    overhead = estimate_request_overhead(
                        self._build_live_system_prompt(),
                        tools_for_overhead,
                        model=model_name,
                    )
                    stored_message_tokens = count_message_tokens(
                        self._context.history, model=model_name
                    )
                    if (
                        estimated < stored_message_tokens
                        and estimated + overhead < compaction_limit
                    ):
                        # Pruning will free enough space — skip compaction
                        _should_compact = False
                        logger.debug(
                            "Pruning estimated to free enough space "
                            "({est} tokens, overhead={overhead}), skipping compaction",
                            est=estimated,
                            overhead=overhead,
                        )
                if _should_compact and self._auto_compaction_allowed(self._global_step_no):
                    # If an async compaction is already running, wait briefly for it
                    # and swap it in rather than starting a redundant LLM call.
                    swapped_async = False
                    if self._async_compaction.is_running:
                        # Bounded hand-over: a background compaction that is
                        # still mid-request must not stall the step. Short wait
                        # only (config), then fall through to a blocking compaction.
                        await self._async_compaction.await_ready(
                            timeout=self._loop_control.async_compaction_await_ready_timeout_s
                        )
                        swapped_async = await self._apply_ready_async_compaction()
                    if not swapped_async:
                        logger.info(
                            "Context too long ({tokens} >= {limit} tokens), compacting...",
                            tokens=tokens_now,
                            limit=compaction_limit,
                        )
                        try:
                            await self.compact_context(options=self._auto_compaction_options())
                        except Exception as compact_err:
                            # Auto-compaction is best-effort: a failed summarization
                            # call must not kill the turn.  Count it as a no-progress
                            # attempt (hysteresis prevents blind retries) and fall
                            # back to deterministic history shrink so the next
                            # request still fits the window.
                            logger.error(
                                "Context compaction failed at step {step_no}: {error_type}: {error}; "
                                "falling back to deterministic shrink",
                                step_no=step_no,
                                error_type=type(compact_err).__name__,
                                error=compact_err,
                            )
                            self._record_auto_compaction_failure(self._global_step_no)
                            shrunk = False
                            with suppress(Exception):
                                shrunk = await self._force_shrink_context(
                                    reason="auto-compaction-failed"
                                )
                            if (
                                shrunk
                                and self._context.token_count_with_pending
                                < compaction_limit
                            ):
                                self._reset_compaction_progress()
                        else:
                            after_tokens = self._context.token_count_with_pending
                            if after_tokens >= compaction_limit:
                                # Compaction left the context above the threshold
                                # (a huge recent tool result survived the summary:
                                # T30 compacted twice in a row for 29,680 + 65,751
                                # tokens).  Deterministically shrink the tail to the
                                # threshold instead of paying for a second LLM
                                # compaction — the same "drop the largest tail
                                # message" fallback, no extra request.
                                with suppress(Exception):
                                    await self._force_shrink_context(
                                        reason="post-compaction-over-threshold",
                                        target_tokens=compaction_limit,
                                    )
                                after_tokens = self._context.token_count_with_pending
                            self._record_auto_compaction(
                                self._global_step_no,
                                tokens_now,
                                after_tokens,
                                compaction_limit,
                            )
                # NOTE: background (async) compaction is deliberately NOT started
                # here. Dispatching it in the step prologue sent a full-history
                # summarization request microseconds *before* this step's own
                # request; on providers that serialize (or throttle) concurrent
                # connections the interactive request then sat behind a huge
                # prefill and the CLI appeared hung ("Start..." with no token)
                # until the provider timed out. It now starts at turn end, and
                # ``LLMRequestGate`` preempts it the moment a turn begins.
                elif _should_compact:
                    # Suppressed: repeated compaction without progress costs a full LLM
                    # call each step. The overflow recovery path still force-compacts if
                    # the provider rejects the request. Log the transition once per
                    # episode, then stay at debug level to avoid per-step log spam.
                    if not self._compaction_suppressed_logged:
                        self._compaction_suppressed_logged = True
                        logger.warning(
                            "Auto-compaction suppressed after {streak} attempt(s) "
                            "without progress ({tokens} >= {limit} tokens)",
                            streak=self._compaction_no_progress,
                            tokens=tokens_now,
                            limit=compaction_limit,
                        )
                    else:
                        logger.debug(
                            "Auto-compaction still suppressed "
                            "({tokens} >= {limit} tokens)",
                            tokens=tokens_now,
                            limit=compaction_limit,
                        )

                # ── 2d. Step Execution ──────────────────────────────────────────
                # Race the step against the steer wake event so a steer can
                # interrupt the step mid-stream (while reasoning/text parts are
                # still printing). The interrupted step's partial output is not
                # grown into the context; the steer is injected as a follow-up
                # user message and a fresh step starts with it in context.
                self._steer_wake_event.clear()
                step_task = asyncio.create_task(self._step())
                self._current_step_task = step_task
                steer_waiter = asyncio.create_task(self._steer_wake_event.wait())
                try:
                    done, _ = await asyncio.wait(
                        {step_task, steer_waiter},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    steer_waiter.cancel()
                    with suppress(asyncio.CancelledError):
                        await steer_waiter
                    if not step_task.done():
                        step_task.cancel()
                        _, pending = await asyncio.wait({step_task}, timeout=5.0)
                        if pending:
                            logger.warning(
                                "Cancelled step task did not finish promptly; detaching"
                            )
                            step_task.add_done_callback(
                                lambda t: t.exception()
                                if not t.cancelled()
                                else None
                            )
                        elif not step_task.cancelled():
                            with suppress(Exception):
                                step_task.exception()
                    self._current_step_task = None
                if step_task in done:
                    # Normal completion (or the step finished exactly as the
                    # steer arrived) — exceptions re-raise into the existing
                    # except clauses below.
                    step_outcome = step_task.result()
                else:
                    # Steer-interrupt path: the wake event fired first and the
                    # step was cancelled above. Inject the steers as user
                    # messages and end the interrupted step on the wire.
                    await self._consume_pending_steers()
                    wire_send(StepInterrupted())
                    continue

            except LoopDetectedError as e:
                # ── 2e-i-b. Graceful stream-loop recovery ──────────────────
                # The provider entered an infinite repetition loop in reasoning
                # or text. The stream wrapper already aborted the HTTP stream
                # and ``kosong.generate`` discarded the partial message, so the
                # repeated garbage never entered ``self._context.history``.
                # Nudge the model with a real user message (bounded budget) so
                # the turn can continue; if it keeps looping, propagate to the
                # caller so it can fail over to a backup provider/model.
                max_stream_rounds = self._loop_control.stream_loop_recovery_rounds
                wire_send(StepInterrupted())
                if stream_loop_recovery_rounds < max_stream_rounds:
                    stream_loop_recovery_rounds += 1
                    logger.warning(
                        "LLM stream loop at step {step_no}; recovery {round}/{max_rounds}: {error}",
                        step_no=step_no,
                        round=stream_loop_recovery_rounds,
                        max_rounds=max_stream_rounds,
                        error=e,
                    )
                    wire_send(
                        TextPart(
                            text=(
                                "\n[Recovering from LLM repetition loop "
                                f"({stream_loop_recovery_rounds}/{max_stream_rounds})...]\n"
                            )
                        )
                    )
                    await self._context.append_message(
                        Message(
                            role="user",
                            content=[
                                TextPart(
                                    text=_make_stream_loop_recovery_prompt(
                                        self._current_turn_user_text
                                        or "<original user request is not available in this context>",
                                        stream_loop_recovery_rounds,
                                        max_stream_rounds,
                                    )
                                )
                            ],
                        )
                    )
                    continue
                logger.warning(
                    "LLM stream loop recovery exhausted at step {step_no}; "
                    "propagating for provider failover",
                    step_no=step_no,
                )
                raise

            except SessionRestartRequired:
                # ── 2e-i. Session restart signal ─────────────────────────────
                # Propagate to outer layers (Session.prompt) for auto-restart.
                # Do NOT send StepInterrupted here — the session will be cleared
                # and restarted, so reporting an error on the old session is
                # misleading.
                #
                # A restart means the provider just failed on us (timeout /
                # connection loss). Re-arming a full-history summarization
                # right after recovery re-creates the very load that caused
                # the failure, so background compaction stays quiet for a while.
                with suppress(Exception):
                    self._async_compaction.reset_watermark()
                    self._async_compaction.pause_for(
                        self._loop_control.async_compaction_restart_cooldown_s,
                        reason="session restart after provider failure",
                    )
                raise

            except Exception as e:
                # ── 2e-ii. Fatal step error ──────────────────────────────────
                req_id = getattr(e, "request_id", None)
                logger.error(
                    "Agent step {step_no} failed: {error_type}: {error}"
                    + (" (request_id={request_id})" if req_id else ""),
                    step_no=step_no,
                    error_type=type(e).__name__,
                    error=e,
                    request_id=req_id,
                )
                wire_send(StepInterrupted())

                # --- StopFailure hook ---
                from kimi_cli.hooks import events as _hook_events

                self._hook_engine.fire_and_forget_trigger(
                        "StopFailure",
                        matcher_value=type(e).__name__,
                        input_data=_hook_events.stop_failure(
                            session_id=self._runtime.session.id,
                            cwd=str(self._runtime.session.work_dir),
                            error_type=type(e).__name__,
                            error_message=str(e),
                        ),
                )
                # break the agent loop
                raise

            # ── 2f. Outcome Resolution ──────────────────────────────────────────
            if step_outcome is not None:
                # Step returned a stop reason -- check for steers before finishing.
                has_steers = await self._consume_pending_steers()
                if has_steers:
                    continue  # steers injected, force another LLM step

                # ── 2g. Verification Gate ────────────────────────────
                # Before ending the turn on no_tool_calls, check whether the
                # turn is actually finished (todos done, verifications run).
                if (
                    step_outcome.stop_reason == "no_tool_calls"
                    and verification_enabled(
                        self._loop_control.verification_gate_enabled
                        and not self._loop_control.non_interactive
                    )
                ):
                    gate_msg = await self._verification_gate.check(self)
                    with suppress(Exception):
                        self._sync_working_state_sources()
                    if gate_msg is not None:
                        # The nudge MUST be a real user message (a plain
                        # ``TextPart``), never a ``<system-reminder>``:
                        # ``_step`` begins with ``strip_system_reminders``,
                        # which deletes reminder-only messages *before* the LLM
                        # sees them (2e.2). Wrapping the nudge in a reminder
                        # therefore made it a silent no-op and left the request
                        # history ending on the assistant turn — strict
                        # providers reject that outright (Gemini:
                        # "Requests ending with a model turn are not
                        # supported."). Same rule as the loop-recovery prompt
                        # above (see ``_make_loop_recovery_prompt``).
                        await self._context.append_message(
                            Message(
                                role="user",
                                content=[
                                    TextPart(text=_make_verification_gate_prompt(gate_msg))
                                ],
                            )
                        )
                        continue  # do not end the turn; force another step

                # ── 2g-i. Specialist review gate (opt-in, risk-triggered) ────
                if step_outcome.stop_reason == "no_tool_calls":
                    specialist_msg = await self._maybe_specialist_review_gate()
                    if specialist_msg is not None:
                        await self._context.append_message(
                            Message(
                                role="user",
                                content=[TextPart(text=specialist_msg)],
                            )
                        )
                        continue

                # ── 2g-iii. Independent read-only goal verifier (/goal:strict) ──
                if step_outcome.stop_reason == "no_tool_calls" and goal_strict_enabled():
                    verifier_msg = await self._maybe_goal_verifier_gate()
                    if verifier_msg is not None:
                        await self._context.append_message(
                            Message(
                                role="user",
                                content=[TextPart(text=verifier_msg)],
                            )
                        )
                        continue

                # ── 2g-ii. Loop-recovery gate (repeated tool calls) ──────────
                # When the toolset's identical-call cycle / streak detectors
                # fire we must NOT end the turn silently: the user's
                # request would be dropped with no answer.  Feed the model a
                # bounded number of plain-user recovery prompts that restate
                # the top-level requirement.  Only after the budget is
                # exhausted do we fall through to a synthesized text answer.
                if step_outcome.stop_reason == "tool_call_repeat":
                    if loop_recovery_rounds < _MAX_LOOP_RECOVERY_ROUNDS:
                        loop_recovery_rounds += 1
                        logger.warning(
                            "Repeated tool-call loop detected; recovery {round}/{max_rounds}",
                            round=loop_recovery_rounds,
                            max_rounds=_MAX_LOOP_RECOVERY_ROUNDS,
                        )
                        loop_reason: str | None = None
                        loop_tool: str | None = None
                        if isinstance(self._agent.toolset, KimiToolset):
                            loop_reason = self._agent.toolset.force_stop_reason
                            key = self._agent.toolset.force_stop_key
                            if key is not None:
                                loop_tool = key[0]
                        recovery_text = _make_loop_recovery_prompt(
                            self._current_turn_user_text
                            or "<original user request is not available in this context>",
                            loop_recovery_rounds,
                            _MAX_LOOP_RECOVERY_ROUNDS,
                            loop_reason=loop_reason,
                            loop_tool=loop_tool,
                        )
                        wire_send(
                            TextPart(
                                text="\n[Recovering from repeated tool calls...]\n"
                            )
                        )
                        await self._context.append_message(
                            Message(
                                role="user",
                                content=[TextPart(text=recovery_text)],
                            )
                        )
                        # Re-arm the toolset so the recovery step starts with a
                        # fresh per-step dedup window (the toolset's
                        # force-stop is cleared at the next begin_step; also
                        # make the next LLM call proceed past the loop guard).
                        continue

                    # Recovery budget exhausted: never return with no final
                    # text.  Synthesize a fallback that references the user
                    # request so the session can hand control back cleanly.
                    logger.warning(
                        "Loop recovery budget exhausted; synthesizing final text "
                        "for user requirement",
                    )
                    final_text = _synthesize_loop_recovery_text(
                        self._current_turn_user_text
                        or "<original user request is not available in this context>"
                    )
                    fallback_message = Message(
                        role="assistant",
                        content=[TextPart(text=final_text)],
                    )
                    await self._context.append_message(fallback_message)
                    wire_send(TextPart(text=final_text))
                    return TurnOutcome(
                        stop_reason="no_tool_calls",
                        final_message=fallback_message,
                        step_count=step_no,
                    )

                # ═══════════════════════════════════════════════════════════════
                # 3. TURN RESOLUTION
                # ═══════════════════════════════════════════════════════════════
                final_message = (
                    step_outcome.assistant_message
                    if step_outcome.stop_reason == "no_tool_calls"
                    else None
                )

                outcome = TurnOutcome(
                    stop_reason=(
                        "no_tool_calls"
                        if step_outcome.stop_reason == "tool_call_repeat"
                        else step_outcome.stop_reason
                    ),
                    final_message=final_message,
                    step_count=step_no,
                )
                # Turn boundary: the provider is idle now, so this is the only
                # safe point to launch the bulk background summarization.
                with suppress(Exception):
                    self._maybe_start_async_compaction()
                return outcome

            # Inject targeted recovery directives / blocker
            # reports at a clean step boundary (assistant tool-call + tool
            # result messages are already paired in the context).
            if step_outcome is None:
                await self._maybe_inject_failure_recovery()
                await self._maybe_inject_convergence_nudges()

            # Consume any pending steers between steps before next iteration.
            await self._consume_pending_steers()

    def _cache_depth_floor(
        self, history_len: int, *, current_tokens: int | None = None
    ) -> int | None:
        """Compute the pruner's cache-depth floor for a history of *history_len*.

        cache-03: protects the whole provider-cached head from a single prune
        pass. Uses ``loop_control.prune_min_cache_prefix_depth`` when set
        (``0`` disables the floor); otherwise derives a dynamic floor. Once
        context tokens exceed ``prune_soft_token_threshold`` (soft pruning is
        active), the floor drops to ``prune_stable_prefix_messages`` so the
        middle band between the stable prefix and the protected recent tail
        can actually be pruned on long large-window histories. Below the soft
        threshold it protects everything except the recent tail band — the
        last ``prune_recent_messages_protected`` turns plus 8 messages, which
        the provider re-computes for the next request regardless.
        """
        config_floor = self._loop_control.prune_min_cache_prefix_depth
        if config_floor is not None:
            return config_floor if config_floor > 0 else None
        soft_thresh = getattr(self._loop_control, "prune_soft_token_threshold", 0) or 0
        tokens = (
            current_tokens
            if current_tokens is not None
            else getattr(self._context, "token_count_with_pending", 0)
        )
        if (
            soft_thresh > 0
            and isinstance(tokens, (int, float))
            and tokens > soft_thresh
        ):
            return min(
                history_len,
                int(getattr(self._loop_control, "prune_stable_prefix_messages", 4) or 0),
            )
        tail_band = self._loop_control.prune_recent_messages_protected + 8
        return max(0, history_len - tail_band)

    async def _step(
        self, _overflow_state: OverflowRecoveryState | None = None
    ) -> StepOutcome | None:
        """Run a single step and return a stop outcome, or None to continue.

        This is the implementation of the *Step Execution* phase of
        ``_agent_loop``. (The ``2e.*`` sub-lifecycle numbering below is this
        method's own internal labeling, kept stable for cross-referencing.)

        Args:
            _overflow_state: Per-step overflow retry budget shared across the
                re-entrant ``_step`` calls made by the context-overflow recovery
                loop. ``None`` (the ``_agent_loop`` call site)
                creates a fresh budget for this top-level step; the overflow
                branch re-enters with the same instance so the budget is
                consumed across re-entries instead of being reset.

        Sub-lifecycle (2e.x):
            2e.1. Notification delivery  - push pending notifications (root only).
            2e.2. Auto-retrieval        - append retrieved-memory reminders.
            2e.3. History normalization  - merge adjacent user messages.
            2e.4. LLM call with retry    - kosong.step + tenacity retry + recovery.
               2e.4.1. Toolset begin_step- reset per-step dedup state.
               2e.4.2. kosong.step       - actual LLM call (may be interrupted).
            2e.5. Usage & status update  - track tokens, emit StatusUpdate.
            2e.6. Tool execution         - wait for all tool results.
            2e.7. Context growth         - append assistant + tool messages.
            2e.8. Outcome resolution     - rejection / D-Mail / stop / continue.
        """
        # already checked in `run`
        assert self._runtime.llm is not None
        chat_provider = self._apply_adaptive_reasoning(
            self._runtime.llm.chat_provider
        )

        # Overflow retry budget for this top-level step. A fresh state
        # is created per top-level invocation (reset on each step begin);
        # re-entrant overflow calls share the same state via
        # ``_overflow_state`` so the budget is bounded across re-entries.
        overflow_state = _overflow_state or OverflowRecoveryState(
            self._loop_control.context_overflow_retries
        )

        # ═══════════════════════════════════════════════════════════════════════
        # 2e.1. NOTIFICATION DELIVERY (root role only)
        # ═══════════════════════════════════════════════════════════════════════
        # Read-only sessions (e.g. plan-mode TodoMaker) should not receive
        # actionable notifications; the planner's sole input is the planning
        # requirement, and pending notifications look like extra user requests.
        if (
            self.is_root
            and not self._runtime.read_only
            and self._loop_control.llm_notifications_enabled
        ):

            async def _append_notification(view: NotificationView) -> None:
                await self._context.append_message(build_notification_message(view, self._runtime))
                # --- Notification hook ---
                from kimi_cli.hooks import events

                self._hook_engine.fire_and_forget_trigger(
                        "Notification",
                        matcher_value=view.event.type,
                        input_data=events.notification(
                            session_id=self._runtime.session.id,
                            cwd=str(self._runtime.session.work_dir),
                            sink="llm",
                            notification_type=view.event.type,
                            title=view.event.title,
                            body=view.event.body,
                            severity=view.event.severity,
                        ),
                )

            await self._runtime.notifications.deliver_pending(
                "llm",
                limit=4,
                before_claim=self._runtime.background_tasks.reconcile,
                on_notification=_append_notification,
            )

        # ═══════════════════════════════════════════════════════════════════════
        # 2e.2. STRIP STALE SYSTEM REMINDERS
        # ═══════════════════════════════════════════════════════════════════════
        # Reminders (verification gate, side questions) are ephemeral: one fresh
        # copy per step, never accumulated. Build the LLM-visible list from a
        # copy so stored history/index/pending token estimates stay consistent.
        # A user may supply a literal reminder tag as the entire request.
        # Only strip stale messages, never the actual current input.
        history_for_llm = [
            message
            for message in self._context.history
            if message is self._current_turn_user_message or not is_system_reminder_message(message)
        ]
        history_was_pruned = False

        # ═══════════════════════════════════════════════════════════════════════
        # 2e.3. CONTEXT PRUNING (smart history removal, Layer 1)
        # ═══════════════════════════════════════════════════════════════════════
        # Run pruner on the LLM-visible history (non-destructive; storage intact).
        # Tier A drops consumed ephemera; Tier B (if enabled) elides stale content.
        if self._loop_control.context_pruning_enabled and (
            self.is_root or self._loop_control.prune_subagents
        ):
            llm = self._runtime.llm
            max_context = llm.max_context_size if llm else 128_000
            model_name = llm.chat_provider.model_name if llm else None
            prune_context_usage = (
                self._context.token_count_with_pending / max_context
                if llm and max_context > 0
                else self.status.context_usage
            )
            apply_sticky = getattr(self._pruner, "apply_sticky_elisions", None)
            if callable(apply_sticky):
                history_for_llm = apply_sticky(
                    history_for_llm,
                    protected_refs=self._recently_restored_refs or None,
                )
            prune_result = self._pruner.prune(
                history_for_llm,
                current_step=self._global_step_no,
                context_usage=prune_context_usage,
                max_context_size=max_context,
                model=model_name,
                current_turn_index=self._current_turn_index_for(history_for_llm),
                min_cache_prefix_depth=self._cache_depth_floor(
                    len(history_for_llm),
                    current_tokens=self._context.token_count_with_pending,
                ),
                protected_refs=self._recently_restored_refs or None,
            )
            if prune_result.earliest_removed_index is not None:
                history_was_pruned = True
                with suppress(Exception):
                    self._record_prune_stats(
                        dropped=max(0, len(history_for_llm) - len(prune_result.messages)),
                        elided=len(prune_result.elided),
                        freed_tokens=int(prune_result.freed_tokens or 0),
                    )
                self._clear_context_caches()
                cache_loss = count_message_tokens(
                    history_for_llm[prune_result.earliest_removed_index :],
                    model=model_name,
                )
                logger.info(
                    "Context pruner freed {freed} tokens, earliest_removed_index={idx}, "
                    "estimated_cache_loss={cache_loss} tokens, Tier B count={tier_b}",
                    freed=prune_result.freed_tokens,
                    idx=prune_result.earliest_removed_index,
                    cache_loss=cache_loss,
                    tier_b=len(prune_result.elided),
                )
                # Feed Tier B elided records into HistoryIndex with deduplication & prune_ref
                if prune_result.elided:
                    indexed_count = self._history_index.index_elided(prune_result.elided)
                    if indexed_count > 0:
                        self._history_index.save()
                history_for_llm = prune_result.messages

        # ═══════════════════════════════════════════════════════════════════════
        # 2e.4. HISTORY NORMALIZATION
        # ═══════════════════════════════════════════════════════════════════════
        effective_history = normalize_history(history_for_llm)

        # Inject any pending mid-window prefix-change notices at the tail so the
        # KV-cached prefix stays byte-stable while the model sees tool/skill updates.
        pending_prefix_notice = (
            self._prefix_freeze.render_window_notices()
            if self._loop_control.prefix_change_notices_enabled
            else None
        )
        prefix_notice_tokens = 0
        if pending_prefix_notice:
            effective_history = [
                *effective_history,
                Message(role="user", content=[TextPart(text=pending_prefix_notice)]),
            ]
            prefix_notice_tokens = count_tokens(
                pending_prefix_notice, model=self.model_name
            )

        # ═══════════════════════════════════════════════════════════════════════
        # 2e.4.0. PROVIDER-SAFETY: NEVER END THE REQUEST ON A MODEL TURN
        # ═══════════════════════════════════════════════════════════════════════
        # Every in-turn continuation is supposed to append a *real* user
        # message before the next step (see ``_make_loop_recovery_prompt`` and
        # ``_make_verification_gate_prompt``). If one is ever lost — a stripped
        # ``<system-reminder>``, a future gate, an interrupted injection — the
        # request would end on the assistant turn, which strict backends reject
        # outright (Gemini: "Requests ending with a model turn are not
        # supported."). Repair it here, at the single funnel every request goes
        # through, so no caller can turn a lost nudge into a hard provider 400.
        effective_history = await self._repair_model_tail(effective_history)
        if (
            effective_history
            and effective_history[-1].role == "assistant"
            and not effective_history[-1].tool_calls
        ):
            # No pending input. Keep the provider's answer instead of sending an
            # invalid model-ending history or inventing a follow-up request.
            return StepOutcome(stop_reason="no_tool_calls", assistant_message=effective_history[-1])

        # ═══════════════════════════════════════════════════════════════════════
        # 2e.4. LLM CALL WITH RETRY
        # ═══════════════════════════════════════════════════════════════════════
        step_attempt = 0
        check_inputs = None
        if (state := getattr(self, "_working_state_store", None)) is not None:
            with suppress(Exception):
                check_inputs = state.edit_revision, state.file_versions()
        # Per-step provider clone: retry escalation mutates this clone only,
        # never the shared runtime provider (subagents/background compaction).
        step_chat_provider = chat_provider

        async def _run_step_once() -> StepResult:
            """Single LLM invocation (wrapped by retry + connection recovery)."""
            nonlocal step_attempt, effective_history, step_chat_provider, history_was_pruned
            step_attempt += 1
            # ── 2e.4.1. Toolset begin_step ────────────────────────────────────
            if isinstance(self._agent.toolset, KimiToolset):
                self._agent.toolset.begin_step(self._last_tool_calls)
            # ── 2e.4.2. kosong.step ───────────────────────────────────────────
            with suppress(Exception):
                await self._ensure_repomem_session_snapshot()
            live_system_prompt = self._build_live_system_prompt()
            live_tools = (
                self._agent.toolset.sorted_tools
                if isinstance(self._agent.toolset, KimiToolset)
                else list(self._agent.toolset.tools)
            )
            system_prompt, frozen_tools = self._prefix_freeze.get_frozen(
                live_system_prompt,
                live_tools,
            )
            step_toolset: Any = (
                _FrozenToolsetView(self._agent.toolset, frozen_tools)
                if self._prefix_freeze.enabled
                else self._agent.toolset
            )
            self._drain_mcp_discoveries()
            input_tokens = self._estimate_request_input_tokens(
                effective_history,
                system_prompt,
                frozen_tools,
                extra_pending_tokens=prefix_notice_tokens,
                pruned_view=history_was_pruned,
            )
            llm = self._runtime.llm
            if llm is not None and llm.max_context_size > 0:
                raw_cap = self._effective_max_output_tokens(step_chat_provider)
                if raw_cap != 0:
                    budget = request_output_budget(
                        llm.max_context_size,
                        input_tokens,
                        max_tokens=raw_cap,
                    )
                    if budget is None:
                        # The input alone no longer fits the window (with the
                        # estimation margin).  Never send an unclamped request:
                        # shrink the stored history deterministically first.
                        logger.warning(
                            "Request input ({tokens} tokens) does not fit the "
                            "{window}-token window before step {step}; "
                            "deterministically shrinking history",
                            tokens=input_tokens,
                            window=llm.max_context_size,
                            step=self._current_step_no,
                        )
                        shrunk = await self._force_shrink_context(
                            reason="request-window-exhausted"
                        )
                        if shrunk:
                            history_was_pruned = False
                            effective_history = normalize_history(
                                list(self._context.history)
                            )
                            if pending_prefix_notice:
                                effective_history = [
                                    *effective_history,
                                    Message(
                                        role="user",
                                        content=[
                                            TextPart(text=pending_prefix_notice)
                                        ],
                                    ),
                                ]
                            effective_history = await self._repair_model_tail(
                                effective_history
                            )
                            if effective_history and effective_history[-1].role == "assistant":
                                raise ContextWindowExhausted(
                                    "Context reduction left no pending user input or tool result"
                                )
                            input_tokens = self._estimate_request_input_tokens(
                                effective_history,
                                system_prompt,
                                frozen_tools,
                                extra_pending_tokens=prefix_notice_tokens,
                                pruned_view=False,
                            )
                        budget = request_output_budget(
                            llm.max_context_size,
                            input_tokens,
                            max_tokens=raw_cap,
                        )
                        if budget is None:
                            raise ContextWindowExhausted(
                                "request input ("
                                f"{input_tokens} tokens) still exceeds the "
                                f"{llm.max_context_size}-token window after "
                                "deterministic shrinking; refusing to send an "
                                "unclamped request"
                            )
            request_provider = self._clamp_provider_for_request(
                step_chat_provider, input_tokens
            )
            self._llm_request_recorder.record(
                request_provider,
                system_prompt,
                frozen_tools,
                effective_history,
                kind="loop",
                turn_step=self._current_step_no,
                attempt=step_attempt,
            )
            # run an LLM step (may be interrupted)
            #
            # Wrap the provider so empty content blocks (empty
            # reasoning/text/tool-call-arg deltas some backends interleave
            # mid-stream — see _is_empty_content_block) are filtered out of
            # the stream *before* kosong.generate merges it. This fixes both
            # the spurious [Think] print spam and — critically — tool-call
            # argument truncation/dropping (arguments arriving as "{" then
            # cut off, yielding invalid/empty tool args).
            filtered_provider = _EmptyPartFilteredChatProvider(request_provider)
            # Reset per attempt: the first visible reasoning chunk of this
            # response announces ``ReasoningBegin`` on the wire *before* its
            # ``ThinkPart``. ``ThinkPart`` is mergeable, so a UI consuming
            # ``merge_wire_messages=True`` (subagent, supervisor worker, ...)
            # only receives the merged block once reasoning has finished;
            # ``ReasoningBegin`` is not mergeable and reaches the UI at once,
            # letting it open the ``thinking...`` indicator live.
            reasoning_started = False

            def _send_message_part(part: StreamedMessagePart) -> None:
                nonlocal reasoning_started
                if not reasoning_started and isinstance(part, ThinkPart) and part.think:
                    reasoning_started = True
                    wire_send(ReasoningBegin())
                wire_send(part)

            # Interactive requests hold the gate: any in-flight background
            # compaction is cancelled here, before the request is issued, so it
            # can never occupy the provider slot this turn needs.
            attempt_t0 = time.monotonic()
            try:
                async with self._request_gate.foreground():
                    # This is the instant the request goes out (``kosong.step`` ->
                    # ``kosong.generate`` stamps its own ``request_at`` a few
                    # microseconds later). Recorded here — inside the gate, per
                    # attempt — because the collapsed reasoning display measures a
                    # block's tokens/second from the *request*, so that the
                    # provider's prefill (time-to-first-token) is part of the rate
                    # instead of being silently dropped. See
                    # ``last_request_started_at``.
                    self._request_started_at = time.monotonic()
                    return await kosong.step(
                        filtered_provider,
                        system_prompt,
                        step_toolset,
                        effective_history,
                        on_message_part=_make_empty_part_filtering_callback(_send_message_part),
                        on_tool_result=wire_send,
                    )
            except BaseException as exc:
                # Record failed / cancelled / loop-stopped attempts so every
                # provider call is visible in the task ledger.
                if isinstance(exc, asyncio.CancelledError):
                    attempt_status, attempt_error_type = "cancelled", "CancelledError"
                elif isinstance(exc, LoopDetectedError):
                    attempt_status, attempt_error_type = "loop_stopped", "LoopDetectedError"
                else:
                    attempt_status, attempt_error_type = "failed", type(exc).__name__
                self._record_usage(
                    filtered_provider.reported_usage,
                    call_kind=self._ledger_call_kind(step_attempt),
                    elapsed_s=time.monotonic() - attempt_t0,
                    step_no=getattr(self, "_current_step_no", None),
                    attempt=step_attempt,
                    status=attempt_status,
                    error_type=attempt_error_type,
                    success=False,
                )
                raise

        max_attempts = self._loop_control.max_retries_per_step

        def _before_step_retry_sleep(retry_state: RetryCallState) -> None:
            nonlocal step_chat_provider
            self._retry_log("step", retry_state)
            self._emit_step_retry(retry_state, max_attempts=max_attempts)
            # When retrying a think-only response (token budget exhaustion during reasoning),
            # increase max_tokens progressively so the model has room to emit text after
            # completing its reasoning chain.  The increase is applied to this
            # step's provider clone only, bounded by the model's max output and
            # the window, and restored automatically when the step ends.
            if retry_state.outcome and retry_state.outcome.exception():
                exc = retry_state.outcome.exception()
                if isinstance(exc, APIEmptyResponseError):
                    current = self._effective_max_output_tokens(step_chat_provider)
                    if current is None or current <= 0:
                        current = 8192
                    ceiling = self._think_retry_output_ceiling()
                    new_max = int(current * 1.5)
                    if ceiling is not None:
                        new_max = min(new_max, ceiling)
                    if new_max <= current:
                        logger.info(
                            "Think-only response (attempt {attempt}), output budget "
                            "already at ceiling ({current}); not escalating",
                            attempt=retry_state.attempt_number,
                            current=current,
                        )
                    else:
                        raised = with_raised_output_budget(step_chat_provider, new_max)
                        if raised is not step_chat_provider:
                            step_chat_provider = raised
                            logger.info(
                                "Think-only response (attempt {attempt}), increasing "
                                "output budget from {old} to {new} for retry",
                                attempt=retry_state.attempt_number,
                                old=current,
                                new=new_max,
                            )

        @tenacity.retry(
            retry=retry_if_exception(self._is_retryable_error),
            before_sleep=_before_step_retry_sleep,
            wait=_RETRY_WAIT,
            stop=stop_after_attempt(max_attempts),
            reraise=True,
        )
        async def _kosong_step_with_retry() -> StepResult:
            return await self._run_with_connection_recovery(
                "step",
                _run_step_once,
                chat_provider=chat_provider,
            )

        t0 = time.monotonic()
        try:
            result = await _kosong_step_with_retry()
            # The step made progress — reset the overflow retry budget.
            # A fresh state is created per top-level ``_step`` anyway, so this is
            # belt-and-suspenders mirroring DSH resetting on agent/status idle
            # and assistant/message.
            overflow_state.reset()
        except APIEmptyResponseError:
            # All retries exhausted — the model keeps producing only thinking
            # content (output token budget exhausted during reasoning).
            # Stop the turn instead of looping infinitely.
            logger.warning(
                "All retries exhausted for think-only response at step {step_no}, "
                "stopping turn",
                step_no=self._current_step_no,
            )
            wire_send(TextPart(
                text="\n(The model produced only thinking content without a response. Stopping this turn.)\n"
            ))
            return StepOutcome(
                stop_reason="no_tool_calls",
                assistant_message=Message(role="assistant", content=[]),
            )
        except Exception as e:
            # All retries exhausted for persistent API errors.
            #
            # Only transient failures reach the recovery path below:
            # ``APIStatusError`` / ``APIConnectionError`` / ``APITimeoutError``
            # (the historical set) plus anything whose payload says "rate
            # limited" — a throttling response delivered as an in-stream SSE
            # error event, with a non-429 status, or leaked by the SDK as a
            # plain ``ChatProviderError``.  Every deterministic failure
            # (invalid request, missing API key, loop-detected, cancellation,
            # ...) re-sending cannot fix, so it keeps propagating as before.
            transient = isinstance(e, (APIStatusError, APIConnectionError, APITimeoutError))
            if not transient and not is_rate_limit_error(e) and not is_context_overflow_error(e):
                raise
            # Context-overflow recovery loop (DSH port). A
            # provider-confirmed context-window-exceeded error force-compacts the
            # context and retries the step instead of immediately interrupting
            # the session. ``overflow_state`` (shared across the re-entrant
            # ``_step`` calls below) bounds the re-entries to
            # ``context_overflow_retries`` per top-level step, so the loop
            # cannot recurse unboundedly (``max_steps_per_turn`` is an
            # additional outer guard).
            #
            # NOTE: the forced compaction bypasses ``should_auto_compact``
            # entirely — ``compact_context`` is called directly — so
            # ``context_overflow_force_threshold`` is effectively always True in
            # this branch (its plan default). The flag is kept in config as the
            # documented DSH "force one useful balanced reduction" switch; when
            # it is False this branch still force-compacts (otherwise the
            # recovery loop would be useless).
            if (
                is_context_overflow_error(e)
                and self._loop_control.context_overflow_retries > 0
                and overflow_state.can_retry()
            ):
                logger.warning(
                    "Context window exceeded at step {step}; force-compacting and retrying",
                    step=self._current_step_no,
                )
                try:
                    await self.compact_context(
                        manual=False,
                        mode=CompactMode.AGGRESSIVE,
                        options=CompactionOptions(
                            preserve_depth_override=(
                                self._loop_control.context_overflow_preserve_depth
                            ),
                        ),
                        trigger_override="overflow",
                    )
                except Exception as compact_err:
                    logger.error(
                        "Overflow compaction failed: {err}; trying deterministic history shrink",
                        err=compact_err,
                    )
                    shrunk = False
                    with suppress(Exception):
                        shrunk = await self._force_shrink_context(
                            reason="overflow-recovery-compaction-failed"
                        )
                    if shrunk:
                        overflow_state.consumed()
                        return await self._step(_overflow_state=overflow_state)
                    overflow_reason = (
                        f"Step {self._current_step_no}: {type(e).__name__}"
                        + (
                            f" (status={e.status_code})"
                            if isinstance(e, APIStatusError)
                            else ""
                        )
                        + " — context overflow recovery compaction failed, "
                        "restarting session"
                    )
                    # Debug snapshot: full session state, so the failed
                    # overflow recovery can be diagnosed offline.
                    record_session_error(
                        phase=PHASE_OVERFLOW_RECOVERY_FAILED,
                        error=e,
                        reason=overflow_reason,
                        soul=self,
                        secondary_errors={"overflow_compaction": compact_err},
                        extra={
                            "step_no": self._current_step_no,
                            "context_overflow_retries_config": (
                                self._loop_control.context_overflow_retries
                            ),
                            "context_overflow_retries_remaining": overflow_state.remaining,
                        },
                    )
                    raise SessionRestartRequired(
                        overflow_reason,
                        original_error=e,
                    ) from e
                overflow_state.consumed()
                # Re-run the same step on the compacted context, sharing the
                # retry budget so the recovery loop stays bounded.
                return await self._step(_overflow_state=overflow_state)
            # Existing generic handling: interrupt the session and restart with
            # the same user input.
            recovery_exhausted = getattr(e, "_kimi_recovery_exhausted", False)
            rate_limited = is_rate_limit_error(e)
            restart_reason = (
                f"Step {self._current_step_no}: {type(e).__name__}"
                + (f" (status={e.status_code})" if isinstance(e, APIStatusError) else "")
                + (" [rate limited]" if rate_limited else "")
                + (" [connection recovery exhausted]" if recovery_exhausted else "")
                + " — retries exhausted, restarting session"
            )
            # Debug snapshot: the chat provider exhausted every retry for a
            # remote connection error; record the comprehensive session state
            # so the failure can be diagnosed from <work dir>/.kimix_cache.
            record_session_error(
                phase=PHASE_STEP_RETRIES_EXHAUSTED,
                error=e,
                reason=restart_reason,
                soul=self,
                extra={
                    "step_no": self._current_step_no,
                    "step_attempt": step_attempt,
                    "max_retries_per_step": max_attempts,
                    "rate_limited": rate_limited,
                    "connection_recovery_exhausted": recovery_exhausted,
                    "context_overflow_retries_remaining": overflow_state.remaining,
                    "history_length_for_llm": len(effective_history),
                    "history_length_full": len(self._context.history),
                },
            )
            raise SessionRestartRequired(restart_reason, original_error=e) from e

        # ═══════════════════════════════════════════════════════════════════════
        # 2e.5. USAGE & STATUS UPDATE
        # ═══════════════════════════════════════════════════════════════════════
        llm_elapsed = time.monotonic() - t0
        usage = result.usage
        throughput = _stream_throughput(result)
        recorded_to_api = False
        # Include calls without usage in the reporting coverage denominator.
        self._record_usage(
            usage,
            call_kind=self._ledger_call_kind(step_attempt),
            elapsed_s=llm_elapsed,
            step_no=getattr(self, "_current_step_no", None),
            attempt=step_attempt,
            message_id=result.id,
        )
        if usage is not None:
            recorded_to_api = self._record_api_key_usage(
                usage,
                stream_seconds=throughput.stream_seconds,
                tokens_per_second=throughput.tokens_per_second,
                message_id=result.id,
            )
        logger.info(
            "LLM step completed in {elapsed:.1f}s (input={input_tokens}, output={output_tokens}, "
            "stream={stream}s, ttft={ttft}s, tps={tps})",
            elapsed=llm_elapsed,
            input_tokens=usage.input if usage else "?",
            output_tokens=usage.output if usage else "?",
            stream=f"{throughput.stream_seconds:.2f}" if throughput.stream_seconds else "?",
            ttft=f"{throughput.time_to_first_token:.2f}"
            if throughput.time_to_first_token is not None
            else "?",
            tps=f"{throughput.tokens_per_second:.1f}" if throughput.tokens_per_second else "?",
        )
        budget_fields: dict[str, Any] = {}
        if usage is not None:
            try:
                ledger_totals = self._token_ledger.totals()
                budget_status = self._budget_guard.compute_status(ledger_totals)
                budget_fields = {
                    "budget_tokens_used": budget_status.tokens_used,
                    "budget_tokens_limit": self._loop_control.task_token_budget,
                }
            except Exception:
                budget_fields = {}
        status_update = StatusUpdate(
            token_usage=usage,
            message_id=result.id,
            stream_seconds=throughput.stream_seconds,
            tokens_per_second=throughput.tokens_per_second,
            time_to_first_token=throughput.time_to_first_token,
            usage_recorded=True if recorded_to_api else None,
            **budget_fields,
        )
        if usage is not None:
            # mark the token count for the context before the step
            await self._context.update_token_count(usage.input)
            # Provider usage now includes the system prompt + tool schemas that
            # were actually sent; use their overhead as the baseline for future
            # delta accounting.
            pending_overhead = getattr(
                self, "_pending_request_overhead_tokens", None
            )
            if pending_overhead is not None:
                self._last_request_overhead_tokens = pending_overhead
            snap = self.status
            status_update.context_usage = snap.context_usage
            status_update.context_tokens = snap.context_tokens
            status_update.max_context_tokens = snap.max_context_tokens
        wire_send(status_update)

        # ═══════════════════════════════════════════════════════════════════════
        # 2e.6. TOOL EXECUTION
        # ═══════════════════════════════════════════════════════════════════════
        # wait for all tool results (may be interrupted)
        results = await result.tool_results()
        logger.debug("Got tool results: {results}", results=results)
        # Update dedup tracking for the next step
        if isinstance(self._agent.toolset, KimiToolset):
            self._last_tool_calls = self._agent.toolset.end_step()
            # Reasoning-aware loop state: record this step's real outcomes.
            # Observable progress (a non-error result or a changed error
            # signature) with reasoning resets the no-thinking repeat ladders;
            # an identical failing signature is NEVER reset by a reasoning
            # block (targeted warning at 3, force-stop at 5). Runs after tool
            # execution and before context growth so a warning can be attached
            # to the failing tool result messages.
            self._agent.toolset.record_step_outcomes(
                results,
                has_reasoning=_message_has_reasoning(result.message),
            )

        # Convergence gate: flag verification that repeats a clean pass with no
        # edit in between.  The gate appends its `[converged]` directive to the
        # redundant tool result (the model reads it on the NEXT step); when the
        # redundant budget is spent the directive wording escalates to "stop all
        # tool calls and return a text-only summary".
        #
        # NEVER end the turn from here: the assistant message of this step
        # carries ONLY the tool call — the provider never signaled completion
        # and there is no text block.  Returning a `no_tool_calls` StepOutcome
        # here made the session quit immediately after the tool result (a bare
        # "✓ bash" followed by "Finished, context usage: ..." with no answer)
        # even though the model had not claimed to quit.  Such premature
        # termination is a bug and must not be reintroduced: a turn may only
        # end on a model response that itself contains no tool calls.
        self._observe_convergence(results, result.message)

        # ═══════════════════════════════════════════════════════════════════════
        # 2e.7. CONTEXT GROWTH
        # ═══════════════════════════════════════════════════════════════════════
        # Shield the context manipulation from interruption — and on the
        # steer-interrupt path, still wait for the shielded growth to finish
        # before propagating the cancellation.  Otherwise the agent loop's
        # ``_consume_pending_steers`` can inject its user message between the
        # assistant message and its tool-result messages, persisting a
        # ``assistant(tool_calls) -> user -> tool`` ordering that strict
        # backends reject with a 400 on the next request.
        grow_task = asyncio.ensure_future(self._grow_context(result, results))
        try:
            await asyncio.shield(grow_task)
        except asyncio.CancelledError:
            # grow_task is shielded, so it is still running; let it finish
            # appending the assistant + tool messages before the cancellation
            # path consumes steers, but never hang indefinitely.
            try:
                await asyncio.wait_for(asyncio.shield(grow_task), timeout=5.0)
            except TimeoutError:
                logger.warning("Context growth did not finish promptly after cancel")
            raise

        # ── 2e.7.6 Adaptive failure observation ──────────────
        # Classify failing execution/verification results and feed the per-turn
        # retry policy; the actual recovery message is injected at the clean
        # step boundary in ``_agent_loop`` (never splitting a tool pair).
        self._observe_step_failures(results, result.message)
        # Deterministic structured working-state updates (changed
        # files, verification checks, blockers) from this step's tool results.
        self._observe_working_state(results, result.message, check_inputs=check_inputs)

        # ── 2e.7.5 Reasoning-aware loop counting ─────────────────────────────
        # Handled by ``record_step_outcomes`` above (before context growth):
        # a reasoning block only resets the ordinary repeat ladders when the
        # step made observable progress, and never resets the identical-failure
        # ladder. This must run BEFORE the outcome-resolution checks (2e.8)
        # consult ``force_stop_turn`` (it does — the call is earlier in _step).

        # ═══════════════════════════════════════════════════════════════════════
        # 2e.8. OUTCOME RESOLUTION
        # ═══════════════════════════════════════════════════════════════════════
        rejected_errors = [
            result.return_value
            for result in results
            if isinstance(result.return_value, ToolRejectedError)
        ]
        if rejected_errors and not any(e.has_feedback for e in rejected_errors) and self.is_root:
            # Pure rejection (no user feedback) — stop the turn.
            # Subagents skip this so the LLM can see the rejection and try
            # an alternative approach instead of terminating immediately.
            return StepOutcome(stop_reason="tool_rejected", assistant_message=result.message)

        toolset = self._agent.toolset
        if (
            isinstance(toolset, KimiToolset)
            and toolset.force_stop_turn
            and toolset.force_stop_reason
            in (
                "adjacent-repeat",
                "cycle-repeat",
                "different-args-overuse",
                "identical-failure",
            )
        ):
            # The toolset force-stops on one of its three repeat ladders: the
            # same call repeated back to back (20), one exact call reappearing
            # inside a short cycle (6), or one tool called with too many
            # distinct arguments (70).  A non-empty thinking block between calls
            # already reset the detectors above (2e.7.5), so nothing else can
            # end the turn here.
            return StepOutcome(stop_reason="tool_call_repeat", assistant_message=result.message)

        if result.tool_calls:
            # Any step that issued tool calls continues the loop.  Only a
            # text-only model response below may end the turn (the convergence
            # gate's force-stop flag is deliberately NOT consulted here — see
            # the note in 2e.6).
            return None
        return StepOutcome(stop_reason="no_tool_calls", assistant_message=result.message)

    async def _repair_model_tail(self, history: list[Message]) -> list[Message]:
        """Repair a lost follow-up only when verification was requested.

        Strict providers reject a request whose last message is a model turn
        (Gemini: ``Requests ending with a model turn are not supported.``).
        In-turn continuations are supposed to append a real user message first;
        this guard catches a lost one instead of surfacing a hard 400.

        The continuation is appended to the session context as well, so the
        persisted conversation matches exactly what the model was sent.
        """
        if not history:
            return history
        last = history[-1]
        if last.role != "assistant" or not verification_enabled(
            self._loop_control.verification_gate_enabled
        ):
            return history
        if last.tool_calls:
            # An assistant turn carrying tool calls is completed by its tool
            # result messages; appending a user message here would split the
            # pair instead of repairing anything.
            logger.warning(
                "Request history ends on an assistant tool-call message without "
                "tool results; leaving the pairing untouched"
            )
            return history
        logger.warning(
            "Request history ends on an assistant turn; appending a continuation "
            "user message so strict providers accept the request"
        )
        continuation = Message(role="user", content=[TextPart(text=_MODEL_TAIL_CONTINUATION)])
        await self._context.append_message(continuation)
        return [*history, continuation]

    async def _grow_context(self, result: StepResult, tool_results: list[ToolResult]):
        logger.debug("Growing context with result: {result}", result=result)

        assert self._runtime.llm is not None
        tool_messages = [tool_result_to_message(tr) for tr in tool_results]
        for tm in tool_messages:
            if missing_caps := check_message(tm, self._runtime.llm.capabilities):
                logger.warning(
                    "Tool result message requires unsupported capabilities: {caps}",
                    caps=missing_caps,
                )
                raise LLMNotSupported(self._runtime.llm, list(missing_caps))

        await self._context.append_message(result.message)
        if result.usage is not None:
            await self._context.update_token_count(result.usage.total)

        logger.debug(
            "Appending tool messages to context: {tool_messages}", tool_messages=tool_messages
        )
        await self._context.append_message(tool_messages)
        # token count of tool results are not available yet

    async def compact_context(self, *args: Any, **kwargs: Any) -> None:
        """Serialize foreground compactions; manual concurrency is classified busy."""
        if getattr(self, "_compaction_in_progress", False):
            if kwargs.get("manual", False):
                raise ManualCompactionError("busy")
            logger.info("Compaction already in progress; skipping concurrent non-manual request")
            return
        self._compaction_in_progress = True
        try:
            await self._compact_context_impl(*args, **kwargs)
        finally:
            self._compaction_in_progress = False

    async def _compact_context_impl(
        self,
        *,
        manual: bool = False,
        custom_instruction: str = "",
        avoid_cascade: bool = False,
        mode: CompactMode = CompactMode.BALANCED,
        options: CompactionOptions | None = None,
        trigger_override: Literal["auto", "manual", "overflow"] | None = None,
    ) -> None:
        """
        Compact the context.

        Args:
            manual: Whether the compaction was explicitly requested by the user
                (e.g. via the ``/compact`` slash command). When ``False``, the
                compaction is treated as auto-triggered by the system.
            custom_instruction: Optional user instruction to guide compaction focus.
            avoid_cascade: When ``True``, always use the structured ``COMPACT``
                prompt instead of the cascade prompt, regardless of compaction depth.
            mode: High-level compaction style / emphasis. Does not change preserve
                depth or adaptive preserve behavior.
            options: Base ``CompactionOptions`` for this compaction. When provided
                it is used as the base (e.g. the overflow recovery branch passes
                ``preserve_depth_override``); ``todos_max_items`` is filled from
                loop control when not set.
            trigger_override: Explicit wire/ledger trigger. When set, it wins over
                the derived ``manual``/``auto`` classification (the overflow
                recovery branch passes ``"overflow"``).

        Raises:
            LLMNotSet: When the LLM is not set.
            ChatProviderError: When the chat provider returns an error.
            ManualCompactionError: For manual compactions, classified failures
                (``changed``) raised by the stability check. A summary that is
                not smaller than the compacted region is not a failure: the
                compaction degrades to a no-op (see
                :meth:`SimpleCompaction.compact`).
        """

        chat_provider = self._runtime.llm.chat_provider if self._runtime.llm is not None else None
        if manual or trigger_override is not None:
            # A user-requested or overflow-forced compaction is a different
            # mechanism, not a retry: re-arm the automatic path.
            self._reset_compaction_progress()

        # The wire/ledger trigger. ``trigger_override`` (used by the
        # overflow recovery branch) wins; otherwise derive from ``manual``.
        trigger: Literal["auto", "manual", "overflow"] = (
            trigger_override if trigger_override is not None else ("manual" if manual else "auto")
        )
        # Cancel any in-flight background compaction before sync compaction runs.
        async_compaction = getattr(self, "_async_compaction", None)
        if async_compaction is not None:
            async_compaction.reset_watermark()

        # Merge the caller's options (overflow passes
        # ``preserve_depth_override``) with the direct keyword arguments and
        # session defaults so ``avoid_cascade`` / ``mode`` are never dropped.
        base_options = options if options is not None else CompactionOptions()
        effective_mode = (
            mode
            if options is None
            or (base_options.mode == CompactMode.BALANCED and mode != CompactMode.BALANCED)
            else base_options.mode
        )
        max_ctx_for_cap = self._runtime.llm.max_context_size if self._runtime.llm else 128_000
        compaction_options = CompactionOptions(
            avoid_cascade=base_options.avoid_cascade or avoid_cascade,
            mode=effective_mode,
            todos_max_items=(
                base_options.todos_max_items
                if base_options.todos_max_items is not None
                else self._loop_control.todo_compact_injection_max_items
            ),
            preserve_depth_override=base_options.preserve_depth_override,
            max_summary_tokens=(
                base_options.max_summary_tokens
                if base_options.max_summary_tokens is not None
                else compute_summary_token_cap(
                    max_ctx_for_cap,
                    hard_cap=self._loop_control.compaction_max_summary_tokens,
                )
            ),
        )

        async def _run_compaction_once() -> CompactionResult:
            if self._runtime.llm is None:
                raise LLMNotSet()
            await self._ensure_recorder_restored()
            # KV-cache-aligned summarization input — replay the real
            # system prompt + tools so the provider's cacheable prefix stays
            # aligned. Only for KimiToolset souls; other toolsets (e.g.
            # ``EmptyToolset``/``SimpleToolset``) fall back to the legacy
            # flattened path.
            aligned_kwargs: dict[str, Any] = {}
            if isinstance(self._agent.toolset, KimiToolset):
                live_prompt = self._build_live_system_prompt()
                live_tools = list(self._agent.toolset.sorted_tools)
                frozen_prompt, frozen_tools = self._prefix_freeze.get_frozen(
                    live_prompt, live_tools
                )
                aligned_kwargs = {
                    "aligned_system_prompt": frozen_prompt,
                    "aligned_tools": list(frozen_tools),
                }
            # Blocking compaction is part of the user-visible turn: preempt any
            # background compaction and hold the provider slot for its duration.
            # Apply previously committed Layer-1 sticky elisions before
            # summarizing so compaction aligns with the cached LLM prefix
            # instead of replaying hundreds of thousands of already-elided
            # ThinkPart/tool tokens.
            history_for_compaction = self._context.history
            if getattr(self._loop_control, "context_pruning_enabled", False):
                pruner = getattr(self, "_pruner", None)
                apply_sticky = getattr(pruner, "apply_sticky_elisions", None)
                if callable(apply_sticky):
                    sticky_history = apply_sticky(
                        history_for_compaction,
                        protected_refs=getattr(self, "_recently_restored_refs", None) or None,
                    )
                    if isinstance(sticky_history, (list, tuple)) and len(
                        sticky_history
                    ) == len(history_for_compaction):
                        history_for_compaction = sticky_history
            attempt_started = time.monotonic()
            try:
                async with self._request_gate.foreground():
                    result = await self._compaction.compact(
                        history_for_compaction,
                        self._runtime.llm,
                        custom_instruction=custom_instruction,
                        options=compaction_options,
                        recorder=self._llm_request_recorder,
                        todos_loader=(
                            self._load_todo_states_for_reminder
                            if self._loop_control.todo_compact_injection_enabled
                            else None
                        ),
                        constraints_loader=self._render_constraints_for_compaction,
                        working_state_loader=self._working_state_for_compaction,
                        ledger=self._compaction_ledger,
                        trigger=trigger,
                        **aligned_kwargs,
                    )
            except BaseException as exc:
                self._record_usage(
                    None,
                    call_kind="compaction",
                    elapsed_s=time.monotonic() - attempt_started,
                    step_no=getattr(self, "_current_step_no", None),
                    status="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                    error_type=type(exc).__name__,
                    success=False,
                )
                raise
            compaction_usage = getattr(result, "usage", None)
            if compaction_usage is not None:
                compaction_id = getattr(result, "compaction_id", "") or None
                self._record_usage(
                    compaction_usage,
                    call_kind="compaction",
                    elapsed_s=time.monotonic() - attempt_started,
                    step_no=getattr(self, "_current_step_no", None),
                    status="ok",
                    message_id=compaction_id,
                )
                self._record_api_key_usage(
                    compaction_usage,
                    message_id=f"compaction:{compaction_id}" if compaction_id else None,
                )
            return result

        start_time = time.monotonic()
        retry_count = 0

        def _retry_log_compaction(retry_state: RetryCallState) -> None:
            nonlocal retry_count
            retry_count = retry_state.attempt_number
            self._retry_log("compaction", retry_state)

        @tenacity.retry(
            retry=retry_if_exception(self._is_retryable_error),
            before_sleep=_retry_log_compaction,
            wait=_RETRY_WAIT,
            stop=stop_after_attempt(self._loop_control.max_retries_per_step),
            reraise=True,
        )
        async def _compact_with_retry() -> CompactionResult:
            return await self._run_with_connection_recovery(
                "compaction",
                _run_compaction_once,
                chat_provider=chat_provider,
            )

        if trigger_override is not None:
            trigger_reason = trigger_override
        elif manual and custom_instruction:
            trigger_reason = "manual-with-prompt"
        elif manual:
            trigger_reason = "manual"
        else:
            trigger_reason = "auto"
        before_tokens = self._context.token_count
        from kimi_cli.hooks import events

        await self._hook_engine.trigger(
            "PreCompact",
            matcher_value=trigger_reason,
            input_data=events.pre_compact(
                session_id=self._runtime.session.id,
                cwd=str(self._runtime.session.work_dir),
                trigger=trigger_reason,
                token_count=before_tokens,
            ),
        )

        # (Pre-compaction durable-state flush removed: recall is archive-only.)
        # Transaction envelope: the Begin/End wire pair carries the
        # compaction_id (a provisional uuid generated before the LLM call;
        # ``CompactionEnd`` prefers the authoritative id returned by the
        # compaction, falling back to the provisional one for no-op compactions),
        # the trigger, and best-effort token accounting. ``CompactionEnd`` is
        # always emitted — on success with stats, on failure with the error — so
        # the wire always sees a balanced Begin/End pair.
        compaction_id = uuid.uuid4().hex
        wire_send(
            CompactionBegin(
                compaction_id=compaction_id,
                trigger=trigger,
                shadowed_tokens=None,
            )
        )

        async def _compact_with_stability_retry() -> CompactionResult:
            """Stability check: if the conversation surface changed while
            the summary was generated, re-prepare and try once more before
            failing. A second ``SurfaceChangedError`` is a classified manual
            error (``changed``) for ``/compact``; auto compactions re-raise so
            the caller decides."""
            try:
                return await _compact_with_retry()
            except SurfaceChangedError:
                logger.warning(
                    "Conversation changed during compaction; re-preparing and retrying once"
                )
                try:
                    return await _compact_with_retry()
                except SurfaceChangedError as second_err:
                    if manual:
                        raise ManualCompactionError(
                            "changed", str(second_err)
                        ) from second_err
                    raise

        pre_compact_history = list(self._context.history)
        try:
            compaction_result = await _compact_with_stability_retry()
            is_noop = (
                not compaction_result.compaction_id
                and compaction_result.shadowed_tokens == 0
            )
            if is_noop:
                # Nothing was compacted (nothing to compact, a discarded
                # non-shrinking summary, or a discarded empty summary).  Do NOT
                # clear the context, swap the system prompt, export, or reset the
                # prefix-cache window for a no-op: that would invalidate the
                # provider KV cache for zero benefit.  Only refresh the
                # context-usage estimate and close the wire transaction.
                system_prompt_text = self._build_live_system_prompt()
                estimated_token_count = self._estimate_context_tokens(system_prompt_text)
                await self._context.update_token_count(estimated_token_count)
                self._record_estimated_overhead_baseline(system_prompt_text)
                wire_send(
                    CompactionEnd(
                        compaction_id=compaction_result.compaction_id or compaction_id,
                        trigger=trigger,
                        shadowed_tokens=0,
                        estimated_token_count=estimated_token_count,
                    )
                )
                return
            else:
                # --- Export pre-compaction context ---
                # cache-05: deterministic per-session export slot (one snapshot per
                # compaction, latest wins) instead of a random ``token_hex`` suffix —
                # the export path is embedded in the compacting system prompt, so a
                # random nonce would make every post-compaction prompt unique and
                # block prefix-cache continuity across runs/compactions.
                rotated_path = self._runtime.session.work_dir / ".kimix_cache" / "context_compacted.md"
                self._compact_cache_dir.append(rotated_path)
                if rotated_path is not None:
                    export_result = await perform_export(
                        history=list(self._context.history),
                        session_id=self._runtime.session.id,
                        work_dir=str(self._runtime.session.work_dir),
                        token_count=self._context.token_count,
                        args=str(rotated_path),
                        default_dir=self._runtime.session.dir,
                    )
                    if isinstance(export_result, tuple):
                        compact_export_path = str(export_result[0])
                        logger.info("Pre-compaction context exported to: {path}", path=compact_export_path)
                    else:
                        logger.warning("Failed to export pre-compaction context: {error}", error=export_result)
                        compact_export_path = None
                else:
                    compact_export_path = None

                self._pruner.reset_cooldown()
                # cache-05: render the compacting prompt (deterministic — the same
                # arguments always produce the same string) and promote it to the
                # persistent cache slot ONLY here, after the export attempt, so the
                # normal prompt slot is never silently overwritten by a compacting
                # render.
                self._refresh_skill_catalog_if_dirty()
                system_prompt_text = self._agent.get_system_prompt(
                    is_compacting=True, compact_export_path=compact_export_path
                )
                replacement_messages = list(compaction_result.messages)
                if self.is_root and self._loop_control.llm_notifications_enabled:
                    active_task_snapshot = build_active_task_snapshot(self._runtime.background_tasks)
                    if active_task_snapshot is not None:
                        replacement_messages.append(
                            Message(
                                role="user",
                                content=[
                                    system(
                                        "The following background tasks are still active after compaction. "
                                        'Use job_output(action="list") if you need to re-enumerate them later.'
                                    ),
                                    TextPart(text=active_task_snapshot),
                                ],
                            )
                        )
                # Commit the complete replacement atomically before touching the
                # cached prompt/cache window; a failure leaves the old context.
                self._history_index.mark_compacted()
                self._history_index.save()
                await self._context.replace_view(
                    replacement_messages,
                    system_prompt=system_prompt_text,
                )
                self._refresh_current_turn_start_index()
                self._agent.system_prompt_cached = system_prompt_text
                # Deliberate KV-cache prefix window reset at compaction boundary
                prefix_freeze = getattr(self, "_prefix_freeze", None)
                if prefix_freeze is not None:
                    prefix_freeze.reset(reason="compaction")
                self._clear_context_caches()
                with suppress(Exception):
                    self._record_prune_stats(compactions=1)
                # Once immediately after compaction, re-surface
                # relevant project memories + archived turns as a <system-reminder>
                # (as a real [memory]-marked user message so it survives
                # strip_system_reminders; never mutates the frozen prompt).
                with suppress(Exception):
                    await self._inject_post_compaction_memories()

                # Recompute the token estimate from the rebuilt context so it
                # reflects the checkpoint marker, preserved messages, compaction
                # summary, and any active-task snapshot. Count the system prompt and
                # the tool schemas too: every request carries them, and the
                # pre-compaction usage snapshots this value is compared against
                # include both.
                estimated_token_count = self._estimate_context_tokens(system_prompt_text)

                # Estimate token count so context_usage is not reported as 0%
                await self._context.update_token_count(estimated_token_count)
                self._record_estimated_overhead_baseline(system_prompt_text)

                wire_send(
                    CompactionEnd(
                        compaction_id=compaction_result.compaction_id or compaction_id,
                        trigger=trigger,
                        shadowed_tokens=compaction_result.shadowed_tokens,
                        estimated_token_count=estimated_token_count,
                    )
                )
        except asyncio.CancelledError:
            wire_send(
                CompactionEnd(
                    compaction_id=compaction_id,
                    trigger=trigger,
                    error="compaction cancelled",
                )
            )
            raise
        except Exception as exc:
            if manual and isinstance(exc, CompactionInputTooLarge):
                wrapped = ManualCompactionError("commit", str(exc))
                wire_send(
                    CompactionEnd(
                        compaction_id=compaction_id,
                        trigger=trigger,
                        error=str(wrapped),
                    )
                )
                raise wrapped from exc
            # End-of-transaction on failure: the ledger already records the error
            # inside ``SimpleCompaction.compact``; do not
            # double-record here — just make sure the wire sees a paired
            # ``CompactionEnd`` carrying the failure.
            wire_send(
                CompactionEnd(
                    compaction_id=compaction_id,
                    trigger=trigger,
                    error=str(exc),
                )
            )
            raise

        self._hook_engine.fire_and_forget_trigger(
                "PostCompact",
                matcher_value=trigger_reason,
                input_data=events.post_compact(
                    session_id=self._runtime.session.id,
                    cwd=str(self._runtime.session.work_dir),
                    trigger=trigger_reason,
                    estimated_token_count=estimated_token_count,
                ),
        )
        self._schedule_memory_extraction(pre_compact_history)

    @staticmethod
    def _sync_cleanup(
        compact_cache_paths: list[Path],
        file_backend: Path,
        anonymous: bool,
    ) -> None:
        """Best-effort synchronous cleanup of rotated compaction export files.

        This is used as a ``weakref.finalize`` callback so cleanup still runs
        even when ``KimiSoul`` is part of a reference cycle.

        Only deletes files when *anonymous* is True (the session is anonymous).
        """
        if not anonymous:
            return
        for compact_path in compact_cache_paths:
            with suppress(Exception):
                os.remove(str(compact_path))
        with suppress(Exception):
            os.remove(str(file_backend))
        with suppress(Exception):
            os.remove(str(file_backend.with_name("history.jsonl")))

    async def __aenter__(self) -> KimiSoul:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        """Persist state and delete rotated compaction export files/context before process exit."""
        # Stop background async compaction and flush/close cross-session memory cleanly.
        async_compaction = getattr(self, "_async_compaction", None)
        if async_compaction is not None:
            with suppress(Exception):
                await async_compaction.cancel()
        hook_engine = getattr(self, "_hook_engine", None)
        if hook_engine is not None and callable(getattr(hook_engine, "flush", None)):
            with suppress(Exception):
                await hook_engine.flush(timeout=2.0)
        mem_extractor = getattr(self, "_memory_extractor", None)
        if mem_extractor is not None:
            with suppress(Exception):
                await mem_extractor.flush(timeout=1.5)
        if getattr(self, "_memory_store_owned", False):
            store = getattr(self._runtime, "memory_store", None)
            if store is not None:
                with suppress(Exception):
                    store.close()
                self._runtime.memory_store = None
            self._memory_store_owned = False

        # Stop the broadcast poller and release the shared bus connection first:
        # nothing else in the teardown path may wait on a database handle.
        with suppress(Exception):
            await self._stop_broadcast_poller()
        with suppress(Exception):
            self._broadcast_bus.close()

        # Persist any turns indexed since the last explicit save.
        try:
            self._history_index.save()
        except Exception:
            logger.exception("Failed to save history index")

        # Close the retained history JSONL handle so the session directory
        # can be moved/deleted on Windows without a lock.
        try:
            self._history_index.close()
        except Exception:
            logger.exception("Failed to close history index")

        # Break the soul <-> context reference cycle so the object can be
        # reclaimed promptly without waiting for cyclic GC.
        with suppress(Exception):
            self._context._on_append = None

        # Close the retained context JSONL handle before anonymous cleanup.
        try:
            await self._context.close()
        except Exception:
            logger.exception("Failed to close context storage")

        # Close the chat provider's underlying HTTP client before the event loop
        # shuts down.  This avoids noisy "Event loop is closed" RuntimeErrors from
        # the httpx/anyio transport teardown on Windows/Python 3.14.
        if self._runtime.llm is not None:
            chat_provider = self._runtime.llm.chat_provider
            if hasattr(chat_provider, "aclose"):
                try:
                    await chat_provider.aclose()  # type: ignore[misc]
                except Exception:
                    logger.exception("Failed to close chat provider")

        if self._anonymous:
            for compact_path in self._compact_cache_dir:
                try:
                    await asyncio.to_thread(os.remove, str(compact_path))
                    logger.debug("Removed rotated compaction export: {path}", path=compact_path)
                except FileNotFoundError:
                    logger.debug("Rotated compaction export already gone: {path}", path=compact_path)
                except Exception:
                    logger.exception("Failed to remove rotated compaction export: {path}", path=compact_path)
            self._compact_cache_dir.clear()

            try:
                await asyncio.to_thread(os.remove, str(self._context.file_backend))
                logger.debug("Removed context file: {path}", path=self._context.file_backend)
            except FileNotFoundError:
                logger.debug("Context file already gone: {path}", path=self._context.file_backend)
            except Exception:
                logger.exception("Failed to remove context file: {path}", path=self._context.file_backend)

            history_file = self._context.file_backend.with_name("history.jsonl")
            try:
                await asyncio.to_thread(os.remove, str(history_file))
                logger.debug("Removed history file: {path}", path=history_file)
            except FileNotFoundError:
                pass
            except Exception:
                logger.exception("Failed to remove history file: {path}", path=history_file)

        # Cleanup already happened; detach the finalizer so it does not run again.
        self._finalizer.detach()

    @staticmethod
    def _is_retryable_error(exception: BaseException) -> bool:
        if isinstance(exception, LoopDetectedError):
            return False
        if isinstance(exception, (APIConnectionError, APITimeoutError)):
            return not bool(getattr(exception, "_kimi_recovery_exhausted", False))
        if isinstance(exception, APIEmptyResponseError):
            return True
        if isinstance(exception, APIStatusError) and exception.status_code in (
            408,  # Request Timeout
            429,  # Too Many Requests
            500,  # Internal Server Error
            502,  # Bad Gateway
            503,  # Service Unavailable
            504,  # Gateway Timeout
            529,  # Site Overloaded (Anthropic-style capacity error)
        ):
            return True
        # Provider-agnostic throttling fallback (see ``is_rate_limit_error``):
        # some backends report a rate limit with a non-429 status or deliver it
        # as a generic ``ChatProviderError`` (in-stream SSE error payload).
        # Without this the very first "Too many requests" aborted the turn
        # instead of being retried with backoff.
        return is_rate_limit_error(exception)

    async def _run_with_connection_recovery(
        self,
        name: str,
        operation: Callable[[], Awaitable[Any]],
        *,
        chat_provider: object | None = None,
        _auth_retried: bool = False,
        _connection_retried: bool = False,
    ) -> Any:
        try:
            return await operation()
        except APIStatusError as error:
            if error.status_code != 401 or _auth_retried:
                raise
            # Only attempt refresh+retry when the active model's provider
            # uses OAuth.  For plain API-key providers there is nothing
            # to refresh and retrying would just add latency.
            active_llm = self._runtime.llm
            active_provider = getattr(active_llm, "provider_config", None)
            if active_provider is None and active_llm and active_llm.model_config:
                active_provider = self._runtime.config.provider
            if not (active_provider and active_provider.oauth):
                raise
            logger.warning(
                "Received 401 during {name}, attempting token refresh",
                name=name,
            )
            try:
                await self._runtime.oauth.ensure_fresh(self._runtime, force=True)
            except Exception as refresh_exc:
                logger.exception("Token refresh failed after 401.")
                raise error from refresh_exc
            # Re-enter full recovery so that transient connection errors
            # on the retry are still handled by on_retryable_error.
            return await self._run_with_connection_recovery(
                name,
                operation,
                chat_provider=chat_provider,
                _auth_retried=True,
                _connection_retried=_connection_retried,
            )
        except (APIConnectionError, APITimeoutError) as error:
            if _connection_retried:
                logger.warning(
                    "Chat provider recovery exhausted for {name}: {error_type}: {error}",
                    name=name,
                    error_type=type(error).__name__,
                    error=error,
                )
                error._kimi_recovery_exhausted = True  # type: ignore[attr-defined]
                raise
            if not isinstance(chat_provider, RetryableChatProvider):
                raise
            try:
                recovered = chat_provider.on_retryable_error(error)
            except Exception:
                logger.exception(
                    "Failed to recover chat provider during {name} after {error_type}.",
                    name=name,
                    error_type=type(error).__name__,
                )
                raise
            if not recovered:
                logger.warning(
                    "Chat provider recovery not available for {name} after {error_type}.",
                    name=name,
                    error_type=type(error).__name__,
                )
                raise
            logger.info(
                "Recovered chat provider during {name} after {error_type}; retrying once.",
                name=name,
                error_type=type(error).__name__,
            )
            # Re-enter the full recovery path so a 401 on the retry can still
            # trigger OAuth refresh instead of bubbling straight to the user.
            return await self._run_with_connection_recovery(
                name,
                operation,
                chat_provider=chat_provider,
                _auth_retried=_auth_retried,
                _connection_retried=True,
            )

    @staticmethod
    def _retry_log(name: str, retry_state: RetryCallState):
        error = retry_state.outcome.exception() if retry_state.outcome else None
        logger.warning(
            "Retrying {name} for the {n} time (last error: {error_type}: {error}). "
            "Waiting {sleep} seconds.",
            name=name,
            n=retry_state.attempt_number,
            error_type=type(error).__name__ if error else "unknown",
            error=error or "unknown",
            sleep=retry_state.next_action.sleep
            if retry_state.next_action is not None
            else "unknown",
        )

    def _emit_step_retry(self, retry_state: RetryCallState, *, max_attempts: int) -> None:
        error = retry_state.outcome.exception() if retry_state.outcome else None
        next_action = retry_state.next_action
        wait_s = next_action.sleep if next_action is not None else 0.0
        wire_send(
            StepRetry(
                n=self._current_step_no,
                next_attempt=retry_state.attempt_number + 1,
                max_attempts=max_attempts,
                wait_s=wait_s,
                error_type=type(error).__name__ if error else "unknown",
                status_code=error.status_code if isinstance(error, APIStatusError) else None,
            )
        )

