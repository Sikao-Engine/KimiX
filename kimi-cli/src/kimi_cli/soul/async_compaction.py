"""Asynchronous background compaction manager (MiniMax Code §3.5).

Launches a non-blocking background compaction task once context usage crosses
the soft threshold, then exposes the completed summary for atomic swap-in at the
next turn boundary without losing turns appended while the summarization call
ran. When the caller provides the effective hard compaction boundary, the soft
trigger is anchored a safety margin below it (capped by
``soft_trigger_ratio * window``) so a large window is not compacted at a fixed
fraction like 60%.

Key invariants:
- Never mutates the live ``Context`` from the background task.
- Captures a frozen prefix snapshot and verifies its content fingerprint before
  swapping so concurrent ``/clear``, manual ``/compact``, or rewind operations
  safely invalidate any stale summary.
- Preserves all tail messages appended after the snapshot verbatim.
- Respects balanced tool-call/result boundaries via ``SimpleCompaction``.
- Failure-isolated: background errors are logged and recorded on the manager
  without propagating unhandled asyncio task exceptions.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import orjson
import xxhash

from kimi_cli.soul.compaction import (
    Compaction,
    CompactionOptions,
    CompactionResult,
    compute_summary_token_cap,
)
from kimi_cli.soul.compaction_ledger import CompactionLedger
from kimi_cli.soul.context_budget import safety_margin_for_window
from kimi_cli.soul.jsonl_search import extract_text_from_content
from kimi_cli.soul.request_gate import LLMRequestGate
from kimi_cli.utils.logging import logger
from kimi_cli.utils.tokens import count_message_tokens
from kosong.chat_provider import TokenUsage
from kosong.message import Message
from kosong.tooling import Tool

if TYPE_CHECKING:
    from kimi_cli.llm import LLM
    from kimi_cli.session_state import TodoItemState
    from kimi_cli.soul.llm_request_recorder import LLMRequestRecorder

AsyncCompactionState = Literal["idle", "running", "ready"]


def fingerprint_history_prefix(messages: Sequence[Message]) -> str:
    """Deterministic full-fidelity fingerprint over a message sequence prefix.

    Includes tool-call arguments, reasoning parts, media references and message
    metadata — anything that can change the semantic content of the snapshot.
    """
    hasher = xxhash.xxh64()
    hasher.update(str(len(messages)).encode("ascii"))
    for msg in messages:
        hasher.update(b"\x00")
        try:
            payload = msg.model_dump(mode="json", exclude_none=True)
            hasher.update(
                orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)
            )
        except Exception:
            hasher.update((msg.role or "").encode("utf-8", errors="ignore"))
            hasher.update((msg.tool_call_id or "").encode("utf-8", errors="ignore"))
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    hasher.update((tc.id or "").encode("utf-8", errors="ignore"))
                    hasher.update((tc.function.name or "").encode("utf-8", errors="ignore"))
                    hasher.update((tc.function.arguments or "").encode("utf-8", errors="ignore"))
            hasher.update(extract_text_from_content(msg.content).encode("utf-8", errors="ignore"))
    return hasher.hexdigest()


@dataclass(frozen=True, slots=True)
class PendingAsyncCompaction:
    """Completed background compaction ready for turn-boundary swap-in."""

    compaction_id: str
    snapshot_len: int
    snapshot_fingerprint: str
    compacted_messages: tuple[Message, ...]
    shadowed_tokens: int
    summary_tokens: int
    usage: TokenUsage | None
    created_at: float


class AsyncCompactionManager:
    """Manage non-blocking background compaction and turn-boundary swap-in."""

    def __init__(
        self,
        compaction: Compaction,
        *,
        enabled: bool = True,
        soft_trigger_ratio: float = 0.6,
        hard_summary_token_cap: int = 25_000,
        gate: LLMRequestGate | None = None,
        request_timeout_s: float = 300.0,
        preempt_cooldown_s: float = 60.0,
        token_ledger: Any = None,
        turn_id_getter: Callable[[], str | None] | None = None,
    ) -> None:
        self._compaction = compaction
        self._enabled = enabled
        self._soft_trigger_ratio = soft_trigger_ratio
        self._hard_summary_token_cap = hard_summary_token_cap
        # Optional shared task token/cost ledger: async compaction LLM usage is
        # recorded as call_kind="async_compaction" so background summarization
        # spend is part of the task totals.
        self._token_ledger = token_ledger
        self._turn_id_getter = turn_id_getter
        # The gate guarantees a background request never delays an interactive
        # one (see ``kimi_cli.soul.request_gate``).
        self._gate = gate if gate is not None else LLMRequestGate()
        # Hard wall-clock bound for one background summarization call: a stalled
        # provider connection must never pin the task (and its slot) forever.
        self._request_timeout_s = max(1.0, request_timeout_s)
        # After a preemption/cancel, stay quiet for a while so a busy session
        # cannot burn prefill tokens by restarting the same compaction every step.
        self._preempt_cooldown_s = max(0.0, preempt_cooldown_s)
        self._blocked_until: float = 0.0
        self._blocked_reason: str | None = None
        self._task: asyncio.Task[PendingAsyncCompaction | None] | None = None
        self._pending: PendingAsyncCompaction | None = None
        self._last_error: str | None = None
        self._last_started_len: int = 0
        self._generation: int = 0
        self._preempted: bool = False

    @property
    def gate(self) -> LLMRequestGate:
        return self._gate

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def state(self) -> AsyncCompactionState:
        if self._pending is not None:
            return "ready"
        if self.is_running:
            return "running"
        return "idle"

    @property
    def is_running(self) -> bool:
        task = self._task
        return task is not None and not task.done()

    @property
    def has_ready(self) -> bool:
        return self._pending is not None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def preempted(self) -> bool:
        """True when the last background attempt was cancelled by a foreground request."""
        return self._preempted

    @property
    def blocked_reason(self) -> str | None:
        """Why new background compactions are currently suppressed, if they are."""
        return self._blocked_reason if self._is_blocked() else None

    def _is_blocked(self) -> bool:
        return time.monotonic() < self._blocked_until

    def pause_for(self, seconds: float, *, reason: str) -> None:
        """Suppress new background compactions for *seconds* (failure isolation)."""
        seconds = max(0.0, seconds)
        self._blocked_until = max(self._blocked_until, time.monotonic() + seconds)
        self._blocked_reason = reason
        logger.info(
            "Background async compaction paused for {secs:.0f}s ({reason})",
            secs=seconds,
            reason=reason,
        )

    def clear_pause(self) -> None:
        self._blocked_until = 0.0
        self._blocked_reason = None

    def soft_threshold(
        self, max_context_size: int, hard_threshold: int | None = None
    ) -> int:
        """Token count at which background pre-compaction is armed.

        When *hard_threshold* is provided (the caller's effective auto-compaction
        boundary from :func:`kimi_cli.soul.context_budget.compaction_threshold`),
        the trigger is ``min(soft_ratio * window, hard_threshold - safety_margin)``:
        pre-compaction starts shortly before the configured/hard boundary instead
        of compacting a large window at a fixed fraction (the old 0.6 default
        compacted a 1M window at 60% even when the policy ratio was 80%). An
        explicit lower ``soft_trigger_ratio`` still arms it earlier.
        """
        window = max(0, max_context_size)
        ratio_threshold = max(1, int(window * self._soft_trigger_ratio))
        if hard_threshold is None or hard_threshold <= 0:
            return ratio_threshold
        lead = safety_margin_for_window(window)
        pre_threshold = max(1, hard_threshold - lead)
        return max(1, min(ratio_threshold, pre_threshold))

    def should_start(
        self,
        token_count: int,
        max_context_size: int,
        history_len: int,
        *,
        hard_threshold: int | None = None,
    ) -> bool:
        if not self._enabled or max_context_size <= 0 or history_len < 3:
            return False
        if self._is_blocked():
            return False
        if self._pending is not None or self.is_running:
            return False
        # Avoid spinning repeatedly on the exact same history length after a no-op/failure.
        if self._last_started_len > 0 and history_len <= self._last_started_len:
            return False
        # The hard-limit path will compact synchronously at the next step prologue;
        # starting a background summary when already over the boundary would only
        # duplicate that work.
        if hard_threshold is not None and token_count >= hard_threshold:
            return False
        return token_count >= self.soft_threshold(
            max_context_size, hard_threshold=hard_threshold
        )

    def maybe_start(
        self,
        *,
        history: Sequence[Message],
        token_count: int,
        llm: LLM,
        max_context_size: int | None = None,
        hard_threshold: int | None = None,
        options: CompactionOptions | None = None,
        aligned_system_prompt: str | None = None,
        aligned_tools: Sequence[Tool] | None = None,
        todos_loader: Callable[[], Sequence[TodoItemState]] | None = None,
        todos_stack_loader: Callable[[], Sequence[str]] | None = None,
        constraints_loader: Callable[[], str | None] | None = None,
        working_state: Any | None = None,
        working_state_loader: Callable[[], Any] | None = None,
        ledger: CompactionLedger | None = None,
        recorder: LLMRequestRecorder | None = None,
        custom_instruction: str = "",
    ) -> bool:
        """Start background compaction if soft threshold is crossed and idle.

        ``max_context_size`` is the *interactive* window used for the trigger and
        summary-cap math; it defaults to ``llm.max_context_size`` but callers pass
        it explicitly when ``llm`` is a dedicated (smaller/larger) compaction
        provider so thresholds keep tracking the conversation window.

        ``hard_threshold`` is the effective auto-compaction boundary (from the
        context-budget policy). When given, the background trigger is anchored a
        safety margin below that boundary instead of an absolute window ratio.

        Returns ``True`` if a background compaction task was launched.
        """
        window = max_context_size if max_context_size is not None else llm.max_context_size
        if not self.should_start(
            token_count, window, len(history), hard_threshold=hard_threshold
        ):
            return False

        snapshot = [message.model_copy(deep=True) for message in history]
        snapshot_len = len(snapshot)
        snapshot_fp = fingerprint_history_prefix(snapshot)
        self._last_started_len = snapshot_len
        self._last_error = None
        self._preempted = False
        generation = self._generation

        base_opts = options if options is not None else CompactionOptions()
        summary_cap = (
            base_opts.max_summary_tokens
            if base_opts.max_summary_tokens is not None
            else compute_summary_token_cap(
                window,
                hard_cap=self._hard_summary_token_cap,
            )
        )
        effective_opts = CompactionOptions(
            avoid_cascade=base_opts.avoid_cascade,
            mode=base_opts.mode,
            todos_max_items=base_opts.todos_max_items,
            preserve_depth_override=base_opts.preserve_depth_override,
            max_summary_tokens=summary_cap,
        )
        preemptions_before = self._gate.stats.preemptions

        async def _run_compaction() -> CompactionResult:
            """One background summarization call, bounded in time."""
            kwargs: dict[str, Any] = {
                "custom_instruction": custom_instruction,
                "options": effective_opts,
            }
            # Pass optional kwargs supported by SimpleCompaction.
            if aligned_system_prompt is not None:
                kwargs["aligned_system_prompt"] = aligned_system_prompt
                kwargs["aligned_tools"] = list(aligned_tools or [])
            if todos_loader is not None:
                kwargs["todos_loader"] = todos_loader
            if todos_stack_loader is not None:
                kwargs["todos_stack_loader"] = todos_stack_loader
            if constraints_loader is not None:
                kwargs["constraints_loader"] = constraints_loader
            if working_state is not None:
                kwargs["working_state"] = working_state
            if working_state_loader is not None:
                kwargs["working_state_loader"] = working_state_loader
            if ledger is not None:
                kwargs["ledger"] = ledger
            if recorder is not None:
                kwargs["recorder"] = recorder
            kwargs["trigger"] = "auto"

            # Bind kwargs before invoking so an internal TypeError from the
            # compaction implementation is never mistaken for an unsupported
            # signature and retried (which would double-bill the LLM call).
            try:
                signature = inspect.signature(self._compaction.compact)
                signature.bind(snapshot, llm, **kwargs)
            except (TypeError, ValueError):
                kwargs = {
                    "custom_instruction": custom_instruction,
                    "options": effective_opts,
                }
            return await asyncio.wait_for(
                self._compaction.compact(snapshot, llm, **kwargs),
                timeout=self._request_timeout_s,
            )

        async def _worker() -> PendingAsyncCompaction | None:
            try:
                # Hard priority for the interactive turn: the gate keeps this
                # request out of the provider while a user request is (or is
                # about to be) in flight, and cancels it the moment one starts.
                async with self._gate.background():
                    result = await _run_compaction()

                if generation != self._generation:
                    return None
                self._record_compaction_usage(result, llm)
                if not result.compaction_id and result.shadowed_tokens == 0:
                    # No-op compaction (e.g. summary didn't shrink or too short).
                    return None

                # Size accounting must reflect the *stored* summary text, not
                # provider usage.output (which includes reasoning tokens for
                # thinking models and is stripped before storage).
                model_name = getattr(llm, "model_name", None)
                if not isinstance(model_name, str):
                    model_name = None
                summary_tokens = count_message_tokens(
                    list(result.messages[:1]), model=model_name
                )
                pending = PendingAsyncCompaction(
                    compaction_id=result.compaction_id or f"async_{int(time.time() * 1000)}",
                    snapshot_len=snapshot_len,
                    snapshot_fingerprint=snapshot_fp,
                    compacted_messages=tuple(result.messages),
                    shadowed_tokens=result.shadowed_tokens,
                    summary_tokens=summary_tokens,
                    usage=result.usage,
                    created_at=time.time(),
                )
                self._pending = pending
                logger.info(
                    "Async compaction ready (id={cid}, snapshot_len={slen}, "
                    "shadowed={shadowed}, summary={summary})",
                    cid=pending.compaction_id,
                    slen=snapshot_len,
                    shadowed=pending.shadowed_tokens,
                    summary=pending.summary_tokens,
                )
                return pending
            except asyncio.CancelledError:
                # Distinguish a foreground preemption (back off, then retry on a
                # later turn) from an explicit ``cancel``/``reset_watermark``
                # (``/clear``, manual ``/compact``, soul shutdown) which must not
                # arm a cooldown that outlives the reset.
                preempted = self._gate.stats.preemptions > preemptions_before
                self._preempted = preempted
                if preempted:
                    self._last_error = "preempted by foreground request"
                    if self._preempt_cooldown_s > 0 and generation == self._generation:
                        self.pause_for(
                            self._preempt_cooldown_s,
                            reason="background compaction preempted by an interactive request",
                        )
                raise
            except TimeoutError:
                self._last_error = f"timeout after {self._request_timeout_s:.0f}s"
                self._record_compaction_failure("timeout", "TimeoutError", llm)
                logger.warning(
                    "Background async compaction timed out after {secs:.0f}s",
                    secs=self._request_timeout_s,
                )
                self.pause_for(
                    self._preempt_cooldown_s,
                    reason="background compaction timed out",
                )
                return None
            except Exception as exc:  # noqa: BLE001 — background task must never crash loop
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._record_compaction_failure("failed", type(exc).__name__, llm)
                logger.warning(
                    "Background async compaction failed: {err}",
                    err=self._last_error,
                )
                return None

        task = asyncio.create_task(_worker(), name="kimix-async-compaction")
        self._task = task
        task.add_done_callback(self._forget_finished_task)
        return True

    def _record_compaction_usage(self, result: CompactionResult, llm: Any) -> None:
        """Record a background compaction call into the shared task ledger."""
        ledger = self._token_ledger
        usage = getattr(result, "usage", None)
        if ledger is None or usage is None:
            return
        try:
            model_name = getattr(llm, "model_name", None)
            if not isinstance(model_name, str):
                model_name = ""
            turn_id: str | None = None
            if callable(self._turn_id_getter):
                with suppress(Exception):
                    raw_turn = self._turn_id_getter()
                    if isinstance(raw_turn, str) and raw_turn:
                        turn_id = raw_turn
            ledger.record_usage(
                usage,
                call_kind="async_compaction",
                model=model_name,
                turn_id=turn_id,
                status="ok",
                message_id=getattr(result, "compaction_id", None) or None,
            )
        except Exception as exc:  # noqa: BLE001 — accounting must never break compaction
            logger.debug("Failed to record async compaction usage: {err}", err=exc)

    def _record_compaction_failure(
        self, status: str, error_type: str, llm: Any
    ) -> None:
        ledger = self._token_ledger
        if ledger is None:
            return
        try:
            model_name = getattr(llm, "model_name", None)
            if not isinstance(model_name, str):
                model_name = ""
            turn_id: str | None = None
            if callable(self._turn_id_getter):
                with suppress(Exception):
                    raw_turn = self._turn_id_getter()
                    if isinstance(raw_turn, str) and raw_turn:
                        turn_id = raw_turn
            ledger.record_usage(
                None,
                call_kind="async_compaction",
                model=model_name,
                turn_id=turn_id,
                status=status,
                error_type=error_type,
                success=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to record async compaction failure: {err}", err=exc)

    def _forget_finished_task(self, task: asyncio.Task[PendingAsyncCompaction | None]) -> None:
        """Drop the finished task handle so ``is_running`` cannot stay stuck.

        ``_task`` used to be cleared only by ``consume_if_compatible`` /
        ``cancel``, so a task orphaned by loop teardown reported ``is_running``
        forever and could make the hard-limit path wait on a dead future.
        """
        if self._task is task:
            self._task = None
        if task.cancelled():
            return
        with suppress(Exception):
            task.exception()

    async def await_ready(self, *, timeout: float | None = None) -> PendingAsyncCompaction | None:
        """Await an in-flight background compaction (used if hard limit is hit)."""
        if self._pending is not None:
            return self._pending
        task = self._task
        if task is None:
            return None
        try:
            if timeout is not None:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            else:
                await task
        except TimeoutError:
            return None
        except asyncio.CancelledError:
            # Caller cancellation must propagate; only the bounded hand-over
            # timeout is swallowed.
            raise
        except Exception:  # noqa: BLE001
            return None
        return self._pending

    def consume_if_compatible(
        self,
        live_history: Sequence[Message],
    ) -> tuple[list[Message], PendingAsyncCompaction] | None:
        """Swap in a ready summary if *live_history* still starts with the summarized prefix.

        Returns ``(merged_messages, pending)`` on success, where ``merged_messages``
        is ``[*pending.compacted_messages, *live_history[pending.snapshot_len:]]``,
        preserving every turn appended while compaction ran in the background.
        Returns ``None`` if no summary is ready or if the prefix was invalidated.
        """
        pending = self._pending
        if pending is None:
            return None
        self._pending = None
        self._task = None

        if len(live_history) < pending.snapshot_len:
            logger.debug(
                "Discarding stale async compaction {cid}: live history shrank ({live} < {snap})",
                cid=pending.compaction_id,
                live=len(live_history),
                snap=pending.snapshot_len,
            )
            self._last_started_len = 0
            return None

        live_fp = fingerprint_history_prefix(live_history[: pending.snapshot_len])
        if live_fp != pending.snapshot_fingerprint:
            logger.debug(
                "Discarding stale async compaction {cid}: covered prefix fingerprint changed",
                cid=pending.compaction_id,
            )
            self._last_started_len = 0
            return None

        tail = list(live_history[pending.snapshot_len :])
        merged = [*pending.compacted_messages, *tail]
        self._last_started_len = 0
        return merged, pending

    async def cancel(self) -> None:
        """Cancel any in-flight task and drop any ready summary."""
        self._generation += 1
        self._pending = None
        self._last_started_len = 0
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    def reset_watermark(self) -> None:
        """Reset last-started history length after a manual/sync compaction or clear."""
        self._generation += 1
        self._pending = None
        self._last_started_len = 0
        # An explicit reset (manual ``/compact``, ``/clear``, sync auto-compaction)
        # also lifts any preemption/timeout cooldown: the context just changed.
        self.clear_pause()
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
