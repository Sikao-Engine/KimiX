"""Task token budget guard: one-shot soft warning + hard stop checkpoint.

The guard is driven by cumulative :class:`~kimi_cli.soul.token_ledger.TaskTokenLedger`
totals (including subagents, swarm samples and compaction calls) measured from a
baseline captured at the first turn of the task.  It is checked at step
boundaries in :meth:`kimi_cli.soul.kimisoul.KimiSoul._agent_loop` and before
spawning subagent / swarm batches.

A *non-interactive* run (``loop_control.non_interactive``) is one task with no
human to cut it short, so there the baseline is task-scoped: a hard stop ends
the turn, and a later turn in the same session keeps spending from the same
baseline instead of silently getting a fresh allowance (``kimix_defection.md``
K-4: T30 was hard-stopped twice and still ended at 208% of its budget because
every new turn re-based the counter to zero).  An explicit ``reset_turn`` (the
``/budget`` command) is the only way to re-base.

Behavior:
- ``ratio >= budget_soft_warning_ratio`` (default 0.8): emit a single one-shot
  warning message for the turn with the exact used/limit numbers, telling the
  model to wrap up, run final verification and checkpoint.
- ``ratio >= 1.0`` and ``budget_hard_stop_enabled``: write
  ``<session.dir>/budget_checkpoint.json``, append a conversation checkpoint
  (``context.checkpoint(add_user_message=False)`` — never a bare user message,
  so balanced tool pairing is preserved), emit a ``BudgetExhausted`` event and
  raise :class:`BudgetExceededError` to cleanly end the turn.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import orjson

from kimi_cli.soul.token_ledger import LedgerTotals, TaskTokenLedger
from kimi_cli.utils.logging import logger

__all__ = [
    "BUDGET_WRAP_UP_MARKER",
    "BudgetDecision",
    "BudgetExceededError",
    "BudgetGuard",
    "BudgetStatus",
    "checkpoint_path_for_session",
    "format_budget_report",
    "format_hard_stop_message",
    "format_soft_warning",
    "format_wrap_up_directive",
    "parse_token_budget",
    "write_budget_checkpoint",
]

CHECKPOINT_FILENAME = "budget_checkpoint.json"
BUDGET_WARNING_MARKER = "[budget-warning]"
BUDGET_WRAP_UP_MARKER = "[budget-wrap-up]"
BUDGET_EXHAUSTED_MARKER = "[budget-exhausted]"


@dataclass(frozen=True, slots=True)
class BudgetStatus:
    """Current budget usage snapshot."""

    tokens_used: int = 0
    token_budget: int | None = None
    token_ratio: float = 0.0
    ratio: float = 0.0
    binding: str | None = None
    totals: LedgerTotals | None = None

    @property
    def has_budget(self) -> bool:
        return self.token_budget is not None

    @property
    def tokens_remaining(self) -> int | None:
        if self.token_budget is None:
            return None
        return max(0, self.token_budget - self.tokens_used)


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    """Result of a budget check at a step/dispatch boundary."""

    kind: Literal["ok", "soft", "wrap_up", "hard"]
    status: BudgetStatus
    message: str = ""


class BudgetExceededError(Exception):
    """Raised when the hard token budget is exhausted.

    The turn is terminated cleanly after a structured checkpoint was written.
    """

    def __init__(
        self,
        message: str,
        *,
        status: BudgetStatus | None = None,
        checkpoint_path: Path | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.checkpoint_path = checkpoint_path
        self.totals = status.totals if status is not None else None


class BudgetGuard:
    """Enforce per-task token soft warning and hard stop thresholds."""

    def __init__(self, ledger: TaskTokenLedger | None, loop_control: Any) -> None:
        self._ledger = ledger
        self._loop_control = loop_control
        self._turn_id: str | None = None
        self._baseline_tokens: int = 0
        self._baseline_turn_id: str | None = None
        self._soft_warned_turns: set[str] = set()
        # Wrap-up state (soft-warning escalation + the one-shot grace window).
        self._soft_pending: str | None = None
        self._soft_steps: int = 0
        self._grace_granted: bool = False
        self._wrap_up_turn: str | None = None
        self._wrap_up_steps: int = 0

    # ── config accessors (live: /budget mutates loop_control in place) ──

    @property
    def ledger(self) -> TaskTokenLedger | None:
        return self._ledger

    @property
    def token_budget(self) -> int | None:
        raw = getattr(self._loop_control, "task_token_budget", None)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        value = int(raw)
        return value if value > 0 else None

    @property
    def soft_warning_ratio(self) -> float:
        raw = getattr(self._loop_control, "budget_soft_warning_ratio", 0.8)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return 0.8
        return max(0.05, min(float(raw), 0.99))

    @property
    def hard_stop_enabled(self) -> bool:
        raw = getattr(self._loop_control, "budget_hard_stop_enabled", True)
        return True if raw is None else bool(raw)

    @property
    def soft_escalation_steps(self) -> int:
        raw = getattr(self._loop_control, "budget_soft_escalation_steps", 2)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return 2
        return max(1, int(raw))

    @property
    def wrap_up_grace_ratio(self) -> float:
        raw = getattr(self._loop_control, "budget_wrap_up_grace_ratio", 0.25)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return 0.25
        return max(0.0, min(float(raw), 1.0))

    @property
    def wrap_up_max_steps(self) -> int:
        raw = getattr(self._loop_control, "budget_wrap_up_max_steps", 4)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return 4
        return max(1, int(raw))

    @property
    def task_scoped(self) -> bool:
        """True when one budget covers the whole run (non-interactive worker).

        Interactive sessions keep a per-turn baseline: a human keeps driving the
        conversation and ``/budget`` is the explicit escape hatch.  A worker run
        is a single unattended task, so the allowance must not be re-based by
        every new turn.
        """
        return bool(getattr(self._loop_control, "non_interactive", False))

    # ── turn baseline ──────────────────────────────────────────────────

    def begin_turn(self, turn_id: str) -> None:
        """Capture the spend baseline for a fresh turn.

        Task-scoped runs (non-interactive) only capture it once: subsequent
        turns continue from the same baseline so a resumed session cannot
        spend the budget again.
        """
        totals = self._ledger.totals() if self._ledger is not None else LedgerTotals()
        if self._turn_id != turn_id:
            self._soft_pending = None
            self._soft_steps = 0
            self._wrap_up_turn = None
            self._wrap_up_steps = 0
        self._turn_id = turn_id
        if not (self.task_scoped and self._baseline_turn_id is not None):
            self._baseline_tokens = totals.total_tokens
        self._baseline_turn_id = turn_id
        # A fresh turn id starts with a clean warning slate; prune old entries.
        if len(self._soft_warned_turns) > 64:
            self._soft_warned_turns.clear()
        self._soft_warned_turns.discard(turn_id)

    def reset_turn(self, turn_id: str | None = None) -> None:
        """Re-arm the soft warning (e.g. after the user raised the budget)."""
        if turn_id is None:
            self._soft_warned_turns.clear()
        else:
            self._soft_warned_turns.discard(turn_id)
        # Raising the budget re-arms the whole escalation chain, grace included.
        self._soft_pending = None
        self._soft_steps = 0
        self._grace_granted = False
        self._wrap_up_turn = None
        self._wrap_up_steps = 0
        if self._ledger is not None:
            totals = self._ledger.totals()
            # Re-base to the current cumulative spend so raising the budget
            # mid-turn does not instantly re-trigger with the old spend.
            self._baseline_tokens = totals.total_tokens
            self._baseline_turn_id = turn_id or self._turn_id or ""

    # ── evaluation ─────────────────────────────────────────────────────

    def compute_status(self, totals_all: LedgerTotals | None = None) -> BudgetStatus:
        if totals_all is None:
            totals_all = (
                self._ledger.totals() if self._ledger is not None else LedgerTotals()
            )
        tokens_used = max(0, totals_all.total_tokens - self._baseline_tokens)
        token_budget = self.token_budget
        token_ratio = tokens_used / token_budget if token_budget else 0.0
        return BudgetStatus(
            tokens_used=tokens_used,
            token_budget=token_budget,
            token_ratio=token_ratio,
            ratio=token_ratio,
            binding="tokens" if token_budget else None,
            totals=totals_all,
        )

    def check(
        self,
        turn_id: str | None = None,
        *,
        totals_all: LedgerTotals | None = None,
    ) -> BudgetDecision:
        """Evaluate the budget; returns ``ok`` / ``soft`` / ``wrap_up`` / ``hard``.

        * ``soft`` is a one-shot warning per turn: the first check that crosses
          the soft threshold returns it.
        * ``wrap_up`` is an advisory directive that does **not** end the turn:
          it fires ``soft_escalation_steps`` steps after the soft warning when
          the model has not wrapped up (T02/T30 spent another ~120K tokens
          after the warning), and once when a non-interactive run first reaches
          the hard limit (the one-shot grace window that lets it finish the
          edit it is in the middle of and run the verification instead of being
          truncated mid-repair).
        * ``hard`` ends the turn.
        """
        if turn_id is not None and turn_id != self._turn_id:
            self.begin_turn(turn_id)
        status = self.compute_status(totals_all)
        if not status.has_budget:
            return BudgetDecision("ok", status)
        key = turn_id or self._turn_id or ""

        # Soft-warning escalation: the warning was ignored for N steps.
        if self._soft_pending == key and key != self._wrap_up_turn:
            self._soft_steps += 1
            if self._soft_steps >= self.soft_escalation_steps:
                self._soft_pending = None
                self._wrap_up_turn = key
                self._wrap_up_steps = 0
                return BudgetDecision(
                    "wrap_up",
                    status,
                    format_wrap_up_directive(status, reason="soft"),
                )

        if self.hard_stop_enabled and status.ratio >= 1.0:
            grace = self.wrap_up_grace_ratio if self.task_scoped else 0.0
            if grace > 0 and not self._grace_granted:
                # Task-scoped (non-interactive) runs get one wrap-up window:
                # finish the current edit + verification, then stop.
                self._grace_granted = True
                self._soft_pending = None
                self._wrap_up_turn = key
                self._wrap_up_steps = 0
                return BudgetDecision(
                    "wrap_up",
                    status,
                    format_wrap_up_directive(
                        status,
                        reason="grace",
                        grace_ratio=grace,
                        max_steps=self.wrap_up_max_steps,
                    ),
                )
            if grace > 0:
                self._wrap_up_steps += 1
                within_grace = (
                    status.ratio < 1.0 + grace
                    and self._wrap_up_steps <= self.wrap_up_max_steps
                )
                if within_grace:
                    return BudgetDecision("ok", status)
            return BudgetDecision(
                "hard",
                status,
                format_hard_stop_message(status, non_interactive=self.task_scoped),
            )

        if status.ratio >= self.soft_warning_ratio:
            if key not in self._soft_warned_turns:
                self._soft_warned_turns.add(key)
                self._soft_pending = key
                self._soft_steps = 0
                return BudgetDecision(
                    "soft",
                    status,
                    format_soft_warning(status, self.soft_warning_ratio),
                )
        return BudgetDecision("ok", status)

    async def checkpoint_and_stop(
        self, soul: Any, *, status: BudgetStatus | None = None
    ) -> tuple[BudgetExceededError, Path | None]:
        """Write the structured + conversation checkpoint and build the error."""
        if status is None:
            status = self.compute_status()
        message = format_hard_stop_message(status, non_interactive=self.task_scoped)
        try:
            checkpoint_path = await write_budget_checkpoint(soul, status=status)
        except Exception as exc:  # noqa: BLE001 — checkpoint must never mask stop
            logger.warning("Failed to write budget checkpoint: {err}", err=exc)
            checkpoint_path = None
        error = BudgetExceededError(
            message, status=status, checkpoint_path=checkpoint_path
        )
        return error, checkpoint_path


# ---------------------------------------------------------------------------
# Message formatting
# ---------------------------------------------------------------------------


def _pct(ratio: float) -> str:
    return f"{float(ratio) * 100:.0f}%"


def parse_token_budget(text: str) -> int | None:
    """Parse a token count like ``250000`` / ``250k`` / ``2m`` / ``1.5b``."""
    raw = (text or "").strip().lower().replace(",", "").replace("_", "").replace(" ", "")
    if not raw:
        return None
    multiplier = 1
    for suffix, scale in (("k", 1_000), ("m", 1_000_000), ("b", 1_000_000_000)):
        if raw.endswith(suffix):
            multiplier = scale
            raw = raw[:-1]
            break
    try:
        return int(float(raw) * multiplier)
    except ValueError:
        return None


def format_soft_warning(status: BudgetStatus, soft_ratio: float) -> str:
    """Build the one-shot soft-budget reminder injected as a real user message."""
    lines = [
        f"{BUDGET_WARNING_MARKER} <system-reminder>",
        f"Task budget warning: {_pct(status.ratio)} of the task budget is used "
        f"(soft threshold {_pct(soft_ratio)}).",
    ]
    if status.token_budget is not None:
        lines.append(
            f"Tokens: {status.tokens_used:,} used / {status.token_budget:,} budget "
            f"({_pct(status.token_ratio)})."
        )
    lines.append(
        "Wrap up now: finish the current verification, checkpoint your state "
        "(changed files, remaining work), and produce a concise final summary. "
        "Do not start new long-running work."
    )
    lines.append("</system-reminder>")
    return "\n".join(lines)


def format_wrap_up_directive(
    status: BudgetStatus,
    *,
    reason: str = "soft",
    grace_ratio: float = 0.0,
    max_steps: int = 4,
) -> str:
    """Build the advisory wrap-up directive (never stops the turn by itself)."""
    lines = [f"{BUDGET_WRAP_UP_MARKER} <system-reminder>"]
    if reason == "grace":
        total = int(status.token_budget or 0)
        limit = int(total * (1.0 + grace_ratio))
        remaining = max(0, limit - int(status.tokens_used))
        lines.append(
            f"Task budget hard limit reached ({status.tokens_used:,} used / "
            f"{total:,}). One wrap-up window was granted: ~{remaining:,} tokens "
            f"and at most {max_steps} steps."
        )
        lines.append(
            "Use it only to finish what is broken: fix the last edit if it left a "
            "file unparsable, make the smallest remaining change, run the "
            "verification command, then stop with a short summary. No new exploration."
        )
    else:
        lines.append(
            f"Wrap-up mode: {_pct(status.ratio)} of the task budget is used "
            f"({status.tokens_used:,} used / {status.token_budget:,}) and no wrap-up "
            "happened after the budget warning."
        )
        lines.append(
            "Stop all read-only exploration now. Make the change (edit/write), run "
            "the verification command, then stop with a short summary."
        )
    lines.append("</system-reminder>")
    return "\n".join(lines)


def format_hard_stop_message(status: BudgetStatus, *, non_interactive: bool = False) -> str:
    """Build the user-facing hard-stop summary."""
    detail = (
        f"token budget exhausted: {status.tokens_used:,} used / "
        f"{status.token_budget:,} ({_pct(status.token_ratio)})"
        if status.token_budget is not None
        else f"budget exhausted: {status.tokens_used:,} tokens"
    )
    if non_interactive:
        return (
            f"{BUDGET_EXHAUSTED_MARKER} Task {detail}. The run was stopped at the "
            "hard limit and a checkpoint was written (non-interactive run: there "
            "is no resume step)."
        )
    return (
        f"{BUDGET_EXHAUSTED_MARKER} Task {detail}. The turn was stopped and a "
        "checkpoint was written. Resume with a higher budget, e.g. "
        "`/budget <tokens>` (or raise `loop_control.task_token_budget` in config)."
    )


# ---------------------------------------------------------------------------
# Checkpoint persistence
# ---------------------------------------------------------------------------


def checkpoint_path_for_session(session_dir: str | Path) -> Path:
    return Path(session_dir) / CHECKPOINT_FILENAME


def _todo_to_dict(todo: Any) -> dict[str, Any]:
    if isinstance(todo, dict):
        return dict(todo)
    result: dict[str, Any] = {}
    title = getattr(todo, "title", None)
    if title is None:
        title = getattr(todo, "content", "")
    result["title"] = str(title or "")
    result["status"] = str(getattr(todo, "status", "") or "")
    notes = getattr(todo, "notes", None)
    if notes:
        result["notes"] = str(notes)
    children = getattr(todo, "children", None) or []
    if children:
        result["children"] = [_todo_to_dict(child) for child in children]
    return result


def _changed_files_from_context(context: Any) -> list[str]:
    """Best-effort list of files touched by write/edit tool calls in the history."""
    changed: list[str] = []
    seen: set[str] = set()
    if context is None:
        return changed
    edit_tool_names = {
        "write",
        "edit",
        "hash_edit",
        "writefile",
        "editfile",
        "multiedit",
        "replace",
    }
    try:
        history = list(getattr(context, "history", []) or [])
    except Exception:
        return changed
    for msg in history:
        tool_calls = getattr(msg, "tool_calls", None) or []
        for call in tool_calls:
            function = getattr(call, "function", None)
            name = str(getattr(function, "name", "") or "").strip().lower()
            if name not in edit_tool_names:
                continue
            arguments = getattr(function, "arguments", None)
            if not isinstance(arguments, str) or not arguments.strip():
                continue
            try:
                data = orjson.loads(arguments)
            except (orjson.JSONDecodeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            path = data.get("file_path") or data.get("path")
            if isinstance(path, str) and path and path not in seen:
                seen.add(path)
                changed.append(path)
                if len(changed) >= 200:
                    return changed
    return changed


def _collect_changed_files(soul: Any, runtime: Any) -> list[str]:
    session = getattr(runtime, "session", None)
    store = getattr(session, "file_snapshot_store", None)
    paths: list[str] = []
    if store is not None:
        for attr in ("paths", "list_paths", "keys"):
            fn = getattr(store, attr, None)
            if callable(fn):
                try:
                    result = fn()
                    if result:
                        paths = [str(p) for p in result][:200]
                        break
                except Exception:
                    continue
        if not paths:
            private_paths = getattr(store, "_paths", None)
            if isinstance(private_paths, dict):
                paths = [str(p) for p in list(private_paths.keys())[:200]]
    if paths:
        return paths
    context = getattr(soul, "context", None) or getattr(soul, "_context", None)
    return _changed_files_from_context(context)


async def write_budget_checkpoint(
    soul: Any, *, status: BudgetStatus | None = None, reason: str = "budget_exhausted"
) -> Path | None:
    """Write ``budget_checkpoint.json`` and append a context checkpoint.

    Only mutates the context through :meth:`Context.checkpoint` with
    ``add_user_message=False``, which records a ``_checkpoint`` control record
    without touching message ordering / tool-call pairing.
    """
    runtime = getattr(soul, "runtime", None) or getattr(soul, "_runtime", None)
    session = getattr(runtime, "session", None)
    session_dir_raw = getattr(session, "dir", None)
    if session_dir_raw is None:
        return None
    session_dir = Path(session_dir_raw)
    context = getattr(soul, "context", None) or getattr(soul, "_context", None)

    checkpoint_id: int | None = None
    context_info: dict[str, Any] = {}
    if context is not None:
        try:
            await context.checkpoint(add_user_message=False)
            n_checkpoints = getattr(context, "n_checkpoints", None)
            if isinstance(n_checkpoints, int) and n_checkpoints > 0:
                checkpoint_id = n_checkpoints - 1
        except Exception as exc:  # noqa: BLE001 — checkpoint is best-effort
            logger.debug("Context checkpoint failed during budget stop: {err}", err=exc)
        try:
            context_info = {
                "messages": len(context.history),
                "token_count": int(getattr(context, "token_count", 0) or 0),
                "checkpoint_id": checkpoint_id,
            }
        except Exception:
            context_info = {"checkpoint_id": checkpoint_id}

    if status is None:
        totals = (
            getattr(soul, "_token_ledger", None).totals()
            if getattr(soul, "_token_ledger", None) is not None
            else LedgerTotals()
        )
        status = BudgetStatus(totals=totals, tokens_used=totals.total_tokens)

    active_todos: list[dict[str, Any]] = []
    loader = getattr(soul, "_load_todo_states_for_reminder", None)
    if callable(loader):
        try:
            active_todos = [
                _todo_to_dict(t)
                for t in loader()
                if str(getattr(t, "status", "") or "").lower() != "done"
            ]
        except Exception:
            active_todos = []

    changed_files = _collect_changed_files(soul, runtime)

    loop_control = getattr(runtime, "config", None)
    loop_control = getattr(loop_control, "loop_control", None)
    totals_dict = status.totals.to_dict() if status.totals is not None else {}
    payload: dict[str, Any] = {
        "version": 1,
        "reason": reason,
        "created_at": time.time(),
        "session_id": getattr(session, "id", None),
        "turn_id": getattr(soul, "_current_turn_id", None) or None,
        "budget": {
            "token_budget": status.token_budget,
            "soft_warning_ratio": getattr(loop_control, "budget_soft_warning_ratio", None),
            "hard_stop_enabled": getattr(loop_control, "budget_hard_stop_enabled", None),
        },
        "usage": {
            "tokens_used": status.tokens_used,
            "token_ratio": status.token_ratio,
            **totals_dict,
        },
        "trigger": {
            "kind": status.binding,
            "used": status.tokens_used,
            "limit": status.token_budget,
        },
        "context": context_info,
        "active_todos": active_todos,
        "changed_files": changed_files,
        "resume_instructions": (
            "The task was stopped because its token budget was exhausted. "
            "Review the progress above, then raise the budget with `/budget <tokens>` "
            "(or loop_control.task_token_budget in config) and continue the task "
            "from the checkpointed conversation."
        ),
    }
    path = checkpoint_path_for_session(session_dir)
    data = orjson.dumps(payload, option=orjson.OPT_INDENT_2)
    try:
        from kimi_cli.utils.io import atomic_write_bytes_async

        await atomic_write_bytes_async(path, data)
    except Exception:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        except Exception as exc:  # noqa: BLE001 — failure-isolated
            logger.warning(
                "Failed to persist budget checkpoint {path}: {err}", path=path, err=exc
            )
            return None
    return path


# ---------------------------------------------------------------------------
# Human-readable report (shared by /budget slash command and CLI command)
# ---------------------------------------------------------------------------


def format_budget_report(
    totals: LedgerTotals | None,
    loop_control: Any,
    *,
    turn_totals: LedgerTotals | None = None,
    forecast: Any | None = None,
) -> str:
    """Render a human-readable budget/usage report."""
    totals = totals or LedgerTotals()
    token_budget = getattr(loop_control, "task_token_budget", None)
    soft_ratio = getattr(loop_control, "budget_soft_warning_ratio", 0.8)
    hard_stop = getattr(loop_control, "budget_hard_stop_enabled", True)

    lines: list[str] = ["Task budget & usage"]
    used_tokens = int(totals.total_tokens)
    if token_budget:
        ratio = used_tokens / token_budget if token_budget else 0.0
        lines.append(
            f"  tokens: {used_tokens:,} / {int(token_budget):,} ({_pct(ratio)}) "
            f"[soft {_pct(float(soft_ratio))}]"
        )
    else:
        lines.append(f"  tokens: {used_tokens:,} used / unlimited")
    lines.append(f"  hard stop: {'enabled' if hard_stop else 'disabled'}")
    lines.append(
        f"  calls: {totals.calls} "
        f"({', '.join(f'{k}={v}' for k, v in sorted(totals.calls_by_kind.items())) or 'none'}); "
        f"retries={totals.retries}; failed={totals.failed_calls}"
    )
    reasoning = f"{totals.reasoning:,}" if totals.reasoning_calls else "unknown"
    lines.append(
        f"  breakdown: input={totals.input_other:,} cache_read={totals.input_cache_read:,} "
        f"cache_write={totals.input_cache_creation:,} output={totals.output:,} "
        f"reasoning={reasoning} ({totals.reasoning_calls}/{totals.calls} calls)"
    )
    if turn_totals is not None and turn_totals.calls:
        lines.append(
            f"  current turn: {turn_totals.total_tokens:,} tokens, {turn_totals.calls} call(s)"
        )
    if forecast is not None:
        lines.append("Forecast:")
        lines.append(
            f"  tier: {forecast.tier} ({forecast.basis}"
            + (f", {forecast.sample_count} historical sample(s)" if getattr(forecast, "sample_count", 0) else "")
            + ")"
        )
        lines.append(
            f"  tokens p50 ~{int(forecast.estimated_tokens_p50):,}, "
            f"p90 ~{int(forecast.estimated_tokens_p90):,}"
        )
        lines.append(
            f"  recommended soft budget ~{int(forecast.recommended_soft_budget):,} tokens, "
            f"hard budget ~{int(forecast.recommended_hard_budget):,} tokens"
        )
    return "\n".join(lines)
