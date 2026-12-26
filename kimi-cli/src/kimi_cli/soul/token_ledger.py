"""Per-task / per-attempt token ledger.

Every LLM call across the whole task tree (main steps, retries, compaction,
subagents, swarm samples, summarizers, auto-repair) appends one JSONL record
to ``<session.dir>/token_ledger.jsonl``.  The ledger is failure-isolated —
I/O errors never break a turn — and is shared by the root runtime and every
subagent / kimix-spawned child session so all spend lands in one place.

Concurrency:
- In-process: a ``threading.RLock`` serializes record/totals mutations.
- Cross-process: a single ``os.write`` on an ``O_APPEND`` descriptor (one
  newline-terminated JSON line) guarded by a bounded sibling lock file
  (``msvcrt.locking`` on Windows / ``fcntl.flock`` on POSIX), so concurrent
  sessions sharing a ledger cannot lose lines.
- ``restore()`` replays an existing ledger so resumed sessions preserve
  cumulative spend.
- Totals are maintained from an incremental tail reader: only newly appended
  bytes are parsed on each refresh, so repeated ``totals()`` calls stay O(1)
  amortized while still seeing records appended by other processes.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson

from kimi_cli.utils.file_lock import cross_process_lock


__all__ = [
    "LedgerEntry",
    "LedgerTotals",
    "TaskTokenLedger",
    "ledger_from_session",
    "ledger_path_for_session",
    "ledger_totals_dict",
]

LEDGER_FILENAME = "token_ledger.jsonl"
LOCK_FILENAME = ".token_ledger.lock"
_LOCK_TIMEOUT_S = 2.0
_LOCK_POLL_S = 0.002

# Derived weighted-token metric: fresh input (including cache creation) weighs
# 1.0, cache reads 0.2, and output 4.0. Persisted records are unchanged.
CACHE_READ_WEIGHT = 0.2
OUTPUT_WEIGHT = 4.0


def weighted_tokens_for_entry(entry: LedgerEntry) -> float:
    """Return the weighted token cost of one ledger entry."""
    return float(
        entry.input_other
        + entry.input_cache_creation
        + CACHE_READ_WEIGHT * entry.input_cache_read
        + OUTPUT_WEIGHT * entry.output
    )


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LedgerEntry:
    """One LLM call (successful or failed) recorded in the task ledger."""

    ts: float = field(default_factory=time.time)
    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    turn_id: str | None = None
    session_id: str | None = None
    agent_id: str | None = None
    call_kind: str = "main"
    """``main`` | ``retry`` | ``subagent`` | ``compaction`` | ``async_compaction``
    | ``summarizer`` | ``auto_repair`` | ``selector`` ..."""
    model: str = ""
    input_other: int = 0
    output: int = 0
    input_cache_read: int = 0
    input_cache_creation: int = 0
    reasoning: int | None = None
    elapsed_s: float | None = None
    step_no: int | None = None
    attempt: int | None = None
    success: bool = True
    status: str = "ok"
    error_type: str | None = None
    message_id: str | None = None

    @property
    def input_tokens(self) -> int:
        """Total prompt tokens including cache reads/writes."""
        return self.input_other + self.input_cache_read + self.input_cache_creation

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "llm_call",
            "ts": self.ts,
            "entry_id": self.entry_id,
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "call_kind": self.call_kind,
            "model": self.model,
            "input_other": self.input_other,
            "output": self.output,
            "input_cache_read": self.input_cache_read,
            "input_cache_creation": self.input_cache_creation,
            "reasoning": self.reasoning,
            "reasoning_reported": self.reasoning is not None,
            "elapsed_s": self.elapsed_s,
            "step_no": self.step_no,
            "attempt": self.attempt,
            "success": self.success,
            "status": self.status,
            "error_type": self.error_type,
            "message_id": self.message_id,
        }

    @classmethod
    def from_dict(cls, data: Any) -> LedgerEntry | None:
        if not isinstance(data, Mapping):
            return None

        def _int(name: str, default: int = 0) -> int:
            raw = data.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                return default
            return int(raw)

        def _opt_int(name: str) -> int | None:
            raw = data.get(name)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                return None
            return int(raw)

        def _opt_float(name: str) -> float | None:
            raw = data.get(name)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                return None
            return float(raw)

        def _str(name: str) -> str:
            raw = data.get(name)
            return raw if isinstance(raw, str) else ""

        def _opt_str(name: str) -> str | None:
            raw = data.get(name)
            return raw if isinstance(raw, str) else None

        try:
            ts = float(data.get("ts", 0.0) or 0.0)
        except (TypeError, ValueError):
            ts = 0.0
        # Legacy writers defaulted unreported reasoning to 0. Positive counts
        # survive replay, but only new records can establish a measured zero.
        reasoning = _opt_int("reasoning")
        if reasoning == 0 and not data.get("reasoning_reported"):
            reasoning = None
        return cls(
            ts=ts,
            entry_id=_str("entry_id") or uuid.uuid4().hex,
            turn_id=_opt_str("turn_id"),
            session_id=_opt_str("session_id"),
            agent_id=_opt_str("agent_id"),
            call_kind=_str("call_kind") or "main",
            model=_str("model"),
            input_other=_int("input_other"),
            output=_int("output"),
            input_cache_read=_int("input_cache_read"),
            input_cache_creation=_int("input_cache_creation"),
            reasoning=reasoning,
            elapsed_s=_opt_float("elapsed_s"),
            step_no=_opt_int("step_no"),
            attempt=_opt_int("attempt"),
            success=bool(data.get("success", True)),
            status=_str("status") or ("ok" if data.get("success", True) else "failed"),
            error_type=_opt_str("error_type"),
            message_id=_opt_str("message_id"),
        )


@dataclass(slots=True)
class LedgerTotals:
    """Aggregated counters over ledger entries; weighted fields are derived."""

    input_other: int = 0
    input_cache_read: int = 0
    input_cache_creation: int = 0
    output: int = 0
    reasoning: int = 0
    reasoning_calls: int = 0
    total_tokens: int = 0
    weighted_tokens: float = 0.0
    weighted_tokens_by_kind: dict[str, float] = field(default_factory=dict)
    calls: int = 0
    calls_by_kind: dict[str, int] = field(default_factory=dict)
    retries: int = 0
    failed_calls: int = 0
    elapsed_s: float = 0.0

    @property
    def input_tokens(self) -> int:
        return self.input_other + self.input_cache_read + self.input_cache_creation

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_other": self.input_other,
            "input_cache_read": self.input_cache_read,
            "input_cache_creation": self.input_cache_creation,
            "output": self.output,
            "reasoning": self.reasoning,
            "reasoning_calls": self.reasoning_calls,
            "total_tokens": self.total_tokens,
            "weighted_tokens": self.weighted_tokens,
            "weighted_tokens_by_kind": dict(self.weighted_tokens_by_kind),
            "calls": self.calls,
            "calls_by_kind": dict(self.calls_by_kind),
            "retries": self.retries,
            "failed_calls": self.failed_calls,
            "elapsed_s": self.elapsed_s,
        }


def _totals_from_entries(entries: Iterable[LedgerEntry]) -> LedgerTotals:
    totals = LedgerTotals()
    for entry in entries:
        totals.input_other += entry.input_other
        totals.input_cache_read += entry.input_cache_read
        totals.input_cache_creation += entry.input_cache_creation
        totals.output += entry.output
        if entry.reasoning is not None:
            totals.reasoning += entry.reasoning
            totals.reasoning_calls += 1
        totals.total_tokens += entry.total_tokens
        entry_weighted = weighted_tokens_for_entry(entry)
        totals.weighted_tokens += entry_weighted
        totals.weighted_tokens_by_kind[entry.call_kind] = (
            totals.weighted_tokens_by_kind.get(entry.call_kind, 0.0) + entry_weighted
        )
        totals.calls += 1
        totals.calls_by_kind[entry.call_kind] = totals.calls_by_kind.get(entry.call_kind, 0) + 1
        if entry.call_kind == "retry" or (entry.attempt is not None and entry.attempt > 1):
            totals.retries += 1
        if not entry.success:
            totals.failed_calls += 1
        if entry.elapsed_s:
            totals.elapsed_s += entry.elapsed_s
    return totals


# ---------------------------------------------------------------------------
# TaskTokenLedger
# ---------------------------------------------------------------------------


class TaskTokenLedger:
    """Append-only JSONL ledger shared by a task tree (root + subagents)."""

    def __init__(
        self,
        path: Path | None,
        *,
        root_session_id: str = "",
    ) -> None:
        self._path: Path | None = Path(path) if path is not None else None
        self._root_session_id = root_session_id
        self._lock = threading.RLock()
        self._entries: list[LedgerEntry] = []
        self._entry_ids: set[str] = set()
        self._outcomes: list[dict[str, Any]] = []
        self._outcome_ids: set[str] = set()
        self._routing_decisions: list[dict[str, Any]] = []
        self._routing_ids: set[str] = set()
        self._loaded_offset: int = 0

    # ── construction / restore ─────────────────────────────────────────

    @classmethod
    def for_session(
        cls,
        session_dir: str | Path,
        *,
        root_session_id: str = "",
        restore_existing: bool = True,
    ) -> TaskTokenLedger:
        session_path = Path(session_dir)
        path = session_path / LEDGER_FILENAME
        if restore_existing:
            return cls.restore(path, root_session_id=root_session_id)
        return cls(path, root_session_id=root_session_id)

    @classmethod
    def restore(
        cls,
        path: str | Path,
        *,
        root_session_id: str = "",
    ) -> TaskTokenLedger:
        """Create a ledger backed by *path*, replaying any existing records."""
        ledger = cls(Path(path), root_session_id=root_session_id)
        with ledger._lock:
            ledger._refresh_from_disk_locked()
        return ledger

    # ── properties / configuration ─────────────────────────────────────

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def root_session_id(self) -> str:
        return self._root_session_id

    def set_root_session_id(self, session_id: str) -> None:
        if session_id:
            self._root_session_id = session_id

    # ── disk tail reader ───────────────────────────────────────────────

    def _refresh_from_disk_locked(self) -> None:
        path = self._path
        if path is None:
            return
        try:
            if not path.exists():
                return
            size = path.stat().st_size
        except OSError:
            return
        if size < self._loaded_offset:
            # File was truncated or replaced: replay from the start.
            self._entries.clear()
            self._entry_ids.clear()
            self._outcomes.clear()
            self._outcome_ids.clear()
            self._routing_decisions.clear()
            self._routing_ids.clear()
            self._loaded_offset = 0
        if size == self._loaded_offset:
            return
        try:
            with path.open("rb") as f:
                f.seek(self._loaded_offset)
                chunk = f.read()
        except OSError:
            return
        if not chunk:
            return
        consumed = 0
        start = 0
        while True:
            newline = chunk.find(b"\n", start)
            if newline < 0:
                break
            line = chunk[start:newline]
            consumed = newline + 1
            start = consumed
            if not line.strip():
                continue
            self._ingest_line(line)
        if consumed:
            self._loaded_offset += consumed

    def _ingest_line(self, line: bytes) -> None:
        try:
            data = orjson.loads(line)
        except (orjson.JSONDecodeError, ValueError):
            return
        if not isinstance(data, dict):
            return
        kind = data.get("kind")
        if kind == "_task_outcome":
            self._outcomes.append(data)
            outcome_id = data.get("outcome_id")
            if isinstance(outcome_id, str):
                self._outcome_ids.add(outcome_id)
            return
        if kind == "_routing_decision":
            self._routing_decisions.append(data)
            record_id = data.get("record_id")
            if isinstance(record_id, str):
                self._routing_ids.add(record_id)
            return
        if kind not in (None, "llm_call"):
            return
        entry = LedgerEntry.from_dict(data)
        if entry is not None:
            self._entries.append(entry)
            self._entry_ids.add(entry.entry_id)

    def _refresh_locked(self) -> None:
        self._refresh_from_disk_locked()

    # ── writing ────────────────────────────────────────────────────────

    def _write_line(self, line: bytes) -> bool:
        path = self._path
        if path is None:
            return False
        lock_path = path.with_name(LOCK_FILENAME)
        payload = line if line.endswith(b"\n") else line + b"\n"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            return False
        with cross_process_lock(lock_path, timeout=_LOCK_TIMEOUT_S, poll_interval=_LOCK_POLL_S):
            fd: int | None = None
            try:
                fd = os.open(
                    str(path),
                    os.O_WRONLY | os.O_APPEND | os.O_CREAT,
                    0o600,
                )
                os.write(fd, payload)
                return True
            except OSError:
                return False
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

    @staticmethod
    def _remember(bucket: list[Any], ids: set[str], key: str, item: Any) -> None:
        if key not in ids:
            bucket.append(item)
            ids.add(key)

    def _append_record(
        self,
        payload: dict[str, Any],
        *,
        bucket: list[Any],
        ids: set[str],
        key: str,
        item: Any,
    ) -> None:
        """Persist *payload* and make *item* visible in memory (never raises)."""
        with self._lock:
            try:
                wrote = self._write_line(orjson.dumps(payload))
                if wrote:
                    self._refresh_from_disk_locked()
                # Ensure the record we just wrote is visible in memory even if a
                # concurrent writer's line was read first or the write failed.
                self._remember(bucket, ids, key, item)
            except Exception:  # noqa: BLE001 — ledger must never break a turn
                try:
                    self._remember(bucket, ids, key, item)
                except Exception:
                    pass

    def record(self, entry: LedgerEntry) -> None:
        """Append *entry* to the ledger and in-memory totals (never raises)."""
        self._append_record(
            entry.to_dict(),
            bucket=self._entries,
            ids=self._entry_ids,
            key=entry.entry_id,
            item=entry,
        )

    def record_usage(
        self,
        usage: Any | None,
        *,
        call_kind: str,
        model: str = "",
        turn_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        elapsed_s: float | None = None,
        step_no: int | None = None,
        attempt: int | None = None,
        status: str = "ok",
        error_type: str | None = None,
        message_id: str | None = None,
        success: bool = True,
    ) -> LedgerEntry:
        """Build a :class:`LedgerEntry` from a ``TokenUsage``-like object and record it."""
        usage = usage if usage is not None else None

        def _count(name: str) -> int:
            if usage is None:
                return 0
            try:
                value = getattr(usage, name, 0)
            except Exception:
                return 0
            if isinstance(value, bool):
                return 0
            try:
                return max(int(value or 0), 0)
            except (TypeError, ValueError):
                return 0

        input_other = _count("input_other")
        output = _count("output")
        cache_read = _count("input_cache_read")
        cache_write = _count("input_cache_creation")
        try:
            reasoning = getattr(usage, "reasoning_tokens", None)
            if reasoning is None:
                reasoning = getattr(usage, "reasoning", None)
            if (
                type(reasoning) is not int
                or reasoning < 0
                or (getattr(usage, "output", None) is not None and reasoning > output)
            ):
                reasoning = None
        except Exception:
            reasoning = None
        entry = LedgerEntry(
            ts=time.time(),
            turn_id=turn_id,
            session_id=session_id or self._root_session_id or None,
            agent_id=agent_id,
            call_kind=call_kind,
            model=model,
            input_other=input_other,
            output=output,
            input_cache_read=cache_read,
            input_cache_creation=cache_write,
            reasoning=reasoning,
            elapsed_s=elapsed_s,
            step_no=step_no,
            attempt=attempt,
            success=success,
            status=status,
            error_type=error_type,
            message_id=message_id,
        )
        self.record(entry)
        return entry

    def record_task_outcome(
        self,
        *,
        turn_id: str,
        verified_success: bool,
        verification_status: str | None = None,
        criteria_summary: Mapping[str, Any] | None = None,
        task_tier: str | None = None,
        totals: LedgerTotals | None = None,
        completion_report: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write a ``_task_outcome`` summary record co-located with spend totals."""
        if totals is None:
            totals = self.totals()
        record: dict[str, Any] = {
            "kind": "_task_outcome",
            "outcome_id": uuid.uuid4().hex,
            "ts": time.time(),
            "turn_id": turn_id,
            "root_session_id": self._root_session_id or None,
            "verified_success": bool(verified_success),
            "criteria_summary": dict(criteria_summary or {}),
            "task_tier": task_tier,
            "totals": totals.to_dict(),
            "completion_report": (
                dict(completion_report) if completion_report is not None else None
            ),
        }
        if verification_status is not None:
            record["outcome_version"] = 2
            record["verification_status"] = verification_status
            record["verified_success"] = bool(verified_success and verification_status == "passed")
        self._append_record(
            record,
            bucket=self._outcomes,
            ids=self._outcome_ids,
            key=record["outcome_id"],
            item=record,
        )
        return record

    def record_routing_decision(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Append a routing / capability-escalation decision record (never raises).

        Routing records use ``kind="_routing_decision"`` and do not contribute
        to token totals or ``entries()`` (which only returns LLM calls).
        They are co-located in ``token_ledger.jsonl`` so orchestration choices
        are observable alongside spend.
        """
        payload: dict[str, Any] = dict(record)
        payload["kind"] = "_routing_decision"
        payload.setdefault("record_id", uuid.uuid4().hex)
        payload.setdefault("ts", time.time())
        if not payload.get("session_id"):
            payload["session_id"] = self._root_session_id or None
        self._append_record(
            payload,
            bucket=self._routing_decisions,
            ids=self._routing_ids,
            key=payload["record_id"],
            item=payload,
        )
        return payload

    # ── reading ────────────────────────────────────────────────────────

    def entries(
        self,
        *,
        turn_id: str | None = None,
        include_subagents: bool = True,
        agent_id: str | None = None,
        since_ts: float | None = None,
        call_kinds: set[str] | None = None,
    ) -> list[LedgerEntry]:
        """Return a snapshot of ledger entries matching the given filters."""
        with self._lock:
            self._refresh_locked()
            result: list[LedgerEntry] = []
            for entry in self._entries:
                if turn_id is not None and entry.turn_id != turn_id:
                    continue
                if not include_subagents and entry.agent_id is not None:
                    continue
                if agent_id is not None and entry.agent_id != agent_id:
                    continue
                if since_ts is not None and entry.ts < since_ts:
                    continue
                if call_kinds is not None and entry.call_kind not in call_kinds:
                    continue
                result.append(entry)
            return result

    def totals(
        self,
        *,
        turn_id: str | None = None,
        include_subagents: bool = True,
        agent_id: str | None = None,
        since_ts: float | None = None,
    ) -> LedgerTotals:
        """Aggregate token totals (optionally filtered)."""
        with self._lock:
            self._refresh_locked()
            selected: list[LedgerEntry] = []
            for entry in self._entries:
                if turn_id is not None and entry.turn_id != turn_id:
                    continue
                if not include_subagents and entry.agent_id is not None:
                    continue
                if agent_id is not None and entry.agent_id != agent_id:
                    continue
                if since_ts is not None and entry.ts < since_ts:
                    continue
                selected.append(entry)
            return _totals_from_entries(selected)

    def totals_since(
        self,
        *,
        agent_id: str | None = None,
        since_ts: float | None = None,
        include_subagents: bool = True,
    ) -> LedgerTotals:
        return self.totals(
            agent_id=agent_id, since_ts=since_ts, include_subagents=include_subagents
        )

    def outcomes(self) -> list[dict[str, Any]]:
        with self._lock:
            self._refresh_locked()
            return list(self._outcomes)

    def outcome_counts(self) -> dict[str, int]:
        """Legacy success flags described termination, not a known self-test."""
        records = self.outcomes()
        return {
            "turns": len(records),
            "natural_stops": sum(
                (r.get("criteria_summary") or {}).get("stop_reason") == "no_tool_calls"
                for r in records
            ),
            "self_checks_passed": sum(r.get("verification_status") == "passed" for r in records),
            "legacy": sum("verification_status" not in r for r in records),
        }

    def routing_decisions(self) -> list[dict[str, Any]]:
        """Return routing / capability-escalation records in append order."""
        with self._lock:
            self._refresh_locked()
            return [dict(item) for item in self._routing_decisions]


def ledger_totals_dict(ledger: Any) -> dict[str, Any] | None:
    """Return a plain-dict totals snapshot for *ledger* (failure-isolated)."""
    if ledger is None or not hasattr(ledger, "totals"):
        return None
    try:
        totals = ledger.totals()
        if isinstance(totals, dict):
            return dict(totals)
        to_dict = getattr(totals, "to_dict", None)
        if callable(to_dict):
            data = to_dict()
            return dict(data) if isinstance(data, dict) else None
    except Exception:
        pass
    return None


def ledger_path_for_session(session_dir: str | Path) -> Path:
    return Path(session_dir) / LEDGER_FILENAME


def ledger_from_session(session: Any) -> TaskTokenLedger | None:
    """Best-effort lookup of the task ledger attached to a kimi_cli/SDK session."""
    if session is None:
        return None
    try:
        data = getattr(session, "custom_data", None)
        if data is None and hasattr(session, "get_custom_data"):
            data = session.get_custom_data()
        if isinstance(data, Mapping):
            ledger = data.get("_token_ledger")
            if isinstance(ledger, TaskTokenLedger):
                return ledger
    except Exception:
        pass
    try:
        cli = getattr(session, "_cli", None)
        soul = getattr(cli, "soul", None)
        runtime = getattr(soul, "runtime", None) or getattr(soul, "_runtime", None)
        ledger = getattr(runtime, "token_ledger", None)
        if isinstance(ledger, TaskTokenLedger):
            return ledger
    except Exception:
        pass
    try:
        ledger = getattr(session, "_token_ledger", None)
        if isinstance(ledger, TaskTokenLedger):
            return ledger
    except Exception:
        pass
    return None
