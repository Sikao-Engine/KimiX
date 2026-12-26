"""Structured persistent working state.

``WorkingStateStore`` keeps a deterministic, LLM-free snapshot of the active
task at ``<session.dir>/working_state.json``:

* ``goal`` — normalized active task objective
* ``acceptance_criteria`` — synced from ``AcceptanceCriteriaStore``
* ``facts_confirmed`` — ``(statement, evidence_ref)`` pairs backed by evidence
* ``hypotheses`` — unverified working hypotheses (kept strictly separate)
* ``decisions_and_rejections`` — ConstraintLedger entries + explicit decisions
* ``changed_files`` — per-file edit revisions and verification status
* ``checks`` — verification runs with turn, revision and optional scope evidence
* ``tool_errors`` — incidental command failures, separate from verification
* ``blockers`` — active blockers with classification
* ``next_action`` — concise next step from the active in-progress todo

All persistence is atomic (temp file + ``os.replace`` via
:mod:`kimi_cli.utils.io`) and failure-isolated: a broken/read-only session
directory never breaks a turn, a tool call or a compaction.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import orjson
import xxhash

from kimi_cli.utils.io import atomic_write_bytes
from kimi_cli.utils.logging import logger
from kimi_cli.utils.tokens import count_tokens

__all__ = [
    "WORKING_STATE_FILENAME",
    "WorkingStateStore",
    "bind_active_working_state",
    "build_subagent_handoff",
    "get_active_working_state",
    "get_working_state_store",
    "validate_compaction_summary",
    "CompactionValidationResult",
]

WORKING_STATE_FILENAME = "working_state.json"
_MAX_TEXT_CHARS = 500
_MAX_REASON_CHARS = 300
_MAX_CHECKS = 50
_MAX_FACTS = 100
_MAX_HYPOTHESES = 50
_MAX_DECISIONS = 100
_MAX_BLOCKERS = 20
_MAX_CHANGED_FILES = 200


def _now() -> float:
    return time.time()


def _check_verdict(check: Mapping[str, Any]) -> str:
    if check.get("stale"):
        return "STALE"
    if check.get("inconclusive"):
        return "INCONCLUSIVE"
    return "PASS" if check.get("passed") else "FAIL"


def _norm_text(value: Any, *, max_chars: int = _MAX_TEXT_CHARS) -> str:
    text = " ".join(str(value or "").strip().split())
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def _norm_rel_path(path: Any, work_dir: str | Path | None = None) -> str:
    text = str(path or "").strip().replace("\\", "/")
    if not text:
        return ""
    while text.startswith("./"):
        text = text[2:]
    if work_dir is not None:
        try:
            base = Path(str(work_dir)).resolve()
            candidate = Path(text)
            if not candidate.is_absolute():
                candidate = base / candidate
            rel = candidate.resolve().relative_to(base)
            return rel.as_posix()
        except Exception:
            pass
    return text


def _session_dir_of(obj: Any) -> Path | None:
    try:
        if isinstance(obj, (str, Path)):
            return Path(str(obj))
        raw = getattr(obj, "dir", None)
        if raw is not None:
            return Path(str(raw))
        context_file = getattr(obj, "context_file", None)
        if context_file is not None:
            return Path(str(context_file)).parent
    except Exception:
        pass
    return None


def _work_dir_of(obj: Any) -> str | None:
    try:
        raw = getattr(obj, "work_dir", None)
        if raw is not None:
            text = str(raw).strip()
            if text and not text.startswith("<"):
                return text
    except Exception:
        pass
    return None


def _as_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        try:
            data = obj.to_dict()
            if isinstance(data, Mapping):
                return dict(data)
        except Exception:
            pass
    return {}


class WorkingStateStore:
    """Deterministic structured working state persisted per session."""

    FILENAME = WORKING_STATE_FILENAME

    def __init__(
        self,
        session_dir: str | Path | None = None,
        *,
        session: Any | None = None,
        path: str | Path | None = None,
        work_dir: str | Path | None = None,
    ) -> None:
        resolved: Path | None = None
        try:
            if path is not None:
                resolved = Path(str(path))
                if resolved.suffix.lower() != ".json":
                    resolved = resolved / self.FILENAME
            elif session is not None:
                base = _session_dir_of(session)
                if base is not None:
                    resolved = base / self.FILENAME
            elif session_dir is not None:
                raw = Path(str(session_dir))
                if raw.suffix.lower() == ".json":
                    resolved = raw
                else:
                    resolved = raw / self.FILENAME
        except Exception:
            resolved = None
        self._path = resolved
        if work_dir is None and session is not None:
            work_dir = _work_dir_of(session)
        self._work_dir: str | None = (
            str(work_dir) if work_dir is not None and str(work_dir).strip() else None
        )
        self._lock = threading.RLock()
        self.version: int = 2
        self.session_id: str = ""
        self.updated_at: float = 0.0
        self.current_turn_id: str = ""
        self.goal: str = ""
        self.acceptance_criteria: list[dict[str, Any]] = []
        self.facts_confirmed: list[dict[str, Any]] = []
        self.hypotheses: list[dict[str, Any]] = []
        self.decisions_and_rejections: list[dict[str, Any]] = []
        self.changed_files: dict[str, dict[str, Any]] = {}
        self.edit_revision = 0
        self.dropped_turn_checks = False
        self.checks: list[dict[str, Any]] = []
        self.tool_errors: list[dict[str, Any]] = []
        self.blockers: list[dict[str, Any]] = []
        self.next_action: str = ""
        self.last_save_error: str | None = None
        self.reload()

    # ── construction ─────────────────────────────────────────────────────

    @classmethod
    def for_session(
        cls,
        session: Any,
        *,
        path: str | Path | None = None,
        work_dir: str | Path | None = None,
    ) -> WorkingStateStore | None:
        try:
            base = _session_dir_of(session)
            if path is None and base is None:
                return None
            return cls(
                session_dir=base,
                path=path,
                work_dir=work_dir if work_dir is not None else _work_dir_of(session),
            )
        except Exception:
            return None

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def work_dir(self) -> str | None:
        return self._work_dir

    # ── persistence ──────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": int(self.version),
                "session_id": self.session_id,
                "updated_at": self.updated_at,
                "current_turn_id": self.current_turn_id,
                "goal": self.goal,
                "acceptance_criteria": [dict(item) for item in self.acceptance_criteria],
                "facts_confirmed": [dict(item) for item in self.facts_confirmed],
                "hypotheses": [
                    item if isinstance(item, str) else dict(item)
                    for item in self.hypotheses
                ],
                "decisions_and_rejections": [
                    dict(item) for item in self.decisions_and_rejections
                ],
                "changed_files": {
                    path: dict(entry) for path, entry in self.changed_files.items()
                },
                "edit_revision": self.edit_revision,
                "dropped_turn_checks": self.dropped_turn_checks,
                "checks": [dict(item) for item in self.checks],
                "tool_errors": [dict(item) for item in self.tool_errors],
                "blockers": [dict(item) for item in self.blockers],
                "next_action": self.next_action,
            }

    snapshot = to_dict

    def reload(self) -> None:
        with self._lock:
            path = self._path
            if path is None:
                return
            try:
                if not path.is_file():
                    return
                data = orjson.loads(path.read_bytes())
                if not isinstance(data, Mapping):
                    return
                self.version = max(2, int(data.get("version") or 1))
                self.edit_revision = int(data.get("edit_revision") or 0)
                self.dropped_turn_checks = bool(data.get("dropped_turn_checks"))
                self.session_id = str(data.get("session_id") or "")
                raw_updated = data.get("updated_at")
                self.updated_at = (
                    float(raw_updated)
                    if isinstance(raw_updated, (int, float))
                    and not isinstance(raw_updated, bool)
                    else 0.0
                )
                self.current_turn_id = str(data.get("current_turn_id") or "")
                self.goal = _norm_text(data.get("goal") or "")
                self.acceptance_criteria = [
                    dict(item)
                    for item in (data.get("acceptance_criteria") or [])
                    if isinstance(item, Mapping)
                ]
                self.facts_confirmed = [
                    dict(item)
                    for item in (data.get("facts_confirmed") or [])
                    if isinstance(item, Mapping)
                ]
                self.hypotheses = [
                    str(item) if isinstance(item, str) else dict(item)
                    for item in (data.get("hypotheses") or [])
                    if isinstance(item, (str, Mapping))
                ]
                self.decisions_and_rejections = [
                    dict(item)
                    for item in (data.get("decisions_and_rejections") or [])
                    if isinstance(item, Mapping)
                ]
                changed = data.get("changed_files")
                if isinstance(changed, Mapping):
                    files: dict[str, dict[str, Any]] = {}
                    for key, value in changed.items():
                        if not isinstance(key, str) or not key.strip():
                            continue
                        entry = dict(value) if isinstance(value, Mapping) else {}
                        files[key] = self._normalize_file_entry(entry)
                    self.changed_files = files
                self.checks = [
                    dict(item)
                    for item in (data.get("checks") or [])
                    if isinstance(item, Mapping)
                ]
                self.tool_errors = [
                    dict(item)
                    for item in (data.get("tool_errors") or [])
                    if isinstance(item, Mapping)
                ]
                self.blockers = [
                    dict(item)
                    for item in (data.get("blockers") or [])
                    if isinstance(item, Mapping)
                ]
                self.next_action = _norm_text(data.get("next_action") or "")
            except Exception as exc:  # noqa: BLE001 — failure-isolated
                self.last_save_error = f"load failed: {exc}"
                logger.warning(
                    "Failed to load working state from {path}: {err}",
                    path=path,
                    err=exc,
                )

    load = reload

    def save(self) -> bool:
        """Atomically persist the working state; returns False on I/O error."""
        with self._lock:
            path = self._path
            if path is None:
                return True
            try:
                self.updated_at = _now()
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = self.to_dict()
                atomic_write_bytes(
                    path,
                    orjson.dumps(payload, option=orjson.OPT_INDENT_2),
                )
                self.last_save_error = None
                return True
            except Exception as exc:  # noqa: BLE001 — never break a turn
                self.last_save_error = str(exc)
                logger.warning(
                    "Failed to persist working state to {path}: {err}",
                    path=path,
                    err=exc,
                )
                return False

    # ── normalizers ──────────────────────────────────────────────────────

    @staticmethod
    def _normalize_file_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
        edits = entry.get("edits", 0)
        last_verified = entry.get("last_verified_ok")
        return {
            "edit_revision": int(entry.get("edit_revision") or 0),
            "turn_id": str(entry.get("turn_id") or ""),
            # Legacy booleans came from unscoped task checks. Keep them for
            # compatibility but never present them as file-level evidence.
            "verification_status": str(entry.get("verification_status") or "unknown"),
            "failed_checks": list(entry.get("failed_checks") or []),
            "edits": (
                int(edits)
                if isinstance(edits, (int, float)) and not isinstance(edits, bool)
                else 0
            ),
            "diff_artifact_id": (
                str(entry["diff_artifact_id"])
                if entry.get("diff_artifact_id")
                else None
            ),
            "last_verified_ok": (
                bool(last_verified) if last_verified is not None else None
            ),
            "reason": _norm_text(entry.get("reason") or "", max_chars=_MAX_REASON_CHARS),
        }

    # ── turn / step lifecycle ────────────────────────────────────────────

    def begin_turn(
        self,
        turn_id: str,
        *,
        goal: str | None = None,
        update_goal: bool = True,
    ) -> None:
        with self._lock:
            if turn_id:
                if self.current_turn_id != str(turn_id):
                    self.dropped_turn_checks = False
                self.current_turn_id = str(turn_id)
            if goal is not None and update_goal:
                normalized = _norm_text(goal)
                if normalized:
                    self.goal = normalized
            self.save()

    def set_goal(self, goal: str) -> None:
        with self._lock:
            normalized = _norm_text(goal)
            if normalized:
                self.goal = normalized
                self.save()

    def set_session_id(self, session_id: str) -> None:
        with self._lock:
            self.session_id = str(session_id or "")
            self.save()

    # ── facts vs hypotheses ──────────────────────────────────────────────

    def record_fact(self, statement: str, evidence_ref: str) -> None:
        text = _norm_text(statement)
        evidence = _norm_text(evidence_ref, max_chars=300)
        if not text:
            return
        with self._lock:
            for item in self.facts_confirmed:
                if (
                    item.get("statement") == text
                    and item.get("evidence_ref") == evidence
                ):
                    return
            self.facts_confirmed.append(
                {
                    "statement": text,
                    "evidence_ref": evidence,
                    "ts": _now(),
                }
            )
            if len(self.facts_confirmed) > _MAX_FACTS:
                del self.facts_confirmed[: len(self.facts_confirmed) - _MAX_FACTS]
            self.save()

    add_fact = record_fact

    def record_hypothesis(self, statement: str) -> None:
        text = _norm_text(statement)
        if not text:
            return
        with self._lock:
            if any(
                (item.get("statement") if isinstance(item, Mapping) else str(item))
                == text
                for item in self.hypotheses
            ):
                return
            self.hypotheses.append(text)
            if len(self.hypotheses) > _MAX_HYPOTHESES:
                del self.hypotheses[: len(self.hypotheses) - _MAX_HYPOTHESES]
            self.save()

    @property
    def facts(self) -> list[tuple[str, str]]:
        """``(statement, evidence_ref)`` view over confirmed facts."""
        with self._lock:
            return [
                (str(item.get("statement", "")), str(item.get("evidence_ref", "")))
                for item in self.facts_confirmed
            ]

    add_hypothesis = record_hypothesis

    def confirm_hypothesis(self, statement_or_index: str | int, evidence_ref: str) -> None:
        with self._lock:
            removed: str | None = None
            if isinstance(statement_or_index, int) and not isinstance(
                statement_or_index, bool
            ):
                idx = statement_or_index
                if 0 <= idx < len(self.hypotheses):
                    item = self.hypotheses.pop(idx)
                    removed = (
                        item.get("statement")
                        if isinstance(item, Mapping)
                        else str(item)
                    )
            else:
                needle = _norm_text(statement_or_index)
                for idx, item in enumerate(self.hypotheses):
                    candidate = (
                        item.get("statement")
                        if isinstance(item, Mapping)
                        else str(item)
                    )
                    if candidate == needle:
                        self.hypotheses.pop(idx)
                        removed = candidate
                        break
            if removed:
                text = removed
                evidence = _norm_text(evidence_ref, max_chars=300)
                if not any(
                    item.get("statement") == text
                    and item.get("evidence_ref") == evidence
                    for item in self.facts_confirmed
                ):
                    self.facts_confirmed.append(
                        {"statement": text, "evidence_ref": evidence, "ts": _now()}
                    )
            self.save()

    # ── decisions / rejections / constraints sync ────────────────────────

    def add_decision(
        self,
        text: str,
        *,
        kind: str = "decision",
        source: str = "explicit",
        status: str = "active",
    ) -> None:
        clean = _norm_text(text)
        if not clean:
            return
        with self._lock:
            for item in self.decisions_and_rejections:
                if item.get("text") == clean and item.get("kind") == kind:
                    return
            self.decisions_and_rejections.append(
                {
                    "text": clean,
                    "kind": kind,
                    "source": source,
                    "status": status,
                    "ts": _now(),
                }
            )
            if len(self.decisions_and_rejections) > _MAX_DECISIONS:
                del self.decisions_and_rejections[: len(self.decisions_and_rejections) - _MAX_DECISIONS]
            self.save()

    def add_rejection(self, text: str, *, reason: str = "") -> None:
        clean = _norm_text(text)
        if not clean:
            return
        if reason:
            clean = _norm_text(f"Rejected: {clean} ({_norm_text(reason, max_chars=160)})")
        self.add_decision(clean, kind="rejected", source="explicit")

    def sync_constraints(self, ledger: Any | None) -> None:
        """Sync active ConstraintLedger entries while keeping explicit items."""
        if ledger is None:
            return
        entries: list[Any] = []
        try:
            if hasattr(ledger, "active_entries") and callable(ledger.active_entries):
                entries = list(ledger.active_entries())
            elif isinstance(ledger, Iterable) and not isinstance(ledger, (str, bytes)):
                entries = list(ledger)
        except Exception:
            return
        synced: list[dict[str, Any]] = []
        for entry in entries:
            if isinstance(entry, Mapping):
                text = _norm_text(entry.get("text") or "")
                kind = str(entry.get("kind") or "constraint")
                entry_id = entry.get("id")
            else:
                text = _norm_text(getattr(entry, "text", "") or "")
                kind = str(getattr(entry, "kind", "constraint") or "constraint")
                entry_id = getattr(entry, "id", None)
            if not text:
                continue
            synced.append(
                {
                    "text": text,
                    "kind": kind,
                    "source": "constraint_ledger",
                    "status": "active",
                    "id": str(entry_id) if entry_id is not None else None,
                }
            )
        with self._lock:
            explicit = [
                item
                for item in self.decisions_and_rejections
                if item.get("source") != "constraint_ledger"
            ]
            merged = synced + explicit
            changed = merged != self.decisions_and_rejections
            if changed:
                self.decisions_and_rejections = merged[:_MAX_DECISIONS]
                self.save()

    # ── acceptance criteria sync ─────────────────────────────────────────

    def sync_acceptance_criteria(self, source: Any | None) -> None:
        if source is None:
            return
        items: list[Any] = []
        try:
            active = getattr(source, "active_criteria", None)
            if callable(active):
                items = list(active())
            elif isinstance(source, Iterable) and not isinstance(source, (str, bytes)):
                items = list(source)
        except Exception:
            return
        normalized: list[dict[str, Any]] = []
        for item in items:
            if isinstance(item, Mapping):
                cid = str(item.get("id") or "")
                text = _norm_text(item.get("text") or item.get("description") or "")
                status = str(item.get("status") or "pending")
                justification = _norm_text(
                    item.get("justification") or "", max_chars=200
                )
                satisfied = item.get("satisfied")
                if not isinstance(satisfied, bool):
                    satisfied = status in ("verified", "waived", "blocked")
            else:
                cid = str(getattr(item, "id", "") or "")
                text = _norm_text(getattr(item, "text", "") or "")
                status = str(getattr(item, "status", "pending") or "pending")
                justification = _norm_text(
                    getattr(item, "justification", "") or "", max_chars=200
                )
                is_satisfied = getattr(item, "is_satisfied", None)
                satisfied = bool(is_satisfied()) if callable(is_satisfied) else (
                    status in ("verified", "waived", "blocked")
                )
            if not cid and not text:
                continue
            normalized.append(
                {
                    "id": cid,
                    "text": text,
                    "status": status,
                    "satisfied": bool(satisfied),
                    "justification": justification,
                }
            )
        with self._lock:
            if normalized != self.acceptance_criteria:
                self.acceptance_criteria = normalized
                self.save()

    def unmet_criteria(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(item)
                for item in self.acceptance_criteria
                if not item.get("satisfied")
            ]

    # ── changed files ────────────────────────────────────────────────────

    def _rel(self, path: Any) -> str:
        return _norm_rel_path(path, self._work_dir)

    def file_versions(self) -> dict[str, int]:
        """Snapshot before running a check. Scope must come from separate evidence."""
        with self._lock:
            return {path: entry["edit_revision"] for path, entry in self.changed_files.items()}

    def _invalidate_file(self, entry: dict[str, Any]) -> None:
        entry["edit_revision"] = self.edit_revision
        entry["diff_artifact_id"] = None
        entry["failed_checks"] = []
        entry["last_verified_ok"] = False
        if entry.get("verification_status") in ("verified", "failed", "stale"):
            entry["verification_status"] = "stale"
        else:
            entry["verification_status"] = "untested"

    def note_unscoped_edit(self) -> None:
        """An unknown write may invalidate any previous or in-flight check."""
        with self._lock:
            self.edit_revision += 1
            for entry in self.changed_files.values():
                self._invalidate_file(entry)
            for check in self.checks:
                check["stale"] = True
            self.save()

    def record_edit(
        self,
        path: str | Path,
        *,
        edits: int = 1,
        reason: str = "",
        diff_artifact_id: str | None = None,
        verified_ok: bool | None = None,
    ) -> None:
        rel = self._rel(path)
        if not rel:
            return
        with self._lock:
            entry = self.changed_files.get(rel)
            if entry is None:
                entry = {
                    "edits": 0,
                    "diff_artifact_id": None,
                    "last_verified_ok": None,
                    "verification_status": "untested",
                    "reason": "",
                }
                self.changed_files[rel] = entry
            if edits:
                self.edit_revision += 1
                self._invalidate_file(entry)
                for check in self.checks:
                    versions = check.get("file_versions")
                    if not versions or rel in versions:
                        check["stale"] = True
                # Only an observed path belongs in this turn's edited_files.
                entry["turn_id"] = self.current_turn_id
                entry["edits"] = int(entry.get("edits") or 0) + int(edits)
            reason_text = _norm_text(reason, max_chars=_MAX_REASON_CHARS)
            if reason_text:
                entry["reason"] = reason_text
            if diff_artifact_id:
                entry["diff_artifact_id"] = str(diff_artifact_id)
            if verified_ok is not None:
                entry["last_verified_ok"] = bool(verified_ok)
                entry["verification_status"] = "verified" if verified_ok else "failed"
                entry["failed_checks"] = []
            entry = self._normalize_file_entry(entry)
            self.changed_files[rel] = entry
            # Preserve a bounded map (evict oldest insertion order).
            while len(self.changed_files) > _MAX_CHANGED_FILES:
                oldest = next(iter(self.changed_files))
                self.changed_files.pop(oldest, None)
            self.save()

    def set_file_reason(self, path: str | Path, reason: str) -> None:
        rel = self._rel(path)
        reason_text = _norm_text(reason, max_chars=_MAX_REASON_CHARS)
        if not rel or not reason_text:
            return
        with self._lock:
            entry = self.changed_files.get(rel)
            if entry is None:
                entry = {
                    "edits": 0,
                    "diff_artifact_id": None,
                    "last_verified_ok": None,
                    "verification_status": "untested",
                    "reason": reason_text,
                }
            else:
                entry = dict(entry)
                entry["reason"] = reason_text
            self.changed_files[rel] = self._normalize_file_entry(entry)
            self.save()

    def mark_file_verified(self, path: str | Path, ok: bool = True) -> None:
        rel = self._rel(path)
        if not rel:
            return
        with self._lock:
            entry = self.changed_files.get(rel)
            if entry is None:
                return
            entry = dict(entry)
            entry["last_verified_ok"] = bool(ok)
            entry["verification_status"] = "verified" if ok else "failed"
            entry["failed_checks"] = []
            self.changed_files[rel] = self._normalize_file_entry(entry)
            self.save()

    # ── checks / blockers ────────────────────────────────────────────────

    def _apply_file_check(
        self, versions: Mapping[str, int], command_id: str, passed: bool
    ) -> None:
        """Apply only matching revisions. Each failed check needs its own retry."""
        for path, revision in versions.items():
            entry = self.changed_files.get(path)
            if entry is None or entry.get("edit_revision") != revision:
                continue
            failures = set(entry["failed_checks"])
            if passed:
                failures.discard(command_id)
            elif len(failures) < _MAX_CHECKS or command_id in failures:
                failures.add(command_id)
            else:
                # Stay conservative if the list of outstanding failures overflowed.
                failures.add("overflow")
            entry["failed_checks"] = sorted(failures)
            entry["last_verified_ok"] = not failures
            entry["verification_status"] = "failed" if failures else "verified"

    def record_check(
        self,
        cmd: str,
        exit_code: int | None,
        *,
        passed: bool | None = None,
        artifact_id: str | None = None,
        ts: float | None = None,
        tool: str = "",
        verification: bool = True,
        covered_files: Iterable[str | Path] | None = None,
        scope_source: str = "",
        file_versions: Mapping[str, int] | Mapping[Path, int] | None = None,
        edit_revision: int | None = None,
        inconclusive: bool = False,
        test_count: int | None = None,
    ) -> None:
        """Record an execution. Only explicit, versioned coverage updates files.

        Capture ``file_versions()`` and ``edit_revision`` before execution when
        results may arrive after another edit. The former describes the inputs,
        not the scope. Supply ``covered_files`` from real targets or a report.
        """
        command = _norm_text(cmd, max_chars=300)
        if not command:
            return
        if passed is None:
            inconclusive = inconclusive or exit_code is None
            passed = exit_code == 0
        if passed and test_count == 0:
            inconclusive = True
        passed = bool(passed) and not inconclusive
        command_id = xxhash.xxh64_hexdigest(cmd.encode())
        check: dict[str, Any] = {
            "cmd": command,
            "command_id": command_id,
            "exit_code": exit_code,
            "passed": passed,
            "artifact_id": str(artifact_id) if artifact_id else None,
            "ts": float(ts) if ts is not None else _now(),
            "tool": str(tool or ""),
            "verification": verification,
        }
        with self._lock:
            check["turn_id"] = self.current_turn_id
            if not verification:
                if not passed:
                    self.tool_errors.append(check)
                    del self.tool_errors[:-_MAX_CHECKS]
                    self.save()
                return
            if isinstance(covered_files, str):
                covered_files = (covered_files,)
            scope = {self._rel(path) for path in covered_files or ()} - {""}
            versions: dict[str, int] = {}
            if scope and file_versions:
                for path, version in file_versions.items():
                    rel = str(path) if path in self.changed_files else self._rel(path)
                    if rel in scope and type(version) is int:
                        versions[rel] = version
            revision = self.edit_revision if edit_revision is None else edit_revision
            stale = (
                any(
                    self.changed_files.get(rel, {}).get("edit_revision") != version
                    for rel, version in versions.items()
                )
                if versions
                else revision != self.edit_revision
            )
            check.update(
                edit_revision=revision,
                covered_files=sorted(scope),
                scope_source=_norm_text(scope_source, max_chars=100),
                file_versions=versions,
                stale=stale,
                inconclusive=inconclusive,
                test_count=test_count,
            )
            self.checks.append(check)
            if len(self.checks) > _MAX_CHECKS:
                if self.checks[0].get("turn_id") == self.current_turn_id:
                    self.dropped_turn_checks = True
                del self.checks[:-_MAX_CHECKS]
            if versions and not inconclusive:
                self._apply_file_check(versions, command_id, passed)
            if stale or inconclusive:
                self.save()
                return
            # Resolve/raise failing-check blockers keyed by the command.
            self.blockers = [
                b
                for b in self.blockers
                if not (
                    b.get("classification") == "failing_check"
                    and b.get("key") in (command_id, command.lower())
                )
            ]
            if not passed:
                exit_part = f"exit {exit_code}" if exit_code is not None else "failed"
                self.blockers.append(
                    {
                        "text": _norm_text(
                            f"`{command}` failed ({exit_part})", max_chars=300
                        ),
                        "classification": "failing_check",
                        "key": command_id,
                        "ts": _now(),
                    }
                )
                if len(self.blockers) > _MAX_BLOCKERS:
                    del self.blockers[: len(self.blockers) - _MAX_BLOCKERS]
            self.save()

    def record_blocker(
        self,
        text: str,
        *,
        classification: str = "unknown",
        key: str | None = None,
    ) -> None:
        clean = _norm_text(text, max_chars=300)
        if not clean:
            return
        with self._lock:
            for item in self.blockers:
                if item.get("text") == clean:
                    return
            self.blockers.append(
                {
                    "text": clean,
                    "classification": str(classification or "unknown"),
                    "key": str(key) if key else None,
                    "ts": _now(),
                }
            )
            if len(self.blockers) > _MAX_BLOCKERS:
                del self.blockers[: len(self.blockers) - _MAX_BLOCKERS]
            self.save()

    def clear_blockers(self) -> None:
        with self._lock:
            if self.blockers:
                self.blockers = []
                self.save()

    def sync_blocker_report(self, report: Mapping[str, Any] | None) -> None:
        if not isinstance(report, Mapping):
            return
        blocker_type = str(report.get("blocker_type") or "blocker")
        message = (
            report.get("summary")
            or report.get("message")
            or report.get("recommended_user_action")
            or ""
        )
        if message:
            self.record_blocker(str(message), classification=blocker_type)

    # ── next action / todo sync ──────────────────────────────────────────

    def set_next_action(self, text: str) -> None:
        normalized = _norm_text(text, max_chars=300)
        with self._lock:
            if normalized != self.next_action:
                self.next_action = normalized
                self.save()

    def sync_next_action(self, todos: Sequence[Any] | None) -> None:
        if todos is None:
            return
        flat: list[Any] = []

        def walk(items: Any) -> None:
            if not isinstance(items, (list, tuple)):
                return
            for item in items:
                flat.append(item)
                walk(getattr(item, "children", None) or (
                    item.get("children") if isinstance(item, Mapping) else None
                ))

        walk(todos)
        chosen = ""
        for status in ("in_progress", "pending"):
            for item in flat:
                if isinstance(item, Mapping):
                    item_status = item.get("status")
                    title = item.get("title") or item.get("content")
                else:
                    item_status = getattr(item, "status", None)
                    title = getattr(item, "title", None) or getattr(
                        item, "content", None
                    )
                if item_status == status and title:
                    chosen = _norm_text(title, max_chars=300)
                    break
            if chosen:
                break
        self.set_next_action(chosen)

    # ── batch sync helper ────────────────────────────────────────────────

    def sync_sources(
        self,
        *,
        acceptance: Any | None = None,
        constraints: Any | None = None,
        todos: Sequence[Any] | None = None,
        blocker_report: Mapping[str, Any] | None = None,
        goal: str | None = None,
    ) -> None:
        if goal is not None:
            normalized = _norm_text(goal)
            if normalized:
                self.goal = normalized
        if acceptance is not None:
            self.sync_acceptance_criteria(acceptance)
        if constraints is not None:
            self.sync_constraints(constraints)
        if todos is not None:
            self.sync_next_action(todos)
        if blocker_report is not None:
            self.sync_blocker_report(blocker_report)
        self.save()

    # ── renderers ────────────────────────────────────────────────────────

    def _render_lines(self) -> list[str]:
        lines: list[str] = ["## Working State"]
        if self.goal:
            lines.append(f"Goal: {_norm_text(self.goal, max_chars=240)}")
        if self.next_action:
            lines.append(f"Next action: {_norm_text(self.next_action, max_chars=240)}")
        active_criteria = list(self.acceptance_criteria)
        if active_criteria:
            lines.append("Acceptance criteria:")
            for item in active_criteria[:8]:
                mark = "x" if item.get("satisfied") else " "
                lines.append(
                    f"- [{mark}] {item.get('id', '?')}: "
                    f"{_norm_text(item.get('text', ''), max_chars=140)} "
                    f"({item.get('status', 'pending')})"
                )
            if len(active_criteria) > 8:
                lines.append(f"- … and {len(active_criteria) - 8} more")
        if self.changed_files:
            lines.append("Changed files:")
            for rel, entry in list(self.changed_files.items())[:12]:
                bits = [f"{int(entry.get('edits') or 0)} edits"]
                bits.append(entry.get("verification_status", "unknown"))
                if entry.get("diff_artifact_id"):
                    bits.append(f"diff={entry['diff_artifact_id']}")
                reason = entry.get("reason")
                if reason:
                    bits.append(f"reason: {_norm_text(reason, max_chars=120)}")
                lines.append(f"- `{rel}` ({'; '.join(bits)})")
            if len(self.changed_files) > 12:
                lines.append(f"- … and {len(self.changed_files) - 12} more")
        if self.checks:
            lines.append("Checks:")
            for check in self.checks[-6:]:
                verdict = _check_verdict(check)
                exit_code = check.get("exit_code")
                exit_part = f"exit {exit_code}" if exit_code is not None else "exit ?"
                art = (
                    f" [{check['artifact_id']}]" if check.get("artifact_id") else ""
                )
                lines.append(
                    f"- `{_norm_text(check.get('cmd', ''), max_chars=140)}` -> "
                    f"{exit_part} ({verdict}){art}"
                )
        if self.blockers:
            lines.append("Blockers:")
            for blocker in self.blockers[:6]:
                lines.append(
                    f"- [{blocker.get('classification', 'unknown')}] "
                    f"{_norm_text(blocker.get('text', ''), max_chars=180)}"
                )
        if self.facts_confirmed:
            lines.append("Facts confirmed:")
            for fact in self.facts_confirmed[:8]:
                lines.append(
                    f"- {_norm_text(fact.get('statement', ''), max_chars=180)} "
                    f"[evidence: {_norm_text(fact.get('evidence_ref', ''), max_chars=120)}]"
                )
        if self.hypotheses:
            lines.append("Hypotheses (unverified):")
            for item in self.hypotheses[:6]:
                statement = (
                    item.get("statement") if isinstance(item, Mapping) else str(item)
                )
                lines.append(f"- {_norm_text(statement, max_chars=180)}")
        if self.decisions_and_rejections:
            lines.append("Decisions & rejections:")
            for item in self.decisions_and_rejections[:8]:
                lines.append(
                    f"- [{item.get('kind', 'decision')}] "
                    f"{_norm_text(item.get('text', ''), max_chars=180)}"
                )
        return lines

    @staticmethod
    def _fit_lines(lines: list[str], max_tokens: int) -> list[str]:
        if max_tokens <= 0:
            return []
        if not lines:
            return []
        # Drop lines from the tail (lowest-priority sections) until it fits.
        kept = list(lines)
        while len(kept) > 1 and count_tokens("\n".join(kept)) > max_tokens:
            kept.pop()
        joined = "\n".join(kept)
        if count_tokens(joined) <= max_tokens:
            return kept
        # Single oversized line: binary-search a character cut.
        lo, hi = 0, len(joined)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if count_tokens(joined[:mid]) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        cut = joined[:lo].rstrip()
        return [cut] if cut else []

    def render_compact(self, max_tokens: int = 450) -> str:
        """Render a compact Markdown snapshot strictly within *max_tokens*."""
        with self._lock:
            try:
                lines = self._render_lines()
                kept = self._fit_lines(lines, int(max_tokens))
                return "\n".join(kept)
            except Exception:  # noqa: BLE001 — renderer must never raise
                return ""

    def render_anchor(self, max_tokens: int = 220) -> str:
        """Render the deterministic evidence footer used by compaction validation."""
        with self._lock:
            try:
                lines: list[str] = []
                if self.goal:
                    lines.append(f"- Goal: {_norm_text(self.goal, max_chars=160)}")
                if self.changed_files:
                    paths = [
                        f"`{rel}` ({int(entry.get('edits') or 0)} edits)"
                        for rel, entry in list(self.changed_files.items())[:10]
                    ]
                    if len(self.changed_files) > 10:
                        paths.append(f"+{len(self.changed_files) - 10} more")
                    lines.append("- Changed files: " + ", ".join(paths))
                latest = self.checks[-1] if self.checks else None
                if latest is not None:
                    exit_code = latest.get("exit_code")
                    exit_part = (
                        f"exit {exit_code}" if exit_code is not None else "exit ?"
                    )
                    verdict = _check_verdict(latest)
                    art = (
                        f", artifact `{latest['artifact_id']}`"
                        if latest.get("artifact_id")
                        else ""
                    )
                    lines.append(
                        f"- Latest check: `{_norm_text(latest.get('cmd', ''), max_chars=140)}` "
                        f"-> {exit_part} ({verdict}{art})"
                    )
                    failing = next(
                        (c for c in reversed(self.checks) if _check_verdict(c) == "FAIL"),
                        None,
                    )
                    if failing is not None and failing is not latest:
                        f_exit = failing.get("exit_code")
                        f_exit_part = (
                            f"exit {f_exit}" if f_exit is not None else "failed"
                        )
                        lines.append(
                            f"- Latest failing check: `{_norm_text(failing.get('cmd', ''), max_chars=140)}` "
                            f"-> {f_exit_part}"
                        )
                    elif failing is not None and not failing.get("passed"):
                        lines.append("- Latest failing check: same command failed")
                elif self.checks == [] and self.changed_files:
                    lines.append("- Verification: no checks recorded yet (unverified)")
                if self.acceptance_criteria:
                    criteria_bits: list[str] = []
                    for item in self.acceptance_criteria[:6]:
                        mark = "x" if item.get("satisfied") else " "
                        criteria_bits.append(
                            f"[{mark}] {item.get('id', '?')}: "
                            f"{_norm_text(item.get('text', ''), max_chars=90)}"
                        )
                    if len(self.acceptance_criteria) > 6:
                        criteria_bits.append(
                            f"+{len(self.acceptance_criteria) - 6} more"
                        )
                    lines.append("- Acceptance criteria: " + "; ".join(criteria_bits))
                if self.blockers:
                    lines.append(
                        "- Blockers: "
                        + "; ".join(
                            _norm_text(b.get("text", ""), max_chars=120)
                            for b in self.blockers[:4]
                        )
                    )
                if self.next_action:
                    lines.append(
                        f"- Next action: {_norm_text(self.next_action, max_chars=160)}"
                    )
                if not lines:
                    return ""
                kept = self._fit_lines(lines, int(max_tokens))
                return "\n".join(kept)
            except Exception:  # noqa: BLE001
                return ""

    def handoff_summary(self, max_tokens: int = 180) -> str:
        """Compact handoff block returned to a parent agent after a subagent run."""
        with self._lock:
            try:
                lines: list[str] = []
                if self.goal:
                    lines.append(f"- Goal: {_norm_text(self.goal, max_chars=140)}")
                if self.changed_files:
                    lines.append(
                        "- Changed files: "
                        + ", ".join(
                            f"`{rel}` ({int(entry.get('edits') or 0)} edits, "
                            f"{entry.get('verification_status', 'unknown')})"
                            for rel, entry in list(self.changed_files.items())[:8]
                        )
                    )
                if self.checks:
                    latest = self.checks[-1]
                    exit_code = latest.get("exit_code")
                    exit_part = (
                        f"exit {exit_code}" if exit_code is not None else "exit ?"
                    )
                    lines.append(
                        f"- Latest check: `{_norm_text(latest.get('cmd', ''), max_chars=120)}` "
                        f"-> {exit_part} ({_check_verdict(latest)})"
                    )
                    if scope := latest.get("covered_files"):
                        paths = ", ".join(str(p) for p in scope[:4])
                        source = latest.get("scope_source") or "explicit"
                        lines.append(f"- Scope ({source}): {_norm_text(paths, max_chars=120)}")
                if self.blockers:
                    lines.append(
                        "- Blockers: "
                        + "; ".join(
                            _norm_text(b.get("text", ""), max_chars=100)
                            for b in self.blockers[:3]
                        )
                    )
                if self.next_action:
                    lines.append(
                        f"- Next action: {_norm_text(self.next_action, max_chars=120)}"
                    )
                if not lines:
                    return ""
                kept = self._fit_lines(lines, int(max_tokens))
                return "\n".join(kept)
            except Exception:  # noqa: BLE001
                return ""


# ── session singleton / active contextvar ────────────────────────────────

_WORKING_STATE_CACHE: dict[str, WorkingStateStore] = {}
_WORKING_STATE_LOCK = threading.Lock()


def get_working_state_store(
    session: Any,
    *,
    path: str | Path | None = None,
    work_dir: str | Path | None = None,
) -> WorkingStateStore | None:
    """Return the cached WorkingStateStore for *session* (failure-isolated)."""
    if session is None:
        return None
    try:
        if path is None:
            custom = getattr(session, "custom_data", None)
            if isinstance(custom, dict):
                existing = custom.get("_working_state_store")
                if isinstance(existing, WorkingStateStore):
                    return existing
        store = WorkingStateStore.for_session(session, path=path, work_dir=work_dir)
        if store is None:
            return None
        if path is None:
            custom = getattr(session, "custom_data", None)
            if isinstance(custom, dict):
                custom["_working_state_store"] = store
        return store
    except Exception:
        return None


_active_working_state: ContextVar[WorkingStateStore | None] = ContextVar(
    "kimi_active_working_state", default=None
)


def set_active_working_state(store: WorkingStateStore | None) -> Any:
    return _active_working_state.set(store)


def reset_active_working_state(token: Any) -> None:
    with contextlib.suppress(Exception):
        _active_working_state.reset(token)


def get_active_working_state() -> WorkingStateStore | None:
    try:
        return _active_working_state.get()
    except Exception:
        return None


@contextmanager
def bind_active_working_state(store: WorkingStateStore | None) -> Iterator[Any]:
    token = _active_working_state.set(store)
    try:
        yield store
    finally:
        _active_working_state.reset(token)


# ── compaction summary validation ────────────────────────────────────────

REQUIRED_SUMMARY_HEADINGS = (
    "## Decisions & Conclusions",
    "## Verification Status",
)
WORKING_STATE_ANCHOR_HEADING = "## Working State Anchor"


class CompactionValidationResult:
    """Structured result of :func:`validate_compaction_summary`."""

    __slots__ = (
        "summary",
        "valid",
        "missing_headings",
        "missing_evidence",
        "appended_anchor",
    )

    def __init__(
        self,
        summary: str,
        valid: bool,
        missing_headings: list[str],
        missing_evidence: list[str],
        appended_anchor: bool,
    ) -> None:
        self.summary = summary
        self.valid = valid
        self.missing_headings = missing_headings
        self.missing_evidence = missing_evidence
        self.appended_anchor = appended_anchor

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "missing_headings": list(self.missing_headings),
            "missing_evidence": list(self.missing_evidence),
            "appended_anchor": self.appended_anchor,
        }


def _state_view(working_state: Any) -> dict[str, Any]:
    """Normalize a WorkingStateStore/dict/snapshot into plain dict fields."""
    if working_state is None:
        return {}
    if isinstance(working_state, WorkingStateStore):
        return working_state.to_dict()
    if isinstance(working_state, Mapping):
        data = dict(working_state)
        return data
    if hasattr(working_state, "to_dict") and callable(working_state.to_dict):
        try:
            data = working_state.to_dict()
            if isinstance(data, Mapping):
                return dict(data)
        except Exception:
            pass
    # Fallback: attribute access
    result: dict[str, Any] = {}
    for key in (
        "goal",
        "acceptance_criteria",
        "facts_confirmed",
        "hypotheses",
        "decisions_and_rejections",
        "changed_files",
        "checks",
        "blockers",
        "next_action",
    ):
        if hasattr(working_state, key):
            with contextlib.suppress(Exception):
                result[key] = getattr(working_state, key)
    return result


def _anchor_from_state(view: Mapping[str, Any], max_tokens: int = 220) -> str:
    """Build the deterministic anchor from a plain state view."""
    # Reuse WorkingStateStore renderer by hydrating a temporary in-memory store.
    temp = WorkingStateStore(path=None)
    try:
        temp.goal = _norm_text(view.get("goal") or "")
        temp.next_action = _norm_text(view.get("next_action") or "")
        criteria = view.get("acceptance_criteria") or []
        temp.acceptance_criteria = [
            dict(item) for item in criteria if isinstance(item, Mapping)
        ]
        changed = view.get("changed_files") or {}
        if isinstance(changed, Mapping):
            temp.changed_files = {
                str(k): temp._normalize_file_entry(
                    v if isinstance(v, Mapping) else {}
                )
                for k, v in changed.items()
                if str(k).strip()
            }
        checks = view.get("checks") or []
        temp.checks = [dict(c) for c in checks if isinstance(c, Mapping)]
        blockers = view.get("blockers") or []
        temp.blockers = [dict(b) for b in blockers if isinstance(b, Mapping)]
        return temp.render_anchor(max_tokens=max_tokens)
    except Exception:
        return ""


def _evidence_missing(summary: str, view: Mapping[str, Any]) -> list[str]:
    """Return deterministic evidence items omitted from *summary*."""
    missing: list[str] = []
    summary_lower = summary.lower()
    # 1. Changed files
    changed = view.get("changed_files") or {}
    if isinstance(changed, Mapping):
        for rel in changed:
            path = str(rel)
            if not path:
                continue
            base = Path(path).name
            if path not in summary and base not in summary:
                missing.append(f"changed_file:{path}")
    # 2. Latest verification status + failing check
    checks = view.get("checks") or []
    check_list = [c for c in checks if isinstance(c, Mapping)]
    latest = check_list[-1] if check_list else None
    if latest is not None:
        cmd = str(latest.get("cmd") or "").strip()
        exit_code = latest.get("exit_code")
        cmd_present = False
        if cmd:
            probes = [cmd[:80], cmd[:40], cmd.split()[0] if cmd.split() else cmd]
            cmd_present = any(p and p in summary for p in probes)
        exit_present = False
        if exit_code is not None and (
            f"exit {exit_code}" in summary_lower
            or f"exit_code {exit_code}" in summary_lower
            or f"-> {exit_code}" in summary
        ):
            exit_present = True
        passed = bool(latest.get("passed"))
        verdict_present = (
            ("PASS" in summary or "passed" in summary_lower or "verified" in summary_lower)
            if passed
            else (
                "FAIL" in summary
                or "failed" in summary_lower
                or "failing" in summary_lower
            )
        )
        status_present = exit_present or verdict_present
        if not cmd_present or not status_present:
            missing.append(f"latest_check:{cmd[:80] or '?'} exit={exit_code}")
    # 3. Failing checks
    for check in check_list:
        if _check_verdict(check) != "FAIL":
            continue
        cmd = str(check.get("cmd") or "").strip()
        exit_code = check.get("exit_code")
        cmd_present = bool(cmd) and (
            cmd[:80] in summary or (cmd.split() and cmd.split()[0] in summary)
        )
        exit_present = exit_code is None or (
            f"exit {exit_code}" in summary_lower
            or f"exit_code {exit_code}" in summary_lower
            or f"-> {exit_code}" in summary
        )
        if not (cmd_present and exit_present):
            missing.append(f"failing_check:{cmd[:80] or '?'} exit={exit_code}")
    # 4. Active acceptance criteria
    criteria = view.get("acceptance_criteria") or []
    for item in criteria:
        if not isinstance(item, Mapping):
            continue
        cid = str(item.get("id") or "")
        text = str(item.get("text") or "")
        probe = text[:40] if text else ""
        if cid and cid in summary:
            continue
        if probe and probe in summary:
            continue
        missing.append(f"acceptance_criterion:{cid or probe[:40]}")
    return missing


def validate_compaction_summary_detailed(
    summary: str,
    working_state: Any | None,
    *,
    required_headings: Sequence[str] = REQUIRED_SUMMARY_HEADINGS,
    anchor_max_tokens: int = 220,
) -> CompactionValidationResult:
    """Structured validator (see :func:`validate_compaction_summary`)."""
    original = str(summary or "")
    try:
        view = _state_view(working_state)
        missing_headings = [
            heading for heading in required_headings if heading not in original
        ]
        missing_evidence = _evidence_missing(original, view) if view else []
        if (
            not view
            or WORKING_STATE_ANCHOR_HEADING in original
            or (not missing_headings and not missing_evidence)
        ):
            return CompactionValidationResult(
                summary=original,
                valid=not missing_headings and not missing_evidence,
                missing_headings=missing_headings,
                missing_evidence=missing_evidence,
                appended_anchor=False,
            )
        anchor_body = _anchor_from_state(view, max_tokens=anchor_max_tokens)
        if not anchor_body:
            return CompactionValidationResult(
                summary=original,
                valid=not missing_headings and not missing_evidence,
                missing_headings=missing_headings,
                missing_evidence=missing_evidence,
                appended_anchor=False,
            )
        footer = f"{WORKING_STATE_ANCHOR_HEADING}\n{anchor_body}"
        if original.strip():
            augmented = original.rstrip() + "\n\n" + footer
        else:
            augmented = footer
        return CompactionValidationResult(
            summary=augmented,
            valid=not missing_headings,
            missing_headings=missing_headings,
            missing_evidence=missing_evidence,
            appended_anchor=True,
        )
    except Exception:  # noqa: BLE001 — validation must never break compaction
        return CompactionValidationResult(
            summary=original,
            valid=True,
            missing_headings=[],
            missing_evidence=[],
            appended_anchor=False,
        )


def validate_compaction_summary(
    summary: str,
    working_state: Any | None,
    *,
    required_headings: Sequence[str] = REQUIRED_SUMMARY_HEADINGS,
    anchor_max_tokens: int = 220,
) -> str:
    """Validate *summary* against *working_state*, appending an anchor if needed.

    Returns the (possibly augmented) summary string.  Deterministic, zero LLM
    calls, 100% failure-isolated (on any internal error the original summary is
    returned unchanged).
    """
    return validate_compaction_summary_detailed(
        summary,
        working_state,
        required_headings=required_headings,
        anchor_max_tokens=anchor_max_tokens,
    ).summary


# ── subagent handoff ─────────────────────────────────────────────────────


def build_subagent_handoff(
    soul: Any | None = None,
    runtime: Any | None = None,
    *,
    max_tokens: int = 220,
) -> str | None:
    """Build a compact structured handoff summary for the parent agent.

    Combines the child's scoped WorkingStateStore with any local constraints
    written to its copy-on-write constraint ledger.  Failure-isolated: returns
    ``None`` when there is nothing to hand off or on any error.
    """
    try:
        rt = getattr(soul, "runtime", None) if soul is not None else None
        if rt is None:
            rt = runtime
        store = getattr(rt, "working_state_store", None) if rt is not None else None
        if store is None and soul is not None:
            store = getattr(soul, "_working_state_store", None)
        lines: list[str] = []
        if isinstance(store, WorkingStateStore):
            rendered = store.handoff_summary(max_tokens=max_tokens)
            if rendered:
                lines.extend(rendered.splitlines())
        ledger = getattr(rt, "constraint_ledger", None)
        if ledger is not None and hasattr(ledger, "local_entries"):
            try:
                local = list(ledger.local_entries())
            except Exception:
                local = []
            if local:
                shown = [
                    f"- [{getattr(e, 'kind', 'constraint')}] {getattr(e, 'text', '')}"
                    for e in local[:5]
                    if getattr(e, "text", "")
                ]
                if shown:
                    lines.append("- Local constraints added by this subagent:")
                    lines.extend(shown)
        if not lines:
            return None
        header = "## Subagent Handoff"
        body = WorkingStateStore._fit_lines(lines, max_tokens=max_tokens)
        if not body:
            return None
        return header + "\n" + "\n".join(body)
    except Exception:  # noqa: BLE001 — handoff must never break subagent completion
        return None
