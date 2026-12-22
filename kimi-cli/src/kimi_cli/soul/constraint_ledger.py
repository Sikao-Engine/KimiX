"""Live working-state constraint ledger (MiniMax Code §3.5).

Stores active user constraints, corrections, and open questions outside any
compaction summary so they survive context rebuilds verbatim and can be
injected into dispatched subagent sessions.

Design invariants:
- Separate from :mod:`kimi_cli.soul.compaction_ledger`, which remains a
  failure-isolated audit log of compaction transactions.
- Append-only JSONL persistence at ``<session_dir>/.kimix_cache/constraint_ledger.jsonl``
  serialized with ``orjson``. Failure-isolated: disk I/O errors degrade to
  ``logger.warning`` and never break the main agent loop.
- Rendered prompt block is strictly capped (default ``<= 500`` tokens) and
  emitted as plain Markdown text — NEVER wrapped in ``<system-reminder>`` so
  ``strip_system_reminders`` in ``kimisoul.py`` never deletes it.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import orjson
import regex as re

from kimi_cli.utils.logging import logger
from kimi_cli.utils.tokens import count_tokens

ConstraintKind = Literal["constraint", "correction", "open_question"]
ConstraintStatus = Literal["active", "superseded", "closed", "expired"]

CONSTRAINT_BLOCK_HEADER = "## Active Session Constraints"
DEFAULT_MAX_PROMPT_TOKENS = 500
_MAX_ENTRY_CHARS = 240

# High-precision patterns for explicit standing directives or corrections from
# user turns. Intentionally conservative to avoid capturing pasted logs/code.
_CORRECTION_PATTERNS = (
 re.compile(r"(?i)^\s*(?:correction|actually|no,|nope,|wait,)\s*[:,-]?\s*(.+)$"),
 re.compile(
  r"(?i)^\s*(?:please\s+)?(?:use|prefer|switch to|replace .*? with)\b.*\b(?:instead of|rather than)\b"
 ),
 re.compile(r"(?i)^\s*(?:please\s+)?(?:stop doing|don't use|do not use)\b"),
 re.compile(r"^\s*(?:改为|改成|不是.+而是|纠正|更正)"),
)
_CONSTRAINT_PATTERNS = (
    re.compile(
        r"(?i)^\s*(?:always|never|must|do not|don't|make sure|remember to|please always|please never|please don't|please do not)\b"
    ),
    re.compile(r"^\s*(?:必须|务必|不要|千万不要|请不要|记住|始终|严格|禁止)"),
)
_OPEN_QUESTION_PATTERNS = (
    re.compile(r"(?i)^\s*(?:open question|todo question|need to clarify|tbd)\s*[:,-]\s*(.+)$"),
)


@dataclass(frozen=True, slots=True)
class ConstraintEntry:
    """Single entry in the live working-state constraint ledger."""

    id: str
    kind: ConstraintKind
    text: str
    status: ConstraintStatus = "active"
    created_at: float = 0.0
    updated_at: float = 0.0
    expiry_condition: str | None = None
    supersedes_id: str | None = None
    superseded_by_id: str | None = None
    closing_reason: str | None = None
    source_turn: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "expiry_condition": self.expiry_condition,
            "supersedes_id": self.supersedes_id,
            "superseded_by_id": self.superseded_by_id,
            "closing_reason": self.closing_reason,
            "source_turn": self.source_turn,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConstraintEntry | None:
        entry_id = data.get("id")
        kind = data.get("kind")
        text = data.get("text")
        status = data.get("status", "active")
        if (
            not isinstance(entry_id, str)
            or not entry_id
            or kind not in ("constraint", "correction", "open_question")
            or not isinstance(text, str)
            or not text.strip()
            or status not in ("active", "superseded", "closed", "expired")
        ):
            return None
        created_at = data.get("created_at", 0.0)
        updated_at = data.get("updated_at", created_at)
        return cls(
            id=entry_id,
            kind=kind,
            text=text.strip(),
            status=status,
            created_at=float(created_at) if isinstance(created_at, (int, float)) else 0.0,
            updated_at=float(updated_at) if isinstance(updated_at, (int, float)) else 0.0,
            expiry_condition=(
                str(data["expiry_condition"])
                if data.get("expiry_condition") is not None
                else None
            ),
            supersedes_id=(
                str(data["supersedes_id"]) if data.get("supersedes_id") is not None else None
            ),
            superseded_by_id=(
                str(data["superseded_by_id"])
                if data.get("superseded_by_id") is not None
                else None
            ),
            closing_reason=(
                str(data["closing_reason"])
                if data.get("closing_reason") is not None
                else None
            ),
            source_turn=(
                int(data["source_turn"])
                if isinstance(data.get("source_turn"), int)
                and not isinstance(data.get("source_turn"), bool)
                else None
            ),
        )


def _normalize_text(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) > _MAX_ENTRY_CHARS:
        cleaned = cleaned[: _MAX_ENTRY_CHARS - 1].rstrip() + "…"
    return cleaned


def _dedup_key(text: str) -> str:
    return " ".join(text.strip().lower().split())


class ConstraintLedger:
    """Append-only JSONL ledger of active user constraints, corrections, and open questions.

    Passing ``path=None`` creates a pure in-memory ledger. All file I/O is
    failure-isolated and never propagates exceptions to the caller.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._entries: dict[str, ConstraintEntry] = {}
        self._order: list[str] = []
        if self._path is not None and self._path.exists():
            self._load_locked()

    @classmethod
    def for_session(cls, session_dir: Path, *, enabled: bool = True) -> ConstraintLedger:
        if not enabled:
            return cls(None)
        path = Path(session_dir) / ".kimix_cache" / "constraint_ledger.jsonl"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning(
                "Cannot create constraint ledger directory {dir}: {err}; using in-memory ledger",
                dir=path.parent,
                err=exc,
            )
            return cls(None)
        return cls(path)

    @property
    def path(self) -> Path | None:
        return self._path

    def _load_locked(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            raw_bytes = self._path.read_bytes()
        except OSError as exc:
            logger.warning(
                "Failed to read constraint ledger {path}: {err}",
                path=self._path,
                err=exc,
            )
            return
        for line_no, raw_line in enumerate(raw_bytes.splitlines(), start=1):
            if not raw_line.strip():
                continue
            try:
                record = orjson.loads(raw_line)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Skipping malformed constraint ledger line {line} in {path}: {err}",
                    line=line_no,
                    path=self._path,
                    err=exc,
                )
                continue
            if not isinstance(record, dict):
                continue
            op = record.get("op")
            if op == "reset":
                self._entries.clear()
                self._order.clear()
                continue
            entry = ConstraintEntry.from_dict(record)
            if entry is None:
                continue
            if entry.id not in self._entries:
                self._order.append(entry.id)
            self._entries[entry.id] = entry

    def _append_record_locked(self, payload: dict[str, Any]) -> None:
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("ab") as fh:
                fh.write(orjson.dumps(payload, option=orjson.OPT_APPEND_NEWLINE))
        except Exception as exc:  # noqa: BLE001 — failure isolation is mandatory
            logger.warning(
                "Failed to persist constraint ledger record to {path}: {err}",
                path=self._path,
                err=exc,
            )

    def add(
        self,
        text: str,
        *,
        kind: ConstraintKind = "constraint",
        expiry_condition: str | None = None,
        supersedes_id: str | None = None,
        source_turn: int | None = None,
        entry_id: str | None = None,
    ) -> ConstraintEntry:
        """Add a new active constraint/correction/open question."""
        cleaned = _normalize_text(text)
        if not cleaned:
            raise ValueError("Constraint text must not be empty")
        now = time.time()
        with self._lock:
            # Avoid duplicate identical active entries (unless explicitly superseding)
            if supersedes_id is None:
                key = _dedup_key(cleaned)
                for existing_id in self._order:
                    existing = self._entries[existing_id]
                    if (
                        existing.status == "active"
                        and existing.kind == kind
                        and _dedup_key(existing.text) == key
                    ):
                        return existing

            new_id = entry_id or f"c_{uuid.uuid4().hex[:10]}"
            updated_old: ConstraintEntry | None = None
            if supersedes_id is not None and supersedes_id in self._entries:
                old = self._entries[supersedes_id]
                if old.status == "active":
                    updated_old = ConstraintEntry(
                        id=old.id,
                        kind=old.kind,
                        text=old.text,
                        status="superseded",
                        created_at=old.created_at,
                        updated_at=now,
                        expiry_condition=old.expiry_condition,
                        supersedes_id=old.supersedes_id,
                        superseded_by_id=new_id,
                        closing_reason=old.closing_reason or f"superseded by {new_id}",
                        source_turn=old.source_turn,
                    )

            entry = ConstraintEntry(
                id=new_id,
                kind=kind,
                text=cleaned,
                status="active",
                created_at=now,
                updated_at=now,
                expiry_condition=expiry_condition,
                supersedes_id=supersedes_id,
                superseded_by_id=None,
                closing_reason=None,
                source_turn=source_turn,
            )
            if new_id not in self._entries:
                self._order.append(new_id)
            self._entries[new_id] = entry
            self._append_record_locked(entry.to_dict())
            if updated_old is not None:
             self._entries[updated_old.id] = updated_old
             self._append_record_locked(updated_old.to_dict())
            return entry

    def supersede(
        self,
        old_id: str,
        new_text: str,
        *,
        kind: ConstraintKind | None = None,
        expiry_condition: str | None = None,
        source_turn: int | None = None,
    ) -> ConstraintEntry | None:
        """Supersede an existing entry with a replacement entry."""
        with self._lock:
            old = self._entries.get(old_id)
            if old is None:
                return None
            return self.add(
                new_text,
                kind=kind or old.kind,
                expiry_condition=expiry_condition,
                supersedes_id=old_id,
                source_turn=source_turn,
            )

    def close(
        self,
        entry_id: str,
        *,
        reason: str = "resolved",
        status: Literal["closed", "expired"] = "closed",
    ) -> bool:
        """Mark an active entry as closed or expired with a closing reason."""
        with self._lock:
            old = self._entries.get(entry_id)
            if old is None or old.status != "active":
                return False
            updated = ConstraintEntry(
                id=old.id,
                kind=old.kind,
                text=old.text,
                status=status,
                created_at=old.created_at,
                updated_at=time.time(),
                expiry_condition=old.expiry_condition,
                supersedes_id=old.supersedes_id,
                superseded_by_id=old.superseded_by_id,
                closing_reason=reason,
                source_turn=old.source_turn,
            )
            self._entries[entry_id] = updated
            self._append_record_locked(updated.to_dict())
            return True

    def expire_matching(self, condition: str, *, reason: str = "condition met") -> int:
        """Expire all active entries whose ``expiry_condition`` matches *condition*."""
        needle = condition.strip().lower()
        if not needle:
            return 0
        closed_count = 0
        with self._lock:
            for entry_id in list(self._order):
                entry = self._entries[entry_id]
                if (
                    entry.status == "active"
                    and entry.expiry_condition
                    and needle in entry.expiry_condition.strip().lower()
                ):
                    if self.close(entry_id, reason=reason, status="expired"):
                        closed_count += 1
        return closed_count

    def get(self, entry_id: str) -> ConstraintEntry | None:
        with self._lock:
            return self._entries.get(entry_id)

    def all_entries(self) -> list[ConstraintEntry]:
        with self._lock:
            return [self._entries[eid] for eid in self._order if eid in self._entries]

    def active_entries(self) -> list[ConstraintEntry]:
        with self._lock:
            return [
                self._entries[eid]
                for eid in self._order
                if eid in self._entries and self._entries[eid].status == "active"
            ]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._order.clear()
            self._append_record_locked({"op": "reset", "timestamp": time.time()})

    def extract_from_user_message(
        self,
        text: str,
        *,
        source_turn: int | None = None,
        max_extracted: int = 3,
    ) -> list[ConstraintEntry]:
        """Conservatively extract standing user constraints/corrections from a user turn.

        Skips code blocks and long pasted dumps so only concise explicit
        user directives enter the live ledger.
        """
        if not text or not text.strip():
            return []
        # Strip fenced code blocks to avoid capturing code/comments as constraints.
        stripped = re.sub(r"```[\s\S]*?```", "", text)
        extracted: list[ConstraintEntry] = []
        for raw_line in stripped.splitlines():
            if len(extracted) >= max_extracted:
                break
            line = raw_line.strip().lstrip("-*• ").strip()
            if len(line) < 8 or len(line) > _MAX_ENTRY_CHARS:
                continue
            # Skip questions unless explicitly tagged as open question
            kind: ConstraintKind | None = None
            if any(p.search(line) for p in _OPEN_QUESTION_PATTERNS):
                kind = "open_question"
            elif any(p.search(line) for p in _CORRECTION_PATTERNS):
                kind = "correction"
            elif not line.endswith("?") and any(p.search(line) for p in _CONSTRAINT_PATTERNS):
                kind = "constraint"
            if kind is not None:
                extracted.append(self.add(line, kind=kind, source_turn=source_turn))
        return extracted

    def render_for_prompt(self, *, max_tokens: int = DEFAULT_MAX_PROMPT_TOKENS) -> str:
        """Render active constraints as plain Markdown strictly within *max_tokens*.

        NEVER wraps output in ``<system-reminder>`` so ``strip_system_reminders``
        cannot remove durable constraints from conversation or subagent prompts.
        """
        if max_tokens <= 0:
            return ""
        active = self.active_entries()
        if not active:
            return ""

        # Priority order: corrections first, then constraints, then open questions.
        # Within each group keep the most recent entries if budget is tight.
        priority = {"correction": 0, "constraint": 1, "open_question": 2}
        # Stable sort: higher priority first; for ties preserve recency (newest first
        # during selection, then restore chronological order for deterministic output).
        indexed = list(enumerate(active))
        selection_order = sorted(
            indexed,
            key=lambda item: (priority[item[1].kind], -item[0]),
        )

        header = CONSTRAINT_BLOCK_HEADER
        header_tokens = count_tokens(header)
        if header_tokens >= max_tokens:
            return ""

        selected: list[tuple[int, str]] = []
        used_tokens = header_tokens
        for orig_idx, entry in selection_order:
            tag = {
                "correction": "Correction",
                "constraint": "Constraint",
                "open_question": "Open Question",
            }[entry.kind]
            suffix = f" (expires: {entry.expiry_condition})" if entry.expiry_condition else ""
            line = f"- [{tag} | {entry.id}] {entry.text}{suffix}"
            line_tokens = count_tokens("\n" + line)
            if used_tokens + line_tokens <= max_tokens:
                selected.append((orig_idx, line))
                used_tokens += line_tokens
            elif not selected:
                # Guarantee at least one truncated line if the first entry is huge
                budget_chars = max(24, (max_tokens - header_tokens - 10) * 3)
                clipped = line[:budget_chars].rstrip() + "…"
                if count_tokens(header + "\n" + clipped) <= max_tokens:
                    selected.append((orig_idx, clipped))
                break

        if not selected:
            return ""
        # Restore chronological order for stable prompt caching
        selected.sort(key=lambda item: item[0])
        rendered = "\n".join([header, *(line for _, line in selected)])
        # Final defensive check against exact token budget
        while len(selected) > 1 and count_tokens(rendered) > max_tokens:
            selected.pop()
            rendered = "\n".join([header, *(line for _, line in selected)])
        return rendered


class ScopedConstraintLedger(ConstraintLedger):
    """Branch-specific copy-on-write view over a parent :class:`ConstraintLedger`.

    Phase 5 §2.3: each subagent inherits the parent's active constraints
    *read-only* and writes its own local constraints to its own subagent
    directory without ever mutating the parent's live ledger.

    Reads merge parent active entries (minus any superseded by a local entry)
    with local entries; all mutations target the local ledger only.  Local
    persistence uses the same append-only JSONL format at
    ``<subagent_dir>/.kimix_cache/constraint_ledger.jsonl``.
    """

    def __init__(
        self,
        parent: ConstraintLedger | None = None,
        path: Path | None = None,
    ) -> None:
        super().__init__(path)
        self._parent: ConstraintLedger | None = parent

    @classmethod
    def for_subagent(
        cls,
        parent: ConstraintLedger | None,
        subagent_dir: Path,
        *,
        enabled: bool = True,
    ) -> "ScopedConstraintLedger":
        if not enabled:
            return cls(None, None)
        path = (
            Path(subagent_dir) / ".kimix_cache" / "constraint_ledger.jsonl"
        )
        # Do not create directories eagerly: the subagent may never add a
        # local constraint (zero disk overhead for read-only delegations).
        return cls(parent, path)

    @property
    def parent_ledger(self) -> ConstraintLedger | None:
        return self._parent

    # ── read views (parent + local) ─────────────────────────────────────

    def _parent_entries(self) -> list[ConstraintEntry]:
        if self._parent is None:
            return []
        try:
            return list(self._parent.all_entries())
        except Exception:
            return []

    def _parent_active(self) -> list[ConstraintEntry]:
        if self._parent is None:
            return []
        try:
            return list(self._parent.active_entries())
        except Exception:
            return []

    def get(self, entry_id: str) -> ConstraintEntry | None:
        with self._lock:
            local = self._entries.get(entry_id)
        if local is not None:
            return local
        return self._parent.get(entry_id) if self._parent is not None else None

    def all_entries(self) -> list[ConstraintEntry]:
        combined: dict[str, ConstraintEntry] = {}
        order: list[str] = []
        for entry in self._parent_entries():
            if entry.id not in combined:
                order.append(entry.id)
            combined[entry.id] = entry
        with self._lock:
            for entry_id in self._order:
                entry = self._entries.get(entry_id)
                if entry is None:
                    continue
                if entry_id not in combined:
                    order.append(entry_id)
                combined[entry_id] = entry
        return [combined[eid] for eid in order if eid in combined]

    def active_entries(self) -> list[ConstraintEntry]:
        with self._lock:
            local_entries = [
                self._entries[eid]
                for eid in self._order
                if eid in self._entries and self._entries[eid].status == "active"
            ]
            local_supersedes = {
                entry.supersedes_id
                for entry in local_entries
                if entry.supersedes_id
            }
        parent_active = [
            entry
            for entry in self._parent_active()
            if entry.id not in local_supersedes
        ]
        return parent_active + local_entries

    def local_entries(self) -> list[ConstraintEntry]:
        """Active entries written locally by this subagent (handoff summary)."""
        with self._lock:
            return [
                self._entries[eid]
                for eid in self._order
                if eid in self._entries and self._entries[eid].status == "active"
            ]

    def local_all_entries(self) -> list[ConstraintEntry]:
        with self._lock:
            return [
                self._entries[eid] for eid in self._order if eid in self._entries
            ]

    # ── copy-on-write mutations (local only) ────────────────────────────

    def add(
        self,
        text: str,
        *,
        kind: ConstraintKind = "constraint",
        expiry_condition: str | None = None,
        supersedes_id: str | None = None,
        source_turn: int | None = None,
        entry_id: str | None = None,
    ) -> ConstraintEntry:
        cleaned = _normalize_text(text)
        if not cleaned:
            raise ValueError("Constraint text must not be empty")
        # A duplicate of an inherited parent constraint resolves to the parent
        # entry (read-only inheritance, no local shadow write).
        if supersedes_id is None and entry_id is None and self._parent is not None:
            key = _dedup_key(cleaned)
            for existing in self._parent_active():
                if existing.kind == kind and _dedup_key(existing.text) == key:
                    return existing
        return super().add(
            text,
            kind=kind,
            expiry_condition=expiry_condition,
            supersedes_id=supersedes_id,
            source_turn=source_turn,
            entry_id=entry_id,
        )

    def supersede(
        self,
        old_id: str,
        new_text: str,
        *,
        kind: ConstraintKind | None = None,
        expiry_condition: str | None = None,
        source_turn: int | None = None,
    ) -> ConstraintEntry | None:
        with self._lock:
            local_old = self._entries.get(old_id)
        if local_old is not None:
            return super().supersede(
                old_id,
                new_text,
                kind=kind,
                expiry_condition=expiry_condition,
                source_turn=source_turn,
            )
        if self._parent is not None:
            parent_old = self._parent.get(old_id)
            if parent_old is not None:
                # Never mutate the parent: record a local replacement that
                # references the inherited entry as superseded.
                return self.add(
                    new_text,
                    kind=kind or parent_old.kind,
                    expiry_condition=expiry_condition,
                    supersedes_id=old_id,
                    source_turn=source_turn,
                )
        return None

    def close(
        self,
        entry_id: str,
        *,
        reason: str = "resolved",
        status: Literal["closed", "expired"] = "closed",
    ) -> bool:
        with self._lock:
            local_old = self._entries.get(entry_id)
        if local_old is None:
            # Inherited parent entries are read-only for subagents.
            return False
        return super().close(entry_id, reason=reason, status=status)

    def expire_matching(self, condition: str, *, reason: str = "condition met") -> int:
        # Only expires local entries; parent constraints stay untouched.
        return super().expire_matching(condition, reason=reason)
