"""Retrieval quality telemetry (Phase 3 §2.8).

Per-session JSONL tracker at ``<session.dir>/retrieval_metrics.jsonl``.
Records every ``read`` / ``grep`` / ``glob`` / ``code_intel`` call with:

* ``bytes_returned``, ``tokens_returned``
* ``duplicate_read_saved_tokens``
* ``files_retrieved``
* ``files_subsequently_edited`` (computed at turn end)

Every operation is failure-isolated — telemetry must never break a tool call
or turn.  Phase 6 evaluation consumes these records via
:func:`read_retrieval_metrics` / :func:`summarize_retrieval_metrics`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

import orjson
import pendulum

from kimi_cli.utils.tokens import count_tokens

METRICS_FILENAME = "retrieval_metrics.jsonl"


def _session_dir(session: Any) -> Path | None:
    """Return a real session directory path, rejecting test doubles.

    ``unittest.mock.MagicMock`` claims to be ``os.PathLike`` and stringifies
    to ``"MagicMock/mock.dir"``; writing telemetry there would create stray
    directories in the process working directory.
    """
    try:
        session_dir = session.dir
    except Exception:
        return None
    if not isinstance(session_dir, (str, Path)):
        return None
    try:
        if isinstance(session_dir, str) and not session_dir.strip():
            return None
        return Path(session_dir)
    except Exception:
        return None


def _norm_path(path: Any, session: Any = None) -> str:
    try:
        p = Path(str(path))
        if session is not None:
            work_dir = getattr(session, "work_dir", None)
            if work_dir is not None:
                try:
                    rel = p.resolve().relative_to(Path(str(work_dir)).resolve())
                    return rel.as_posix()
                except Exception:
                    pass
        return p.as_posix()
    except Exception:
        return str(path)


class RetrievalMetrics:
    """Append-only per-session retrieval metrics recorder."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self._turn_id: str = ""
        self._retrieved_in_turn: list[str] = []
        self._edited_in_turn: set[str] = set()
        self._call_seq: int = 0
        self._turn_seq: int = 0

    @property
    def path(self) -> Path | None:
        try:
            session_dir = _session_dir(self._session)
            if session_dir is None:
                return None
            return session_dir / METRICS_FILENAME
        except Exception:
            return None

    def _append(self, record: dict[str, Any]) -> None:
        path = self.path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            line = orjson.dumps(record).decode("utf-8")
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:
            pass

    def _now(self) -> str:
        try:
            return pendulum.now("UTC").isoformat()
        except Exception:
            return ""

    def record(
        self,
        tool: str,
        *,
        bytes_returned: int = 0,
        tokens_returned: int = 0,
        duplicate_read_saved_tokens: int = 0,
        files_retrieved: Iterable[str] = (),
        extra: dict[str, Any] | None = None,
    ) -> None:
        try:
            self._call_seq += 1
            files = []
            for f in files_retrieved:
                norm = _norm_path(f, self._session)
                if norm and norm not in files:
                    files.append(norm)
            for f in files:
                if f not in self._retrieved_in_turn:
                    self._retrieved_in_turn.append(f)
            record: dict[str, Any] = {
                "type": "retrieval_call",
                "tool": tool,
                "call_id": self._call_seq,
                "turn": self._turn_id or f"turn-{self._turn_seq}",
                "timestamp": self._now(),
                "bytes_returned": int(bytes_returned),
                "tokens_returned": int(tokens_returned),
                "duplicate_read_saved_tokens": int(duplicate_read_saved_tokens),
                "files_retrieved": files,
                "files_subsequently_edited": [],
            }
            if extra:
                record.update(extra)
            self._append(record)
        except Exception:
            pass

    def record_file_edit(self, path: str | Path) -> None:
        """Mark a workspace file as edited (for turn-end precision metrics)."""
        try:
            norm = _norm_path(path, self._session)
            if norm:
                self._edited_in_turn.add(norm)
        except Exception:
            pass

    def finalize_turn(self, turn_id: str | None = None) -> None:
        """Write a turn summary with ``files_subsequently_edited``."""
        try:
            if not self._retrieved_in_turn and not self._edited_in_turn:
                self._turn_id = turn_id or ""
                return
            edited = [
                f for f in self._retrieved_in_turn if f in self._edited_in_turn
            ]
            summary = {
                "type": "turn_summary",
                "turn": turn_id or self._turn_id or f"turn-{self._turn_seq}",
                "timestamp": self._now(),
                "files_retrieved": list(self._retrieved_in_turn),
                "files_subsequently_edited": edited,
                "retrieved_count": len(self._retrieved_in_turn),
                "edited_count": len(self._edited_in_turn),
                "precision": (
                    len(edited) / len(self._retrieved_in_turn)
                    if self._retrieved_in_turn
                    else 0.0
                ),
            }
            self._append(summary)
            self._turn_seq += 1
            self._retrieved_in_turn = []
            self._edited_in_turn = set()
            self._turn_id = turn_id or ""
        except Exception:
            pass

    def begin_turn(self, turn_id: str) -> None:
        try:
            if self._retrieved_in_turn or self._edited_in_turn:
                self.finalize_turn()
            self._turn_id = turn_id
        except Exception:
            pass


def get_retrieval_metrics(session: Any | None) -> RetrievalMetrics | None:
    """Return (lazily creating) the session's :class:`RetrievalMetrics`."""
    if session is None:
        return None
    try:
        existing = getattr(session, "retrieval_metrics", None)
        if isinstance(existing, RetrievalMetrics):
            return existing
        tracker = RetrievalMetrics(session)
        try:
            setattr(session, "retrieval_metrics", tracker)
        except Exception:
            # Session replacement objects / slotted mocks may reject attrs;
            # keep tracker keyed by id in a module fallback.
            _FALLBACK_TRACKERS[id(session)] = tracker
            _FALLBACK_SUBJECTS[id(session)] = session
        return tracker
    except Exception:
        return None


_FALLBACK_TRACKERS: dict[int, RetrievalMetrics] = {}
_FALLBACK_SUBJECTS: dict[int, Any] = {}


def record_retrieval_result(
    session: Any | None,
    tool: str,
    *,
    output: str = "",
    files_retrieved: Iterable[str] = (),
    duplicate_read_saved_tokens: int = 0,
    extra: dict[str, Any] | None = None,
) -> None:
    """Record a tool result (bytes/tokens computed from *output*)."""
    try:
        tracker = get_retrieval_metrics(session)
        if tracker is None:
            return
        output_text = output if isinstance(output, str) else str(output or "")
        tokens = count_tokens(output_text) if output_text else 0
        tracker.record(
            tool,
            bytes_returned=len(output_text.encode("utf-8", errors="replace")),
            tokens_returned=tokens,
            duplicate_read_saved_tokens=duplicate_read_saved_tokens,
            files_retrieved=files_retrieved,
            extra=extra,
        )
    except Exception:
        pass


def record_file_edit(session: Any | None, path: str | Path) -> None:
    """Mark *path* as edited in the session telemetry (failure-isolated)."""
    try:
        tracker = get_retrieval_metrics(session)
        if tracker is not None:
            tracker.record_file_edit(path)
    except Exception:
        pass


def finalize_retrieval_turn(session: Any | None, turn_id: str | None = None) -> None:
    """Flush the turn-end ``files_subsequently_edited`` summary."""
    try:
        tracker = get_retrieval_metrics(session)
        if tracker is not None:
            tracker.finalize_turn(turn_id)
    except Exception:
        pass


def read_retrieval_metrics(session: Any) -> list[dict[str, Any]]:
    """Read all JSONL records for *session* (empty list on error)."""
    try:
        session_dir = _session_dir(session)
        if session_dir is None:
            return []
        path = session_dir / METRICS_FILENAME
    except Exception:
        return []
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data = orjson.loads(line)
                if isinstance(data, dict):
                    records.append(data)
            except Exception:
                continue
    except OSError:
        return []
    return records


def summarize_retrieval_metrics(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate totals consumed by Phase 6 evaluation reports."""
    summary: dict[str, Any] = {
        "calls": {},
        "bytes_returned": 0,
        "tokens_returned": 0,
        "duplicate_read_saved_tokens": 0,
        "files_retrieved": set(),
        "files_subsequently_edited": set(),
    }
    for rec in records:
        if not isinstance(rec, dict):
            continue
        if rec.get("type") == "turn_summary":
            for f in rec.get("files_subsequently_edited") or []:
                summary["files_subsequently_edited"].add(str(f))
            continue
        if rec.get("type") != "retrieval_call":
            continue
        tool = str(rec.get("tool") or "unknown")
        summary["calls"][tool] = summary["calls"].get(tool, 0) + 1
        summary["bytes_returned"] += int(rec.get("bytes_returned") or 0)
        summary["tokens_returned"] += int(rec.get("tokens_returned") or 0)
        summary["duplicate_read_saved_tokens"] += int(
            rec.get("duplicate_read_saved_tokens") or 0
        )
        for f in rec.get("files_retrieved") or []:
            summary["files_retrieved"].add(str(f))
        for f in rec.get("files_subsequently_edited") or []:
            summary["files_subsequently_edited"].add(str(f))
    summary["files_retrieved"] = sorted(summary["files_retrieved"])
    summary["files_subsequently_edited"] = sorted(summary["files_subsequently_edited"])
    return summary


def consume_retrieval_metrics(session: Any) -> list[dict[str, Any]]:
    """Public Phase 6 hook: return all recorded metrics for *session*."""
    return read_retrieval_metrics(session)
