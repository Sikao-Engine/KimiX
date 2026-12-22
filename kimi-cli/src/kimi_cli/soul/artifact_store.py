"""Durable content-addressed artifact store (Phase 5 D10).

Long-lived tool outputs, shell originals, edit diffs, subagent reports and
other artifacts are persisted under ``<session.dir>/artifacts/`` so they
survive process exit, temp-folder cleanup and ``Session.resume``.

Layout::

    <session.dir>/artifacts/
        art_<xxh128 prefix16>.dat   raw payload (atomic write)
        index.jsonl                 append-only metadata log

Every public entry point is failure-isolated: a broken/read-only session
directory degrades to a warning and a ``None``/empty result, never an
exception that could break a turn or a tool call.

The store is content-addressed with ``xxhash.xxh128`` (per AGENTS.md, never
stdlib hashlib): storing identical bytes twice returns the same
``art_<16 hex>`` id and performs no duplicate write.  Retention pruning only
ever removes *expired* artifacts (``ttl_days`` / ``artifact_retention_days``)
ordered LRU-oldest-first — active session artifacts are NEVER deleted on
atexit or by retention pruning.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import orjson
import regex as re
import xxhash

from kimi_cli.utils.io import atomic_write_bytes
from kimi_cli.utils.logging import logger

__all__ = [
    "ARTIFACT_DIR_NAME",
    "ARTIFACT_INDEX_NAME",
    "DEFAULT_ARTIFACT_MAX_SESSION_BYTES",
    "DEFAULT_ARTIFACT_RETENTION_DAYS",
    "ArtifactMeta",
    "ArtifactNotFoundError",
    "ArtifactSearchMatch",
    "ArtifactStore",
    "bind_active_session",
    "configure_artifact_store",
    "format_artifact_reference",
    "format_artifact_reference_for_path",
    "get_active_session",
    "get_artifact_store",
    "reset_active_session",
    "restore_from_session",
    "set_active_session",
    "store_artifact",
]

ARTIFACT_DIR_NAME = "artifacts"
ARTIFACT_INDEX_NAME = "index.jsonl"
DEFAULT_ARTIFACT_RETENTION_DAYS = 14
DEFAULT_ARTIFACT_MAX_SESSION_BYTES = 100 * 1024 * 1024
ARTIFACT_ID_PREFIX = "art_"
_ARTIFACT_ID_LEN = 16
_ARTIFACT_VERSION = 1

ArtifactKind = Literal[
    "tool_output",
    "shell_original",
    "edit_diff",
    "subagent_report",
    "checkpoint_manifest",
    "command_output",
]

# Phase-4 placeholder hooks used the shorter names; normalize to the canonical
# Phase-5 kinds listed in the plan.
_KIND_ALIASES: dict[str, str] = {
    "edit_artifact": "edit_diff",
    "cmd_output": "command_output",
    "shell": "shell_original",
    "tool": "tool_output",
}

_ARTIFACT_PATH_RE = re.compile(r"^(art_[0-9a-f]{%d})\.dat$" % _ARTIFACT_ID_LEN)


class ArtifactNotFoundError(FileNotFoundError):
    """Raised when an artifact id has no live payload or metadata."""


def _normalize_kind(kind: str | None) -> str:
    text = str(kind or "tool_output").strip()
    if not text:
        text = "tool_output"
    return _KIND_ALIASES.get(text, text)


def _count_lines_bytes(data: bytes) -> int:
    if not data:
        return 0
    try:
        text = data.decode("utf-8", errors="replace")
    except Exception:
        return 0
    return len(text.splitlines())


def _normalize_path(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text.replace("\\", "/")


@dataclass(slots=True)
class ArtifactMeta:
    """Metadata record for one durable artifact (``index.jsonl`` line)."""

    artifact_id: str
    kind: str = "tool_output"
    tool_name: str | None = None
    command: str | None = None
    source_path: str | None = None
    byte_size: int = 0
    line_count: int = 0
    created_at: float = 0.0
    ttl_days: float = DEFAULT_ARTIFACT_RETENTION_DAYS
    version: int = _ARTIFACT_VERSION
    parent_artifact_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "artifact_id": self.artifact_id,
            "kind": self.kind,
            "tool_name": self.tool_name,
            "command": self.command,
            "source_path": self.source_path,
            "byte_size": int(self.byte_size),
            "line_count": int(self.line_count),
            "created_at": float(self.created_at),
            "ttl_days": self.ttl_days,
            "version": int(self.version),
            "parent_artifact_id": self.parent_artifact_id,
        }
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactMeta | None:
        if not isinstance(data, Mapping):
            return None
        artifact_id = data.get("artifact_id")
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            return None
        byte_size = data.get("byte_size")
        line_count = data.get("line_count")
        created_at = data.get("created_at")
        version = data.get("version")
        ttl_days = data.get("ttl_days")
        extra = data.get("extra")
        return cls(
            artifact_id=artifact_id.strip(),
            kind=_normalize_kind(data.get("kind") or "tool_output"),
            tool_name=(
                str(data["tool_name"]) if data.get("tool_name") is not None else None
            ),
            command=(str(data["command"]) if data.get("command") is not None else None),
            source_path=_normalize_path(data.get("source_path")),
            byte_size=(
                int(byte_size)
                if isinstance(byte_size, (int, float))
                and not isinstance(byte_size, bool)
                else 0
            ),
            line_count=(
                int(line_count)
                if isinstance(line_count, (int, float))
                and not isinstance(line_count, bool)
                else 0
            ),
            created_at=(
                float(created_at)
                if isinstance(created_at, (int, float))
                and not isinstance(created_at, bool)
                else 0.0
            ),
            ttl_days=(
                float(ttl_days)
                if isinstance(ttl_days, (int, float))
                and not isinstance(ttl_days, bool)
                else DEFAULT_ARTIFACT_RETENTION_DAYS
            ),
            version=(
                int(version)
                if isinstance(version, (int, float)) and not isinstance(version, bool)
                else _ARTIFACT_VERSION
            ),
            parent_artifact_id=(
                str(data["parent_artifact_id"])
                if data.get("parent_artifact_id") is not None
                else None
            ),
            extra=dict(extra) if isinstance(extra, Mapping) else {},
        )

    # Mapping-ish read access so callers can treat metadata like a dict.
    def __getitem__(self, key: str) -> Any:
        data = self.to_dict()
        if key in data:
            return data[key]
        if key in self.extra:
            return self.extra[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return key in self.to_dict() or key in self.extra


@dataclass(slots=True)
class ArtifactSearchMatch:
    """One regex match inside an artifact with surrounding context lines."""

    line_no: int
    line: str
    before: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_no": self.line_no,
            "line": self.line,
            "before": list(self.before),
            "after": list(self.after),
        }


def _artifact_id_for(data: bytes) -> str:
    # xxhash is the mandated non-crypto hash (AGENTS.md performance table).
    try:
        digest = xxhash.xxh128_hexdigest(data)
    except AttributeError:  # older xxhash builds
        digest = xxhash.xxh128(data).hexdigest()
    return f"{ARTIFACT_ID_PREFIX}{digest[:_ARTIFACT_ID_LEN]}"


def format_artifact_reference(meta: ArtifactMeta | Mapping[str, Any]) -> str:
    """Render the stable artifact reference quoted in tool result messages."""
    if isinstance(meta, ArtifactMeta):
        artifact_id = meta.artifact_id
        byte_size = meta.byte_size
        line_count = meta.line_count
    else:
        artifact_id = str(meta.get("artifact_id") or "")
        byte_size = int(meta.get("byte_size") or 0)
        line_count = int(meta.get("line_count") or 0)
    return (
        f"[artifact: {artifact_id} | {byte_size:,} bytes, {line_count:,} lines | "
        f'recall(artifact_id="{artifact_id}", artifact_op="read_range")]'
    )


class ArtifactStore:
    """Durable content-addressed artifact store for one session directory.

    Thread-safe via an internal re-entrant lock; failure-isolated: storage
    methods return ``None`` on I/O failure instead of raising.
    """

    def __init__(
        self,
        session_dir: str | Path,
        *,
        retention_days: int | float = DEFAULT_ARTIFACT_RETENTION_DAYS,
        max_session_bytes: int = DEFAULT_ARTIFACT_MAX_SESSION_BYTES,
    ) -> None:
        self._session_dir = Path(str(session_dir))
        self._root = self._session_dir / ARTIFACT_DIR_NAME
        self._index_path = self._root / ARTIFACT_INDEX_NAME
        self._lock = threading.RLock()
        self._entries: dict[str, ArtifactMeta] = {}
        self._order: list[str] = []
        self._deleted_log: list[dict[str, Any]] = []
        try:
            self._retention_days = max(0.0, float(retention_days))
        except (TypeError, ValueError):
            self._retention_days = float(DEFAULT_ARTIFACT_RETENTION_DAYS)
        try:
            self._max_session_bytes = max(0, int(max_session_bytes))
        except (TypeError, ValueError):
            self._max_session_bytes = DEFAULT_ARTIFACT_MAX_SESSION_BYTES
        self._index_mtime_ns = -1
        self._index_size = -1
        self._load_index()

    # ── construction / accessors ─────────────────────────────────────────

    @property
    def root(self) -> Path:
        return self._root

    @property
    def index_path(self) -> Path:
        return self._index_path

    @property
    def retention_days(self) -> float:
        return self._retention_days

    @property
    def max_session_bytes(self) -> int:
        return self._max_session_bytes

    def configure(
        self,
        *,
        retention_days: int | float | None = None,
        max_session_bytes: int | None = None,
    ) -> None:
        if retention_days is not None:
            with contextlib.suppress(TypeError, ValueError):
                self._retention_days = max(0.0, float(retention_days))
        if max_session_bytes is not None:
            with contextlib.suppress(TypeError, ValueError):
                self._max_session_bytes = max(0, int(max_session_bytes))

    @classmethod
    def for_session(
        cls,
        session: Any,
        *,
        retention_days: int | float | None = None,
        max_session_bytes: int | None = None,
    ) -> ArtifactStore:
        session_dir = resolve_session_dir(session)
        return cls(
            session_dir,
            retention_days=(
                retention_days
                if retention_days is not None
                else DEFAULT_ARTIFACT_RETENTION_DAYS
            ),
            max_session_bytes=(
                max_session_bytes
                if max_session_bytes is not None
                else DEFAULT_ARTIFACT_MAX_SESSION_BYTES
            ),
        )

    @classmethod
    def restore_from_session(
        cls,
        session: Any,
        *,
        retention_days: int | float | None = None,
        max_session_bytes: int | None = None,
    ) -> ArtifactStore:
        """Load artifacts from ``<session.dir>/artifacts`` (fresh instance)."""
        return cls.for_session(
            session,
            retention_days=retention_days,
            max_session_bytes=max_session_bytes,
        )

    def payload_path(self, artifact_id: str) -> Path:
        return self._root / f"{artifact_id}.dat"

    # ── index loading / persistence ──────────────────────────────────────

    def _stat_index(self) -> tuple[int, int]:
        try:
            st = self._index_path.stat()
            return st.st_mtime_ns, st.st_size
        except OSError:
            return -1, -1

    def _load_index(self) -> None:
        with self._lock:
            self._entries.clear()
            self._order.clear()
            self._deleted_log.clear()
            mtime_ns, size = self._stat_index()
            self._index_mtime_ns = mtime_ns
            self._index_size = size
            if not self._index_path.is_file():
                return
            try:
                raw_lines = self._index_path.read_bytes().splitlines()
            except OSError as exc:
                logger.warning(
                    "Failed to read artifact index {path}: {err}",
                    path=self._index_path,
                    err=exc,
                )
                return
            for line in raw_lines:
                if not line.strip():
                    continue
                try:
                    record = orjson.loads(line)
                except Exception:
                    continue
                if not isinstance(record, dict):
                    continue
                if record.get("op") == "delete":
                    artifact_id = record.get("artifact_id")
                    if isinstance(artifact_id, str):
                        self._entries.pop(artifact_id, None)
                        with contextlib.suppress(ValueError):
                            self._order.remove(artifact_id)
                    self._deleted_log.append(dict(record))
                    continue
                meta = ArtifactMeta.from_dict(record)
                if meta is None:
                    continue
                if meta.artifact_id not in self._entries:
                    self._order.append(meta.artifact_id)
                self._entries[meta.artifact_id] = meta

    def _refresh_locked(self) -> None:
        mtime_ns, size = self._stat_index()
        if mtime_ns != self._index_mtime_ns or size != self._index_size:
            self._load_index()

    def _refresh(self) -> None:
        with self._lock:
            self._refresh_locked()

    def _append_index_locked(self, meta: ArtifactMeta) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        payload = orjson.dumps(meta.to_dict(), option=orjson.OPT_APPEND_NEWLINE)
        with self._index_path.open("ab") as fh:
            fh.write(payload)
            with contextlib.suppress(OSError):
                fh.flush()
        self._index_mtime_ns, self._index_size = self._stat_index()

    def _rewrite_index_locked(self) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        chunks: list[bytes] = []
        for artifact_id in self._order:
            meta = self._entries.get(artifact_id)
            if meta is None:
                continue
            chunks.append(
                orjson.dumps(meta.to_dict(), option=orjson.OPT_APPEND_NEWLINE)
            )
        atomic_write_bytes(self._index_path, b"".join(chunks))
        self._index_mtime_ns, self._index_size = self._stat_index()

    # ── storing ──────────────────────────────────────────────────────────

    def store_bytes(
        self,
        data: bytes | bytearray | memoryview,
        *,
        kind: str = "tool_output",
        tool_name: str | None = None,
        command: str | None = None,
        source_path: str | None = None,
        ttl_days: int | float | None = None,
        parent_artifact_id: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Persist *data* content-addressed and return ``art_<16hex>``.

        Deduplicates: identical bytes return the existing id without rewriting
        the payload or appending a duplicate index line.  Never raises.
        """
        try:
            raw = bytes(data)
            artifact_id = _artifact_id_for(raw)
            canonical_kind = _normalize_kind(kind)
            with self._lock:
                self._refresh_locked()
                payload_path = self.payload_path(artifact_id)
                existing = self._entries.get(artifact_id)
                if existing is not None and payload_path.is_file():
                    # Content-addressed dedupe: same bytes -> same id, no write.
                    return artifact_id
                self._root.mkdir(parents=True, exist_ok=True)
                if not payload_path.is_file():
                    atomic_write_bytes(payload_path, raw)
                created_at = time.time()
                try:
                    ttl_value = (
                        float(ttl_days)
                        if ttl_days is not None
                        else float(self._retention_days)
                    )
                except (TypeError, ValueError):
                    ttl_value = float(self._retention_days)
                extra_dict: dict[str, Any] = {}
                if isinstance(extra, Mapping):
                    for key, value in extra.items():
                        if isinstance(key, str) and value is not None:
                            extra_dict[key] = value
                meta = ArtifactMeta(
                    artifact_id=artifact_id,
                    kind=canonical_kind,
                    tool_name=str(tool_name) if tool_name else None,
                    command=str(command) if command else None,
                    source_path=_normalize_path(source_path),
                    byte_size=len(raw),
                    line_count=_count_lines_bytes(raw),
                    created_at=created_at,
                    ttl_days=ttl_value,
                    version=_ARTIFACT_VERSION,
                    parent_artifact_id=(
                        str(parent_artifact_id) if parent_artifact_id else None
                    ),
                    extra=extra_dict,
                )
                if artifact_id not in self._entries:
                    self._order.append(artifact_id)
                self._entries[artifact_id] = meta
                self._append_index_locked(meta)
                return artifact_id
        except Exception as exc:  # noqa: BLE001 — artifact writes must never break a turn
            logger.warning(
                "Failed to store artifact in {root}: {err}",
                root=self._root,
                err=exc,
            )
            return None

    def store_text(
        self,
        text: str,
        *,
        kind: str = "tool_output",
        encoding: str = "utf-8",
        errors: str = "replace",
        **kwargs: Any,
    ) -> str | None:
        try:
            raw = str(text).encode(encoding, errors=errors)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to encode artifact text: {err}", err=exc)
            return None
        return self.store_bytes(raw, kind=kind, **kwargs)

    def store_file(
        self,
        path: str | Path,
        *,
        kind: str = "tool_output",
        source_path: str | None = None,
        **kwargs: Any,
    ) -> str | None:
        try:
            file_path = Path(path)
            raw = file_path.read_bytes()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to read file {path} for artifact storage: {err}",
                path=path,
                err=exc,
            )
            return None
        return self.store_bytes(
            raw,
            kind=kind,
            source_path=source_path if source_path is not None else str(path),
            **kwargs,
        )

    # ── reading / querying ───────────────────────────────────────────────

    def get_meta(self, artifact_id: str) -> ArtifactMeta | None:
        if not artifact_id:
            return None
        try:
            with self._lock:
                self._refresh_locked()
                meta = self._entries.get(artifact_id)
                if meta is None:
                    return None
                if not self.payload_path(artifact_id).is_file():
                    return None
                return meta
        except Exception:  # noqa: BLE001
            return None

    def exists(self, artifact_id: str) -> bool:
        if not artifact_id:
            return False
        try:
            with self._lock:
                self._refresh_locked()
                return (
                    artifact_id in self._entries
                    and self.payload_path(artifact_id).is_file()
                )
        except Exception:  # noqa: BLE001
            return False

    def list_meta(self) -> list[ArtifactMeta]:
        """Return metadata for all live artifacts (oldest first)."""
        with self._lock:
            try:
                self._refresh_locked()
                result: list[ArtifactMeta] = []
                for artifact_id in self._order:
                    meta = self._entries.get(artifact_id)
                    if meta is not None and self.payload_path(artifact_id).is_file():
                        result.append(meta)
                return result
            except Exception:  # noqa: BLE001
                return []

    def all_meta(self) -> list[ArtifactMeta]:
        return self.list_meta()

    def latest_for_source(
        self, *, kind: str | None = None, source_path: str | None = None
    ) -> ArtifactMeta | None:
        """Newest artifact matching *kind* / *source_path* (used by working state)."""
        want_kind = _normalize_kind(kind) if kind else None
        want_path = _normalize_path(source_path)
        matches: list[ArtifactMeta] = []
        for meta in self.list_meta():
            if want_kind is not None and meta.kind != want_kind:
                continue
            if want_path is not None:
                candidate = _normalize_path(meta.source_path) or ""
                if not candidate:
                    continue
                if not (
                    candidate == want_path
                    or candidate.endswith("/" + want_path.lstrip("/"))
                    or want_path.endswith("/" + candidate.lstrip("/"))
                ):
                    continue
            matches.append(meta)
        if not matches:
            return None
        matches.sort(key=lambda item: (item.created_at, item.artifact_id))
        return matches[-1]

    def _iter_lines(self, artifact_id: str) -> Iterator[str]:
        payload_path = self.payload_path(artifact_id)
        with payload_path.open("r", encoding="utf-8", errors="replace", newline=None) as fh:
            for raw_line in fh:
                yield raw_line.rstrip("\r\n")

    def read_range(
        self, artifact_id: str, start_line: int = 1, max_lines: int = 120
    ) -> str:
        """Return the exact line slice ``[start_line, start_line+max_lines)``.

        ``start_line`` is 1-based.  Raises :class:`ArtifactNotFoundError` when
        the artifact does not exist.
        """
        meta = self.get_meta(artifact_id)
        if meta is None:
            raise ArtifactNotFoundError(
                f"Artifact '{artifact_id}' was not found in {self._root}"
            )
        try:
            start = int(start_line)
        except (TypeError, ValueError):
            start = 1
        if start < 1:
            start = 1
        try:
            limit = int(max_lines)
        except (TypeError, ValueError):
            limit = 120
        if limit <= 0:
            return ""
        if meta.line_count > 0 and start > meta.line_count:
            return ""
        end = start + limit - 1
        selected: list[str] = []
        try:
            for line_no, line in enumerate(self._iter_lines(artifact_id), start=1):
                if line_no < start:
                    if line_no > meta.line_count and meta.line_count > 0:
                        break
                    continue
                if line_no > end:
                    break
                selected.append(line)
                if line_no >= meta.line_count and meta.line_count > 0:
                    break
        except OSError as exc:
            raise ArtifactNotFoundError(
                f"Artifact '{artifact_id}' payload is unreadable: {exc}"
            ) from exc
        return "\n".join(selected)

    def read_all(self, artifact_id: str) -> str:
        meta = self.get_meta(artifact_id)
        if meta is None:
            raise ArtifactNotFoundError(f"Artifact '{artifact_id}' was not found")
        try:
            return "\n".join(self._iter_lines(artifact_id))
        except OSError as exc:
            raise ArtifactNotFoundError(
                f"Artifact '{artifact_id}' payload is unreadable: {exc}"
            ) from exc

    def search(
        self,
        artifact_id: str,
        pattern: str,
        *,
        context_lines: int = 2,
        max_matches: int = 50,
    ) -> list[ArtifactSearchMatch]:
        """Regex-search inside an artifact, returning matching lines + context."""
        meta = self.get_meta(artifact_id)
        if meta is None:
            raise ArtifactNotFoundError(
                f"Artifact '{artifact_id}' was not found in {self._root}"
            )
        if not pattern:
            return []
        try:
            compiled = re.compile(pattern)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Invalid regex pattern: {exc}") from exc
        try:
            lines = list(self._iter_lines(artifact_id))
        except OSError as exc:
            raise ArtifactNotFoundError(
                f"Artifact '{artifact_id}' payload is unreadable: {exc}"
            ) from exc
        context = max(0, int(context_lines))
        limit = max(1, int(max_matches))
        matches: list[ArtifactSearchMatch] = []
        for index, line in enumerate(lines):
            if compiled.search(line) is None:
                continue
            before = lines[max(0, index - context) : index] if context else []
            after = (
                lines[index + 1 : index + 1 + context] if context else []
            )
            matches.append(
                ArtifactSearchMatch(
                    line_no=index + 1,
                    line=line,
                    before=list(before),
                    after=list(after),
                )
            )
            if len(matches) >= limit:
                break
        return matches

    # ── retention / pruning ──────────────────────────────────────────────

    def _is_expired(self, meta: ArtifactMeta, now: float) -> bool:
        try:
            ttl = float(meta.ttl_days)
        except (TypeError, ValueError):
            ttl = self._retention_days
        if ttl < 0:
            return False  # negative TTL = never expires
        created = meta.created_at
        if created <= 0:
            return False
        return (now - created) > ttl * 86400.0

    def prune_expired(
        self,
        *,
        now: float | None = None,
        max_session_bytes: int | None = None,
    ) -> int:
        """Delete expired artifacts only (LRU-oldest first); never active ones.

        Returns the number of artifacts removed.  An artifact is expired when
        ``now - created_at > ttl_days * 86400``.  If the total session footprint
        still exceeds the byte cap after all expired artifacts are gone, the
        remaining *active* artifacts are deliberately kept (active session
        artifacts must never be deleted by cleanup).
        """
        try:
            current_time = time.time() if now is None else float(now)
            limit = (
                self._max_session_bytes
                if max_session_bytes is None
                else max(0, int(max_session_bytes))
            )
            removed = 0
            with self._lock:
                self._refresh_locked()
                expired: list[ArtifactMeta] = []
                for artifact_id in list(self._order):
                    meta = self._entries.get(artifact_id)
                    if meta is None:
                        continue
                    if not self.payload_path(artifact_id).is_file():
                        # Dangling entry: drop metadata, not counted as an artifact.
                        self._entries.pop(artifact_id, None)
                        with contextlib.suppress(ValueError):
                            self._order.remove(artifact_id)
                        continue
                    if self._is_expired(meta, current_time):
                        expired.append(meta)
                if not expired:
                    return 0
                # LRU ordering: oldest created_at first; ties by artifact id.
                expired.sort(key=lambda item: (item.created_at, item.artifact_id))
                total_bytes = sum(
                    meta.byte_size
                    for artifact_id, meta in self._entries.items()
                    if self.payload_path(artifact_id).is_file()
                )
                for meta in expired:
                    path = self.payload_path(meta.artifact_id)
                    with contextlib.suppress(OSError):
                        path.unlink(missing_ok=True)
                    self._entries.pop(meta.artifact_id, None)
                    with contextlib.suppress(ValueError):
                        self._order.remove(meta.artifact_id)
                    total_bytes = max(0, total_bytes - max(0, int(meta.byte_size)))
                    removed += 1
                if removed:
                    try:
                        self._rewrite_index_locked()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Failed to rewrite artifact index after pruning {root}: {err}",
                            root=self._root,
                            err=exc,
                        )
                # Active artifacts are never removed even when still above the
                # byte cap; the cap only bounds how many expired ones we keep.
                _ = limit
            return removed
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Artifact pruning failed for {root}: {err}", root=self._root, err=exc
            )
            return 0


# ── module-level session helpers / singleton ─────────────────────────────


def resolve_session_dir(session: Any) -> Path:
    """Best-effort ``<session.dir>`` resolution for real and stand-in sessions."""
    if session is None:
        raise ValueError("session is required")
    if isinstance(session, (str, Path)):
        return Path(session)
    raw_dir = getattr(session, "dir", None)
    if raw_dir is not None:
        return Path(str(raw_dir))
    context_file = getattr(session, "context_file", None)
    if context_file is not None:
        return Path(str(context_file)).parent
    raise ValueError("session has no usable dir/context_file")


_STORE_CACHE: dict[tuple[str, float, int], ArtifactStore] = {}
_STORE_CACHE_LOCK = threading.Lock()


def get_artifact_store(
    session: Any,
    *,
    retention_days: int | float | None = None,
    max_session_bytes: int | None = None,
) -> ArtifactStore | None:
    """Return a cached :class:`ArtifactStore` for *session* (failure-isolated).

    The store is also attached to ``session.custom_data["_artifact_store"]``
    when available so Part B / tools can access it without rebuilding.
    """
    if session is None:
        return None
    try:
        session_dir = resolve_session_dir(session)
    except Exception:
        return None
    custom = getattr(session, "custom_data", None)
    if (
        retention_days is None
        and max_session_bytes is None
        and isinstance(custom, dict)
    ):
        existing = custom.get("_artifact_store")
        if isinstance(existing, ArtifactStore):
            try:
                existing._refresh()  # pick up external/restored index changes
            except Exception:
                pass
            return existing
    ret = (
        float(retention_days)
        if retention_days is not None
        else float(DEFAULT_ARTIFACT_RETENTION_DAYS)
    )
    max_bytes = (
        int(max_session_bytes)
        if max_session_bytes is not None
        else DEFAULT_ARTIFACT_MAX_SESSION_BYTES
    )
    cache_key = (str(session_dir), ret, max_bytes)
    try:
        with _STORE_CACHE_LOCK:
            store = _STORE_CACHE.get(cache_key)
            if store is None:
                store = ArtifactStore(
                    session_dir,
                    retention_days=ret,
                    max_session_bytes=max_bytes,
                )
                _STORE_CACHE[cache_key] = store
        custom = getattr(session, "custom_data", None)
        if isinstance(custom, dict):
            custom["_artifact_store"] = store
        return store
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to create artifact store for session dir {path}: {err}",
            path=session_dir,
            err=exc,
        )
        return None


def configure_artifact_store(
    session: Any,
    *,
    retention_days: int | float | None = None,
    max_session_bytes: int | None = None,
) -> ArtifactStore | None:
    """Create/configure the session artifact store from loop-control policy."""
    store = get_artifact_store(
        session,
        retention_days=retention_days,
        max_session_bytes=max_session_bytes,
    )
    if store is not None:
        store.configure(
            retention_days=retention_days,
            max_session_bytes=max_session_bytes,
        )
        # Enforce retention policy at session start/resume: expired artifacts
        # are pruned LRU-oldest-first; active artifacts are never deleted.
        with contextlib.suppress(Exception):
            store.prune_expired()
    return store


def restore_from_session(
    session: Any,
    *,
    retention_days: int | float | None = None,
    max_session_bytes: int | None = None,
) -> ArtifactStore | None:
    """Build a fresh store over ``<session.dir>/artifacts`` from disk.

    Used after a process restart / ``Session.resume`` so the new process sees
    exactly what is persisted in ``index.jsonl``.
    """
    if session is None:
        return None
    try:
        session_dir = resolve_session_dir(session)
        store = ArtifactStore(
            session_dir,
            retention_days=(
                retention_days
                if retention_days is not None
                else DEFAULT_ARTIFACT_RETENTION_DAYS
            ),
            max_session_bytes=(
                max_session_bytes
                if max_session_bytes is not None
                else DEFAULT_ARTIFACT_MAX_SESSION_BYTES
            ),
        )
        with contextlib.suppress(Exception):
            store.prune_expired()
        return store
    except Exception:  # noqa: BLE001
        return None


def store_artifact(
    session: Any,
    *,
    kind: str = "tool_output",
    data: bytes | bytearray | memoryview | None = None,
    text: str | None = None,
    meta: Mapping[str, Any] | None = None,
    tool_name: str | None = None,
    command: str | None = None,
    source_path: str | None = None,
    ttl_days: int | float | None = None,
    parent_artifact_id: str | None = None,
) -> str | None:
    """Guarded Phase-4 placeholder hook: persist *data*/*text* for *session*.

    Returns the artifact id, or ``None`` when no store/session is available or
    the write failed (never raises).
    """
    try:
        store = get_artifact_store(session)
        if store is None:
            return None
        extra: dict[str, Any] = {}
        meta_map = meta if isinstance(meta, Mapping) else {}
        mapped_source = source_path
        mapped_tool = tool_name
        mapped_command = command
        for key, value in meta_map.items():
            if key == "path" and mapped_source is None:
                mapped_source = value
            elif key == "tool_name" and mapped_tool is None:
                mapped_tool = value
            elif key == "command" and mapped_command is None:
                mapped_command = value
            elif key == "source_path" and mapped_source is None:
                mapped_source = value
            elif key in ("kind", "ttl_days", "parent_artifact_id"):
                continue
            elif value is not None:
                extra[key] = value
        if isinstance(meta_map.get("ttl_days"), (int, float)) and ttl_days is None:
            ttl_days = meta_map["ttl_days"]
        if meta_map.get("parent_artifact_id") and parent_artifact_id is None:
            parent_artifact_id = str(meta_map["parent_artifact_id"])
        kwargs: dict[str, Any] = {
            "kind": kind,
            "tool_name": str(mapped_tool) if mapped_tool else None,
            "command": str(mapped_command) if mapped_command else None,
            "source_path": _normalize_path(mapped_source),
            "ttl_days": ttl_days,
            "parent_artifact_id": parent_artifact_id,
            "extra": extra or None,
        }
        if data is not None:
            return store.store_bytes(bytes(data), **kwargs)
        if text is not None:
            return store.store_text(text, **kwargs)
        return None
    except Exception as exc:  # noqa: BLE001
        logger.debug("store_artifact hook failed: {err}", err=exc)
        return None


# ── active session context (tools route persisted outputs here) ──────────

_active_session: ContextVar[Any | None] = ContextVar(
    "kimi_active_tool_session", default=None
)


def set_active_session(session: Any) -> Any:
    """Bind the currently executing tool session (returns a reset token)."""
    return _active_session.set(session)


def reset_active_session(token: Any) -> None:
    with contextlib.suppress(Exception):
        _active_session.reset(token)


def get_active_session() -> Any | None:
    try:
        return _active_session.get()
    except Exception:  # noqa: BLE001
        return None


@contextmanager
def bind_active_session(session: Any) -> Iterator[Any]:
    token = _active_session.set(session)
    try:
        yield session
    finally:
        _active_session.reset(token)


# ── path-based reference helper (shell originals / summary fallback) ─────


def _meta_for_path(artifacts_dir: Path, artifact_id: str) -> ArtifactMeta | None:
    index_path = artifacts_dir / ARTIFACT_INDEX_NAME
    found: ArtifactMeta | None = None
    try:
        if index_path.is_file():
            for raw_line in index_path.read_bytes().splitlines():
                if not raw_line.strip():
                    continue
                try:
                    record = orjson.loads(raw_line)
                except Exception:
                    continue
                if not isinstance(record, dict):
                    continue
                if record.get("op") == "delete":
                    if record.get("artifact_id") == artifact_id:
                        found = None
                    continue
                if record.get("artifact_id") == artifact_id:
                    found = ArtifactMeta.from_dict(record)
    except OSError:
        found = None
    if found is not None:
        return found
    payload = artifacts_dir / f"{artifact_id}.dat"
    try:
        if payload.is_file():
            raw = payload.read_bytes()
            return ArtifactMeta(
                artifact_id=artifact_id,
                byte_size=len(raw),
                line_count=_count_lines_bytes(raw),
            )
    except OSError:
        pass
    return None


def format_artifact_reference_for_path(path: str | Path | None) -> str | None:
    """Return the ``[artifact: ...]`` marker when *path* is a durable artifact.

    Returns ``None`` for any other path (temp files, user files, ...).  Safe
    to call on hot message paths: it only inspects the filename first.
    """
    if not path:
        return None
    try:
        p = Path(str(path))
        match = _ARTIFACT_PATH_RE.match(p.name)
        if match is None:
            return None
        artifact_id = match.group(1)
        artifacts_dir = p.parent
        if not artifacts_dir.is_dir():
            return None
        meta = _meta_for_path(artifacts_dir, artifact_id)
        if meta is None:
            return None
        return format_artifact_reference(meta)
    except Exception:  # noqa: BLE001
        return None
