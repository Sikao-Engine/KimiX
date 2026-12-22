"""APSW SQLite cross-session persistent memory store (MiniMax Code §3.5).

Stores durable cross-session notes (user preferences, architectural decisions,
project conventions, verified solutions) in ``~/.kimi/memory.db`` (or an
explicit path) using ``apsw`` with WAL mode, FTS5 full-text search (with
automatic BM25/CJK substring fallback), and deduplication by normalized
content hash.

Windows safety:
- ``close()`` explicitly closes the ``apsw.Connection`` so temporary directories
  and DB files can be cleanly unlinked without ``PermissionError``.
- All operations are thread-safe via ``threading.RLock``.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import apsw
import orjson
import xxhash

from kimi_cli.share import get_share_dir
from kimi_cli.soul.jsonl_search import normalize_text, tokenize
from kimi_cli.utils.logging import logger

MemoryScope = Literal["project", "global"]
MemoryKind = Literal["preference", "decision", "fact", "convention", "solution", "note"]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    project_key TEXT NOT NULL,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '[]',
    source_session_id TEXT NOT NULL DEFAULT '',
    importance REAL NOT NULL DEFAULT 1.0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    last_accessed_at REAL NOT NULL DEFAULT 0.0,
    expired INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_memories_scope_proj ON memories(scope, project_key, expired);
CREATE INDEX IF NOT EXISTS idx_memories_hash ON memories(scope, project_key, content_hash, expired);
CREATE INDEX IF NOT EXISTS idx_memories_updated ON memories(updated_at DESC);
"""

# Idempotent additive migrations (D9).  Applied on every ``__init__`` so an
# existing ``~/.kimi/memory.db`` created by an older binary is upgraded in
# place and remains 100% readable.
_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("derived_from", "TEXT NOT NULL DEFAULT '[]'"),
    ("last_verified", "REAL NOT NULL DEFAULT 0.0"),
    ("confidence", "REAL NOT NULL DEFAULT 0.8"),
    ("ttl_seconds", "REAL DEFAULT NULL"),
    ("dep_fingerprints", "TEXT NOT NULL DEFAULT '{}'"),
    ("invalidation_reason", "TEXT NOT NULL DEFAULT ''"),
)

#: Canonical projection shared by every SELECT so ``_row_to_item`` sees a
#: stable column order (legacy columns first, migration columns appended).
_SELECT_COLUMNS = (
    "id, scope, project_key, kind, content, tags, source_session_id, importance, "
    "created_at, updated_at, access_count, last_accessed_at, derived_from, "
    "last_verified, confidence, ttl_seconds, dep_fingerprints, invalidation_reason"
)

#: Max file size hashed for a dependency fingerprint; larger files degrade to
#: a cheap (mtime_ns, size) signature instead of reading the whole payload.
_DEP_HASH_MAX_BYTES = 8 * 1024 * 1024


def compute_file_fingerprint(path: Path) -> str:
    """Return a stable fingerprint for *path* (xxh64 content or stat tuple).

    Missing paths are reported as ``"missing"`` so an invalidation pass can
    distinguish a deleted dependency from a modified one.
    """
    try:
        st = path.stat()
    except OSError:
        return "missing"
    try:
        if not path.is_file():
            return "missing"
    except OSError:
        return "missing"
    if st.st_size <= _DEP_HASH_MAX_BYTES:
        try:
            return f"xxh64:{xxhash.xxh64(path.read_bytes()).hexdigest()}"
        except OSError:
            return "missing"
    return f"stat:{st.st_mtime_ns}:{st.st_size}"


def normalize_dep_path(rel_path: str | Path, work_dir: str | Path | None = None) -> str:
    """Normalize a dependency path to a POSIX relative path when possible."""
    text = str(rel_path or "").strip().replace("\\", "/")
    if not text:
        return ""
    if work_dir is not None:
        try:
            base = Path(str(work_dir)).resolve()
            candidate = Path(text)
            if not candidate.is_absolute():
                candidate = base / candidate
            return candidate.resolve().relative_to(base).as_posix()
        except Exception:  # noqa: BLE001 — un-normalizable paths keep their spelling
            pass
    while text.startswith("./"):
        text = text[2:]
    return text


def _looks_like_file_ref(ref: str) -> bool:
    text = str(ref or "").strip()
    if not text:
        return False
    if text.startswith(("turn:", "art_", "http://", "https://", "cmd:", "check:")):
        return False
    if text.startswith("mem_"):
        return False
    return True


def capture_dep_fingerprints(
    work_dir: str | Path | None, paths: Iterable[str]
) -> dict[str, str]:
    """Capture current on-disk fingerprints for every existing file in *paths*."""
    out: dict[str, str] = {}
    base = Path(str(work_dir)) if work_dir is not None and str(work_dir).strip() else None
    for raw in paths:
        if not isinstance(raw, str):
            continue
        ref = raw.strip()
        if not _looks_like_file_ref(ref):
            continue
        candidate = Path(ref)
        if not candidate.is_absolute() and base is not None:
            candidate = base / candidate
        try:
            if not candidate.is_file():
                continue
        except OSError:
            continue
        rel = normalize_dep_path(ref, base) if base is not None else normalize_dep_path(ref)
        if rel:
            out[rel] = compute_file_fingerprint(candidate)
    return out

_FTS_SCHEMA_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    id UNINDEXED,
    content,
    tags,
    kind
);
"""


def default_memory_db_path() -> Path:
    return get_share_dir() / "memory.db"


def normalize_project_key(work_dir: str | Path | None) -> str:
    """Normalize a project directory into a stable cross-session key."""
    if work_dir is None:
        return ""
    raw = str(work_dir).strip()
    if not raw:
        return ""
    try:
        resolved = str(Path(raw).resolve())
    except OSError:
        resolved = raw
    return resolved.replace("\\", "/").rstrip("/").lower()


def _content_hash(content: str) -> str:
    norm = " ".join(normalize_text(content).split())
    return xxhash.xxh128_hexdigest(norm.encode("utf-8", errors="replace"))


@dataclass(frozen=True, slots=True)
class MemoryItem:
    id: str
    scope: MemoryScope
    project_key: str
    kind: MemoryKind
    content: str
    tags: tuple[str, ...] = ()
    source_session_id: str = ""
    importance: float = 1.0
    created_at: float = 0.0
    updated_at: float = 0.0
    access_count: int = 0
    last_accessed_at: float = 0.0
    score: float = 0.0
    derived_from: tuple[str, ...] = ()
    last_verified: float = 0.0
    confidence: float = 0.8
    ttl_seconds: float | None = None
    dep_fingerprints: dict[str, str] = field(default_factory=dict)
    invalidation_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "scope": self.scope,
            "project_key": self.project_key,
            "kind": self.kind,
            "content": self.content,
            "tags": list(self.tags),
            "source_session_id": self.source_session_id,
            "importance": self.importance,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "access_count": self.access_count,
            "last_accessed_at": self.last_accessed_at,
            "score": self.score,
            "derived_from": list(self.derived_from),
            "last_verified": self.last_verified,
            "confidence": self.confidence,
            "ttl_seconds": self.ttl_seconds,
            "dep_fingerprints": dict(self.dep_fingerprints),
            "invalidation_reason": self.invalidation_reason,
        }


class MemoryStore:
    """APSW-backed cross-session persistent memory store."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._db_path = Path(db_path) if db_path is not None else default_memory_db_path()
        self._lock = threading.RLock()
        self._conn: apsw.Connection | None = None
        self._fts_available = False
        self._init_db()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _init_db(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = apsw.Connection(str(self._db_path))
        conn.setbusytimeout(5000)
        cur = conn.cursor()
        try:
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(_SCHEMA_SQL)
            self._migrate_schema(cur)
            try:
                cur.execute(_FTS_SCHEMA_SQL)
                self._fts_available = True
            except apsw.SQLError:
                self._fts_available = False
        finally:
            cur.close()
        self._conn = conn

    @staticmethod
    def _migrate_schema(cur: apsw.Cursor) -> None:
        """Idempotently add Phase-5 D9 columns to a legacy ``memories`` table."""
        try:
            existing = {
                str(row[1])
                for row in cur.execute("PRAGMA table_info(memories)")
            }
        except apsw.Error:
            return
        for name, ddl in _MIGRATION_COLUMNS:
            if name in existing:
                continue
            try:
                cur.execute(f"ALTER TABLE memories ADD COLUMN {name} {ddl}")
            except apsw.SQLError as exc:
                # Concurrent process may have migrated first; verify below.
                logger.debug(
                    "Memory schema migration skipped column {col}: {err}",
                    col=name,
                    err=exc,
                )

    def _require_conn(self) -> apsw.Connection:
        if self._conn is None:
            self._init_db()
        assert self._conn is not None
        return self._conn

    @staticmethod
    def _row_to_item(row: tuple[Any, ...], *, score: float = 0.0) -> MemoryItem:
        try:
            tags_raw = orjson.loads(row[5]) if isinstance(row[5], (str, bytes)) else []
            tags = tuple(str(t) for t in tags_raw if isinstance(t, str))
        except Exception:  # noqa: BLE001
            tags = ()
        derived: tuple[str, ...] = ()
        dep_fingerprints: dict[str, str] = {}
        try:
            derived_raw = row[12] if len(row) > 12 else None
            if isinstance(derived_raw, (str, bytes)):
                parsed = orjson.loads(derived_raw)
                if isinstance(parsed, list):
                    derived = tuple(str(x) for x in parsed if isinstance(x, str))
        except Exception:  # noqa: BLE001
            derived = ()
        try:
            deps_raw = row[16] if len(row) > 16 else None
            if isinstance(deps_raw, (str, bytes)):
                parsed_deps = orjson.loads(deps_raw)
                if isinstance(parsed_deps, Mapping):
                    dep_fingerprints = {
                        str(k): str(v) for k, v in parsed_deps.items() if isinstance(k, str)
                    }
        except Exception:  # noqa: BLE001
            dep_fingerprints = {}

        def _float_at(index: int, default: float) -> float:
            if len(row) <= index:
                return default
            value = row[index]
            if isinstance(value, bool) or value is None:
                return default
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        ttl_raw = row[15] if len(row) > 15 else None
        ttl_seconds: float | None
        if isinstance(ttl_raw, bool) or ttl_raw is None:
            ttl_seconds = None
        else:
            try:
                ttl_seconds = float(ttl_raw)
            except (TypeError, ValueError):
                ttl_seconds = None
        return MemoryItem(
            id=str(row[0]),
            scope=row[1],
            project_key=str(row[2]),
            kind=row[3],
            content=str(row[4]),
            tags=tags,
            source_session_id=str(row[6] or ""),
            importance=float(row[7]),
            created_at=float(row[8]),
            updated_at=float(row[9]),
            access_count=int(row[10]),
            last_accessed_at=float(row[11]),
            score=score,
            derived_from=derived,
            last_verified=_float_at(13, 0.0),
            confidence=_float_at(14, 0.8),
            ttl_seconds=ttl_seconds,
            dep_fingerprints=dep_fingerprints,
            invalidation_reason=str(row[17] or "") if len(row) > 17 else "",
        )

    def save(
        self,
        content: str,
        *,
        kind: MemoryKind = "note",
        scope: MemoryScope = "project",
        project_key: str = "",
        tags: list[str] | tuple[str, ...] = (),
        source_session_id: str = "",
        importance: float = 1.0,
        derived_from: Sequence[str] = (),
        last_verified: float | None = None,
        confidence: float = 0.8,
        ttl_seconds: float | None = None,
        dep_fingerprints: Mapping[str, str] | None = None,
        work_dir: str | Path | None = None,
    ) -> MemoryItem:
        """Persist a memory note, deduplicating exact normalized duplicates.

        Phase 5 D9 additions (all optional/keyword-only, backward compatible):
        ``derived_from`` (file paths / artifacts / turn refs), ``confidence``,
        ``ttl_seconds``, ``last_verified`` and ``dep_fingerprints``.  When
        ``dep_fingerprints`` is omitted but ``work_dir`` is provided, the
        fingerprints of all existing file refs in ``derived_from`` are captured
        automatically.
        """
        cleaned = " ".join(content.strip().split())
        if not cleaned:
            raise ValueError("Memory content must not be empty")
        norm_proj = normalize_project_key(project_key) if scope == "project" else ""
        c_hash = _content_hash(cleaned)
        norm_tags = tuple(sorted({t.strip().lower() for t in tags if t and t.strip()}))
        tags_json = orjson.dumps(list(norm_tags)).decode("utf-8")
        now = time.time()
        norm_derived = tuple(
            dict.fromkeys(str(ref).strip() for ref in derived_from if str(ref).strip())
        )
        derived_json = orjson.dumps(list(norm_derived)).decode("utf-8")
        if dep_fingerprints is None:
            deps = (
                capture_dep_fingerprints(work_dir, norm_derived)
                if work_dir is not None
                else {}
            )
        else:
            deps = {str(k): str(v) for k, v in dep_fingerprints.items() if isinstance(k, str)}
        deps_json = orjson.dumps(deps).decode("utf-8")
        try:
            conf_value = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            conf_value = 0.8
        verified_ts = float(last_verified) if last_verified is not None else 0.0

        with self._lock:
            conn = self._require_conn()
            cur = conn.cursor()
            try:
                existing = cur.execute(
                    f"""
                    SELECT {_SELECT_COLUMNS}
                    FROM memories
                    WHERE scope = ? AND project_key = ? AND content_hash = ? AND expired = 0
                    LIMIT 1
                    """,
                    (scope, norm_proj, c_hash),
                ).fetchone()
                if existing is not None:
                    mem_id = str(existing[0])
                    existing_item = self._row_to_item(existing)
                    merged_importance = max(existing_item.importance, float(importance))
                    merged_derived = tuple(
                        dict.fromkeys((*existing_item.derived_from, *norm_derived))
                    )
                    merged_deps = dict(existing_item.dep_fingerprints)
                    merged_deps.update(deps)
                    merged_verified = max(existing_item.last_verified, verified_ts)
                    merged_ttl = (
                        ttl_seconds if ttl_seconds is not None else existing_item.ttl_seconds
                    )
                    merged_conf = max(existing_item.confidence, conf_value)
                    cur.execute(
                        """
                        UPDATE memories
                        SET updated_at = ?, importance = ?, tags = ?, kind = ?,
                            derived_from = ?, last_verified = ?, confidence = ?,
                            ttl_seconds = ?, dep_fingerprints = ?
                        WHERE id = ?
                        """,
                        (
                            now,
                            merged_importance,
                            tags_json,
                            kind,
                            orjson.dumps(list(merged_derived)).decode("utf-8"),
                            merged_verified,
                            merged_conf,
                            merged_ttl,
                            orjson.dumps(merged_deps).decode("utf-8"),
                            mem_id,
                        ),
                    )
                    if self._fts_available:
                        cur.execute("DELETE FROM memories_fts WHERE id = ?", (mem_id,))
                        cur.execute(
                            "INSERT INTO memories_fts(id, content, tags, kind) VALUES (?, ?, ?, ?)",
                            (mem_id, cleaned, " ".join(norm_tags), kind),
                        )
                    return MemoryItem(
                        id=mem_id,
                        scope=scope,
                        project_key=norm_proj,
                        kind=kind,
                        content=cleaned,
                        tags=norm_tags,
                        source_session_id=str(existing[6] or source_session_id),
                        importance=merged_importance,
                        created_at=existing_item.created_at,
                        updated_at=now,
                        access_count=int(existing[10]),
                        last_accessed_at=float(existing[11]),
                        derived_from=merged_derived,
                        last_verified=merged_verified,
                        confidence=merged_conf,
                        ttl_seconds=merged_ttl,
                        dep_fingerprints=merged_deps,
                    )

                mem_id = f"mem_{uuid.uuid4().hex[:12]}"
                cur.execute(
                    """
                    INSERT INTO memories(
                        id, scope, project_key, kind, content, content_hash, tags,
                        source_session_id, importance, created_at, updated_at,
                        access_count, last_accessed_at, expired, derived_from,
                        last_verified, confidence, ttl_seconds, dep_fingerprints,
                        invalidation_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0.0, 0, ?, ?, ?, ?, ?, '')
                    """,
                    (
                        mem_id,
                        scope,
                        norm_proj,
                        kind,
                        cleaned,
                        c_hash,
                        tags_json,
                        source_session_id,
                        float(importance),
                        now,
                        now,
                        derived_json,
                        verified_ts,
                        conf_value,
                        ttl_seconds,
                        deps_json,
                    ),
                )
                if self._fts_available:
                    cur.execute(
                        "INSERT INTO memories_fts(id, content, tags, kind) VALUES (?, ?, ?, ?)",
                        (mem_id, cleaned, " ".join(norm_tags), kind),
                    )
                return MemoryItem(
                    id=mem_id,
                    scope=scope,
                    project_key=norm_proj,
                    kind=kind,
                    content=cleaned,
                    tags=norm_tags,
                    source_session_id=source_session_id,
                    importance=float(importance),
                    created_at=now,
                    updated_at=now,
                    derived_from=norm_derived,
                    last_verified=verified_ts,
                    confidence=conf_value,
                    ttl_seconds=ttl_seconds,
                    dep_fingerprints=deps,
                )
            finally:
                cur.close()

    def search(
        self,
        query: str,
        *,
        project_key: str | None = None,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
        top_k: int = 5,
    ) -> list[MemoryItem]:
        """Search persistent memories using hybrid FTS5 + token/CJK overlap ranking."""
        if top_k <= 0 or not query or not query.strip():
            return []
        norm_proj = normalize_project_key(project_key) if project_key else ""
        norm_query = normalize_text(query.strip())
        query_tokens = list(dict.fromkeys(tokenize(norm_query)))

        with self._lock:
            conn = self._require_conn()
            cur = conn.cursor()
            try:
                clauses = ["expired = 0"]
                params: list[Any] = []
                if scope == "global":
                    clauses.append("scope = 'global'")
                elif scope == "project":
                    clauses.append("scope = 'project' AND project_key = ?")
                    params.append(norm_proj)
                elif norm_proj:
                    # Include both current project memories and global memories
                    clauses.append("(scope = 'global' OR (scope = 'project' AND project_key = ?))")
                    params.append(norm_proj)
                if kind is not None:
                    clauses.append("kind = ?")
                    params.append(kind)

                where_sql = " AND ".join(clauses)
                rows = list(
                    cur.execute(
                        f"""
                        SELECT {_SELECT_COLUMNS}
                        FROM memories
                        WHERE {where_sql}
                        ORDER BY updated_at DESC
                        LIMIT 1000
                        """,
                        params,
                    )
                )
                if not rows:
                    return []

                # Optional FTS5 boost scores (failure-isolated for arbitrary punctuation queries)
                fts_scores: dict[str, float] = {}
                if self._fts_available and query_tokens:
                    fts_query = " OR ".join(
                        f'"{tok.replace(chr(34), "")}"' for tok in query_tokens if tok
                    )
                    if fts_query:
                        try:
                            for fts_id, bm25_val in cur.execute(
                                "SELECT id, bm25(memories_fts) FROM memories_fts WHERE memories_fts MATCH ? LIMIT 200",
                                (fts_query,),
                            ):
                                # SQLite bm25() returns smaller/negative values for better matches
                                fts_scores[str(fts_id)] = max(0.1, -float(bm25_val) + 1.0)
                        except apsw.SQLError:
                            pass

                now = time.time()
                scored: list[MemoryItem] = []
                for row in rows:
                    item = self._row_to_item(row)
                    haystack = normalize_text(
                        f"{item.content} {' '.join(item.tags)} {item.kind}"
                    )
                    doc_tokens = set(tokenize(haystack))
                    score = 0.0
                    if norm_query in haystack:
                        score += 3.0
                    if query_tokens:
                        overlap = sum(1 for tok in query_tokens if tok in doc_tokens)
                        if overlap > 0:
                            score += 2.0 * (overlap / len(query_tokens))
                    if item.id in fts_scores:
                        score += fts_scores[item.id]
                    if score <= 0.0:
                        continue
                    # Recency + importance boost (30-day gentle decay)
                    age_days = max(0.0, (now - item.updated_at) / 86_400.0)
                    recency = 1.0 + 0.25 * math.exp(-age_days / 30.0)
                    proj_boost = 1.15 if (norm_proj and item.scope == "project") else 1.0
                    final_score = score * recency * proj_boost * max(0.5, item.importance)
                    scored.append(self._row_to_item(row, score=final_score))

                scored.sort(key=lambda m: (-m.score, -m.updated_at, m.id))
                top_items = scored[:top_k]

                # Update access telemetry for returned items
                for item in top_items:
                    cur.execute(
                        "UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? WHERE id = ?",
                        (now, item.id),
                    )
                return top_items
            finally:
                cur.close()

    def list_recent(
        self,
        *,
        limit: int = 20,
        project_key: str | None = None,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
    ) -> list[MemoryItem]:
        if limit <= 0:
            return []
        norm_proj = normalize_project_key(project_key) if project_key else ""
        with self._lock:
            conn = self._require_conn()
            cur = conn.cursor()
            try:
                clauses = ["expired = 0"]
                params: list[Any] = []
                if scope == "global":
                    clauses.append("scope = 'global'")
                elif scope == "project":
                    clauses.append("scope = 'project' AND project_key = ?")
                    params.append(norm_proj)
                elif norm_proj:
                    clauses.append("(scope = 'global' OR (scope = 'project' AND project_key = ?))")
                    params.append(norm_proj)
                if kind is not None:
                    clauses.append("kind = ?")
                    params.append(kind)
                params.append(limit)
                rows = cur.execute(
                    f"""
                    SELECT {_SELECT_COLUMNS}
                    FROM memories
                    WHERE {' AND '.join(clauses)}
                    ORDER BY updated_at DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
                return [self._row_to_item(r) for r in rows]
            finally:
                cur.close()

    # ── Phase 5 D9: staleness / verification lifecycle ───────────────────

    def get(self, memory_id: str, *, include_expired: bool = True) -> MemoryItem | None:
        """Return one memory by id (optionally excluding expired rows)."""
        with self._lock:
            conn = self._require_conn()
            cur = conn.cursor()
            try:
                clause = "" if include_expired else " AND expired = 0"
                row = cur.execute(
                    f"SELECT {_SELECT_COLUMNS} FROM memories WHERE id = ?{clause}",
                    (memory_id,),
                ).fetchone()
                return self._row_to_item(row) if row is not None else None
            finally:
                cur.close()

    def list_all(self, *, include_expired: bool = False) -> list[MemoryItem]:
        """Return every stored memory (used by invalidation and diagnostics)."""
        with self._lock:
            conn = self._require_conn()
            cur = conn.cursor()
            try:
                clause = "" if include_expired else " WHERE expired = 0"
                rows = cur.execute(
                    f"SELECT {_SELECT_COLUMNS} FROM memories{clause} ORDER BY updated_at DESC"
                ).fetchall()
                return [self._row_to_item(r) for r in rows]
            finally:
                cur.close()

    def invalidate_stale(self, work_dir: str | Path | None = None) -> int:
        """Expire memories whose TTL elapsed or whose file dependencies changed.

        * TTL: ``now > created_at + ttl_seconds`` expires the row.
        * Dependencies: every recorded ``dep_fingerprints`` entry is re-checked
          against the file on disk (relative to ``work_dir``).  A changed or
          missing dependency expires the memory with an ``invalidation_reason``
          instead of serving a stale fact forever.

        Returns the number of invalidated (expired) memories.  Never raises.
        """
        try:
            base = (
                Path(str(work_dir))
                if work_dir is not None and str(work_dir).strip()
                else None
            )
            norm_proj = normalize_project_key(base) if base is not None else ""
            now = time.time()
            invalidated = 0
            with self._lock:
                conn = self._require_conn()
                cur = conn.cursor()
                try:
                    rows = list(
                        cur.execute(
                            f"SELECT {_SELECT_COLUMNS} FROM memories WHERE expired = 0"
                        )
                    )
                    for row in rows:
                        item = self._row_to_item(row)
                        reason = ""
                        if item.ttl_seconds is not None and now > item.created_at + max(
                            0.0, item.ttl_seconds
                        ):
                            reason = (
                                f"ttl_expired: age {max(0.0, now - item.created_at):.0f}s "
                                f"exceeds ttl {item.ttl_seconds:g}s"
                            )
                        elif base is not None and item.dep_fingerprints and (
                            not norm_proj
                            or item.scope == "global"
                            or item.project_key == norm_proj
                        ):
                            for rel, recorded in item.dep_fingerprints.items():
                                candidate = Path(rel)
                                if not candidate.is_absolute():
                                    candidate = base / rel
                                current = compute_file_fingerprint(candidate)
                                if current == recorded:
                                    continue
                                if current == "missing":
                                    reason = f"dependency_missing: {rel}"
                                else:
                                    reason = f"dependency_changed: {rel}"
                                break
                        if not reason:
                            continue
                        cur.execute(
                            "UPDATE memories SET expired = 1, invalidation_reason = ?, "
                            "updated_at = ? WHERE id = ?",
                            (reason, now, item.id),
                        )
                        if self._fts_available:
                            cur.execute(
                                "DELETE FROM memories_fts WHERE id = ?", (item.id,)
                            )
                        invalidated += 1
                    return invalidated
                finally:
                    cur.close()
        except Exception as exc:  # noqa: BLE001 — invalidation must never break a turn
            logger.warning("Memory invalidation failed: {err}", err=exc)
            return 0

    def mark_verified(
        self, memory_id: str, work_dir: str | Path | None = None
    ) -> MemoryItem | None:
        """Refresh ``last_verified`` + dependency fingerprints and revive the row."""
        try:
            base = (
                Path(str(work_dir))
                if work_dir is not None and str(work_dir).strip()
                else None
            )
            now = time.time()
            with self._lock:
                conn = self._require_conn()
                cur = conn.cursor()
                try:
                    row = cur.execute(
                        f"SELECT {_SELECT_COLUMNS} FROM memories WHERE id = ?",
                        (memory_id,),
                    ).fetchone()
                    if row is None:
                        return None
                    item = self._row_to_item(row)
                    dep_paths = list(item.dep_fingerprints.keys())
                    for ref in item.derived_from:
                        if _looks_like_file_ref(ref):
                            dep_paths.append(ref)
                    new_fps = (
                        capture_dep_fingerprints(base, dep_paths)
                        if base is not None
                        else dict(item.dep_fingerprints)
                    )
                    cur.execute(
                        "UPDATE memories SET last_verified = ?, dep_fingerprints = ?, "
                        "expired = 0, invalidation_reason = '', updated_at = ? WHERE id = ?",
                        (
                            now,
                            orjson.dumps(new_fps).decode("utf-8"),
                            now,
                            memory_id,
                        ),
                    )
                    if self._fts_available:
                        cur.execute(
                            "DELETE FROM memories_fts WHERE id = ?", (memory_id,)
                        )
                        cur.execute(
                            "INSERT INTO memories_fts(id, content, tags, kind) VALUES (?, ?, ?, ?)",
                            (
                                memory_id,
                                item.content,
                                " ".join(item.tags),
                                item.kind,
                            ),
                        )
                    return MemoryItem(
                        id=item.id,
                        scope=item.scope,
                        project_key=item.project_key,
                        kind=item.kind,
                        content=item.content,
                        tags=item.tags,
                        source_session_id=item.source_session_id,
                        importance=item.importance,
                        created_at=item.created_at,
                        updated_at=now,
                        access_count=item.access_count,
                        last_accessed_at=item.last_accessed_at,
                        derived_from=item.derived_from,
                        last_verified=now,
                        confidence=max(item.confidence, 0.8),
                        ttl_seconds=item.ttl_seconds,
                        dep_fingerprints=new_fps,
                        invalidation_reason="",
                    )
                finally:
                    cur.close()
        except Exception as exc:  # noqa: BLE001 — verification must never raise
            logger.warning("Memory mark_verified failed: {err}", err=exc)
            return None

    def delete(self, memory_id: str) -> bool:
        with self._lock:
            conn = self._require_conn()
            cur = conn.cursor()
            try:
                exists = cur.execute(
                    "SELECT 1 FROM memories WHERE id = ? AND expired = 0",
                    (memory_id,),
                ).fetchone()
                if exists is None:
                    return False
                cur.execute("UPDATE memories SET expired = 1 WHERE id = ?", (memory_id,))
                if self._fts_available:
                    cur.execute("DELETE FROM memories_fts WHERE id = ?", (memory_id,))
                return True
            finally:
                cur.close()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed closing memory DB {path}: {err}", path=self._db_path, err=exc)
                finally:
                    self._conn = None

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
