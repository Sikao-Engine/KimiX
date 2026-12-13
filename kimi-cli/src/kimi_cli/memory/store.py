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
from dataclasses import dataclass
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
            "score": self.score,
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
            try:
                cur.execute(_FTS_SCHEMA_SQL)
                self._fts_available = True
            except apsw.SQLError:
                self._fts_available = False
        finally:
            cur.close()
        self._conn = conn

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
    ) -> MemoryItem:
        """Persist a memory note, deduplicating exact normalized duplicates."""
        cleaned = " ".join(content.strip().split())
        if not cleaned:
            raise ValueError("Memory content must not be empty")
        norm_proj = normalize_project_key(project_key) if scope == "project" else ""
        c_hash = _content_hash(cleaned)
        norm_tags = tuple(sorted({t.strip().lower() for t in tags if t and t.strip()}))
        tags_json = orjson.dumps(list(norm_tags)).decode("utf-8")
        now = time.time()

        with self._lock:
            conn = self._require_conn()
            cur = conn.cursor()
            try:
                existing = cur.execute(
                    """
                    SELECT id, scope, project_key, kind, content, tags,
                           source_session_id, importance, created_at, updated_at,
                           access_count, last_accessed_at
                    FROM memories
                    WHERE scope = ? AND project_key = ? AND content_hash = ? AND expired = 0
                    LIMIT 1
                    """,
                    (scope, norm_proj, c_hash),
                ).fetchone()
                if existing is not None:
                    mem_id = str(existing[0])
                    merged_importance = max(float(existing[7]), float(importance))
                    cur.execute(
                        """
                        UPDATE memories
                        SET updated_at = ?, importance = ?, tags = ?, kind = ?
                        WHERE id = ?
                        """,
                        (now, merged_importance, tags_json, kind, mem_id),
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
                        created_at=float(existing[8]),
                        updated_at=now,
                        access_count=int(existing[10]),
                        last_accessed_at=float(existing[11]),
                    )

                mem_id = f"mem_{uuid.uuid4().hex[:12]}"
                cur.execute(
                    """
                    INSERT INTO memories(
                        id, scope, project_key, kind, content, content_hash, tags,
                        source_session_id, importance, created_at, updated_at,
                        access_count, last_accessed_at, expired
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0.0, 0)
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
                        SELECT id, scope, project_key, kind, content, tags,
                               source_session_id, importance, created_at, updated_at,
                               access_count, last_accessed_at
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
                    SELECT id, scope, project_key, kind, content, tags,
                           source_session_id, importance, created_at, updated_at,
                           access_count, last_accessed_at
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
