"""APSW SQLite storage layer: transactions, FTS sync, audit events, CRUD primitives."""

from __future__ import annotations

import contextlib
import uuid
from typing import Any, Iterator

import apsw
import orjson
import pendulum

from .constants import MAX_OBS_SNAPSHOTS
from .errors import (
    ConflictError,
    CorruptDatabaseError,
    NotFoundError,
    PermissionDeniedError,
)
from .hashing import canonical_json
from .paths import coerce_local_path
from .schema import apply_pragmas, initialize_db
from .tokenizer import body_text_for_indexing, identifier_tokens

MEMORY_COLS = (
    "id",
    "repo_scope",
    "branch_scope",
    "kind",
    "title",
    "trigger_text",
    "body_json",
    "keywords_json",
    "scope_json",
    "lifecycle",
    "superseded_by",
    "trust_level",
    "locked_by_human",
    "importance",
    "version",
    "embed_model_id",
    "embed_source_hash",
    "created_by",
    "created_at",
    "updated_at",
    "last_verified_at",
)

ANCHOR_COLS = (
    "id",
    "repo_id",
    "kind",
    "path",
    "start_line",
    "end_line",
    "byte_start",
    "byte_end",
    "symbol_key",
    "watch_scope",
    "verified_rev_id",
    "bound_blob_hash",
    "bound_range_hash",
    "bound_norm_hash",
    "bound_sig_hash",
    "code_excerpt_at_verified",
    "version",
)

PATCHABLE_FIELDS = (
    "branch_scope",
    "title",
    "trigger_text",
    "body_json",
    "keywords_json",
    "scope_json",
    "lifecycle",
    "superseded_by",
    "trust_level",
    "importance",
    "last_verified_at",
    "embed_model_id",
    "embed_source_hash",
)


def now_iso() -> str:
    return pendulum.now("UTC").to_iso8601_string()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


class Store:
    """Single-connection SQLite store (WAL + BEGIN IMMEDIATE + explicit close)."""

    def __init__(self, db_path: Any, *, preview: bool = False) -> None:
        self.db_path = coerce_local_path(db_path)
        if not preview:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._closed = False
        try:
            self.conn: Any = apsw.Connection(":memory:" if preview else str(self.db_path))
            if preview and self.db_path.is_file():
                # Dry runs need existing memories for similarity search, but even
                # a read query normally writes snapshots and observations.
                source = apsw.Connection(str(self.db_path), flags=apsw.SQLITE_OPEN_READONLY)
                with contextlib.closing(source), self.conn.backup("main", source, "main") as backup:
                    backup.step()
            apply_pragmas(self.conn)
            initialize_db(self.conn)
        except apsw.Error as exc:
            raise CorruptDatabaseError(f"Failed to open SQLite database {db_path}: {exc}") from exc

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self.conn.close(force=True)
            except TypeError:
                self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @contextlib.contextmanager
    def tx(self) -> Iterator[Any]:
        if self.conn.in_transaction:
            yield self.conn
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
            self.conn.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(Exception):
                self.conn.execute("ROLLBACK")
            raise

    # -- meta & snapshots --------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row is not None else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value)
        )

    @staticmethod
    def adopt_unborn_memories(conn: Any, repo_id: str) -> None:
        """Move provisional scopes to the clone's stable ID after its first commit."""
        if repo_id.startswith("repo_unborn_"):
            return
        old_ids = list(conn.execute(
            "SELECT DISTINCT repo_scope FROM memories WHERE repo_scope GLOB 'repo_unborn_*'"
        ))
        if old_ids:
            with conn:
                for (previous,) in old_ids:
                    conn.execute("UPDATE memories SET repo_scope = ? WHERE repo_scope = ?", (repo_id, previous))
                    for table in ("anchors", "snapshots", "impact_batches", "task_runs"):
                        conn.execute(f"UPDATE {table} SET repo_id = ? WHERE repo_id = ?", (repo_id, previous))

    def upsert_snapshot(
        self,
        snap: dict[str, Any],
        repo_id: str,
        file_blobs: list[tuple[str, bytes | None]] | None = None,
    ) -> None:
        with self.tx():
            self._upsert_snapshot_in_tx(self.conn, snap, repo_id, file_blobs)

    def _upsert_snapshot_in_tx(
        self,
        conn: Any,
        snap: dict[str, Any],
        repo_id: str,
        file_blobs: list[tuple[str, bytes | None]] | None = None,
    ) -> None:
        conn.execute(
            "INSERT OR IGNORE INTO snapshots "
            "(snapshot_id, repo_id, kind, commit_sha, base_commit_sha, branch, worktree_id, tree_hash, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                snap["snapshot_id"],
                repo_id,
                snap["kind"],
                snap.get("commit_sha"),
                snap.get("base_commit_sha"),
                snap.get("branch"),
                snap.get("worktree_id"),
                snap["tree_hash"],
                now_iso(),
            ),
        )
        if file_blobs:
            for path, blob in file_blobs:
                conn.execute(
                    "INSERT OR REPLACE INTO snapshot_files (snapshot_id, path, content) VALUES (?, ?, ?)",
                    (snap["snapshot_id"], path, blob),
                )

    def get_snapshot_row(self, snapshot_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT snapshot_id, kind, commit_sha, base_commit_sha, branch, worktree_id, tree_hash "
            "FROM snapshots WHERE snapshot_id = ?",
            (snapshot_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "snapshot_id": row[0],
            "kind": row[1],
            "commit_sha": row[2],
            "base_commit_sha": row[3],
            "branch": row[4],
            "worktree_id": row[5],
            "tree_hash": row[6],
        }

    def snapshot_file_entry(self, snapshot_id: str, path: str) -> tuple[bytes | None] | None:
        """No row inherits the base commit. A row with NULL content records deletion."""
        return self.conn.execute(
            "SELECT content FROM snapshot_files WHERE snapshot_id = ? AND path = ?",
            (snapshot_id, path),
        ).fetchone()

    def get_snapshot_file_blob(self, snapshot_id: str, path: str) -> bytes | None:
        row = self.snapshot_file_entry(snapshot_id, path)
        return row[0] if row else None

    # -- row serialization -------------------------------------------------

    @staticmethod
    def _row_to_dict(row: Any, cols: tuple[str, ...]) -> dict[str, Any] | None:
        if row is None:
            return None
        return dict(zip(cols, row))

    @staticmethod
    def _enrich_memory(d: dict[str, Any]) -> dict[str, Any]:
        out = dict(d)
        try:
            out["body"] = orjson.loads(out["body_json"])
        except Exception:
            out["body"] = {}
        try:
            out["keywords"] = orjson.loads(out["keywords_json"])
        except Exception:
            out["keywords"] = []
        try:
            out["scope"] = orjson.loads(out["scope_json"])
        except Exception:
            out["scope"] = {}
        return out

    def get_memory_raw(self, memory_id: str, *, conn: Any = None) -> dict[str, Any] | None:
        c = conn or self.conn
        row = c.execute(
            f"SELECT {', '.join(MEMORY_COLS)} FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return self._row_to_dict(row, MEMORY_COLS)

    def require_memory(self, memory_id: str, *, conn: Any = None) -> dict[str, Any]:
        row = self.get_memory_raw(memory_id, conn=conn)
        if row is None:
            raise NotFoundError(f"Memory not found: {memory_id}", memory_id=memory_id)
        return row

    def memory_anchors_rows(
        self, memory_id: str, *, conn: Any = None
    ) -> list[dict[str, Any]]:
        c = conn or self.conn
        cur = c.execute(
            "SELECT a.id, a.repo_id, a.kind, a.path, a.start_line, a.end_line, a.byte_start, a.byte_end, "
            "a.symbol_key, a.watch_scope, a.verified_rev_id, a.bound_blob_hash, a.bound_range_hash, "
            "a.bound_norm_hash, a.bound_sig_hash, a.code_excerpt_at_verified, a.version, "
            "l.rel, l.role, l.strength, l.weight "
            "FROM memory_anchors l JOIN anchors a ON a.id = l.anchor_id "
            "WHERE l.memory_id = ? ORDER BY a.id, l.rel, l.role",
            (memory_id,),
        )
        keys = ANCHOR_COLS + ("rel", "role", "strength", "weight")
        return [dict(zip(keys, r)) for r in cur]

    def get_anchors_map(
        self, memory_ids: list[str], *, conn: Any = None
    ) -> dict[str, list[dict[str, Any]]]:
        result: dict[str, list[dict[str, Any]]] = {mid: [] for mid in memory_ids}
        if not memory_ids:
            return result
        c = conn or self.conn
        for i in range(0, len(memory_ids), 500):
            chunk = memory_ids[i : i + 500]
            ph = ",".join("?" for _ in chunk)
            cur = c.execute(
                f"SELECT l.memory_id, a.id, a.repo_id, a.kind, a.path, a.start_line, a.end_line, "
                f"a.byte_start, a.byte_end, a.symbol_key, a.watch_scope, a.verified_rev_id, "
                f"a.bound_blob_hash, a.bound_range_hash, a.bound_norm_hash, a.bound_sig_hash, "
                f"a.code_excerpt_at_verified, a.version, l.rel, l.role, l.strength, l.weight "
                f"FROM memory_anchors l JOIN anchors a ON a.id = l.anchor_id "
                f"WHERE l.memory_id IN ({ph}) ORDER BY a.id, l.rel, l.role",
                chunk,
            )
            keys = ("memory_id",) + ANCHOR_COLS + ("rel", "role", "strength", "weight")
            for r in cur:
                d = dict(zip(keys, r))
                mid = str(d.pop("memory_id"))
                result.setdefault(mid, []).append(d)
        return result

    def enrich_with_anchors(
        self, row: dict[str, Any], *, include_anchors: bool = True, conn: Any = None
    ) -> dict[str, Any]:
        d = self._enrich_memory(row)
        if include_anchors:
            anchors = self.memory_anchors_rows(str(d["id"]), conn=conn)
            for a in anchors:
                a.pop("code_excerpt_at_verified", None)
            d["anchors"] = anchors
        return d

    # -- optimistic lock & permissions -------------------------------------

    @staticmethod
    def check_write_access(
        row: dict[str, Any], actor_role: str, *, allow_hard_delete: bool = False
    ) -> None:
        if actor_role == "agent" and int(row.get("locked_by_human") or 0) == 1:
            from .errors import LockedMemoryError

            raise LockedMemoryError(
                f"Memory {row['id']} is locked by a human maintainer",
                memory_id=row["id"],
                version=row["version"],
            )
        _ = allow_hard_delete

    def check_base_version(self, row: dict[str, Any], base_version: int | None) -> None:
        if base_version is not None and int(row["version"]) != int(base_version):
            raise ConflictError(
                f"Version conflict on {row['id']}: expected {base_version}, current {row['version']}",
                memory_id=row["id"],
                expected_version=int(base_version),
                current_version=int(row["version"]),
                current_item=self._enrich_memory(row),
            )

    # -- FTS synchronization -----------------------------------------------

    def path_symbol_text(self, memory_id: str, *, conn: Any = None) -> str:
        c = conn or self.conn
        rows = list(
            c.execute(
                "SELECT DISTINCT a.path, a.symbol_key FROM memory_anchors l "
                "JOIN anchors a ON a.id = l.anchor_id WHERE l.memory_id = ?",
                (memory_id,),
            )
        )
        raw: list[str] = []
        for p, s in rows:
            if p:
                raw.append(str(p))
            if s:
                raw.append(str(s))
        joined = " ".join(raw)
        from .native_bridge import memory_compat

        toks = set(raw) | set(memory_compat().identifier_tokens(joined))
        return " ".join(sorted(toks))

    def sync_fts(self, memory_id: str, *, conn: Any = None) -> None:
        from .native_bridge import memory_compat

        mc = memory_compat()
        c = conn or self.conn
        rid = mc.fts_rowid(memory_id)
        c.execute("DELETE FROM memories_fts_word WHERE rowid = ?", (rid,))
        c.execute("DELETE FROM memories_fts_ngram WHERE rowid = ?", (rid,))
        row = self.get_memory_raw(memory_id, conn=c)
        if row is None:
            return
        body = orjson.loads(row["body_json"])
        kws = orjson.loads(row["keywords_json"])
        body_text = body_text_for_indexing(str(row["kind"]), body)
        kw_text = " ".join(str(k) for k in kws)
        title = str(row["title"])
        trig = str(row["trigger_text"])
        ident = " ".join(
            identifier_tokens(f"{title} {trig} {kw_text} {body_text[:4000]}")
        )
        path_sym = self.path_symbol_text(memory_id, conn=c)
        c.execute(
            "INSERT INTO memories_fts_word "
            "(rowid, memory_id, title, trigger_text, body_text, keywords_text, identifier_tokens, path_symbol_text) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (rid, memory_id, title, trig, body_text, kw_text, ident, path_sym),
        )
        ngrams = " ".join(mc.ngram_tokens(f"{title} {trig} {kw_text} {body_text[:8000]}"))
        c.execute(
            "INSERT INTO memories_fts_ngram (rowid, memory_id, ngram_tokens) VALUES (?, ?, ?)",
            (rid, memory_id, ngrams),
        )

    def rebuild_fts(self) -> int:
        with self.tx():
            self.conn.execute("DELETE FROM memories_fts_word")
            self.conn.execute("DELETE FROM memories_fts_ngram")
            ids = [str(r[0]) for r in self.conn.execute("SELECT id FROM memories").fetchall()]
            for mid in ids:
                self.sync_fts(mid, conn=self.conn)
        return len(ids)

    # -- audit events ------------------------------------------------------

    def find_idempotent_result(self, key: str | None, *, conn: Any = None) -> Any | None:
        if not key:
            return None
        c = conn or self.conn
        row = c.execute(
            "SELECT patch_json FROM memory_events WHERE idempotency_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        payload = orjson.loads(row[0])
        return payload.get("result")

    def insert_event(
        self,
        memory_id: str,
        version: int,
        op: str,
        actor: str,
        reason: str | None,
        before_fields: dict[str, Any] | None,
        after_fields: dict[str, Any] | None,
        result: Any,
        idempotency_key: str | None = None,
        *,
        conn: Any = None,
        created_at: str | None = None,
    ) -> None:
        c = conn or self.conn
        patch = {"before": before_fields, "after": after_fields, "result": result}
        c.execute(
            "INSERT INTO memory_events "
            "(memory_id, version, op, actor, reason, patch_json, idempotency_key, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                memory_id,
                int(version),
                op,
                actor,
                reason,
                canonical_json(patch),
                idempotency_key,
                created_at or now_iso(),
            ),
        )

    def state_at_version(self, memory_id: str, version: int) -> dict[str, Any]:
        """Reconstruct memory row fields at given version by replaying audit events."""
        events = list(
            self.conn.execute(
                "SELECT version, op, patch_json FROM memory_events WHERE memory_id = ? "
                "AND seq >= (SELECT MAX(seq) FROM memory_events WHERE memory_id = ? "
                "AND op IN ('create', 'purge')) ORDER BY seq ASC",
                (memory_id, memory_id),
            )
        )
        if events and events[0][1] == "purge":
            # A purge must not persist another copy of the body. Undo subsequent
            # deltas in memory to recover only versions at or after the purge.
            current = self.require_memory(memory_id)
            for ver, _op, pj in reversed(events):
                if ver == version:
                    current["version"] = version
                    return current
                current.update(orjson.loads(pj).get("before") or {})
            raise NotFoundError(f"No auditable state at version {version} for {memory_id}")
        state: dict[str, Any] | None = None
        for ver, op, pj in events:
            payload = orjson.loads(pj)
            if op == "create" and payload.get("after"):
                state = dict(payload["after"])
            elif state is not None and payload.get("after") and isinstance(payload["after"], dict):
                for k, v in payload["after"].items():
                    if k != "version":
                        state[k] = v
            if state is not None:
                state["version"] = int(ver)
            if int(ver) >= int(version):
                break
        if state is None or state["version"] != version:
            raise NotFoundError(f"No auditable state at version {version} for {memory_id}")
        return state

    def update_memory_columns(
        self,
        memory_id: str,
        changes: dict[str, Any],
        expected_version: int,
        *,
        bump_version: bool = True,
        conn: Any,
        now: str | None = None,
    ) -> int:
        new_ver = expected_version + 1 if bump_version else expected_version
        sets = ["version = ?"]
        vals: list[Any] = [new_ver]
        for k, v in changes.items():
            if k not in PATCHABLE_FIELDS and k != "locked_by_human" and k != "repo_scope":
                continue
            sets.append(f"{k} = ?")
            vals.append(v)
        if now is not None:
            sets.append("updated_at = ?")
            vals.append(now)
        sql = (
            f"UPDATE memories SET {', '.join(sets)} WHERE id = ? AND version = ?"
        )
        vals.extend([memory_id, int(expected_version)])
        c = conn or self.conn
        c.execute(sql, vals)
        changed = int(c.changes())
        if changed == 0:
            cur_row = self.get_memory_raw(memory_id, conn=c)
            raise ConflictError(
                f"Concurrent modification on {memory_id}",
                memory_id=memory_id,
                expected_version=int(expected_version),
                current_version=int(cur_row["version"]) if cur_row else -1,
                current_item=self._enrich_memory(cur_row) if cur_row else None,
            )
        return new_ver

    # -- anchors & observations --------------------------------------------

    def insert_anchor(self, anchor_row: dict[str, Any], *, conn: Any = None) -> None:
        c = conn or self.conn
        vals = [anchor_row.get(k) for k in ANCHOR_COLS]
        c.execute(
            f"INSERT INTO anchors ({', '.join(ANCHOR_COLS)}) VALUES ({', '.join('?' for _ in ANCHOR_COLS)})",
            vals,
        )

    def update_anchor(
        self, anchor_id: str, changes: dict[str, Any], *, bump_version: bool = True, conn: Any = None
    ) -> None:
        c = conn or self.conn
        sets: list[str] = []
        vals: list[Any] = []
        for k, v in changes.items():
            if k in ANCHOR_COLS and k != "id":
                sets.append(f"{k} = ?")
                vals.append(v)
        if bump_version:
            sets.append("version = version + 1")
        if sets:
            vals.append(anchor_id)
            c.execute(f"UPDATE anchors SET {', '.join(sets)} WHERE id = ?", vals)

    def link_anchor_row(
        self,
        memory_id: str,
        anchor_id: str,
        rel: str,
        role: str = "primary",
        strength: str = "explicit",
        weight: float = 1.0,
        *,
        conn: Any = None,
    ) -> None:
        c = conn or self.conn
        c.execute(
            "INSERT OR IGNORE INTO memory_anchors (memory_id, anchor_id, rel, role, strength, weight) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (memory_id, anchor_id, rel, role, strength, float(weight)),
        )

    def unlink_anchor_row(
        self,
        memory_id: str,
        anchor_id: str,
        rel: str | None = None,
        role: str | None = None,
        *,
        conn: Any = None,
    ) -> None:
        c = conn or self.conn
        sql = "DELETE FROM memory_anchors WHERE memory_id = ? AND anchor_id = ?"
        vals: list[Any] = [memory_id, anchor_id]
        if rel is not None:
            sql += " AND rel = ?"
            vals.append(rel)
        if role is not None:
            sql += " AND role = ?"
            vals.append(role)
        c.execute(sql, vals)

    def gc_orphan_anchors(self, *, conn: Any = None) -> None:
        c = conn or self.conn
        c.execute(
            "DELETE FROM anchors WHERE id NOT IN (SELECT DISTINCT anchor_id FROM memory_anchors)"
        )

    def get_observation(
        self, anchor_id: str, snapshot_id: str, *, conn: Any = None
    ) -> dict[str, Any] | None:
        c = conn or self.conn
        row = c.execute(
            "SELECT anchor_id, snapshot_id, path, start_line, end_line, match_state, norm_hash, sig_hash, "
            "candidate_path, candidate_start_line, candidate_end_line, confidence, observed_at "
            "FROM anchor_observations WHERE anchor_id = ? AND snapshot_id = ?",
            (anchor_id, snapshot_id),
        ).fetchone()
        if row is None:
            return None
        cols = (
            "anchor_id", "snapshot_id", "path", "start_line", "end_line", "match_state",
            "norm_hash", "sig_hash", "candidate_path", "candidate_start_line",
            "candidate_end_line", "confidence", "observed_at",
        )
        return dict(zip(cols, row))

    def put_observation(self, obs: dict[str, Any], *, conn: Any = None) -> None:
        c = conn or self.conn
        cols = (
            "anchor_id", "snapshot_id", "path", "start_line", "end_line", "match_state",
            "norm_hash", "sig_hash", "candidate_path", "candidate_start_line",
            "candidate_end_line", "confidence", "observed_at",
        )
        c.execute(
            f"INSERT OR REPLACE INTO anchor_observations ({', '.join(cols)}) "
            f"VALUES ({', '.join('?' for _ in cols)})",
            [obs.get(k) for k in cols],
        )

    def gc_observations(self, max_snapshots: int = MAX_OBS_SNAPSHOTS) -> int:
        """LRU prune of observation snapshots, retaining snapshots referenced by anchors/runs."""
        keep_rows = list(
            self.conn.execute(
                "SELECT DISTINCT snapshot_id FROM anchor_observations "
                "ORDER BY observed_at DESC LIMIT ?",
                (int(max_snapshots),),
            )
        )
        keep = {str(r[0]) for r in keep_rows}
        protected = {
            str(r[0])
            for r in self.conn.execute("SELECT DISTINCT verified_rev_id FROM anchors").fetchall()
        }
        all_snaps = [
            str(r[0])
            for r in self.conn.execute(
                "SELECT DISTINCT snapshot_id FROM anchor_observations ORDER BY observed_at ASC"
            ).fetchall()
        ]
        to_del = [s for s in all_snaps if s not in keep and s not in protected]
        with self.tx():
            for s in to_del:
                self.conn.execute("DELETE FROM anchor_observations WHERE snapshot_id = ?", (s,))
        return len(to_del)

    # -- links / graph -----------------------------------------------------

    def links_for(self, memory_id: str, *, conn: Any = None) -> list[dict[str, Any]]:
        c = conn or self.conn
        cur = c.execute(
            "SELECT src_id, dst_id, rel, weight, created_at FROM memory_links "
            "WHERE src_id = ? OR dst_id = ? ORDER BY src_id, dst_id, rel",
            (memory_id, memory_id),
        )
        return [
            dict(zip(("src_id", "dst_id", "rel", "weight", "created_at"), r)) for r in cur
        ]

    def graph_neighbors(
        self, start_id: str, depth: int, rels: list[str] | None = None, *, conn: Any = None
    ) -> tuple[list[str], list[dict[str, Any]]]:
        c = conn or self.conn
        rel_filter = ""
        params: list[Any] = [start_id, max(0, min(int(depth), 8))]
        if rels:
            rel_filter = " AND l.rel IN (" + ",".join("?" for _ in rels) + ")"
            params.extend(rels)
        params.append(start_id)
        # Recursive CTE with UNION (deduplicated paths by node+rel to break cycles safely).
        sql = f"""
        WITH RECURSIVE walk(id, depth) AS (
            SELECT ?, 0
            UNION
            SELECT CASE WHEN l.src_id = w.id THEN l.dst_id ELSE l.src_id END, w.depth + 1
            FROM walk w
            JOIN memory_links l ON (l.src_id = w.id OR l.dst_id = w.id)
            WHERE w.depth < ? {rel_filter}
        )
        SELECT DISTINCT id FROM walk WHERE id != ?
        """
        node_ids = [str(r[0]) for r in c.execute(sql, params).fetchall()]
        edges: list[dict[str, Any]] = []
        if node_ids:
            all_ids = [start_id, *node_ids]
            ph = ",".join("?" for _ in all_ids)
            edge_sql = f"SELECT src_id, dst_id, rel, weight, created_at FROM memory_links WHERE src_id IN ({ph}) AND dst_id IN ({ph})"
            for r in c.execute(edge_sql, all_ids + all_ids).fetchall():
                edges.append(dict(zip(("src_id", "dst_id", "rel", "weight", "created_at"), r)))
        return node_ids, edges

    # -- permissions for hard delete ---------------------------------------

    def assert_hard_delete_allowed(self, actor_role: str, allow_agent_hard_delete: bool) -> None:
        if actor_role == "agent" and not allow_agent_hard_delete:
            raise PermissionDeniedError(
                "Hard delete is disabled for agent actors by default; use archive or grant actor_role='human'."
            )
