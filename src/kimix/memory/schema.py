"""SQLite schema DDL, pragmas, and idempotent initialization."""

from __future__ import annotations

from typing import Any

import orjson

from .constants import SCHEMA_VERSION
from .errors import CorruptDatabaseError
from .native_bridge import memory_compat

SCHEMA_SQL: str = str(memory_compat().SCHEMA_SQL)

PRAGMAS = (
    "PRAGMA journal_mode = WAL;",
    "PRAGMA synchronous = NORMAL;",
    "PRAGMA foreign_keys = ON;",
    "PRAGMA busy_timeout = 5000;",
    "PRAGMA temp_store = MEMORY;",
)


def apply_pragmas(conn: Any) -> None:
    for pragma in PRAGMAS:
        conn.execute(pragma)


def initialize_db(conn: Any) -> None:
    """Create schema inside BEGIN IMMEDIATE; set user_version idempotently."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        for stmt in SCHEMA_SQL.split(";"):
            s = stmt.strip()
            if s:
                conn.execute(s)
        cur_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
        if cur_ver > SCHEMA_VERSION:
            raise CorruptDatabaseError(
                f"Database schema version {cur_ver} is newer than supported {SCHEMA_VERSION}"
            )
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        conn.execute("COMMIT")
    except CorruptDatabaseError:
        conn.execute("ROLLBACK")
        raise
    except Exception as exc:  # apsw.Error subclasses
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        low = str(exc).lower()
        if "not a database" in low or "corrupt" in low or "malformed" in low:
            raise CorruptDatabaseError(f"SQLite database is corrupt: {exc}") from exc
        raise


def check_integrity(conn: Any) -> str:
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        return str(row[0]) if row else "unknown"
    except Exception as exc:
        raise CorruptDatabaseError(f"integrity_check failed: {exc}") from exc


def canonical_dump(value: Any) -> str:
    return orjson.dumps(value, option=orjson.OPT_SORT_KEYS).decode("utf-8")
