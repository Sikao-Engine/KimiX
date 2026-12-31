"""Shared per-session cross-turn result deduplication cache.

Phase 1 infrastructure: a single namespace-partitioned cache attached to the
session (``session.result_dedup_cache``) with a module-level fallback keyed by
``id(session)`` for slotted sessions / mocks that reject attribute assignment.
Cleared together with the read / skill caches at compaction or context reset
boundaries, while mutation epochs (``workspace``, ``repomem``, ``memory``,
``todo`` ...) stay monotonic across clears.

Entries carry metadata (content hash, turn, creation time for TTL, history
length guard, line/byte/token counts, structured truncation flag, canonical
path and free-form meta) so individual tools do not need bespoke caches.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import xxhash

DEFAULT_FETCH_URL_TTL_SECONDS = 900.0
DEFAULT_WEB_SEARCH_TTL_SECONDS = 300.0
DEFAULT_TODO_MIN_TOKENS = 500
MAX_FULL_HASH_BYTES = 10 * 1024 * 1024
"""Files up to 10 MiB are hashed in full; larger ones use head/mid/tail
64 KiB sample windows so dedup checks never read gigabytes of media."""

_SAMPLE_WINDOW_BYTES = 64 * 1024


@dataclass(slots=True)
class DedupEntry:
    """One cached tool result / pointer target."""

    key: tuple[Any, ...]
    namespace: str
    runtime_scope: str
    content_xxh64: str
    turn: int
    created_at: float = field(default_factory=time.monotonic)
    history_len: int = 0
    lines: int = 0
    bytes_count: int = 0
    tokens: int = 0
    truncated: bool = False
    canonical_path: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class ResultDedupCache:
    """Per-session in-memory dedup cache partitioned by namespace."""

    __slots__ = (
        "epoch",
        "_namespaces",
        "_epochs",
        "_turn_numbers",
        "_turn_seq",
        "_call_seq",
        "_per_ns_cap",
    )

    def __init__(self) -> None:
        self.epoch: int = 0
        self._namespaces: dict[str, dict[tuple[Any, ...], DedupEntry]] = {}
        self._epochs: dict[str, int] = {}
        self._turn_numbers: dict[str, int] = {}
        self._turn_seq: int = 0
        self._call_seq: int = 0
        # Slotted attribute (cannot double as a class constant); drops the
        # oldest 64 entries once a namespace exceeds the cap.
        self._per_ns_cap: int = 256

    def clear(self) -> None:
        """Drop every cached entry (compaction / context reset boundary).

        Mutation epochs are intentionally preserved so they stay monotonic
        across context clears.
        """
        self._namespaces.clear()
        self.epoch += 1

    def invalidate_namespace(self, namespace: str) -> None:
        """Drop one tool namespace entirely."""
        self._namespaces.pop(namespace, None)

    def invalidate_path(
        self, canonical_path: str, namespace: str | None = None
    ) -> None:
        """Drop entries pointing at *canonical_path* (write / edit hook)."""
        target = canonical_path_str(canonical_path)
        namespaces = (
            [namespace] if namespace is not None else list(self._namespaces)
        )
        for ns in namespaces:
            bucket = self._namespaces.get(ns)
            if not bucket:
                continue
            stale = [
                key
                for key, entry in bucket.items()
                if entry.canonical_path is not None
                and canonical_path_str(entry.canonical_path) == target
            ]
            for key in stale:
                bucket.pop(key, None)

    def bump_epoch(self, name: str) -> int:
        """Advance and return the named mutation epoch."""
        value = self._epochs.get(name, 0) + 1
        self._epochs[name] = value
        return value

    def get_epoch(self, name: str) -> int:
        """Return the current value of the named mutation epoch."""
        return self._epochs.get(name, 0)

    def turn_number(self, turn_id: str | None = None) -> int:
        """Return a stable per-turn sequence number (for pointer text)."""
        if turn_id:
            existing = self._turn_numbers.get(turn_id)
            if existing is not None:
                return existing
            self._turn_seq += 1
            self._turn_numbers[turn_id] = self._turn_seq
            if len(self._turn_numbers) > 512:
                # Bound the map; keep insertion order of recent turns.
                for old in list(self._turn_numbers)[:256]:
                    self._turn_numbers.pop(old, None)
            return self._turn_seq
        # Direct tool invocations (tests / PTC) without a soul turn id: each
        # call advances the sequence so pointers still read sensibly.
        self._call_seq += 1
        return max(self._call_seq, 1)

    def lookup(
        self,
        namespace: str,
        key: tuple[Any, ...],
        *,
        current_history_len: int | None = None,
        ttl_seconds: float | None = None,
    ) -> DedupEntry | None:
        """Return a live entry, evicting it when it became stale."""
        bucket = self._namespaces.get(namespace)
        if not bucket:
            return None
        entry = bucket.get(key)
        if entry is None:
            return None
        if (
            current_history_len is not None
            and entry.history_len > max(0, current_history_len)
        ):
            # The prior tool output was pruned / reverted out of context.
            bucket.pop(key, None)
            return None
        if (
            ttl_seconds is not None
            and (time.monotonic() - entry.created_at) > ttl_seconds
        ):
            bucket.pop(key, None)
            return None
        return entry

    def record(self, entry: DedupEntry) -> None:
        """Store *entry*, enforcing a bounded FIFO cap per namespace."""
        bucket = self._namespaces.setdefault(entry.namespace, {})
        bucket[entry.key] = entry
        if len(bucket) > self._per_ns_cap:
            for old_key in list(bucket)[:64]:
                bucket.pop(old_key, None)

    def iter_namespace(self, namespace: str) -> list[DedupEntry]:
        """Return all entries in *namespace* (for covering-range lookups)."""
        return list(self._namespaces.get(namespace, {}).values())


# ── session attachment ──────────────────────────────────────────────────────

_FALLBACK_CACHES: dict[int, ResultDedupCache] = {}


def get_result_dedup_cache(session: Any | None) -> ResultDedupCache | None:
    """Return (lazily creating) the session's :class:`ResultDedupCache`."""
    if session is None:
        return None
    try:
        existing = getattr(session, "result_dedup_cache", None)
        if isinstance(existing, ResultDedupCache):
            return existing
        # Slotted session objects reject attribute assignment; reuse the
        # existing fallback cache instead of replacing it on every call.
        fallback = _FALLBACK_CACHES.get(id(session))
        if fallback is not None:
            return fallback
        cache = ResultDedupCache()
        try:
            session.result_dedup_cache = cache
        except Exception:
            _FALLBACK_CACHES[id(session)] = cache
        return cache
    except Exception:
        return None


def clear_result_dedup_cache(session: Any | None) -> None:
    """Clear the session result dedup cache (compaction / reset hook)."""
    if session is None:
        return
    try:
        cache = getattr(session, "result_dedup_cache", None)
        if isinstance(cache, ResultDedupCache):
            cache.clear()
            return
        fallback = _FALLBACK_CACHES.get(id(session))
        if fallback is not None:
            fallback.clear()
    except Exception:
        pass


def invalidate_result_dedup_path(
    session: Any | None, path: str | Path, namespace: str | None = None
) -> None:
    """Drop cached entries for *path* after a write/edit."""
    if session is None:
        return
    try:
        cache = getattr(session, "result_dedup_cache", None)
        if not isinstance(cache, ResultDedupCache):
            cache = _FALLBACK_CACHES.get(id(session))
        if isinstance(cache, ResultDedupCache):
            cache.invalidate_path(canonical_path_str(path), namespace=namespace)
    except Exception:
        pass


def bump_session_epoch(session: Any | None, name: str) -> int:
    """Advance the named mutation epoch on *session* (failure-isolated)."""
    try:
        cache = get_result_dedup_cache(session)
        if cache is None:
            return 0
        return cache.bump_epoch(name)
    except Exception:
        return 0


def get_session_epoch(session: Any | None, name: str) -> int:
    """Return the named mutation epoch on *session* (0 when unavailable)."""
    try:
        cache = get_result_dedup_cache(session)
        if cache is None:
            return 0
        return cache.get_epoch(name)
    except Exception:
        return 0


# ── context & config helpers ────────────────────────────────────────────────


def make_runtime_scope(runtime: Any | None) -> str:
    """Return the isolation scope string for *runtime*.

    Parent and subagent contexts sharing one Session object get distinct
    scopes because the runtime identity and scope label are both included.
    """
    if runtime is None:
        return "none:root"
    subagent_id = getattr(runtime, "subagent_id", None)
    if isinstance(subagent_id, str) and subagent_id:
        scope_label = subagent_id
    else:
        scope_label = str(getattr(runtime, "role", "") or "root")
    return f"{id(runtime)}:{scope_label}"


def get_active_context_info(
    runtime: Any | None,
) -> tuple[Any | None, str | None, int | None]:
    """Return ``(context, turn_id, current_history_len)`` for *runtime*.

    Every lookup is defensive: embedders and tests may pass lightweight
    runtimes without a soul/context attached.
    """
    if runtime is None:
        return None, None, None
    try:
        soul = getattr(runtime, "soul", None)
        if soul is None:
            return None, None, None
        context_obj = getattr(soul, "_context", None)
        raw_turn_id = getattr(soul, "_current_turn_id", None)
        turn_id = (
            raw_turn_id
            if isinstance(raw_turn_id, str) and raw_turn_id
            else None
        )
        current_history_len: int | None = None
        if context_obj is not None:
            try:
                current_history_len = len(context_obj.history)
            except Exception:
                current_history_len = None
        return context_obj, turn_id, current_history_len
    except Exception:
        return None, None, None


def dedup_enabled(runtime: Any | None) -> bool:
    """Respect ``loop_control.read_cache_enabled`` (default True)."""
    try:
        config = getattr(runtime, "config", None)
        loop_control = getattr(config, "loop_control", None)
        return bool(getattr(loop_control, "read_cache_enabled", True))
    except Exception:
        return True


def get_dedup_ttl(runtime: Any | None, attr_name: str, default: float) -> float:
    """Read an optional TTL override from ``loop_control`` else *default*."""
    try:
        config = getattr(runtime, "config", None)
        loop_control = getattr(config, "loop_control", None)
        raw = getattr(loop_control, attr_name, None)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            value = float(raw)
            if value > 0:
                return value
    except Exception:
        pass
    return float(default)


def format_dedup_pointer(
    tool_label: str,
    entry: DedupEntry,
    *,
    verb: str = "unchanged",
    extra: str = "",
    param_hint: str = "force_reread=true",
) -> str:
    """Render the compact single-line pointer for a dedup hit."""
    return (
        f"[{tool_label}: {verb} since turn {entry.turn} "
        f"(xxh={entry.content_xxh64[:16]}, {entry.lines} lines, "
        f"{entry.bytes_count} bytes{extra}) — already in context; "
        f"pass {param_hint} to re-emit]"
    )


def record_dedup_saved_tokens(
    session: Any | None,
    path_or_key: str,
    *,
    original_tokens: int,
    pointer_text: str,
    files_retrieved: Iterable[str] = (),
) -> int:
    """Record a dedup hit in retrieval metrics; return the saved token count."""
    try:
        original = max(0, int(original_tokens or 0))
    except Exception:
        original = 0
    try:
        from kimi_cli.utils.tokens import count_tokens

        saved = max(0, original - int(count_tokens(pointer_text or "")))
    except Exception:
        saved = original
    try:
        from kimi_cli.repo.metrics import record_retrieval_result

        record_retrieval_result(
            session,
            path_or_key,
            output=pointer_text or "",
            files_retrieved=files_retrieved,
            duplicate_read_saved_tokens=saved,
        )
    except Exception:
        pass
    return saved


# ── hashing / fingerprints ──────────────────────────────────────────────────


def compute_bytes_xxh64(data: bytes) -> str:
    """Return the xxh64 hex digest of *data*."""
    return xxhash.xxh64(data).hexdigest()


def compute_text_xxh64(text: str) -> str:
    """Return the xxh64 hex digest of *text* encoded as UTF-8."""
    return xxhash.xxh64(text.encode("utf-8", errors="replace")).hexdigest()


def compute_file_fingerprint(
    path: str | Path, *, max_full_hash_bytes: int = MAX_FULL_HASH_BYTES
) -> tuple[int, int, str] | None:
    """Return ``(mtime_ns, size, xxh64_or_sample_hash)`` or ``None`` on error.

    Files at or below *max_full_hash_bytes* are hashed in full.  Larger files
    hash ``size`` + ``mtime_ns`` plus 64 KiB head / middle / tail windows so
    fingerprinting never reads gigabytes of media.
    """
    try:
        st = os.stat(str(path))
        mtime_ns = int(st.st_mtime_ns)
        size = int(st.st_size)
        with open(path, "rb") as fh:
            if size <= max_full_hash_bytes:
                return mtime_ns, size, xxhash.xxh64(fh.read()).hexdigest()
            window = min(_SAMPLE_WINDOW_BYTES, size)
            hasher = xxhash.xxh64()
            hasher.update(f"{size}:{mtime_ns}".encode("ascii"))
            head = fh.read(window)
            fh.seek(max(0, (size - window) // 2))
            middle = fh.read(window)
            fh.seek(max(0, size - window))
            tail = fh.read(window)
            for chunk in (head, middle, tail):
                hasher.update(chunk)
            return mtime_ns, size, hasher.hexdigest()
    except (OSError, ValueError):
        return None


def canonical_path_str(path: str | Path) -> str:
    """Case-normalized canonical path string used for cache invalidation."""
    try:
        return os.path.normcase(os.path.realpath(str(path)))
    except (OSError, ValueError):
        try:
            return os.path.normcase(os.path.abspath(str(path)))
        except (OSError, ValueError):
            return str(path)
