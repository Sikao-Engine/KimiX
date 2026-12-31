"""Cross-turn read & result deduplication cache.

Keyed by ``(canonical_path, offset, limit, outline, symbol, mtime_ns, size,
content_xxh64)`` and tracked against the active context window.  The cache is
attached per-session and cleared on compaction / context reset (and on
explicit writes to a path).  When the model re-reads the exact same unchanged
file/range within the same compaction epoch and the prior read message has
not been pruned/elided, the read tool returns a compact pointer instead of
resending identical content:

    [unchanged since turn N (xxh=<hash>, <lines> lines, <bytes> bytes) —
     already in context; pass force_reread=true to re-emit full content]

``force_reread=True`` on the read tool bypasses the lookup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CacheKey = tuple[Any, ...]


@dataclass(slots=True)
class ReadCacheEntry:
    key: CacheKey
    canonical_path: str
    offset: int
    limit: int
    outline: bool
    symbol: str | None
    mtime_ns: int
    size: int
    content_xxh64: str
    turn: int
    lines: int
    bytes_count: int
    tokens: int
    history_len: int = 0
    max_char: int = 16000
    char_offset: int = 0
    show_line_numbers: bool = True
    truncated: bool = False
    runtime_scope: str = ""


class ReadCache:
    """Per-session in-memory dedup cache."""

    __slots__ = ("epoch", "entries", "_turn_numbers", "_turn_id", "_turn_seq", "_call_seq")

    def __init__(self) -> None:
        self.epoch: int = 0
        self.entries: dict[CacheKey, ReadCacheEntry] = {}
        self._turn_numbers: dict[str, int] = {}
        self._turn_id: str = ""
        self._turn_seq: int = 0
        self._call_seq: int = 0

    def clear(self) -> None:
        """Clear all entries (compaction / context reset boundary)."""
        self.entries.clear()
        self.epoch += 1

    def invalidate_path(self, canonical_path: str) -> None:
        """Drop entries for one canonical path (write / edit)."""
        target = _canonical(canonical_path)
        stale = [
            key
            for key, entry in self.entries.items()
            if _canonical(entry.canonical_path) == target
        ]
        for key in stale:
            self.entries.pop(key, None)

    def turn_number(self, turn_id: str | None = None) -> int:
        """Return a stable per-turn sequence number (for the pointer text)."""
        if turn_id:
            existing = self._turn_numbers.get(turn_id)
            if existing is not None:
                self._turn_id = turn_id
                return existing
            self._turn_seq += 1
            self._turn_numbers[turn_id] = self._turn_seq
            if len(self._turn_numbers) > 512:
                # Bound the map; keep insertion order of recent turns.
                for old in list(self._turn_numbers)[:256]:
                    self._turn_numbers.pop(old, None)
            self._turn_id = turn_id
            return self._turn_seq
        # Direct tool invocations (tests / PTC) without a soul turn id: each
        # lookup call advances the sequence so pointers still read sensibly.
        self._call_seq += 1
        return max(self._call_seq, 1)

    def lookup(
        self,
        key: CacheKey,
        *,
        current_history_len: int | None = None,
    ) -> ReadCacheEntry | None:
        entry = self.entries.get(key)
        if entry is None:
            return None
        if (
            current_history_len is not None
            and entry.history_len > max(0, current_history_len)
        ):
            # The prior read message was pruned / reverted out of context.
            self.entries.pop(key, None)
            return None
        return entry

    def lookup_covering(
        self,
        canonical_path: str,
        offset: int,
        limit: int,
        *,
        content_xxh64: str,
        mtime_ns: int,
        size: int,
        outline: bool = False,
        symbol: str | None = None,
        show_line_numbers: bool = True,
        current_history_len: int | None = None,
        char_offset: int = 0,
        max_char: int | None = None,
        runtime_scope: str = "",
    ) -> ReadCacheEntry | None:
        """Return an earlier untruncated read whose line range covers the request.

        Enables sub-range dedup: reading lines 1-300 then lines 100-200 returns
        the cached pointer instead of re-emitting already-in-context content.
        Negative ``offset`` (tail mode) is also covered: a cached tail of
        ``-K`` lines covers any smaller tail request for the same file.
        Never mutates earlier messages (zero prompt-cache invalidation).
        """
        if outline or symbol or offset == 0 or limit <= 0:
            return None
        target = _canonical(canonical_path)
        tail_mode = offset < 0
        req_end = offset + limit - 1
        for entry in self.entries.values():
            if entry.runtime_scope != runtime_scope:
                continue
            if _canonical(entry.canonical_path) != target:
                continue
            if (
                entry.content_xxh64 != content_xxh64
                or entry.mtime_ns != mtime_ns
                or entry.size != size
            ):
                continue
            if entry.outline or entry.symbol or entry.truncated:
                continue
            if bool(entry.show_line_numbers) != bool(show_line_numbers):
                continue
            if entry.char_offset != char_offset:
                continue
            if max_char is not None and entry.max_char < max_char:
                continue
            if (
                current_history_len is not None
                and entry.history_len > max(0, current_history_len)
            ):
                continue
            if tail_mode:
                if entry.offset >= 0 or char_offset != 0 or entry.lines <= 0:
                    continue
                cached_span = abs(entry.offset)
                if cached_span < abs(offset):
                    continue
                # The cached tail window must actually reach the requested
                # trailing lines: full tails (or files shorter than the tail
                # window) cover everything, clipped windows only cover when
                # their rendered span reaches the requested end line.
                if (
                    entry.limit >= cached_span
                    or entry.lines >= cached_span
                    or entry.lines < min(cached_span, entry.limit)
                ):
                    return entry
                if cached_span - entry.lines <= max(0, abs(offset) - limit):
                    return entry
                continue
            if entry.offset <= 0:
                continue
            if entry.offset > offset:
                continue
            entry_end = entry.offset + max(0, entry.lines) - 1
            if entry_end >= req_end:
                return entry
        return None

    def record(self, entry: ReadCacheEntry) -> None:
        self.entries[entry.key] = entry
        # Keep memory bounded; 512 entries is plenty for one context window.
        if len(self.entries) > 512:
            for old_key in list(self.entries)[:128]:
                self.entries.pop(old_key, None)


def _canonical(path: str) -> str:
    try:
        return os.path.normcase(os.path.realpath(str(path)))
    except (OSError, ValueError):
        return os.path.normcase(str(path))


def make_cache_key(
    canonical_path: str,
    *,
    offset: int,
    limit: int,
    outline: bool,
    symbol: str | None,
    mtime_ns: int,
    size: int,
    content_xxh64: str,
    max_char: int = 16000,
    char_offset: int = 0,
    show_line_numbers: bool = True,
    runtime_scope: str = "",
) -> CacheKey:
    return (
        runtime_scope,
        _canonical(canonical_path),
        offset,
        limit,
        bool(outline),
        symbol or "",
        mtime_ns,
        size,
        content_xxh64,
        max_char,
        char_offset,
        bool(show_line_numbers),
    )


def format_pointer(entry: ReadCacheEntry) -> str:
    return (
        f"[unchanged since turn {entry.turn} (xxh={entry.content_xxh64}, "
        f"{entry.lines} lines, {entry.bytes_count} bytes) — already in context; "
        "pass force_reread=true to re-emit full content]"
    )


# ── session attachment ──────────────────────────────────────────────────────

_FALLBACK_CACHES: dict[int, ReadCache] = {}


def get_read_cache(session: Any | None) -> ReadCache | None:
    """Return (lazily creating) the session's :class:`ReadCache`."""
    if session is None:
        return None
    try:
        existing = getattr(session, "read_cache", None)
        if isinstance(existing, ReadCache):
            return existing
        # Slotted session objects reject attribute assignment; reuse the
        # existing fallback cache instead of replacing it on every call.
        fallback = _FALLBACK_CACHES.get(id(session))
        if fallback is not None:
            return fallback
        cache = ReadCache()
        try:
            setattr(session, "read_cache", cache)
        except Exception:
            _FALLBACK_CACHES[id(session)] = cache
        return cache
    except Exception:
        return None


def clear_read_cache(session: Any | None) -> None:
    """Clear the session read cache (compaction / context reset hook)."""
    if session is None:
        return
    try:
        cache = getattr(session, "read_cache", None)
        if isinstance(cache, ReadCache):
            cache.clear()
            return
        fallback = _FALLBACK_CACHES.get(id(session))
        if fallback is not None:
            fallback.clear()
    except Exception:
        pass


def invalidate_read_cache_path(session: Any | None, path: str | Path) -> None:
    """Drop cached entries for *path* after a write/edit."""
    if session is None:
        return
    try:
        cache = getattr(session, "read_cache", None)
        if not isinstance(cache, ReadCache):
            cache = _FALLBACK_CACHES.get(id(session))
        if isinstance(cache, ReadCache):
            cache.invalidate_path(str(path))
    except Exception:
        pass


def read_cache_enabled(runtime: Any | None) -> bool:
    """Respect ``loop_control.read_cache_enabled`` (default True)."""
    try:
        config = getattr(runtime, "config", None)
        loop_control = getattr(config, "loop_control", None)
        return bool(getattr(loop_control, "read_cache_enabled", True))
    except Exception:
        return True
