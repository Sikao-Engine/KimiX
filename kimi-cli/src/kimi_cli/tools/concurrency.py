"""Canonical path lock keys and locked atomic writers shared by tools.

Every tool that reads and then mutates a file (or publishes a whole-file
result) derives its lock key(s) from the canonical target path so that two
spellings of the same file (relative vs absolute, case/drive variants,
symlink vs target, VFS logical vs physical path) map to the same key.

Lock keys are process-wide (see :mod:`kimi_cli.utils.keyed_lock`); they
coordinate concurrent tool calls across tasks, threads, and event loops in one
process.  Cross-process coordination is left to atomic replacement and the
existing mtime/drift checks.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path

import xxhash

from kaos.path import KaosPath
from kimi_cli.utils.io import atomic_write_text_async
from kimi_cli.utils.keyed_lock import keyed_lock

PathLike = str | Path | KaosPath


def _path_str(path: PathLike, base: PathLike | None) -> str:
    raw = str(path)
    if base is not None and not os.path.isabs(raw):
        base_raw = str(base)
        if not os.path.isabs(base_raw):
            base_raw = os.path.abspath(base_raw)
        raw = os.path.join(base_raw, raw)
    return raw


def canonical_file_key(path: PathLike, *, base: PathLike | None = None) -> str:
    """Return the canonical ``file:`` lock key for *path*.

    Resolves relative paths against *base* (when given) or the process cwd,
    resolves symlinks/junctions (including the existing prefix of a not-yet
    created path), and normalizes case on Windows so spelling variants share
    one key.  Remote/non-local paths that cannot be resolved locally fall back
    to a deterministic normalized string key.
    """
    raw = _path_str(path, base)
    try:
        canonical = os.path.realpath(raw, strict=False)
        key = os.path.normcase(canonical)
    except (OSError, ValueError):
        key = os.path.normcase(raw)
    return f"file:{key}"


def file_lock_keys(*paths: PathLike | None, base: PathLike | None = None) -> tuple[str, ...]:
    """Return deduplicated, sorted lock keys for *paths* (``None`` skipped)."""
    keys = {canonical_file_key(path, base=base) for path in paths if path is not None}
    return tuple(sorted(keys))


async def locked_atomic_write_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    errors: str = "strict",
) -> None:
    """Atomically write *text* to *path* while holding the shared path lock."""
    target = Path(path)
    async with keyed_lock(canonical_file_key(target)):
        await atomic_write_text_async(target, text, encoding=encoding, errors=errors)


# Bounded process-wide record of the last content each tool write published
# for a canonical path.  Stale-anchor snapshot recovery uses it to avoid
# overwriting a change that another serialized tool write just made.
_LAST_TOOL_WRITE_LOCK = threading.Lock()
_LAST_TOOL_WRITE_DIGEST: OrderedDict[str, str] = OrderedDict()
_LAST_TOOL_WRITE_MAX = 512


def _content_digest(content: str) -> str:
    return xxhash.xxh64(content.encode("utf-8")).hexdigest()


def record_tool_file_write(path: PathLike, content: str) -> None:
    """Remember *content* as the last tool-published content for *path*."""
    key = canonical_file_key(path)
    digest = _content_digest(content)
    with _LAST_TOOL_WRITE_LOCK:
        _LAST_TOOL_WRITE_DIGEST[key] = digest
        _LAST_TOOL_WRITE_DIGEST.move_to_end(key)
        while len(_LAST_TOOL_WRITE_DIGEST) > _LAST_TOOL_WRITE_MAX:
            _LAST_TOOL_WRITE_DIGEST.popitem(last=False)


def is_last_tool_file_write(path: PathLike, content: str) -> bool:
    """True when *content* equals the last content a tool write published."""
    key = canonical_file_key(path)
    digest = _content_digest(content)
    with _LAST_TOOL_WRITE_LOCK:
        return _LAST_TOOL_WRITE_DIGEST.get(key) == digest
