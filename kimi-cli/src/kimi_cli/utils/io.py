from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import orjson

# ---------------------------------------------------------------------------
# Native acceleration: kimix_native.fs (atomic whole-file publish).
#
# The native path is optional: a missing shim, a stale extension without
# runtime_py.fs, or KIMIX_NATIVE_FS=0 selects the original pure-Python bodies
# below unchanged.  Only pre-call availability checks choose the fallback; an
# error raised once the native call starts propagates (never replayed here).
# ---------------------------------------------------------------------------
from kimi_cli.native_loader import get_module as _native_get_module
from kimi_cli.native_loader import use_native as _native_use_native

_NATIVE_FS = _native_get_module("fs")


# Snapshot of the pure-Python retry seam: a test/caller that replaces
# ``os.replace`` (the existing retry tests do) exercises the pure-Python body
# below and must not be bypassed by the native leaf.
_ORIGINAL_OS_REPLACE = os.replace


def _fs_native_active() -> bool:
    """True when the native atomic-write leaf should be used."""
    if _NATIVE_FS is None:
        return False
    if os.replace is not _ORIGINAL_OS_REPLACE:
        return False
    if not _native_use_native("FS"):
        return False
    try:
        return bool(_NATIVE_FS.native_active())
    except Exception:
        return False


# Bounded retry policy for `os.replace` on Windows sharing violations (another
# process has the target open).  Total wait ~= 0.6s before giving up.
_REPLACE_ATTEMPTS = 5
_REPLACE_BASE_DELAY = 0.02


def _is_sharing_violation(exc: OSError) -> bool:
    """True when *exc* looks like a transient Windows sharing violation."""
    winerror = getattr(exc, "winerror", None)
    if winerror in (5, 32, 33):
        return True
    return exc.errno in (errno.EACCES, errno.EPERM, errno.EBUSY)


def _replace_with_retry(
    src: Path,
    dst: Path,
    *,
    attempts: int = _REPLACE_ATTEMPTS,
    base_delay: float = _REPLACE_BASE_DELAY,
) -> None:
    """``os.replace`` with bounded backoff on transient sharing violations."""
    delay = base_delay
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:
            if attempt + 1 >= attempts or not _is_sharing_violation(exc):
                raise
            time.sleep(delay)
            delay *= 2


def atomic_write_bytes(path: Path, data: bytes, *, preserve_mode: bool = True) -> None:
    """Atomically publish *data* at *path* (temp sibling + ``os.replace``).

    The target is never opened in truncate mode, so readers observe either the
    old whole file or the new whole file.  Encoding must already be done by the
    caller; the temp file is created next to the target (same filesystem) and
    removed on any failure.
    """
    if _fs_native_active():
        _NATIVE_FS.atomic_write_bytes(path, data, preserve_mode=preserve_mode)
        return None
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        if preserve_mode:
            with contextlib.suppress(OSError):
                mode = os.stat(path).st_mode & 0o7777
                os.chmod(tmp_path, mode)
        with os.fdopen(fd, "wb") as f:
            fd = -1
            f.write(data)
            f.flush()
        _replace_with_retry(tmp_path, path)
    except BaseException:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def atomic_write_text(
    path: Path,
    text: str,
    *,
    encoding: str = "utf-8",
    errors: str = "strict",
    preserve_mode: bool = True,
) -> None:
    """Atomically publish *text* at *path* (UTF-8 by default).

    Encoding happens before any file is touched so an encoding error leaves
    the target and the directory completely untouched.
    """
    if _fs_native_active():
        _NATIVE_FS.atomic_write_text(
            path, text, encoding=encoding, errors=errors, preserve_mode=preserve_mode
        )
        return None
    data = text.encode(encoding, errors)
    atomic_write_bytes(Path(path), data, preserve_mode=preserve_mode)


async def _run_blocking_cancellation_safe[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run a blocking helper in a thread and wait for it even if cancelled.

    A caller typically holds a path lock while awaiting an atomic write.  If
    the task is cancelled, the lock must not be released while the worker
    thread is still about to ``os.replace`` the target, so we shield the
    worker task and wait for it to finish before propagating cancellation.
    """
    task = asyncio.ensure_future(asyncio.to_thread(fn, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except BaseException:
                break
        if not task.done():
            with contextlib.suppress(BaseException):
                await task
        # Retrieve any worker exception so asyncio doesn't warn about it;
        # cancellation wins.
        with contextlib.suppress(BaseException):
            task.result()
        raise


async def atomic_write_bytes_async(path: Path, data: bytes, **kwargs: Any) -> None:
    """Async wrapper for :func:`atomic_write_bytes` (cancellation-safe)."""
    await _run_blocking_cancellation_safe(atomic_write_bytes, Path(path), data, **kwargs)


async def atomic_write_text_async(path: Path, text: str, **kwargs: Any) -> None:
    """Async wrapper for :func:`atomic_write_text` (cancellation-safe)."""
    await _run_blocking_cancellation_safe(atomic_write_text, Path(path), text, **kwargs)


def atomic_json_write(data: Any, path: Path) -> None:
    """Write JSON data to a file atomically using tmp-file + os.replace.

    This prevents data corruption if the process crashes mid-write: either the
    old file is kept intact or the new file is fully committed.
    """
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(orjson.dumps(data, option=orjson.OPT_INDENT_2).decode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        _replace_with_retry(Path(tmp_path), Path(path))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise
