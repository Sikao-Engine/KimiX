"""kimix_native.fs -- FS kernel: canonical lock keys + atomic whole-file I/O.

Native implementation lives in ``runtime_py.fs`` (compiled into the pybind11
extension, GIL released around every kernel call)::

    canonical_key(path: str, base: str | None = None) -> str
    file_lock_keys(paths: Sequence[str | None], base: str | None = None) -> tuple[str, ...]
    atomic_write_bytes(path: str, data: bytes, preserve_mode: bool = True) -> int
    atomic_write_text(path: str, text: str, encoding: str = "utf-8",
                      errors: str = "strict", preserve_mode: bool = True) -> int
    atomic_append_bytes(path: str, data: bytes) -> int
    atomic_append_text(path: str, text: str, encoding: str = "utf-8",
                       errors: str = "strict") -> int
    read_bytes(path: str) -> bytes
    read_text(path: str, encoding: str = "utf-8", errors: str = "strict") -> str

Effective gate: native dispatch is active iff the compiled extension imported
and passed the version gate (``kimix_native._native is not None``),
``use_native("FS")`` is true (re-reads ``KIMIX_NATIVE`` / ``KIMIX_NATIVE_FS``
on every call), AND the ``runtime_py.fs`` submodule exists.  A stale
``runtime_py`` build without the ``fs`` submodule behaves exactly like
``KIMIX_NATIVE_FS=0`` (pure-Python fallback), even when its version marker
matches.  Use :func:`native_active` to query the effective gate.

This module is the single dispatch point: callers must not import ``runtime_py``
directly.  The pure-Python ``_compat_*`` fallback is standalone (no kimi_cli
import) and bit-compatible with the reference semantics: canonical path keys
(relative/absolute/base resolution, realpath, normcase, ``file:`` prefix),
atomic whole-file publish (temp sibling ``.name.*.tmp``, mode preservation,
5-attempt / 20 ms doubling replace retry on sharing violations, temp cleanup on
every failure), and encoding before touching the target.

A failure raised by a native function is never caught or replayed in Python:
once the native call starts, errors propagate (OSError subclasses with
errno/winerror/filename); only a pre-call availability check (extension /
toggle / missing function attribute) selects the fallback.
"""

from __future__ import annotations

import contextlib
import errno
import os
import sys
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from . import use_native

__all__ = [
    "atomic_append_bytes",
    "atomic_append_text",
    "atomic_write_bytes",
    "atomic_write_text",
    "canonical_key",
    "file_lock_keys",
    "native_active",
    "read_bytes",
    "read_text",
]

# Bounded retry policy for os.replace on Windows sharing violations (same as
# kimi_cli/utils/io.py and kaos/local.py).
_REPLACE_ATTEMPTS = 5
_REPLACE_BASE_DELAY = 0.02


def _native_fs():
    """The compiled ``runtime_py.fs`` submodule, or None when inactive.

    Gate checked live on every call: ``use_native("FS")`` (covers
    ``KIMIX_NATIVE`` / ``KIMIX_NATIVE_FS`` and the version gate) AND the
    ``fs`` submodule existing on the loaded extension (a stale build without
    it must not crash the shim).
    """
    if not use_native("FS"):
        return None
    pkg = sys.modules.get(__package__)
    native = getattr(pkg, "_native", None) if pkg is not None else None
    if native is None:
        return None
    return getattr(native, "fs", None)


def native_active() -> bool:
    """True when the native FS kernels (not the pure-Python fallback) run."""
    return _native_fs() is not None


def _as_str(path: Any) -> str:
    """os.fspath + fsdecode: accept str and os.PathLike[str] like pathlib."""
    raw = os.fspath(path)
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    return raw


# ---------------------------------------------------------------------------
# pure-Python fallback (standalone; mirrors kimi_cli/utils/io.py,
# kaos/local.py and kimi_cli/tools/concurrency.py semantics)
# ---------------------------------------------------------------------------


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


def _path_str(path: str, base: str | None) -> str:
    raw = str(path)
    if base is not None and not os.path.isabs(raw):
        base_raw = str(base)
        if not os.path.isabs(base_raw):
            base_raw = os.path.abspath(base_raw)
        raw = os.path.join(base_raw, raw)
    return raw


def _compat_canonical_key(path: str, base: str | None = None) -> str:
    raw = _path_str(path, base)
    try:
        canonical = os.path.realpath(raw, strict=False)
        key = os.path.normcase(canonical)
    except (OSError, ValueError):
        key = os.path.normcase(raw)
    return f"file:{key}"


def _compat_file_lock_keys(
    paths: Iterable[str | None], base: str | None = None
) -> tuple[str, ...]:
    keys = {_compat_canonical_key(path, base) for path in paths if path is not None}
    return tuple(sorted(keys))


def _compat_atomic_write_bytes(
    path: Path, data: bytes, preserve_mode: bool = True
) -> int:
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
        return len(data)
    except BaseException:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def _compat_atomic_write_text(
    path: Path,
    text: str,
    encoding: str = "utf-8",
    errors: str = "strict",
    preserve_mode: bool = True,
) -> int:
    data = text.encode(encoding, errors)
    _compat_atomic_write_bytes(path, data, preserve_mode)
    return len(text)


def _compat_atomic_append_bytes(path: Path, data: bytes) -> int:
    try:
        existing = path.read_bytes()
    except FileNotFoundError:
        existing = b""
    _compat_atomic_write_bytes(path, existing + data, True)
    return len(data)


def _compat_atomic_append_text(
    path: Path, text: str, encoding: str = "utf-8", errors: str = "strict"
) -> int:
    data = text.encode(encoding, errors)
    _compat_atomic_append_bytes(path, data)
    return len(text)


def _compat_read_bytes(path: Path) -> bytes:
    return path.read_bytes()


def _compat_read_text(
    path: Path, encoding: str = "utf-8", errors: str = "strict"
) -> str:
    return path.read_text(encoding=encoding, errors=errors)


# ---------------------------------------------------------------------------
# public API (native dispatch, fallback before any side effect)
# ---------------------------------------------------------------------------


def canonical_key(path: Any, base: Any = None) -> str:
    """Canonical ``file:`` lock key (see kimi_cli.tools.concurrency)."""
    as_str = _as_str(path)
    base_str = None if base is None else _as_str(base)
    native = _native_fs()
    if native is not None:
        fn = getattr(native, "canonical_key", None)
        if fn is not None:
            return fn(as_str, base_str)
    return _compat_canonical_key(as_str, base_str)


def file_lock_keys(paths: Iterable[Any], base: Any = None) -> tuple[str, ...]:
    """Deduplicated, sorted lock keys for *paths* (None entries skipped)."""
    normalized = [None if item is None else _as_str(item) for item in paths]
    base_str = None if base is None else _as_str(base)
    native = _native_fs()
    if native is not None:
        fn = getattr(native, "file_lock_keys", None)
        if fn is not None:
            return tuple(fn(normalized, base_str))
    return _compat_file_lock_keys(normalized, base_str)


def atomic_write_bytes(
    path: Any, data: bytes, preserve_mode: bool = True
) -> int:
    """Atomically publish *data* at *path*; returns the bytes written."""
    as_str = _as_str(path)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes")
    if not isinstance(data, bytes):
        data = bytes(data)
    native = _native_fs()
    if native is not None:
        fn = getattr(native, "atomic_write_bytes", None)
        if fn is not None:
            return fn(as_str, data, preserve_mode)
    return _compat_atomic_write_bytes(Path(as_str), data, preserve_mode)


def atomic_write_text(
    path: Any,
    text: str,
    encoding: str = "utf-8",
    errors: str = "strict",
    preserve_mode: bool = True,
) -> int:
    """Atomically publish *text* at *path*; returns len(text)."""
    as_str = _as_str(path)
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if not isinstance(encoding, str):
        raise TypeError("encoding must be str")
    if not isinstance(errors, str):
        raise TypeError("errors must be str")
    native = _native_fs()
    if native is not None:
        fn = getattr(native, "atomic_write_text", None)
        if fn is not None:
            return fn(as_str, text, encoding, errors, preserve_mode)
    return _compat_atomic_write_text(Path(as_str), text, encoding, errors, preserve_mode)


def atomic_append_bytes(path: Any, data: bytes) -> int:
    """Atomically append *data* to *path*; returns the bytes appended."""
    as_str = _as_str(path)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes")
    if not isinstance(data, bytes):
        data = bytes(data)
    native = _native_fs()
    if native is not None:
        fn = getattr(native, "atomic_append_bytes", None)
        if fn is not None:
            return fn(as_str, data)
    return _compat_atomic_append_bytes(Path(as_str), data)


def atomic_append_text(
    path: Any,
    text: str,
    encoding: str = "utf-8",
    errors: str = "strict",
) -> int:
    """Atomically append *text* to *path*; returns len(text)."""
    as_str = _as_str(path)
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if not isinstance(encoding, str):
        raise TypeError("encoding must be str")
    if not isinstance(errors, str):
        raise TypeError("errors must be str")
    native = _native_fs()
    if native is not None:
        fn = getattr(native, "atomic_append_text", None)
        if fn is not None:
            return fn(as_str, text, encoding, errors)
    return _compat_atomic_append_text(Path(as_str), text, encoding, errors)


def read_bytes(path: Any) -> bytes:
    """Read a whole file as bytes."""
    as_str = _as_str(path)
    native = _native_fs()
    if native is not None:
        fn = getattr(native, "read_bytes", None)
        if fn is not None:
            return fn(as_str)
    return _compat_read_bytes(Path(as_str))


def read_text(
    path: Any, encoding: str = "utf-8", errors: str = "strict"
) -> str:
    """Read a whole file and decode it with the Python codec *encoding*."""
    as_str = _as_str(path)
    if not isinstance(encoding, str):
        raise TypeError("encoding must be str")
    if not isinstance(errors, str):
        raise TypeError("errors must be str")
    native = _native_fs()
    if native is not None:
        fn = getattr(native, "read_text", None)
        if fn is not None:
            return fn(as_str, encoding, errors)
    return _compat_read_text(Path(as_str), encoding, errors)
