from __future__ import annotations

import asyncio
import contextlib
import errno
import itertools
import os
import sys
import time
from asyncio.subprocess import Process as AsyncioProcess
from collections.abc import AsyncGenerator, Callable, Generator
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, Literal

if os.name == "nt":
    import ntpath as pathmodule
    from pathlib import PureWindowsPath as PurePathClass
else:
    import posixpath as pathmodule
    from pathlib import PurePosixPath as PurePathClass

from collections.abc import Mapping

import aiofiles
import aiofiles.os

from kaos import AsyncReadable, AsyncWritable, Kaos, KaosProcess, StatResult, StrOrKaosPath
from kaos.path import KaosPath

if TYPE_CHECKING:

    def type_check(local: LocalKaos) -> None:
        _: Kaos = local


# Native acceleration: kimix_native.fs atomic whole-file publish (optional).
# The import is lazy so kaos never depends on kimi_cli / the loader at import
# time; a positive module is cached, native_active() is evaluated on every
# call (honours KIMIX_NATIVE_FS in-process), and a missing shim falls back to
# the pure-Python body below unchanged.  There is no negative cache, so a
# later call retries once the shim becomes importable.
_NATIVE_FS = None


def _drop_discovered_shim() -> None:
    """Undo a shim import made before the loader staged its search path.

    ``from kimix_native import fs`` can resolve an inactive wheel copy in
    site-packages when the loader has not inserted ``bin/`` yet.  Leaving that
    package in ``sys.modules`` would shadow the staged shim for the rest of the
    process (native would stay disabled), so only an import that we started and
    that did not yield an active FS kernel is rolled back.
    """
    for name in list(sys.modules):
        if name == "kimix_native" or name.startswith("kimix_native."):
            sys.modules.pop(name, None)


def _native_fs_active():
    """Return the kimix_native.fs shim module when the FS kernel is active."""
    global _NATIVE_FS
    # A test/caller that replaces the pure-Python retry seam exercises the
    # Python body below and must not be bypassed by the native leaf.
    if _replace_with_retry is not _REPLACE_WITH_RETRY_IMPL:
        return None
    mod = _NATIVE_FS
    loaded_here = False
    if mod is None:
        loader = sys.modules.get("kimi_cli.native_loader")
        if loader is not None and not getattr(loader, "NATIVE_AVAILABLE", False):
            # The loader already resolved the process-wide gate; anything we
            # could import now would be an unstaged/stale shim.
            return None
        had_pkg = "kimix_native" in sys.modules
        try:
            from kimix_native import fs as mod  # noqa: PLC0415
        except Exception:
            if not had_pkg:
                _drop_discovered_shim()
            return None
        loaded_here = not had_pkg
    try:
        active = bool(mod.native_active())
    except Exception:
        active = False
    if not active:
        if loaded_here:
            _drop_discovered_shim()
        return None
    if _NATIVE_FS is None:
        _NATIVE_FS = mod
    return mod


# Bounded retry policy for `os.replace` on Windows sharing violations (another
# process holds the target open). ~0.6s total wait before giving up.
_REPLACE_ATTEMPTS = 5
_REPLACE_BASE_DELAY = 0.02
_REPLACE_WITH_RETRY_IMPL = None  # set right after _replace_with_retry is defined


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


_REPLACE_WITH_RETRY_IMPL = _replace_with_retry


def _atomic_write_bytes_sync(local_path: Path, data: bytes) -> int:
    """Write *data* to *local_path* via a temp sibling and ``os.replace``.

    Runs entirely inside one worker thread so a cancelled caller can wait for
    the worker to finish before releasing its path lock: no thread is left
    running that could still publish a temp file after the lock is released.
    """
    mod = _native_fs_active()
    if mod is not None:
        return mod.atomic_write_bytes(str(local_path), data, preserve_mode=True)
    import tempfile

    fd, tmp_name = tempfile.mkstemp(
        dir=str(local_path.parent),
        prefix=local_path.name + ".",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        # Keep an existing target's permission bits across the replace (the
        # previous append path preserved them by writing in place).
        with contextlib.suppress(OSError):
            mode = os.stat(local_path).st_mode & 0o7777
            os.chmod(tmp_path, mode)
        with os.fdopen(fd, "wb") as f:
            fd = -1
            written = f.write(data)
            f.flush()
        _replace_with_retry(tmp_path, local_path)
        return written
    except BaseException:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


async def _run_blocking_cancellation_safe[T](fn: Callable[..., T], *args: Any) -> T:
    """Run *fn* in a thread and wait for it before propagating cancellation."""
    task = asyncio.ensure_future(asyncio.to_thread(fn, *args))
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
        # Retrieve any worker exception so asyncio does not warn about it;
        # cancellation wins.
        with contextlib.suppress(BaseException):
            task.result()
        raise


class LocalKaos:
    """
    A KAOS implementation that directly interacts with the local filesystem.
    """

    name: str = "local"

    class Process:
        """Local KAOS process wrapper around asyncio.subprocess.Process."""

        def __init__(self, process: AsyncioProcess) -> None:
            if process.stdin is None or process.stdout is None or process.stderr is None:
                raise ValueError("Process must be created with stdin/stdout/stderr pipes.")

            self._process = process
            self.stdin: AsyncWritable = process.stdin
            self.stdout: AsyncReadable = process.stdout
            self.stderr: AsyncReadable = process.stderr

        @property
        def pid(self) -> int:
            return self._process.pid

        @property
        def returncode(self) -> int | None:
            return self._process.returncode

        async def wait(self) -> int:
            return await self._process.wait()

        async def kill(self) -> None:
            self._process.kill()

    def pathclass(self) -> type[PurePath]:
        return PurePathClass

    def normpath(self, path: StrOrKaosPath) -> KaosPath:
        return KaosPath(pathmodule.normpath(str(path)))

    def gethome(self) -> KaosPath:
        return KaosPath.unsafe_from_local_path(Path.home())

    def getcwd(self) -> KaosPath:
        return KaosPath.unsafe_from_local_path(Path.cwd())

    async def chdir(self, path: StrOrKaosPath) -> None:
        local_path = path.unsafe_to_local_path() if isinstance(path, KaosPath) else Path(path)
        os.chdir(local_path)

    async def stat(self, path: StrOrKaosPath, *, follow_symlinks: bool = True) -> StatResult:
        local_path = path.unsafe_to_local_path() if isinstance(path, KaosPath) else Path(path)
        st = await aiofiles.os.stat(local_path, follow_symlinks=follow_symlinks)
        return StatResult(
            st_mode=st.st_mode,
            st_ino=st.st_ino,
            st_dev=st.st_dev,
            st_nlink=st.st_nlink,
            st_uid=st.st_uid,
            st_gid=st.st_gid,
            st_size=st.st_size,
            st_atime=st.st_atime,
            st_mtime=st.st_mtime,
            st_ctime=st.st_ctime if os.name != "nt" else st.st_birthtime,
        )

    async def iterdir(self, path: StrOrKaosPath) -> AsyncGenerator[KaosPath]:
        local_path = path.unsafe_to_local_path() if isinstance(path, KaosPath) else Path(path)
        for entry in await aiofiles.os.listdir(local_path):
            yield KaosPath.unsafe_from_local_path(local_path / entry)

    async def glob(
        self, path: StrOrKaosPath, pattern: str, *, case_sensitive: bool = True
    ) -> AsyncGenerator[KaosPath]:
        local_path = path.unsafe_to_local_path() if isinstance(path, KaosPath) else Path(path)

        def _glob_batches(
            path: Path, pattern: str, case_sensitive: bool, chunk_size: int = 256
        ) -> Generator[list[Path]]:
            it = path.glob(pattern, case_sensitive=case_sensitive)
            while True:
                batch = list(itertools.islice(it, chunk_size))
                if not batch:
                    break
                yield batch

        for batch in await asyncio.to_thread(_glob_batches, local_path, pattern, case_sensitive):
            for entry in batch:
                yield KaosPath.unsafe_from_local_path(entry)

    async def readbytes(self, path: StrOrKaosPath, n: int | None = None) -> bytes:
        local_path = path.unsafe_to_local_path() if isinstance(path, KaosPath) else Path(path)
        async with aiofiles.open(local_path, mode="rb") as f:
            return await f.read() if n is None else await f.read(n)

    async def readtext(
        self,
        path: str | KaosPath,
        *,
        encoding: str = "utf-8",
        errors: Literal["strict", "ignore", "replace"] = "strict",
    ) -> str:
        local_path = path.unsafe_to_local_path() if isinstance(path, KaosPath) else Path(path)
        async with aiofiles.open(local_path, encoding=encoding, errors=errors) as f:
            return await f.read()

    async def readlines(
        self,
        path: str | KaosPath,
        *,
        encoding: str = "utf-8",
        errors: Literal["strict", "ignore", "replace"] = "strict",
    ) -> AsyncGenerator[str]:
        local_path = path.unsafe_to_local_path() if isinstance(path, KaosPath) else Path(path)
        async with aiofiles.open(local_path, encoding=encoding, errors=errors) as f:
            async for line in f:
                yield line

    async def writebytes(self, path: StrOrKaosPath, data: bytes) -> int:
        local_path = path.unsafe_to_local_path() if isinstance(path, KaosPath) else Path(path)
        # Atomic overwrite: write to a temp sibling, then os.replace. A plain
        # "wb" open truncates the target first, so any failure mid-write
        # (encode error, crash, cancellation) would destroy the old content.
        return await self._atomic_write_bytes(local_path, data)

    async def _atomic_write_bytes(self, local_path: Path, data: bytes) -> int:
        # Wait for the worker thread to finish publishing/cleaning up before
        # returning or propagating cancellation; callers hold path locks around
        # this call and must not release them mid-replace.
        return await _run_blocking_cancellation_safe(
            _atomic_write_bytes_sync, local_path, data
        )

    async def writetext(
        self,
        path: str | KaosPath,
        data: str,
        *,
        mode: Literal["w"] | Literal["a"] = "w",
        encoding: str = "utf-8",
        errors: Literal["strict", "ignore", "replace"] = "strict",
    ) -> int:
        local_path = path.unsafe_to_local_path() if isinstance(path, KaosPath) else Path(path)
        if mode == "a":
            # Append keeps existing content; a failed encode mid-write can only
            # leave a partial tail, never destroy prior data. Pre-encode anyway
            # so an encode failure happens before the file is touched at all.
            encoded = data.encode(encoding, errors)
            async with aiofiles.open(local_path, mode="ab") as f:
                await f.write(encoded)
            return len(data)
        # Overwrite path: encode BEFORE opening anything, so an unencodable
        # character raises while the target file is still untouched; then
        # publish via an atomic temp-file + os.replace.
        encoded = data.encode(encoding, errors)
        await self._atomic_write_bytes(local_path, encoded)
        return len(data)

    async def mkdir(
        self, path: StrOrKaosPath, parents: bool = False, exist_ok: bool = False
    ) -> None:
        local_path = path.unsafe_to_local_path() if isinstance(path, KaosPath) else Path(path)
        await asyncio.to_thread(local_path.mkdir, parents=parents, exist_ok=exist_ok)

    async def exec(self, *args: str, env: Mapping[str, str] | None = None) -> KaosProcess:
        if not args:
            raise ValueError("At least one argument (the program to execute) is required.")

        process = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        return self.Process(process)


local_kaos = LocalKaos()
"""The default local KAOS instance."""
