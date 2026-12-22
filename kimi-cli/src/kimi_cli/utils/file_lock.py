"""Best-effort cross-process advisory file lock (msvcrt on Windows / flock POSIX)."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

__all__ = ["cross_process_lock"]


@contextmanager
def cross_process_lock(
    lock_path: Path,
    timeout: float = 2.0,
    poll_interval: float = 0.002,
) -> Iterator[bool]:
    """Best-effort exclusive advisory lock on a sibling lock file.

    Yields ``True`` when the lock was acquired, ``False`` when it timed out or
    could not be created (callers still proceed in a failure-isolated way).
    """
    fd: int | None = None
    locked = False
    try:
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            if os.name == "nt":
                try:
                    if os.fstat(fd).st_size == 0:
                        os.write(fd, b"\0")
                except OSError:
                    pass
        except OSError:
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
                fd = None
            yield False
            return
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(poll_interval)
        yield locked
    finally:
        if fd is not None:
            if locked:
                with contextlib.suppress(OSError):
                    if os.name == "nt":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)
