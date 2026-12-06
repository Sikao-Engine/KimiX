"""Lightweight, opt-in startup profiler for kimix / kimi-cli.

Enabled by setting ``KIMIX_STARTUP_PROFILE=1`` (or ``true`` / ``yes`` / ``on``)
or passing ``--profile-startup`` on the CLI. When disabled (the default), every
instrumentation point reduces to a single boolean check with zero allocations.

Uses only Python standard-library primitives so importing it adds negligible
overhead even on the hot ``kimix --help`` startup path.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _env_enabled() -> bool:
    raw = os.environ.get("KIMIX_STARTUP_PROFILE", "")
    return raw.strip().lower() in _TRUTHY


@dataclass(slots=True)
class ProfileEntry:
    """One timed span or point-in-time marker recorded during startup."""

    name: str
    start_ms: float
    duration_ms: float
    depth: int


class StartupProfiler:
    """Collects nested wall-clock spans from process startup to first prompt."""

    def __init__(self, *, enabled: bool | None = None) -> None:
        self._enabled: bool = _env_enabled() if enabled is None else enabled
        self._t0: float = time.perf_counter()
        self._depth: int = 0
        self._entries: list[ProfileEntry] = []
        self._reported: bool = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def reset(self, *, enabled: bool | None = None) -> None:
        if enabled is not None:
            self._enabled = enabled
        self._t0 = time.perf_counter()
        self._depth = 0
        self._entries.clear()
        self._reported = False

    @property
    def entries(self) -> list[ProfileEntry]:
        return list(self._entries)

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    def mark(self, name: str) -> None:
        if not self._enabled:
            return
        now_ms = self.elapsed_ms()
        self._entries.append(
            ProfileEntry(name=name, start_ms=now_ms, duration_ms=0.0, depth=self._depth)
        )

    @contextlib.contextmanager
    def span(self, name: str) -> Iterator[None]:
        if not self._enabled:
            yield
            return
        start = time.perf_counter()
        start_ms = (start - self._t0) * 1000.0
        depth = self._depth
        entry = ProfileEntry(name=name, start_ms=start_ms, duration_ms=0.0, depth=depth)
        self._entries.append(entry)
        self._depth = depth + 1
        try:
            yield
        finally:
            self._depth = depth
            entry.duration_ms = (time.perf_counter() - start) * 1000.0

    def format_report(self, *, min_ms: float = 0.0) -> str:
        total_ms = self.elapsed_ms()
        denom = total_ms if total_ms > 0 else 1.0
        lines = [
            f"[startup-profile] total={total_ms:.1f} ms",
            f"  {'Duration':>9}  {'At':>9}  {'Share':>6}  Phase",
            f"  {'-' * 9}  {'-' * 9}  {'-' * 6}  {'-' * 40}",
        ]
        for entry in self._entries:
            if entry.duration_ms < min_ms and entry.depth > 0:
                continue
            indent = "  " * entry.depth
            pct = (entry.duration_ms / denom) * 100.0
            lines.append(
                f"  {entry.duration_ms:7.1f}ms  {entry.start_ms:7.1f}ms  {pct:5.1f}%  {indent}{entry.name}"
            )
        return "\n".join(lines)

    def print_report(self, *, min_ms: float = 1.0, once: bool = True) -> None:
        if not self._enabled:
            return
        if once and self._reported:
            return
        self._reported = True
        report = self.format_report(min_ms=min_ms)
        print(report, file=sys.stderr, flush=True)


_PROFILER = StartupProfiler()


def get_profiler() -> StartupProfiler:
    return _PROFILER


def is_enabled() -> bool:
    return _PROFILER.enabled


def enable() -> None:
    _PROFILER.enable()


def disable() -> None:
    _PROFILER.disable()


def reset(*, enabled: bool | None = None) -> None:
    _PROFILER.reset(enabled=enabled)


def mark(name: str) -> None:
    _PROFILER.mark(name)


def span(name: str) -> contextlib.AbstractContextManager[None]:
    return _PROFILER.span(name)


def format_report(*, min_ms: float = 0.0) -> str:
    return _PROFILER.format_report(min_ms=min_ms)


def print_report(*, min_ms: float = 1.0, once: bool = True) -> None:
    _PROFILER.print_report(min_ms=min_ms, once=once)
