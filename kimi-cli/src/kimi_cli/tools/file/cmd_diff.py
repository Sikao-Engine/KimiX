"""Incremental repeated-command diagnostic diffing (Phase 4 §2.4 item 2).

Tracks the last run's structured diagnostics per normalized verification
command in session memory.  When the same build/test command is re-run in the
foreground, :func:`record_and_diff` / :func:`record_and_diff_details` produce
a compact delta summary::

    [Delta vs previous run: 3 fixed, 1 still failing, 0 new failures]
    Still failing (1):
      - tests/test_a.py:12 error [pytest]: AssertionError: boom (test: ...)

The full raw output is preserved for Phase 5's durable artifact store when
that module is available (guarded import — the hook is a no-op otherwise).
Every entry point is failure-isolated: telemetry/diffing must never break a
tool result.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import regex as re

from kimi_cli.tools.file.diagnostics import (
    StructuredDiagnostic,
    extract_diagnostics,
    format_diagnostic_line,
    render_diagnostics_summary,
)

_STATE_ATTR = "__cmd_diff_store__"
_MAX_RECORDS = 64

_WHITESPACE_RE = re.compile(r"\s+")

#: Heuristic matcher for build/test/lint/typecheck commands that deserve
#: structured diagnostics + repeated-run delta summaries.
_VERIFICATION_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:sudo\s+|env\s+\S+=\S+\s+)*"
    r"(?:uv\s+run\s+)?(?:python[0-9.]*\s+-m\s+)?"
    r"(?:pytest|py\.test|unittest|tox|nox|ruff|mypy|pyright|tsc|eslint|vitest|jest|"
    r"cmake|ninja|xmake|gcc|g\+\+|clang|clang\+\+|cl\.exe|msbuild|bazel|gradle|mvn|make)\b"
    r"|(?:^|[;&|]\s*|\s)(?:cargo|go|npm|yarn|pnpm|dotnet|uv)\s+"
    r"(?:test|build|check|clippy|vet|run\s+(?:pytest|mypy|ruff|tsc|vitest|build|test))\b"
    r"|(?:^|[;&|]\s*|\s)(?:\./gradlew|npx\s+(?:tsc|eslint|vitest|jest))\b"
    r"|(?:^|[;&|]\s*|\s)node\s+--test\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class CommandRun:
    """One recorded run of a normalized verification command."""

    command: str
    normalized: str
    exit_code: int | None
    diagnostics: list[StructuredDiagnostic] = field(default_factory=list)
    passed: bool = True
    timestamp: float = 0.0
    output_artifact: str | None = None


@dataclass(slots=True)
class CommandDeltaResult:
    """Delta between the previous and current run of one command."""

    command: str
    normalized: str
    fixed: list[StructuredDiagnostic] = field(default_factory=list)
    remaining: list[StructuredDiagnostic] = field(default_factory=list)
    new: list[StructuredDiagnostic] = field(default_factory=list)
    current_diagnostics: list[StructuredDiagnostic] = field(default_factory=list)
    previous_exit_code: int | None = None
    current_exit_code: int | None = None
    is_delta: bool = False
    previous_passed: bool = True
    current_passed: bool = True

    @property
    def summary_line(self) -> str:
        return (
            f"[Delta vs previous run: {len(self.fixed)} fixed, "
            f"{len(self.remaining)} still failing, {len(self.new)} new failures]"
        )

    @property
    def current_failures(self) -> list[StructuredDiagnostic]:
        return [diag for diag in self.current_diagnostics if diag.is_failure]

    def render(self, *, max_items: int = 10) -> str:
        """Render the delta summary + only changed/remaining diagnostics."""
        if not self.is_delta:
            return ""
        lines = [self.summary_line]

        def section(title: str, items: list[StructuredDiagnostic]) -> None:
            if not items:
                return
            lines.append(f"{title} ({len(items)}):")
            for diag in items[: max(1, max_items)]:
                lines.append(f"  - {format_diagnostic_line(diag)}")
            if len(items) > max_items:
                lines.append(f"  … and {len(items) - max_items} more")

        section("Still failing", self.remaining)
        section("New failures", self.new)
        section("Fixed", self.fixed)
        return "\n".join(lines)


class _CommandDiffStore:
    """Bounded in-memory map normalized command -> last run."""

    def __init__(self) -> None:
        self._runs: OrderedDict[str, CommandRun] = OrderedDict()

    def get(self, normalized: str) -> CommandRun | None:
        return self._runs.get(normalized)

    def put(self, run: CommandRun) -> None:
        self._runs[run.normalized] = run
        self._runs.move_to_end(run.normalized)
        while len(self._runs) > _MAX_RECORDS:
            self._runs.popitem(last=False)

    def clear(self) -> None:
        self._runs.clear()


_GLOBAL_STORE = _CommandDiffStore()


def _get_store(session: Any | None) -> _CommandDiffStore:
    if session is None:
        return _GLOBAL_STORE
    try:
        custom = session.custom_data
    except Exception:
        return _GLOBAL_STORE
    if isinstance(custom, dict):
        store = custom.get(_STATE_ATTR)
        if not isinstance(store, _CommandDiffStore):
            store = _CommandDiffStore()
            custom[_STATE_ATTR] = store
        return store
    return _GLOBAL_STORE


def normalize_command(command: str) -> str:
    """Collapse whitespace/newlines so repeated spellings share one key."""
    if not isinstance(command, str):
        return ""
    text = command.strip().replace("\r", " ").replace("\n", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text.rstrip(";").strip()


def is_verification_command(command: str) -> bool:
    """True when *command* looks like a build/test/lint/typecheck command."""
    normalized = normalize_command(command)
    if not normalized:
        return False
    return _VERIFICATION_RE.search(normalized) is not None


def _store_output_artifact(session: Any | None, command: str, output: str) -> str | None:
    """Store the full output in Phase 5's artifact store when available.

    Guarded: Phase 5 may not be installed yet; the hook is a no-op then.
    """
    if session is None or not output:
        return None
    try:
        module = __import__("kimi_cli.soul.artifact_store", fromlist=["store_artifact"])
    except Exception:
        return None
    func = getattr(module, "store_artifact", None)
    if not callable(func):
        return None
    try:
        ref = func(
            session,
            kind="cmd_output",
            data=output.encode("utf-8", errors="replace"),
            meta={"command": command},
        )
        return str(ref) if ref is not None else None
    except Exception:
        return None


def _build_delta(
    previous: CommandRun | None,
    current: CommandRun,
    command: str,
) -> CommandDeltaResult:
    result = CommandDeltaResult(
        command=command,
        normalized=current.normalized,
        current_diagnostics=list(current.diagnostics),
        previous_exit_code=previous.exit_code if previous is not None else None,
        current_exit_code=current.exit_code,
        current_passed=current.passed,
        previous_passed=previous.passed if previous is not None else True,
    )
    if previous is None:
        result.is_delta = False
        return result

    previous_failures = [d for d in previous.diagnostics if d.is_failure]
    current_failures = [d for d in current.diagnostics if d.is_failure]
    previous_failed = not previous.passed
    current_failed = not current.passed

    if current_failures:
        prev_by_id = {d.identity(): d for d in previous_failures}
        curr_by_id = {d.identity(): d for d in current_failures}
        result.remaining = [
            d for d in current_failures if d.identity() in prev_by_id
        ]
        result.new = [d for d in current_failures if d.identity() not in prev_by_id]
        result.fixed = [
            d for d in previous_failures if d.identity() not in curr_by_id
        ]
    elif current_failed and previous_failures:
        # Still failing but this run produced no parsable diagnostics:
        # treat previous failures as still outstanding instead of "fixed".
        result.remaining = list(previous_failures)
    elif not current_failed:
        result.fixed = list(previous_failures)

    result.is_delta = bool(
        previous_failed
        or current_failed
        or result.fixed
        or result.remaining
        or result.new
        or (previous.exit_code != current.exit_code)
    )
    return result


def record_and_diff_details(
    command: str,
    output: str,
    exit_code: int | None,
    *,
    session: Any | None = None,
) -> CommandDeltaResult | None:
    """Record this run and return the delta detail (failure-isolated).

    Returns ``None`` when the command is not verification-like (and was never
    recorded before) or on any internal error.  The first run returns a result
    with ``is_delta=False`` (so callers can still render the current failing
    diagnostics) after recording it.
    """
    try:
        normalized = normalize_command(command)
        if not normalized:
            return None
        store = _get_store(session)
        previous = store.get(normalized)
        if previous is None and not is_verification_command(normalized):
            return None
        diagnostics = extract_diagnostics(output or "")
        failure = (exit_code is not None and exit_code != 0) or any(
            d.is_failure for d in diagnostics
        )
        current = CommandRun(
            command=command,
            normalized=normalized,
            exit_code=exit_code,
            diagnostics=list(diagnostics),
            passed=not failure,
            timestamp=time.time(),
            output_artifact=_store_output_artifact(session, normalized, output or ""),
        )
        result = _build_delta(previous, current, command)
        store.put(current)
        return result
    except Exception:
        return None


def record_and_diff(
    command: str,
    output: str,
    exit_code: int | None,
    *,
    session: Any | None = None,
) -> str | None:
    """Return the rendered delta summary for a repeated verification command.

    Returns ``None`` on the first run, when nothing changed between two
    passing runs, for non-verification commands, or on any internal error.
    """
    details = record_and_diff_details(command, output, exit_code, session=session)
    if details is None or not details.is_delta:
        return None
    return details.render()


def get_last_run(
    command: str, *, session: Any | None = None
) -> CommandRun | None:
    """Return the last recorded run for *command* (or ``None``)."""
    try:
        normalized = normalize_command(command)
        if not normalized:
            return None
        return _get_store(session).get(normalized)
    except Exception:
        return None


def reset_cmd_diff_state(*, session: Any | None = None) -> None:
    """Clear recorded runs (tests / context reset)."""
    try:
        _get_store(session).clear()
    except Exception:
        pass


async def attach_output_footer(
    command: str,
    raw_output: str,
    exit_code: int | None,
    base_output: str,
    session: Any | None = None,
    *,
    max_items: int = 30,
) -> str:
    """Append the delta summary + failing diagnostics to a tool output block.

    The normal output is kept intact: the footer is appended after it.  Only
    verification-like commands produce a footer, and only when there is a
    delta (repeated command) or at least one failing structured diagnostic.
    Runs the regex extraction off the event loop.
    """
    try:
        details = await asyncio.to_thread(
            record_and_diff_details,
            command,
            raw_output,
            exit_code,
            session=session,
        )
    except Exception:
        return base_output
    if details is None:
        return base_output
    parts: list[str] = []
    if details.is_delta:
        rendered = details.render()
        if rendered:
            parts.append(rendered)
    failures = details.current_failures
    if failures:
        summary = render_diagnostics_summary(
            failures, header="Diagnostics", max_items=max_items
        )
        if summary:
            parts.append(summary)
    if not parts:
        return base_output
    footer = "\n\n".join(parts)
    if not base_output:
        return footer
    return base_output.rstrip("\n") + "\n\n" + footer


__all__ = [
    "CommandDeltaResult",
    "CommandRun",
    "attach_output_footer",
    "get_last_run",
    "is_verification_command",
    "normalize_command",
    "record_and_diff",
    "record_and_diff_details",
    "reset_cmd_diff_state",
]
