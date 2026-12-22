"""Edit parse guard: blackbox detection + auto-repair orchestrator."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from kimi_cli.session import Session
from kimi_cli.tools.file.auto_repair import (
    CompleteFn,
    attempt_edit_auto_repair,
)
from kimi_cli.tools.file.blackbox import (
    AppliedEditSnapshot,
    NoOpBlackboxRecorder,
    create_edit_blackbox_recorder,
)
from kimi_cli.tools.file.parse_check import introduced_parse_failure
from kimi_cli.tools.file.snapshot_store import record_file_snapshot
from kimi_cli.utils.logging import logger


def _run_single_file_diagnostics(work_dir: str, path: str) -> list[dict[str, Any]]:
    """Single-file lint/typecheck via the LSP fallback engine (worker-thread)."""
    try:
        from kimi_cli.lsp.fallback import FallbackIntelligence

        engine = FallbackIntelligence(work_dir)
        diagnostics = engine.diagnostics(path, run_external=True)
        return [diag.to_dict() for diag in diagnostics]
    except Exception:
        return []


class EditParseGuard:
    """Per-call observer for edit/write parse safety.

    Mirrors oh-my-pi's per-tool-call `parseFailures` map and post-execute repair
    loop. All failures are best-effort and never turn a committed edit into an
    error.

    Phase 4 §2.6 early smoke checks: after the parse guard runs, ``finish()``
    surfaces (a) structured post-write diagnostics recorded by the session
    bridge (:func:`session_bridge.get_last_diagnostics`, cheap dict lookup) and
    (b) when ``edit.smoke_check_enabled`` is configured, a bounded single-file
    lint/type check via the LSP fallback engine.  Both are failure-isolated.
    """

    def __init__(
        self,
        session: Session,
        *,
        variant: str,
        arg: object,
        enabled_for_write: bool = False,
        complete: CompleteFn | None = None,
    ) -> None:
        self._session = session
        self._variant = variant
        self._arg = arg
        self._enabled_for_write = enabled_for_write
        self._complete = complete
        self._parse_failures: dict[str, AppliedEditSnapshot] = {}
        # Paths observed in this call (prev, next) — used by the smoke checks.
        self._observed: dict[str, tuple[str, str]] = {}
        self._recorder = create_edit_blackbox_recorder(session, variant, arg)

    async def observe_applied(self, path: str, prev: str, next: str) -> None:
        """Record a committed transition and detect introduced parse failures."""
        try:
            self._observed[path] = (prev, next)
            snapshot = AppliedEditSnapshot(path=path, prev=prev, next=next)
            await record_file_snapshot(self._session, path)
            if not introduced_parse_failure(snapshot.prev, snapshot.next, snapshot.path):
                self._parse_failures.pop(path, None)
                return
            self._parse_failures[path] = snapshot
            if not isinstance(self._recorder, NoOpBlackboxRecorder):
                await self._recorder.record(
                    snapshot,
                    variant=self._variant,
                    arg=self._arg,
                )
        except Exception as e:
            logger.debug("EditParseGuard.observe_applied failed", error=str(e))

    async def finish(self) -> list[str]:
        """Attempt repairs for any stashed parse failures and return note strings."""
        notes: list[str] = []
        failed_paths = set(self._parse_failures.keys())
        for path, snapshot in self._parse_failures.items():
            try:
                repair = await attempt_edit_auto_repair(
                    self._session,
                    snapshot.path,
                    snapshot.prev,
                    snapshot.next,
                    complete=self._complete,
                    enabled_for_write=self._enabled_for_write,
                )
                display = self._display_path(snapshot.path)
                if repair:
                    notes.append(
                        f"Note: {display} stopped parsing after this edit; "
                        f"an automatic syntax repair ({repair.model}) applied:\n{repair.diff}\n"
                        "Review the repaired region in case the repair guessed wrong."
                    )
                else:
                    notes.append(
                        f"Warning: {display} no longer parses after this edit. "
                        "Applied anyway; re-read the edited region and fix the syntax, "
                        "or revert if unintended."
                    )
            except Exception as e:
                logger.debug("EditParseGuard.finish repair failed", error=str(e))
                display = self._display_path(path)
                notes.append(
                    f"Warning: {display} no longer parses after this edit. "
                    "Applied anyway; re-read the edited region and fix the syntax, "
                    "or revert if unintended."
                )
        self._parse_failures.clear()
        try:
            notes.extend(await self._smoke_checks(failed_paths))
        except Exception as e:
            logger.debug("EditParseGuard.finish smoke check failed", error=str(e))
        return notes

    async def _smoke_checks(self, failed_paths: set[str]) -> list[str]:
        """Fast post-edit smoke checks (bridge diagnostics + optional lint)."""
        notes: list[str] = []
        if not self._observed:
            return notes
        smoke_enabled = self._smoke_check_enabled()
        work_dir = getattr(self._session, "work_dir", None)
        for path in list(self._observed.keys()):
            if path in failed_paths:
                # Already warned about the parse failure; skip duplicate noise.
                continue
            display = self._display_path(path)
            # (a) structured diagnostics recorded by the session bridge.
            try:
                from kimi_cli.tools.file.session_bridge import get_last_diagnostics

                entries = get_last_diagnostics(path)
            except Exception:
                entries = []
            if entries:
                lines: list[str] = []
                for item in entries[:5]:
                    if not isinstance(item, dict):
                        continue
                    diag_path = str(item.get("path") or path).replace("\\", "/")
                    line_no = int(item.get("line") or 0)
                    col = int(item.get("col") or 0)
                    message = str(item.get("message") or "").strip()
                    loc = (
                        f"{diag_path}:{line_no}:{col}"
                        if line_no > 0
                        else diag_path
                    )
                    lines.append(f"  {loc}: {message}" if message else f"  {loc}")
                if lines:
                    more = (
                        f"\n  … and {len(entries) - 5} more"
                        if len(entries) > 5
                        else ""
                    )
                    notes.append(
                        f"Smoke check: {len(entries)} diagnostic(s) reported for "
                        f"{display}:\n" + "\n".join(lines) + more
                    )
            # (b) optional single-file lint/type check (config-gated).
            if smoke_enabled and work_dir is not None:
                try:
                    diagnostics = await asyncio.to_thread(
                        _run_single_file_diagnostics, str(work_dir), path
                    )
                except Exception:
                    diagnostics = []
                if diagnostics:
                    lines = []
                    for diag in diagnostics[:5]:
                        diag_path = str(diag.get("path") or path).replace("\\", "/")
                        line_no = int(diag.get("line") or 0)
                        col = int(diag.get("col") or 0)
                        code = str(diag.get("code") or "")
                        message = str(diag.get("message") or "").strip()
                        loc = (
                            f"{diag_path}:{line_no}:{col}"
                            if line_no > 0
                            else diag_path
                        )
                        code_part = f" [{code}]" if code else ""
                        lines.append(
                            f"  {loc}{code_part}: {message}" if message else f"  {loc}{code_part}"
                        )
                    more = (
                        f"\n  … and {len(diagnostics) - 5} more"
                        if len(diagnostics) > 5
                        else ""
                    )
                    notes.append(
                        f"Smoke check (lint/type): {len(diagnostics)} diagnostic(s) in "
                        f"{display}:\n" + "\n".join(lines) + more
                    )
        return notes

    def _smoke_check_enabled(self) -> bool:
        try:
            config = self._session.custom_config.get("config_json", {})
            if not isinstance(config, dict):
                return False
            edit_cfg = config.get("edit", {})
            if not isinstance(edit_cfg, dict):
                return False
            value = edit_cfg.get("smoke_check_enabled", False)
            if isinstance(value, dict):
                return bool(value.get("enabled", False))
            return bool(value)
        except Exception:
            return False

    def _display_path(self, path: str) -> str:
        try:
            rel = Path(path).relative_to(Path(str(self._session.work_dir)))
            return str(rel).replace("\\", "/")
        except ValueError:
            return path.replace("\\", "/")


def create_edit_parse_guard(
    session: Session,
    *,
    variant: str,
    arg: object,
    enabled_for_write: bool = False,
    complete: CompleteFn | None = None,
) -> EditParseGuard:
    """Factory helper used by edit/write tools."""
    return EditParseGuard(
        session,
        variant=variant,
        arg=arg,
        enabled_for_write=enabled_for_write,
        complete=complete,
    )
