"""Soul-layer verification gate.

When the agent tries to end a turn (``stop_reason == "no_tool_calls"``),
the gate checks whether the turn is *actually* finished:

1. unfinished todos remain (root or subagent scope);
2. the turn modified code files (edit-class tool calls) but no objective,
   passing verification ran AFTER the last code edit.

Verification is result-aware (see ``verification_classifier``): a shell/python
call only counts when it actually invokes a verification tool and its paired
tool result completed with exit code 0 / no error. ``todo_list`` alone is not
a substitute for running tests on edited code; docs-only edits never nudge.

If any condition hits, the gate returns a reminder text and the turn
continues. A hard ``max_nudges`` cap per turn prevents deadlocks.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson

from kimi_cli.config import cli_goal_mode, current_goal_tier
from kimi_cli.soul.failure_analysis import FailureAnalysis, analyze_failure
from kimi_cli.soul.message import is_system_reminder_message
from kimi_cli.soul.task_plan import (
    AcceptanceCriteriaStore,
    CompletionReport,
    build_completion_report,
    classify_task_profile,
)
from kimi_cli.soul.tool_taxonomy import VERIFICATION_TOOL_HINTS
from kimi_cli.soul.verification_classifier import (
    TurnVerificationAnalysis,
    VerificationCheck,
    analyze_turn_verification,
    parse_tool_arguments,
)
from kosong.message import Message

if TYPE_CHECKING:
    from kimi_cli.soul.kimisoul import KimiSoul

_MAX_UNFINISHED_LISTED = 10
_MAX_EVIDENCE_CHECKS = 10
#: Max time spent computing impact-based test suggestions for a nudge.
_IMPACT_HINT_TIMEOUT_S = 4.0
#: Filename of the persisted latest goal completion report.
GOAL_REPORT_FILENAME = "last_goal_report.json"

#: Internal user-message markers that must not be treated as a new turn start.
#: The convergence / budget directives are injected as plain user messages
#: (a ``<system-reminder>``-only message is stripped before the model sees it),
#: so they must be listed here or they would grant a fresh nudge budget.
_INTERNAL_USER_MARKERS = (
    "[verification-gate]",
    "[goal-verifier]",
    "[loop-recovery]",
    "[continuation]",
    "[retry-policy]",
    "[blocker-report]",
    "[memory]",
    "[exploration-budget]",
    "[verify]",
    "[budget-warning]",
    "[budget-wrap-up]",
    "[converged]",
    "[shell-write]",
    "Recovering from ",
)


def persist_goal_report(session_dir: Path | None, report_dict: dict[str, Any]) -> Path | None:
    """Atomically write the latest goal completion report (failure-isolated).

    Writes ``<session_dir>/last_goal_report.json`` via a temp file +
    ``os.replace`` so readers never observe a partial file. Returns the target
    path on success, ``None`` otherwise. Never raises.
    """
    if session_dir is None:
        return None
    tmp_name: str | None = None
    try:
        directory = Path(session_dir)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / GOAL_REPORT_FILENAME
        payload = orjson.dumps(
            report_dict, option=orjson.OPT_INDENT_2, default=str
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix=".last_goal_report.", suffix=".tmp", dir=str(directory)
        )
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp_name, target)
        tmp_name = None
        return target
    except Exception:
        return None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _message_text_of(msg: Any) -> str:
    try:
        text = msg.extract_text("\n")
        if isinstance(text, str) and text.strip():
            return text
    except Exception:
        pass
    content = getattr(msg, "content", None)
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content or []:
        value = getattr(part, "text", None)
        if isinstance(value, str):
            parts.append(value)
    return "\n".join(parts)


def _last_assistant_text(turn_history: list[Message]) -> str:
    """Return the latest assistant text in the turn ("" when absent)."""
    try:
        for msg in reversed(list(turn_history or [])):
            if getattr(msg, "role", None) != "assistant":
                continue
            text = _message_text_of(msg)
            if text.strip():
                return text
    except Exception:
        return ""
    return ""


_READ_TOOL_HINTS = frozenset(
    {
        "read",
        "readfile",
        "read_file",
        "readfiles",
        "read_files",
        "read_media",
        "readmedia",
        "read_pdf_pages",
        "read_sqlite",
        "read_url",
        "grep",
        "grep_local",
        "find_str",
        "find",
        "search",
        "search_files",
        "list_dir",
        "ls",
        "glob",
        "code_intel",
    }
)
_READ_PATH_ARG_KEYS = (
    "path",
    "paths",
    "file_path",
    "file_paths",
    "filename",
    "file",
    "files",
    "dir",
    "directory",
    "target_file",
)


def _read_paths_from_history(turn_history: list[Message]) -> list[str]:
    """Extract file/dir path arguments from read-like tool calls (failure-isolated)."""
    paths: list[str] = []
    try:
        for msg in list(turn_history or []):
            for call in getattr(msg, "tool_calls", None) or []:
                function = getattr(call, "function", None)
                if function is None and isinstance(call, Mapping):
                    function = call.get("function")
                if function is None:
                    continue
                if isinstance(function, Mapping):
                    tool_name = function.get("name")
                    raw_args = function.get("arguments")
                else:
                    tool_name = getattr(function, "name", None)
                    raw_args = getattr(function, "arguments", None)
                name = str(tool_name or "").strip().lower()
                if name not in _READ_TOOL_HINTS:
                    continue
                if isinstance(raw_args, Mapping):
                    args = dict(raw_args)
                elif isinstance(raw_args, str):
                    args = parse_tool_arguments(raw_args)
                else:
                    args = {}
                if not isinstance(args, dict):
                    continue
                for key in _READ_PATH_ARG_KEYS:
                    value = args.get(key)
                    values: list[Any] = []
                    if isinstance(value, str):
                        values = [value]
                    elif isinstance(value, (list, tuple)):
                        values = list(value)
                    for item in values:
                        if not isinstance(item, str):
                            continue
                        text = item.strip()
                        if text and text not in paths:
                            paths.append(text)
    except Exception:
        return paths
    return paths


def _finding_to_dict(finding: Any) -> dict[str, Any] | None:
    if isinstance(finding, Mapping):
        return dict(finding)
    to_dict = getattr(finding, "to_dict", None)
    if callable(to_dict):
        try:
            data = to_dict()
        except Exception:
            data = None
        if isinstance(data, Mapping):
            return dict(data)
    return None


def _finding_field(finding: Any, key: str, default: Any = "") -> Any:
    if isinstance(finding, Mapping):
        return finding.get(key, default)
    return getattr(finding, key, default)


class VerificationGate:
    """Decides whether a turn may end, and produces nudge text otherwise."""

    def __init__(self, *, max_nudges: int = 2) -> None:
        self._max_nudges = max(0, max_nudges)
        self._nudges = 0
        self._gate_turn_id = ""
        self._real_user_anchor_value = ""
        # Objective verification evidence for the current turn, attached via
        # TaskTokenLedger.record_task_outcome.
        self._last_evidence: dict[str, Any] | None = None
        # Structured completion report + failure analysis.
        self._last_completion_report: CompletionReport | None = None
        self._last_failure_analysis: FailureAnalysis | None = None
        # True when the nudge budget is exhausted with unresolved findings.
        self._exhausted: bool = False
        self._last_guard_findings: list[dict[str, Any]] = []
        self._last_recommended_mode: str = ""

    @property
    def exhausted(self) -> bool:
        """Whether the nudge budget was exhausted with unresolved findings."""
        return self._exhausted

    # ------------------------------------------------------------------
    # Turn-scope helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _last_assistant_text(turn_history: list[Message]) -> str:
        return _last_assistant_text(turn_history)

    @staticmethod
    def _read_paths_from_history(turn_history: list[Message]) -> list[str]:
        return _read_paths_from_history(turn_history)

    def begin_turn(self, turn_id: str) -> None:
        """Reset per-turn gate state (nudge budget + evidence)."""
        if turn_id != self._gate_turn_id:
            self._gate_turn_id = turn_id
            self._nudges = 0
            self._last_evidence = None
            self._last_completion_report = None
            self._last_failure_analysis = None
            self._exhausted = False
            self._last_guard_findings = []
            self._last_recommended_mode = ""

    @staticmethod
    def _real_user_anchor(soul: KimiSoul) -> str:
        """Identify the real user message that owns the current nudge budget.

        Scans history backwards for the latest real (non system-reminder, non
        internal-marker) user message and returns a hash of its index+content.
        Falls back to ``soul._current_turn_id`` when history has no real user
        message (synthetic unit-test histories).
        """
        try:
            history = list(soul.context.history)
        except Exception:
            history = []
        for idx in range(len(history) - 1, -1, -1):
            msg = history[idx]
            if msg.role != "user" or is_system_reminder_message(msg):
                continue
            text = msg.extract_text(" ")
            if any(marker in text for marker in _INTERNAL_USER_MARKERS):
                continue
            import xxhash

            return xxhash.xxh64(f"{idx}:{text}".encode("utf-8", "ignore")).hexdigest()
        return str(getattr(soul, "_current_turn_id", "") or "")

    def _reset_turn_state(self, turn_id: str, *, reset_nudges: bool) -> None:
        self._gate_turn_id = turn_id
        if reset_nudges:
            self._nudges = 0
        self._last_evidence = None
        self._last_completion_report = None
        self._last_failure_analysis = None
        self._exhausted = False
        self._last_guard_findings = []
        self._last_recommended_mode = ""

    @property
    def last_completion_report(self) -> CompletionReport | None:
        """Structured completion report from the latest gate check."""
        return self._last_completion_report

    @property
    def last_failure_analysis(self) -> FailureAnalysis | None:
        """Classification/localization of the latest failing verification."""
        return self._last_failure_analysis

    def _sync_turn(self, soul: KimiSoul) -> None:
        turn_id = soul._current_turn_id  # pyright: ignore[reportPrivateUsage]
        anchor = self._real_user_anchor(soul)
        if anchor != self._real_user_anchor_value:
            # A genuinely new real user message owns a fresh nudge budget.
            self._real_user_anchor_value = anchor
            self._reset_turn_state(turn_id, reset_nudges=True)
            return
        if turn_id != self._gate_turn_id:
            # Same real user message, but the soul rotated its internal turn id:
            # refresh evidence without granting a fresh nudge budget.
            self._reset_turn_state(turn_id, reset_nudges=False)

    @property
    def last_evidence(self) -> dict[str, Any] | None:
        """Last recorded verification evidence for the current turn (a copy)."""
        return dict(self._last_evidence) if self._last_evidence is not None else None

    def evidence(self) -> dict[str, Any] | None:
        return self.last_evidence

    @staticmethod
    def _current_turn_history(soul: KimiSoul) -> list[Message]:
        """History suffix belonging to the current turn.

        Scans backwards from the end and stops before the most recent
        *real* user message (the one that started the turn). Injected
        system-reminder user messages are skipped.
        """
        history = list(soul.context.history)
        turn_message = getattr(soul, "_current_turn_user_message", None)
        if turn_message is not None:
            for idx, msg in enumerate(history):
                if msg is turn_message:
                    return history[idx:]
        tracked_start = getattr(soul, "_current_turn_start_history_index", None)
        if isinstance(tracked_start, int) and 0 <= tracked_start <= len(history):
            return history[tracked_start:]
        start = 0
        for idx in range(len(history) - 1, -1, -1):
            msg = history[idx]
            if msg.role != "user" or is_system_reminder_message(msg):
                continue
            text = msg.extract_text(" ")
            if any(marker in text for marker in _INTERNAL_USER_MARKERS):
                continue
            start = idx + 1
            break
        return history[start:]

    @staticmethod
    def _configured_verify_commands(soul: KimiSoul) -> list[str]:
        """User-configured ``verify_commands`` / ``test_commands`` (repo config)."""
        commands: list[str] = []
        config_json: Any = None
        try:
            session = getattr(getattr(soul, "runtime", None), "session", None)
            custom_config = getattr(session, "custom_config", None)
            if isinstance(custom_config, dict):
                config_json = custom_config.get("config_json")
            if not isinstance(config_json, dict) and session is not None:
                work_dir = getattr(session, "work_dir", None)
                if work_dir is not None:
                    cfg_path = Path(str(work_dir)) / ".kimix" / "config.json"
                    if cfg_path.is_file():
                        data = orjson.loads(cfg_path.read_bytes())
                        config_json = data if isinstance(data, dict) else None
        except Exception:
            config_json = None
        if isinstance(config_json, dict):
            for key in ("verify_commands", "test_commands", "required_checks"):
                value = config_json.get(key)
                if isinstance(value, str) and value.strip():
                    command = value.strip()
                    if command not in commands:
                        commands.append(command)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        if isinstance(item, str) and item.strip():
                            command = item.strip()
                            if command not in commands:
                                commands.append(command)
        return commands

    @staticmethod
    def _classify_turn_tool_calls(turn_history: list[Message]) -> tuple[bool, bool]:
        """Return ``(has_code_edits, has_passing_verification_after_edits)``.

        Backwards-compatible helper (used by older tests): delegates to the
        result-aware objective classifier.
        """
        analysis = analyze_turn_verification(turn_history)
        return analysis.has_code_edits, analysis.has_verification_after_last_edit

    @staticmethod
    def _todolist_marks_done(arguments: str | None) -> bool:
        if not arguments:
            return False
        try:
            args = orjson.loads(arguments)
        except orjson.JSONDecodeError:
            return False
        if not isinstance(args, dict):
            return False

        def _has_done(value: object) -> bool:
            if isinstance(value, dict):
                if value.get("status") in ("done", "completed"):
                    return True
                if value.get("complete") is True:
                    return True
                return any(_has_done(item) for item in value.values())
            if isinstance(value, list):
                return any(_has_done(item) for item in value)
            return False

        return _has_done(args.get("todos") or args.get("items") or args)

    # ------------------------------------------------------------------
    # Nudge text
    # ------------------------------------------------------------------

    @staticmethod
    def _edited_files_label(analysis: TurnVerificationAnalysis) -> str:
        paths = list(analysis.code_edited_paths) or list(analysis.edited_paths)
        if not paths:
            return "edited file(s)"
        shown = ", ".join(paths[:5])
        if len(paths) > 5:
            shown += f", … (+{len(paths) - 5} more)"
        return shown

    @staticmethod
    def _format_check_failure(check: VerificationCheck) -> str:
        label = check.command or check.tool
        if len(label) > 200:
            label = label[:200] + "…"
        exit_part = (
            f"exited with code {check.exit_code}"
            if check.exit_code is not None
            else (check.detail or "did not pass")
        )
        return f"`{label}` ({exit_part})"

    def _build_edit_nudge(
        self,
        analysis: TurnVerificationAnalysis,
        failure_analysis: FailureAnalysis | None = None,
    ) -> str:
        edited = self._edited_files_label(analysis)
        failing_after_edit = [
            c
            for c in analysis.failing_verifications
            if c.position > analysis.last_edit_pos
            and c.position > analysis.last_passing_verification_pos
        ]
        if failing_after_edit:
            worst = max(failing_after_edit, key=lambda c: c.position)
            lines = [
                f"Verification failed after editing {edited}: "
                f"your last verification command {self._format_check_failure(worst)}.",
            ]
            if worst.detail and worst.detail not in ("tool reported an error",):
                lines.append(f"Failure detail: {worst.detail}.")
            if failing_after_edit:
                lines.append(
                    f"Failing verification count: {len(failing_after_edit)}."
                )
            lines.append(
                "Fix the failure and re-run verification before finishing."
            )
            text = "\n".join(lines)
        else:
            text = (
                f"You modified code this turn but ran no verification after editing {edited} "
                "(no tests/check commands). "
                "Run the project's tests or a verification command before finishing."
            )
        if (
            failure_analysis is not None
            and failure_analysis.failure_class == "pre_existing"
        ):
            matches = ", ".join(failure_analysis.pre_existing_matches[:3])
            note = "Failure classification: pre_existing"
            if matches:
                note += f" (matches the recorded baseline: {matches})"
            note += "; do not blame this turn's edits for it."
            text += "\n" + note
        return text

    # ------------------------------------------------------------------
    # Acceptance criteria + failure classification
    # ------------------------------------------------------------------

    @staticmethod
    def _raw_work_dir(soul: KimiSoul) -> str | None:
        try:
            runtime = getattr(soul, "runtime", None)
            builtin_args = getattr(runtime, "builtin_args", None)
            raw = getattr(builtin_args, "KIMI_WORK_DIR", None)
            if raw is None:
                raw = getattr(getattr(runtime, "session", None), "work_dir", None)
            if raw is None:
                return None
            text = str(raw).strip()
            if not text or text.startswith("<"):
                return None
            return text
        except Exception:
            return None

    @staticmethod
    def _raw_session_dir(soul: KimiSoul) -> Path | None:
        try:
            raw = getattr(
                getattr(getattr(soul, "runtime", None), "session", None), "dir", None
            )
            if isinstance(raw, (str, Path)):
                text = str(raw)
                if text and not text.startswith("<"):
                    return Path(text)
        except Exception:
            pass
        return None

    @classmethod
    def _env_recon(cls, soul: KimiSoul) -> Any | None:
        work_dir = cls._raw_work_dir(soul)
        if not work_dir:
            return None
        try:
            from kimi_cli.repo.env_recon import load_cached_env_recon

            return load_cached_env_recon(work_dir)
        except Exception:
            return None

    @classmethod
    def _criteria_store(cls, soul: KimiSoul) -> AcceptanceCriteriaStore | None:
        store = getattr(soul, "_acceptance_criteria_store", None)
        if isinstance(store, AcceptanceCriteriaStore):
            return store
        session_dir = cls._raw_session_dir(soul)
        if session_dir is None:
            return None
        try:
            return AcceptanceCriteriaStore(session_dir)
        except Exception:
            return None

    @staticmethod
    def _flatten_todos(todos: Any) -> list[Any]:
        out: list[Any] = []

        def walk(items: Any) -> None:
            if not isinstance(items, (list, tuple)):
                return
            for item in items:
                out.append(item)
                walk(getattr(item, "children", None) or [])

        walk(todos or [])
        return out

    @classmethod
    def _criteria_eligible_ids(
        cls, store: AcceptanceCriteriaStore, todos: Any
    ) -> set[str]:
        flat = cls._flatten_todos(todos)
        eligible: set[str] = set()
        for criterion in store.active_criteria():
            if criterion.status in ("waived", "blocked"):
                continue
            linked = set(criterion.linked_todo_ids)
            if not linked:
                eligible.add(criterion.id)
                continue
            blocked_by_todo = False
            for item in flat:
                title = getattr(item, "title", None)
                if title in linked and getattr(item, "status", None) != "done":
                    blocked_by_todo = True
                    break
            if not blocked_by_todo:
                eligible.add(criterion.id)
        return eligible

    def _sync_criteria_with_turn(
        self,
        store: AcceptanceCriteriaStore,
        analysis: TurnVerificationAnalysis,
        todos: Any,
    ) -> None:
        """Record the turn's latest verification outcome onto eligible criteria."""
        try:
            eligible = self._criteria_eligible_ids(store, todos)
            if not eligible:
                return
            candidates: list[tuple[int, bool, VerificationCheck]] = []
            for check in analysis.passing_verifications:
                if check.position > analysis.last_edit_pos:
                    candidates.append((check.position, True, check))
            for check in analysis.failing_verifications:
                if check.position > analysis.last_edit_pos:
                    candidates.append((check.position, False, check))
            if not candidates:
                return
            candidates.sort(key=lambda item: item[0])
            _pos, passed, latest = candidates[-1]
            if passed:
                store.apply_passing_evidence(
                    [latest], eligible_ids=eligible, turn_id=self._gate_turn_id
                )
            else:
                store.apply_failing_evidence(
                    [latest], eligible_ids=eligible, turn_id=self._gate_turn_id
                )
        except Exception:
            pass

    def _classify_failure(
        self,
        soul: KimiSoul,
        turn_history: list[Message],
        analysis: TurnVerificationAnalysis,
    ) -> FailureAnalysis | None:
        failure = analysis.latest_failing_verification
        if failure is None or not failure.tool_call_id:
            return None
        try:
            result = next(
                (m for m in reversed(turn_history)
                 if m.role == "tool" and m.tool_call_id == failure.tool_call_id),
                None,
            )
            if result is None:
                return None
            return analyze_failure(
                result.extract_text("\n"),
                changed_files=list(analysis.code_edited_paths or analysis.edited_paths),
                env_recon=self._env_recon(soul),
                command_history=None,
                command=failure.command,
                work_dir=self._raw_work_dir(soul),
            )
        except Exception:
            return None

    async def _impact_hint(
        self, soul: KimiSoul, analysis: TurnVerificationAnalysis
    ) -> str:
        work_dir = self._raw_work_dir(soul)
        if not work_dir:
            return ""
        changed = [
            str(path)
            for path in (analysis.code_edited_paths or analysis.edited_paths)
            if str(path).strip()
        ]
        if not changed:
            commands = self._configured_verify_commands(soul)
            if commands:
                return f"Suggested targeted command: `{commands[0]}`"
            env = self._env_recon(soul)
            smoke = (
                getattr(env, "fast_smoke_command", None) if env is not None else None
            )
            if isinstance(smoke, str) and smoke.strip():
                return f"Suggested targeted command: `{smoke.strip()}`"
            return ""
        try:
            from kimi_cli.repo.test_impact import (
                render_impact_hint,
                select_impacted_tests,
            )

            result = await asyncio.wait_for(
                asyncio.to_thread(select_impacted_tests, work_dir, changed),
                timeout=_IMPACT_HINT_TIMEOUT_S,
            )
            return render_impact_hint(result)
        except Exception:
            commands = self._configured_verify_commands(soul)
            if commands:
                return f"Suggested targeted command: `{commands[0]}`"
            return ""

    async def _build_criteria_nudge(
        self,
        soul: KimiSoul,
        store: AcceptanceCriteriaStore,
        analysis: TurnVerificationAnalysis,
    ) -> str | None:
        unmet = store.unmet_criteria()
        if not unmet:
            return None
        lines = [
            "Acceptance criteria are not yet satisfied (each needs recorded passing "
            "evidence or an explicit waive/block with justification):",
        ]
        for criterion in unmet[:6]:
            line = f"- [{criterion.status}] {criterion.id}: {criterion.text}"
            if (
                criterion.status in ("waived", "blocked")
                and not criterion.justification.strip()
            ):
                line += " (missing justification)"
            elif criterion.status == "failed":
                latest = criterion.latest_evidence()
                if latest is not None and latest.command:
                    line += (
                        f" (failing check: `{latest.command[:120]}` exit {latest.exit_code})"
                    )
            lines.append(line)
        if len(unmet) > 6:
            lines.append(f"- … and {len(unmet) - 6} more")
        hint = await self._impact_hint(soul, analysis)
        if hint:
            lines.append(hint)
        lines.append(
            "Run targeted verification, record passing evidence, "
            "or waive/block the criterion with a justification."
        )
        return "\n".join(lines)

    def _edit_artifacts_for_report(self, soul: KimiSoul) -> list[dict[str, Any]]:
        if self._raw_session_dir(soul) is None:
            return []
        try:
            from kimi_cli.tools.file.scope_guard import read_edit_artifacts

            session = getattr(getattr(soul, "runtime", None), "session", None)
            if session is None:
                return []
            records = read_edit_artifacts(session)
            return [record for record in records if isinstance(record, dict)]
        except Exception:
            return []

    @staticmethod
    def _token_totals(soul: KimiSoul) -> dict[str, Any] | None:
        from kimi_cli.soul.token_ledger import ledger_totals_dict

        data = ledger_totals_dict(getattr(soul, "_token_ledger", None))
        if data is None:
            return None
        tokens = data.get("total_tokens")
        if isinstance(tokens, (int, float)) and not isinstance(tokens, bool):
            return data
        return None

    def _run_guards(
        self,
        soul: KimiSoul,
        turn_history: list[Message],
        analysis: TurnVerificationAnalysis,
    ) -> tuple[list[dict[str, Any]], str, list[str]]:
        """Run Option E false-claim / diff guards in goal mode.

        Returns ``(finding_dicts, high_severity_text, advisory_lines)``.
        Failure-isolated: a missing or broken ``goal_guards`` module never
        affects the gate. Only runs when ``cli_goal_mode.get()`` is ``True`` so
        non-goal SDK turns are unaffected.
        """
        self._last_guard_findings = []
        try:
            setattr(soul, "_last_guard_findings", [])
        except Exception:
            pass
        if cli_goal_mode.get() is not True:
            return [], "", []
        try:
            from kimi_cli.soul.goal_guards import (  # type: ignore[import-not-found]
                render_guard_findings,
                run_goal_guards,
            )
        except Exception:
            return [], "", []
        try:
            findings = run_goal_guards(
                _last_assistant_text(turn_history),
                analysis,
                read_paths=_read_paths_from_history(turn_history),
                edit_artifacts=self._edit_artifacts_for_report(soul),
                work_dir=self._raw_work_dir(soul),
                include_impact=True,
            )
        except Exception:
            findings = []
        finding_list = list(findings or [])
        dicts: list[dict[str, Any]] = []
        for item in finding_list:
            data = _finding_to_dict(item)
            if data is not None:
                dicts.append(data)
        self._last_guard_findings = dicts
        try:
            setattr(soul, "_last_guard_findings", list(dicts))
        except Exception:
            pass

        high = [
            item
            for item in finding_list
            if str(_finding_field(item, "severity", "") or "").lower() == "high"
        ]
        high_text = ""
        if high:
            try:
                high_text = str(
                    render_guard_findings(high, only_high=True) or ""
                ).strip()
            except Exception:
                high_text = ""
            if not high_text:
                rendered: list[str] = ["Guard findings:"]
                for item in high:
                    kind = str(_finding_field(item, "kind", "") or "guard")
                    message = str(_finding_field(item, "message", "") or "").strip()
                    rendered.append(f"- [high] {kind}: {message}".rstrip())
                high_text = "\n".join(rendered)

        advisory: list[str] = []
        if analysis.has_code_edits and not analysis.has_verification_after_last_edit:
            for item in finding_list:
                kind = str(_finding_field(item, "kind", "") or "").strip()
                if kind.lower() != "impacted_test_not_run":
                    continue
                message = str(
                    _finding_field(item, "message", "") or ""
                ).strip() or "impacted tests were not run after the last code edit"
                line = f"[advisory] {kind}: {message}"
                if line not in advisory:
                    advisory.append(line)
        return dicts, high_text, advisory

    def _recommended_mode(
        self, soul: KimiSoul, analysis: TurnVerificationAnalysis
    ) -> str:
        """Suggest ``supervisor`` for high-risk or complex goal tasks."""
        try:
            prompt_text = ""
            raw_prompt = getattr(soul, "_current_turn_user_text", None)
            if isinstance(raw_prompt, str) and raw_prompt.strip():
                prompt_text = raw_prompt
            if not prompt_text:
                try:
                    history = list(soul.context.history)
                except Exception:
                    history = []
                for msg in reversed(history):
                    if getattr(msg, "role", None) != "user":
                        continue
                    if is_system_reminder_message(msg):
                        continue
                    text = _message_text_of(msg)
                    if any(marker in text for marker in _INTERNAL_USER_MARKERS):
                        continue
                    prompt_text = text
                    break
            work_dir = self._raw_work_dir(soul)
            changed: list[str] = []
            for raw_path in (analysis.code_edited_paths or analysis.edited_paths):
                text = str(raw_path).strip()
                if not text:
                    continue
                if work_dir:
                    try:
                        rel = Path(text).resolve().relative_to(Path(work_dir).resolve())
                        text = rel.as_posix()
                    except (OSError, ValueError):
                        pass
                if text not in changed:
                    changed.append(text)
            profile = classify_task_profile(
                prompt_text,
                work_dir=work_dir,
                changed_files=changed,
            )
            if (
                profile.risk_level in ("high", "critical")
                or profile.complexity == "complex"
            ):
                return "supervisor"
        except Exception:
            return ""
        return ""

    def _build_completion_report(
        self,
        soul: KimiSoul,
        analysis: TurnVerificationAnalysis,
        store: AcceptanceCriteriaStore | None,
        failure_analysis: FailureAnalysis | None,
        *,
        gate_exhausted: bool = False,
        unfinished_todos: list[str] | None = None,
        guard_findings: list[dict[str, Any]] | None = None,
        recommended_mode: str = "",
    ) -> CompletionReport:
        pre_existing: list[str] = []
        env = self._env_recon(soul)
        if env is not None:
            raw = getattr(env, "pre_existing_failures", None) or []
            if isinstance(raw, (list, tuple)):
                for item in raw:
                    text = str(item).strip()
                    if text and text not in pre_existing:
                        pre_existing.append(text)
        if (
            failure_analysis is not None
            and failure_analysis.failure_class == "pre_existing"
        ):
            for match in failure_analysis.pre_existing_matches:
                if match not in pre_existing:
                    pre_existing.append(match)
        blocker = getattr(soul, "_last_blocker_report", None)
        if not isinstance(blocker, dict):
            blocker = None
        raw_verifier = getattr(soul, "_last_verifier_result", None)
        verifier_result: dict[str, Any] | None = None
        if isinstance(raw_verifier, Mapping):
            verifier_result = dict(raw_verifier)
        elif raw_verifier is not None:
            to_dict = getattr(raw_verifier, "to_dict", None)
            if callable(to_dict):
                try:
                    data = to_dict()
                except Exception:
                    data = None
                if isinstance(data, Mapping):
                    verifier_result = dict(data)
        findings = (
            list(guard_findings)
            if guard_findings is not None
            else list(self._last_guard_findings)
        )
        report = build_completion_report(
            turn_id=self._gate_turn_id,
            analysis=analysis,
            criteria_store=store,
            edit_artifacts=self._edit_artifacts_for_report(soul),
            token_totals=self._token_totals(soul),
            pre_existing_failures=pre_existing,
            blocker_report=blocker,
            goal_mode=current_goal_tier() or "",
            gate_exhausted=gate_exhausted,
            unfinished_todos=unfinished_todos,
            guard_findings=findings,
            verifier_result=verifier_result,
            recommended_mode=recommended_mode,
        )
        self._last_completion_report = report
        try:
            setattr(soul, "_last_completion_report", report.to_dict())
        except Exception:
            pass
        return report

    def _record_evidence(
        self, soul: KimiSoul, analysis: TurnVerificationAnalysis
    ) -> dict[str, Any]:
        now = time.time()
        last_passing = (
            max(analysis.passing_verifications, key=lambda c: c.position)
            if analysis.passing_verifications
            else None
        )
        evidence = {
            "turn_id": self._gate_turn_id,
            "timestamp": now,
            "verified": analysis.has_verification_after_last_edit,
            "has_code_edits": analysis.has_code_edits,
            "edited_paths": list(
                analysis.code_edited_paths or analysis.edited_paths
            ),
            "passing_checks": [
                c.evidence() for c in analysis.passing_verifications[-_MAX_EVIDENCE_CHECKS:]
            ],
            "failing_checks": [
                c.evidence() for c in analysis.failing_verifications[-_MAX_EVIDENCE_CHECKS:]
            ],
            "last_verification": last_passing.evidence() if last_passing else None,
        }
        self._last_evidence = evidence
        try:
            setattr(soul, "_last_verification_evidence", evidence)
        except Exception:
            pass
        return evidence

    # ------------------------------------------------------------------
    # Gate check
    # ------------------------------------------------------------------

    async def check(self, soul: KimiSoul) -> str | None:
        """Return a nudge text if the turn must continue, else ``None``."""
        # Read-only runtimes (the plan-mode planner) have no verification duty:
        # their deliverable is a written plan, and they cannot run tests. The
        # check below would otherwise fire on every ``write_plan`` turn and
        # force an extra turn after the planner already answered.
        if getattr(getattr(soul, "runtime", None), "read_only", False) is True:
            return None
        # Mutual exclusion: the host already told the model to stop and report
        # a blocker — never simultaneously demand "fix and re-run" this turn.
        if getattr(soul, "_blocker_report_injected", False) is True:
            return None

        self._sync_turn(soul)

        goal_mode = cli_goal_mode.get() is True
        reasons: list[str] = []

        # Condition 1: unfinished todos (root or subagent scope).
        try:
            todos = soul._load_todo_states_for_reminder()  # pyright: ignore[reportPrivateUsage]
        except Exception:
            todos = []
        unfinished = [t for t in todos if t.status != "done"]
        unfinished_labels = [
            f"[{item.status}] {item.title}" for item in unfinished
        ]
        if unfinished:
            lines = ["Unfinished todo items remain:"]
            for item in unfinished[:_MAX_UNFINISHED_LISTED]:
                lines.append(f"- [{item.status}] {item.title}")
            if len(unfinished) > _MAX_UNFINISHED_LISTED:
                lines.append(f"- … and {len(unfinished) - _MAX_UNFINISHED_LISTED} more")
            reasons.append("\n".join(lines))

        # Condition 2: code edits this turn without a passing objective
        # verification AFTER the last code edit.
        turn_history = self._current_turn_history(soul)
        analysis = analyze_turn_verification(
            turn_history,
            configured_commands=self._configured_verify_commands(soul),
        )
        self._record_evidence(soul, analysis)

        # Condition 3: acceptance criteria must be verified
        # with recorded passing evidence or explicitly waived/blocked with a
        # justification. Docs-only/trivial turns without active criteria are
        # never nudged by this condition.
        store = self._criteria_store(soul)
        if store is not None and store.active_criteria():
            self._sync_criteria_with_turn(store, analysis, todos or [])
            if self._can_verify(soul):
                criteria_nudge = await self._build_criteria_nudge(soul, store, analysis)
                if criteria_nudge:
                    reasons.append(criteria_nudge)

        failure_analysis = self._classify_failure(soul, turn_history, analysis)
        self._last_failure_analysis = failure_analysis
        if (
            analysis.has_code_edits
            and not analysis.has_verification_after_last_edit
            and self._can_verify(soul)
        ):
            reasons.append(self._build_edit_nudge(analysis, failure_analysis))

        # Condition 4 (goal mode only): false-claim / diff guards.
        guard_dicts, guard_high_text, guard_advisories = self._run_guards(
            soul, turn_history, analysis
        )
        if guard_high_text:
            reasons.append(guard_high_text)

        recommended_mode = ""
        if goal_mode:
            recommended_mode = self._recommended_mode(soul, analysis)
        self._last_recommended_mode = recommended_mode
        try:
            setattr(soul, "_last_recommended_mode", recommended_mode)
        except Exception:
            pass

        # Nudge budget exhausted: never return before the completion report is
        # refreshed. Report exhaustion honestly so the turn outcome carries the
        # unresolved gaps instead of a silent success.
        if self._nudges >= self._max_nudges:
            exhausted = bool(reasons)
            self._exhausted = exhausted
            try:
                setattr(soul, "_verification_gate_exhausted", exhausted)
            except Exception:
                pass
            report = self._build_completion_report(
                soul,
                analysis,
                store,
                failure_analysis,
                gate_exhausted=exhausted,
                unfinished_todos=unfinished_labels,
                guard_findings=guard_dicts,
                recommended_mode=recommended_mode,
            )
            if goal_mode:
                persist_goal_report(self._raw_session_dir(soul), report.to_dict())
            return None

        self._exhausted = False
        try:
            setattr(soul, "_verification_gate_exhausted", False)
        except Exception:
            pass

        # Always refresh the structured completion report for the turn so the
        # soul can attach it to the turn outcome and task-ledger outcome record.
        report = self._build_completion_report(
            soul,
            analysis,
            store,
            failure_analysis,
            gate_exhausted=False,
            unfinished_todos=unfinished_labels,
            guard_findings=guard_dicts,
            recommended_mode=recommended_mode,
        )

        if goal_mode and not reasons:
            persist_goal_report(self._raw_session_dir(soul), report.to_dict())

        if not reasons:
            return None

        self._nudges += 1
        advisory_block = ""
        if guard_advisories:
            advisory_block = (
                "\n\nAdvisory (non-blocking):\n" + "\n".join(guard_advisories)
            )
        return (
            "The turn cannot finish yet — verification gate findings:\n\n"
            + "\n\n".join(reasons)
            + "\n\nAddress the findings above, then finish. "
            f"(nudge {self._nudges}/{self._max_nudges} this turn)"
            + advisory_block
        )

    @staticmethod
    def _can_verify(soul: KimiSoul) -> bool:
        """Whether the turn *could* satisfy a verification nudge.

        Nudging an agent whose toolset has no shell/todo tool to "run the
        project's tests" is unactionable — it can only answer, so the nudge
        buys an extra turn and no verification (the plan-mode planner is the
        canonical case). Only an inspectable tool table that lacks every
        verification tool disables the nudge; an unknown one keeps the
        previous behaviour.
        """
        toolset = getattr(getattr(soul, "agent", None), "toolset", None)
        tools = getattr(toolset, "tools", None)
        if not isinstance(tools, (list, tuple)):
            return True
        names = {name for tool in tools if isinstance(name := getattr(tool, "name", None), str)}
        return bool(names & VERIFICATION_TOOL_HINTS)
