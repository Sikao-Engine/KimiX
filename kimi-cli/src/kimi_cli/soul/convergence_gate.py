"""Convergence gate: stop verifying once a clean pass is on record.

Defect (kimix_defection.md K-2 / K-6): long-tail tasks keep issuing verification
commands after their own self-test already passed.  Every repeat re-sends the
whole context, and on a 70K-token prompt that replay is the dominant cost of the
run (T30: 46 tool calls, 39 LLM requests, 34 of the calls were bash repeats
after the first green run).  The soul layer needs an explicit "verified, now
stop" criterion instead of relying on the model to notice.

The gate observes every step's tool calls and results:

* a successful edit-class tool call marks the turn **dirty** (the clean state is
  cleared: the previous pass no longer describes the files on disk);
* an execution call that the verification classifier recognises as a
  verification (shell command or Python verification code) and that completed
  with exit 0 / no error marks the turn **clean** and records the command that
  passed — but only once the turn has actually **edited** something
  (``kimix_defection.md`` K-1: a pre-edit baseline test run is not convergence
  evidence, and a turn that never edits anything must never be told that
  "verification already passed");
* a further verification call while the state is still clean (no edit in
  between) is **redundant**: the caller appends :func:`redundant_directive` to
  that call's tool result, and after ``max_redundant`` consecutive redundant
  steps — or immediately when the exact clean command is repeated — the
  directive escalates to demand a text-only summary.  The gate is strictly
  advisory: it must never end the turn on the tool-calling step itself (the
  provider did not claim to quit and no text block exists yet); the model
  reads the directive on its next step and finishes normally with text.

A failing verification clears the clean state again, so a real regression is
never reported as converged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import regex as re

from kimi_cli.soul.tool_taxonomy import (
    COMMAND_PARAM_KEYS,
    EDIT_TOOLS,
    EXECUTION_TOOLS,
    PLAN_EDIT_TOOLS,
)
from kosong.message import TextPart
from kosong.tooling import ToolReturnValue

__all__ = [
    "ConvergenceGate",
    "ConvergenceOutcome",
    "EXPLORATION_DIRECTIVE",
    "REDUNDANT_VERIFICATION_DIRECTIVE",
    "VERIFY_NUDGE_DIRECTIVE",
    "exploration_directive",
    "is_shell_source_write",
    "redundant_directive",
    "verification_nudge_directive",
]

#: Marker used so callers/tests can locate an injected directive.
REDUNDANT_VERIFICATION_DIRECTIVE = "[converged]"
EXPLORATION_DIRECTIVE = "[exploration-budget]"
VERIFY_NUDGE_DIRECTIVE = "[verify]"

#: Shell tools whose command argument may modify files.
_SHELL_TOOL_NAMES = frozenset({"bash", "pwsh", "shell", "terminal", "run"})

#: Patterns for a shell command that writes source files (kimix_defection.md
#: D5: T03/T17/T23 edited through ``python - <<PY`` heredocs instead of the
#: edit tool, bypassing the edit syntax guard and the dirty state).
#: The destination of a redirect / ``tee`` must look like a source file:
#: writing ``/dev/null`` or a ``.log`` is not an edit.
_SOURCE_EXTS = (
    r"py|pyi|js|jsx|ts|tsx|mjs|cjs|java|go|rs|rb|c|h|cc|cpp|cs|kt|scala|"
    r"json|ya?ml|toml"
)
_SHELL_WRITE_PATTERNS = (
    re.compile(r"\bsed\s+(?:-[A-Za-z]*i\b|--in-place\b)"),
    re.compile(r"\bperl\s+-[A-Za-z]*i\b"),
    re.compile(rf"\btee\s+(?:-a\s+)?[^\s|&;]+\.(?:{_SOURCE_EXTS})\b", re.IGNORECASE),
    re.compile(
        rf"(?<!>)>>?\s*[^\s|&;]+\.(?:{_SOURCE_EXTS})\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bwrite_text\s*\(|\bwrite_bytes\s*\("),
    re.compile(r"\bopen\s*\([^)]*['\"][wax][b+]?['\"]"),
    # ``cp`` / ``mv`` only.  ``install`` is deliberately absent: ``pip install``
    # and ``npm install`` are dependency commands, not source edits.
    re.compile(r"\b(?:cp|mv)\s+"),
)


def is_shell_source_write(lowered_tool_name: str, command: str) -> bool:
    """True when a shell command writes files (sed -i, redirect, heredoc write)."""
    if (
        lowered_tool_name not in _SHELL_TOOL_NAMES
        and lowered_tool_name not in _PYTHON_TOOL_NAMES
    ):
        return False
    text = command or ""
    if not text.strip():
        return False
    return any(pattern.search(text) for pattern in _SHELL_WRITE_PATTERNS)


def exploration_directive(streak: int, threshold: int) -> str:
    """One-shot directive: the pre-edit exploration budget is spent.

    Returned as plain user-message text (never a standalone
    ``<system-reminder>`` message): ``strip_system_reminders`` runs at the top
    of every ``_step`` and would delete a reminder-only user message before the
    model ever saw it, turning the nudge into a silent no-op.  Same rule as
    ``_make_verification_gate_prompt``.
    """
    return (
        f"{EXPLORATION_DIRECTIVE} You have made {streak} consecutive read-only "
        f"steps without editing any file (budget: {threshold}). Stop exploring: "
        "apply the fix now with edit/write, then run the verification command. "
        "Every extra exploratory step replays the whole prompt."
    )


def verification_nudge_directive() -> str:
    """One-shot directive: an edit is in, but nothing verified it yet.

    Plain user-message text for the same reason as :func:`exploration_directive`.
    """
    return (
        f"{VERIFY_NUDGE_DIRECTIVE} You changed source files but have not run any "
        "verification command since the last edit. Run the project's test/check "
        "command for the change now, fix what fails, then finish with a short "
        "summary."
    )

#: Edit spellings accepted in addition to ``tool_taxonomy.EDIT_TOOLS``.
_EXTRA_EDIT_TOOLS = frozenset({"write_file", "edit_file"})

#: Tool names whose command argument is Python code rather than a shell command.
_PYTHON_TOOL_NAMES = frozenset({"python", "Python"})

_TRACEBACK_MARKER = "Traceback (most recent call last)"


def _directive_text(clean_command: str, *, force_stop: bool) -> str:
    shown = clean_command if len(clean_command) <= 160 else clean_command[:159] + "…"
    if "\n" in shown:
        shown = " ".join(shown.split())
    if force_stop:
        tail = (
            "Do not run any more checks. Stop all tool calls and return a "
            "text-only summary of what changed."
        )
    else:
        tail = (
            "Do not re-run it. Continue only if a new check covers different "
            "behaviour; otherwise finish with a text-only summary of the change."
        )
    return (
        "\n\n<system-reminder>\n"
        f"{REDUNDANT_VERIFICATION_DIRECTIVE} Verification already passed after the "
        f"last edit (`{shown}` exited clean) and no file changed since.\n"
        f"{tail}\n"
        "</system-reminder>"
    )


def redundant_directive(clean_command: str, *, force_stop: bool = False) -> str:
    """Return the stop directive appended to a redundant verification result."""
    return _directive_text(clean_command, force_stop=force_stop)


@dataclass(slots=True)
class ConvergenceOutcome:
    """What one observed step meant for the convergence state."""

    redundant: bool = False
    """The step re-ran verification after a clean pass with no edit in between."""
    force_stop: bool = False
    """The redundant-verification budget is exhausted: escalate the directive
    to demand a text-only summary.  Never ends the turn directly."""
    clean_command: str = ""
    """The verification command whose clean pass is still the latest evidence."""
    clean_step: int = 0
    """Step number of that clean pass."""
    redundant_streak: int = 0
    """Consecutive redundant verification steps."""
    redundant_calls: int = 0
    """Redundant verification calls seen in *this* step."""
    exploration_streak: int = 0
    """Consecutive tool-calling steps with no edit yet in this turn."""
    edited_here: bool = False
    """A successful edit (edit tool or shell write) happened in this step."""
    shell_write: bool = False
    """This step modified files through a shell command, not edit/write."""
    needs_verification: bool = False
    """Files were edited and no verification command ran since the last edit."""


def _append_text(return_value: Any, text: str) -> Any:
    """Return *return_value* with *text* appended to its output."""
    if not isinstance(return_value, ToolReturnValue):
        return return_value
    output = return_value.output
    if isinstance(output, str):
        new_output: Any = output + text
    else:
        new_output = list(output)
        if new_output and isinstance(new_output[-1], TextPart):
            new_output[-1] = TextPart(text=new_output[-1].text + text)
        else:
            new_output.append(TextPart(text=text))
    return return_value.model_copy(update={"output": new_output})


def _result_text(return_value: Any) -> tuple[str, bool]:
    """Return ``(combined_text, is_error)`` for a tool return value."""
    is_error = bool(getattr(return_value, "is_error", False))
    output = getattr(return_value, "output", "")
    if isinstance(output, str):
        output_text = output
    else:
        try:
            output_text = "\n".join(
                str(getattr(part, "text", "") or "") for part in output
            )
        except Exception:
            output_text = ""
    message = getattr(return_value, "message", "") or ""
    combined = f"{message}\n{output_text}" if message else output_text
    return combined, is_error


def _parse_arguments(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str) or not arguments.strip():
        return {}
    try:
        import orjson as _orjson

        parsed = _orjson.loads(arguments)
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


class ConvergenceGate:
    """Track the turn's latest clean verification and flag redundant repeats."""

    def __init__(self, *, enabled: bool = True, max_redundant: int = 2) -> None:
        self._enabled = enabled
        self._max_redundant = max(1, int(max_redundant))
        self._edited = False
        self._clean = False
        self._clean_command = ""
        self._clean_step = 0
        self._redundant_streak = 0
        self._exploration_streak = 0
        self._verified_after_edit = False

    @classmethod
    def from_loop_control(cls, loop_control: Any) -> ConvergenceGate:
        """Build the gate from the live ``loop_control`` config block."""
        enabled = bool(getattr(loop_control, "convergence_gate_enabled", True))
        raw_max = getattr(loop_control, "convergence_gate_max_redundant_verifications", 2)
        try:
            max_redundant = int(raw_max)
        except (TypeError, ValueError):
            max_redundant = 2
        return cls(enabled=enabled, max_redundant=max_redundant)

    # ── state accessors ──────────────────────────────────────────────────────

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def is_clean(self) -> bool:
        """True while the latest verification still describes the files on disk."""
        return self._clean

    @property
    def has_edited(self) -> bool:
        """True once a successful edit happened in this turn."""
        return self._edited

    @property
    def clean_command(self) -> str:
        return self._clean_command

    @property
    def clean_step(self) -> int:
        return self._clean_step

    @property
    def redundant_streak(self) -> int:
        return self._redundant_streak

    @property
    def exploration_streak(self) -> int:
        """Consecutive tool-calling steps with no edit yet in this turn."""
        return self._exploration_streak

    @property
    def needs_verification(self) -> bool:
        """True when files were edited and nothing verified them since."""
        return bool(self._edited and not self._verified_after_edit)

    def reset(self) -> None:
        """Turn boundary: forget the previous turn's verification evidence."""
        self._edited = False
        self._clean = False
        self._clean_command = ""
        self._clean_step = 0
        self._redundant_streak = 0
        self._exploration_streak = 0
        self._verified_after_edit = False

    def _note_edit(self) -> None:
        """A fresh edit invalidates the clean pass and arms the gate."""
        self._edited = True
        self._clean = False
        self._clean_command = ""
        self._clean_step = 0
        self._redundant_streak = 0
        self._verified_after_edit = False

    # ── observation ──────────────────────────────────────────────────────────

    def observe_step(
        self,
        assistant_message: Any,
        results: Any,
        *,
        step_no: int = 0,
        configured_commands: Sequence[str] = (),
        changed_files: Sequence[str] = (),
    ) -> ConvergenceOutcome:
        """Observe one step's tool calls/results and annotate redundant checks.

        Redundant verification results are rewritten in place (the directive is
        appended to their output) so the model sees it on its next step.  The
        outcome is advisory only: callers must not terminate the turn while the
        assistant message still carries tool calls.

        Besides the convergence state the gate tracks the two cost signals the
        soul layer surfaces as one-shot directives:

        * ``exploration_streak`` — consecutive tool-calling steps with **no**
          edit yet (T30 spent 24 such steps before its first edit, T02 23);
        * ``needs_verification`` — files were edited and no verification ran
          since (the change is in, but nothing checked it yet);
        * ``shell_write`` — source files were modified by a shell command
          (``sed -i``, redirect, ``python - <<PY`` ``write_text``) instead of
          ``edit``/``write``, so they bypassed the edit syntax guard; such a
          write counts as an edit here (dirty, needs verification) and the tool
          result carries a ``[shell-write]`` note.
        """
        outcome = ConvergenceOutcome(
            clean_command=self._clean_command,
            clean_step=self._clean_step,
            redundant_streak=self._redundant_streak,
        )
        if not self._enabled:
            return outcome
        result_list = list(results or ())
        if not result_list:
            return outcome
        calls: dict[str, tuple[str, dict[str, Any]]] = {}
        for tool_call in getattr(assistant_message, "tool_calls", None) or []:
            try:
                name = tool_call.function.name
                args = _parse_arguments(tool_call.function.arguments)
            except Exception:
                continue
            calls[tool_call.id] = (name, args)
        if not calls:
            return outcome

        edited_here = False
        identical_repeat = False
        redundant_indexes: list[int] = []
        shell_write_indexes: list[int] = []
        for index, tool_result in enumerate(result_list):
            pair = calls.get(getattr(tool_result, "tool_call_id", ""))
            if pair is None:
                continue
            tool_name, args = pair
            return_value = getattr(tool_result, "return_value", None)
            if return_value is None:
                continue
            combined, is_error = _result_text(return_value)
            lowered = tool_name.lower()

            if tool_name in PLAN_EDIT_TOOLS:
                # Plan documents are never source code: editing one must not
                # arm the "you edited code, verify it" state.
                continue
            if tool_name in EDIT_TOOLS or lowered in _EXTRA_EDIT_TOOLS:
                if not is_error:
                    # A fresh edit invalidates the clean pass and arms the gate:
                    # from here on a passing verification is real convergence
                    # evidence.
                    self._note_edit()
                    edited_here = True
                continue

            if (
                tool_name not in EXECUTION_TOOLS
                and lowered not in _PYTHON_TOOL_NAMES
                and lowered not in _SHELL_TOOL_NAMES
            ):
                continue
            command = ""
            for key in COMMAND_PARAM_KEYS:
                value = args.get(key)
                if isinstance(value, str) and value.strip():
                    command = value.strip()
                    break
            if not command:
                continue

            if not is_error and is_shell_source_write(lowered, command):
                # sed -i / redirect / heredoc write_text modified source files:
                # count it as an edit and annotate the tool result.
                self._note_edit()
                edited_here = True
                outcome.shell_write = True
                shell_write_indexes.append(index)
                continue

            exit_code = _extract_exit_code(combined)
            passed = (
                not is_error
                and (exit_code is None or exit_code == 0)
                and _TRACEBACK_MARKER not in combined
            )
            verification = self._is_verification(
                lowered,
                command,
                configured_commands=configured_commands,
                changed_files=changed_files,
            )
            if not verification:
                continue
            if self._edited:
                # Any verification attempt after an edit answers "you have not
                # verified your change yet" — passing or failing.
                self._verified_after_edit = True
            if not passed:
                # A failing check means the clean pass no longer holds.
                self._clean = False
                self._clean_command = ""
                self._clean_step = 0
                self._redundant_streak = 0
                continue
            if not self._edited:
                # Baseline run before any edit: it says nothing about the
                # change (there is none yet), so it neither arms the gate nor
                # produces a convergence directive.
                continue
            if self._clean:
                redundant_indexes.append(index)
                outcome.redundant_calls += 1
                if _normalized_command(command) == _normalized_command(
                    self._clean_command
                ):
                    identical_repeat = True
                continue
            self._clean = True
            self._clean_command = command
            self._clean_step = step_no

        if shell_write_indexes:
            note = (
                "\n\n<system-reminder>\n[shell-write] This command modified source "
                "files through the shell (the edit tool runs syntax checks and "
                "records the change). Prefer edit/write next time; run the "
                "verification command after this change.\n</system-reminder>"
            )
            for index in shell_write_indexes:
                try:
                    result = result_list[index]
                    updated = _append_text(result.return_value, note)
                    result_list[index] = result.model_copy(
                        update={"return_value": updated}
                    )
                except Exception:
                    continue
            if isinstance(results, list):
                results[:] = result_list

        # Exploration streak: consecutive tool-calling steps without any edit
        # yet in this turn.
        if edited_here or outcome.shell_write:
            self._exploration_streak = 0
        elif not self._edited:
            self._exploration_streak += 1

        outcome.clean_command = self._clean_command
        outcome.clean_step = self._clean_step
        if redundant_indexes and edited_here:
            # A file changed in this same step: the clean pass the earlier call
            # repeated is already stale, so "verification already passed ... no
            # file changed since" would be a false statement to the model.
            redundant_indexes = []
            outcome.redundant_calls = 0
        if redundant_indexes:
            outcome.redundant = True
            if not edited_here:
                self._redundant_streak += 1
            outcome.force_stop = not edited_here and (
                self._redundant_streak >= self._max_redundant or identical_repeat
            )
            directive = _directive_text(
                self._clean_command or "(previous verification)",
                force_stop=outcome.force_stop,
            )
            for index in redundant_indexes:
                try:
                    result = result_list[index]
                    updated = _append_text(result.return_value, directive)
                    result_list[index] = result.model_copy(
                        update={"return_value": updated}
                    )
                except Exception:
                    continue
            if isinstance(results, list):
                results[:] = result_list
        elif edited_here:
            self._redundant_streak = 0
        outcome.redundant_streak = self._redundant_streak
        outcome.exploration_streak = self._exploration_streak
        outcome.edited_here = edited_here
        outcome.needs_verification = self.needs_verification
        return outcome

    @staticmethod
    def _is_verification(
        lowered_tool_name: str,
        command: str,
        *,
        configured_commands: Sequence[str],
        changed_files: Sequence[str],
    ) -> bool:
        try:
            from kimi_cli.soul.verification_classifier import (
                is_python_verification_code,
                is_shell_verification_command,
            )

            if lowered_tool_name in _PYTHON_TOOL_NAMES:
                return bool(is_python_verification_code(command, list(changed_files)))
            return bool(
                is_shell_verification_command(
                    command, configured_commands=configured_commands
                )
            )
        except Exception:
            return False


def _normalized_command(command: str) -> str:
    """Collapse whitespace so ``pytest  -q`` and ``pytest -q`` compare equal."""
    return " ".join(command.split())


def _extract_exit_code(text: str) -> int | None:
    """Best-effort exit code from a shell/python tool result text."""
    try:
        from kimi_cli.soul.verification_classifier import extract_exit_code

        return extract_exit_code(text)
    except Exception:
        pass
    match = re.search(r"exit code[n]?[:\s]+(-?\d+)", text or "", re.IGNORECASE)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None
