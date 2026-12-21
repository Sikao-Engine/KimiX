"""Soul-layer verification gate (P2, B-3).

When the agent tries to end a turn (``stop_reason == "no_tool_calls"``),
the gate checks whether the turn is *actually* finished:

1. unfinished todos remain (root or subagent scope);
2. the turn modified files (edit-class tool calls) but ran no
   verification-class call at all.

If any condition hits, the gate returns a reminder text and the turn
continues. A hard ``max_nudges`` cap per turn prevents deadlocks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import orjson
from kosong.message import Message

from kimi_cli.soul.tool_taxonomy import EDIT_TOOLS, VERIFICATION_TOOL_HINTS
from kimi_cli.tools import RETIRED_TODO_TOOL_NAMES
from kimi_cli.soul.message import is_system_reminder_message

if TYPE_CHECKING:
    from kimi_cli.soul.kimisoul import KimiSoul

_MAX_UNFINISHED_LISTED = 10


class VerificationGate:
    """Decides whether a turn may end, and produces nudge text otherwise."""

    def __init__(self, *, max_nudges: int = 2) -> None:
        self._max_nudges = max(0, max_nudges)
        self._nudges = 0
        self._gate_turn_id = ""

    # ------------------------------------------------------------------
    # Turn-scope helpers
    # ------------------------------------------------------------------

    def _sync_turn(self, soul: KimiSoul) -> None:
        turn_id = soul._current_turn_id  # pyright: ignore[reportPrivateUsage]
        if turn_id != self._gate_turn_id:
            self._gate_turn_id = turn_id
            self._nudges = 0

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
            if any(marker in text for marker in ("[verification-gate]", "[loop-recovery]", "[continuation]", "Recovering from ")):
                continue
            start = idx + 1
            break
        return history[start:]

    @staticmethod
    def _classify_turn_tool_calls(turn_history: list[Message]) -> tuple[bool, bool]:
        """Return ``(has_edits, has_verification)`` for the turn's tool calls."""
        has_edits = False
        last_edit_pos = -1
        last_verification_pos = -1
        position = 0
        for msg in turn_history:
            if msg.role != "assistant" or not msg.tool_calls:
                continue
            for tool_call in msg.tool_calls:
                position += 1
                name = tool_call.function.name
                if name in EDIT_TOOLS:
                    has_edits = True
                    last_edit_pos = position
                if name in VERIFICATION_TOOL_HINTS:
                    # A todo_list call only counts as verification when it
                    # actually marks something done.
                    if name == "todo_list" or name in RETIRED_TODO_TOOL_NAMES:
                        if VerificationGate._todolist_marks_done(
                            tool_call.function.arguments
                        ):
                            last_verification_pos = position
                    else:
                        last_verification_pos = position
        # Verification must occur after the last edit; a shell command run
        # before the edit does not verify it.
        return has_edits, last_verification_pos > last_edit_pos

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

        self._sync_turn(soul)
        if self._nudges >= self._max_nudges:
            return None

        reasons: list[str] = []

        # Condition 1: unfinished todos (root or subagent scope).
        try:
            todos = soul._load_todo_states_for_reminder()  # pyright: ignore[reportPrivateUsage]
        except Exception:
            todos = []
        unfinished = [t for t in todos if t.status != "done"]
        if unfinished:
            lines = ["Unfinished todo items remain:"]
            for item in unfinished[:_MAX_UNFINISHED_LISTED]:
                lines.append(f"- [{item.status}] {item.title}")
            if len(unfinished) > _MAX_UNFINISHED_LISTED:
                lines.append(f"- … and {len(unfinished) - _MAX_UNFINISHED_LISTED} more")
            reasons.append("\n".join(lines))

        # Condition 2: edits this turn but no verification-class call.
        turn_history = self._current_turn_history(soul)
        has_edits, has_verification = self._classify_turn_tool_calls(turn_history)
        if has_edits and not has_verification and self._can_verify(soul):
            reasons.append(
                "You modified code this turn but ran no verification "
                "(no tests/check commands). "
                "Run the project's tests or a verification command before finishing."
            )

        if not reasons:
            return None

        self._nudges += 1
        return (
            "The turn cannot finish yet — verification gate findings:\n\n"
            + "\n\n".join(reasons)
            + "\n\nAddress the findings above, then finish. "
            f"(nudge {self._nudges}/{self._max_nudges} this turn)"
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
