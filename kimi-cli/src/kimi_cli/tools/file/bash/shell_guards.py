"""Shared guard / session-result helpers for the Bash, Powershell and Run tools.

The three shell tools enforce the same command guards (hardline floor,
self-kill guard, read-only allowlist, wait-for-pattern compilation) and share
the same foreground-timeout cleanup and session-result formatting.  Keeping
them here gives every shell tool one implementation.
"""

from __future__ import annotations

from typing import Any

import regex as re
from kosong.tooling import ToolError, ToolOk, ToolReturnValue
from kosong.utils.typing import JsonType

from kimi_cli.tools.common import (
    _append_elapsed,
    _build_session_output_block,
    _command_saved_message,
    _maybe_export_output_async,
    _original_saved_message,
    _subprocess_elapsed,
)
from kimi_cli.tools.file.bash.output_enhance import (
    classify_exit,
    shell_failure_hint,
)
from kimi_cli.tools.file.bash.safety import (
    check_hardline_blocked,
    check_read_only_command,
    neutralize_tool_text,
    safe_block_description,
    self_kill_hint,
)

__all__ = [
    "compile_wait_pattern",
    "exit_metadata",
    "format_session_result",
    "hardline_blocked",
    "read_only_blocked",
    "self_kill_blocked",
    "stop_after_timeout",
]


def compile_wait_pattern(
    wait_for_pattern: str | None,
) -> re.Pattern[str] | ToolError | None:
    """Compile a ``wait_for_pattern`` value into a regex or a ToolError."""
    if wait_for_pattern is None:
        return None
    try:
        return re.compile(wait_for_pattern)
    except re.error as e:
        return ToolError(
            output="",
            message=f"Invalid wait_for_pattern: {e}",
            brief="Invalid pattern",
        )


def read_only_blocked(
    command: str,
    *,
    is_read_only: bool,
    shell: str,
    mode: str,
    task_id: str | None,
) -> ToolError | None:
    """Enforce the strict read-only command allowlist for explore/read-only runtimes."""
    if not is_read_only:
        return None
    if task_id is not None or mode != "execute":
        return ToolError(
            output="",
            message=(
                "Read-only mode permits only foreground read-only commands "
                "(background and interactive shell sessions are not allowed)."
            ),
            brief="Read-only shell guard",
        )
    violation = check_read_only_command(command, shell=shell)
    if violation is None:
        return None
    return ToolError(
        output="",
        message=f"Blocked (read-only guard): {violation}",
        brief="Read-only shell guard",
    )


def hardline_blocked(
    command: str, *, enabled: bool, sanitize_description: bool = True
) -> ToolError | None:
    """Return a ToolError when *command* hits the unconditional hardline floor.

    Applies deobfuscation variants (quotes/backslash-escapes/case tricks)
    before matching, so ``r\\m -rf /``, ``rm "" -rf /`` and ``Rm -Rf /`` are all
    blocked.  Skipped entirely when the ``shell.hardline`` config gate is
    explicitly ``False``.
    """
    if not enabled or not command:
        return None
    blocked, desc = check_hardline_blocked(command)
    if not blocked:
        return None
    description = safe_block_description(desc) if sanitize_description else desc
    return ToolError(
        output="",
        message=f"Blocked (hardline): {description}.",
        brief="Blocked (hardline)",
    )


def self_kill_blocked(command: str, *, enabled: bool) -> ToolError | None:
    """Return a ToolError when *command* would kill the agent process itself.

    The LLM backend sometimes resolves the wrong PID (or uses a broad
    image-name/pattern kill such as ``taskkill /IM python.exe /F`` or
    ``pkill -f python``), terminating the very process hosting the agent.
    The guard compares kill targets against the current PID, its ancestor
    PIDs, and the agent's own image name, returning a smart hint instead of
    executing.  PID targets reached through shell loop variables are resolved
    too.  Skipped when the ``shell.self_kill_guard`` config gate is explicitly
    ``False``.
    """
    if not enabled or not command:
        return None
    hint = self_kill_hint(command)
    if hint is None:
        return None
    return ToolError(
        output="",
        message=f"Blocked (agent-process guard): {hint}",
        brief="Blocked (agent-process guard)",
    )


async def stop_after_timeout(
    session: Any,
    process_task: Any,
    task_id: str,
    output: str,
    message: str,
) -> ToolError:
    """Kill a foreground command that exceeded its timeout and clean up.

    Stops the whole process tree, removes the background-task registration and
    returns a definitive timeout ``ToolError`` carrying the partial output.
    """
    await process_task.stop()
    from kimi_cli.tools.background.utils import remove_task_id

    remove_task_id(session, task_id)
    output = await _maybe_export_output_async(output)
    if output:
        message += "; partial output above"
    return ToolError(output=output, message=message, brief="Timeout")


def exit_metadata(
    code: int | None, reason: str | None, match_expectation: str | None = None
) -> dict[str, JsonType]:
    """Carry the shell's decision to working state separately from stdout."""
    data: dict[str, JsonType] = {"exit_code": code, "expected_exit_reason": reason}
    if match_expectation is not None:
        data["match_expectation"] = match_expectation
    return data


async def format_session_result(
    *,
    task_id: str,
    stream: Any,
    command: str,
    output: str,
    status: str,
    shell: str,
    command_ext: str,
    wait_matched: bool | None,
    elapsed_seconds: float | None,
    message: str,
    brief: str,
    process_output: Any,
    rtk_rewritten: bool = False,
    exit_code_meaning: str | None = None,
    failure_hint: str | None = None,
) -> ToolReturnValue:
    """Build a ToolOk response with a structured output block."""
    processed, output_path, output_truncated, original_path = await process_output()
    if status != "completed":
        real_exit_code = None
    else:
        real_exit_code = stream.exit_code if stream else None
        if real_exit_code is None and stream is not None:
            real_exit_code = 0 if await stream.success() else None
    reason, meaning = classify_exit(command, real_exit_code)
    if exit_code_meaning is None:
        exit_code_meaning = neutralize_tool_text(meaning)
    failed = False
    if status == "completed" and stream is not None:
        failed = not await stream.success() and reason is None
    if failed and failure_hint is None:
        failure_hint = neutralize_tool_text(
            shell_failure_hint(shell, command, real_exit_code, output)
        )
    block = _build_session_output_block(
        task_id=task_id,
        status=status,
        output=processed,
        exit_code=real_exit_code,
        exit_code_meaning=exit_code_meaning,
        failure_hint=failure_hint,
        wait_matched=wait_matched,
        elapsed_seconds=elapsed_seconds,
        output_path=output_path,
        output_truncated=output_truncated,
        original_path=original_path,
        include_session_fields=True,
    )
    suffix = _original_saved_message(original_path)
    if suffix:
        message = f"{message} {suffix}" if message else suffix
    spent_seconds: float | None = None
    if status == "completed":
        # Only a finished sub-process has a meaningful "spent time"; a
        # still-running task would report the wait time instead.
        spent_seconds = _subprocess_elapsed(stream, elapsed_seconds)
        message = _append_elapsed(message, spent_seconds)
    if failed:
        failure_message = "failed" + (f" Hint: {failure_hint}" if failure_hint else "")
        cmd_suffix = _command_saved_message(command, command_ext, shell)
        if cmd_suffix:
            failure_message = f"{failure_message} {cmd_suffix}"
        if suffix:
            failure_message = f"{failure_message} {suffix}"
        result: ToolReturnValue = ToolError(
            output=block,
            message=_append_elapsed(failure_message, spent_seconds),
            brief="Command execution failed",
        )
    else:
        result = ToolOk(output=block, message=message, brief=brief)
    if status == "completed":
        result.extras = exit_metadata(real_exit_code, reason)
    return result
