"""Pure tool-concurrency admission classification for ``KimiToolset``.

Classification never acquires locks itself: ``KimiToolset._call`` acquires any
returned ``lock_key`` inside the spawned task (after ``PreToolUse`` hooks and
before ``tool.call``), keeping ``handle()``'s synchronous dispatch non-blocking.
"""

from __future__ import annotations

from typing import Any

_READ_ONLY_TOOLS = frozenset({"read", "grep"})
_PATH_SCOPED_TOOLS = frozenset({"edit", "write", "apply_patch"})
_SHELL_TOOLS = frozenset({"bash", "pwsh", "python"})


def _mcp_server_name(tool_name: str) -> str | None:
    """Extract ``<server>`` from ``mcp__<server>__<tool>`` or ``mcp_<server>_<tool>``."""
    if tool_name.startswith("mcp__"):
        server, sep, _tool = tool_name[len("mcp__") :].partition("__")
        if sep and server:
            return server
        return None
    if tool_name.startswith("mcp_"):
        server, sep, tool = tool_name[len("mcp_") :].partition("_")
        if sep and server and tool:
            return server
    return None


def classify_tool_admission(
    tool_name: str,
    arguments: Any,
    session_id: str,
) -> tuple[str, str | None]:
    """Return ``(category, lock_key)`` for a tool call.

    ``lock_key`` of ``None`` means no outer admission lock is taken (the tool
    either is read-only, runs independent work, or manages its own per-path
    locks internally such as ``edit``/``write``/``apply_patch``).
    """
    args = arguments if isinstance(arguments, dict) else {}

    if tool_name in _READ_ONLY_TOOLS:
        return ("read_only_parallel", None)

    if tool_name == "job_output":
        action = args.get("action") or "get"
        if action in ("get", "list"):
            return ("read_only_parallel", None)
        job_id = args.get("job_id")
        if job_id:
            return ("stateful_serial", f"job-ctl:{job_id}")
        return ("stateful_serial", f"tool-state:{session_id}")

    if tool_name in _PATH_SCOPED_TOOLS:
        # edit/write/apply_patch already hold keyed_locks(file_lock_keys(...))
        # internally; keyed_lock is non-reentrant so never add an outer file lock.
        return ("path_scoped", None)

    if tool_name in _SHELL_TOOLS:
        task_id = args.get("task_id")
        if task_id:
            return ("shell_task_serial", f"shell-task:{task_id}")
        return ("shell_parallel", None)

    server = _mcp_server_name(tool_name)
    if server is not None:
        return ("stateful_serial", f"mcp-state:{server}")
    return ("stateful_serial", f"tool-state:{session_id}")
