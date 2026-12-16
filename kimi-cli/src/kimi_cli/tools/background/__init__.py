"""Background task management tools."""
import asyncio
import sys
from typing import Literal

import regex as re
from pydantic import AliasChoices, BaseModel, Field, model_validator

from kimi_cli.session import Session
from kimi_cli.tools.common import (
    _append_elapsed,
    _elapsed_tag,
    _maybe_export_output_async,
    _maybe_export_rtk_original_async,
    _original_saved_message,
)
from kimi_cli.tools.display import BackgroundTaskDisplayBlock
from kimi_cli.tools.prompt_common import (
    accepts_alias_text,
    wait_for_pattern_field,
)
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

from .utils import (
    MAX_FINISHED_TASKS,
    BackgroundStream,
    FinishedTask,
    add_task,
    discard_all_tasks,
    generate_task_id,
    get_all_tasks,
    get_finished_task,
    record_finished_task,
    remove_task_id,
)

#: Maximum ``timeout`` (seconds) accepted by ``job_output`` for shell-job
#: waits — two hours.  This is intentionally separate from the shared
#: ``prompt_common.MAX_TIMEOUT_SECONDS`` (1200 s), which bounds the
#: *process-spawning* tools (``bash`` / ``pwsh`` / ``python`` / ``Run``);
#: ``job_output`` only observes an already-running task, so it may wait
#: longer.
MAX_JOB_OUTPUT_TIMEOUT_SECONDS = 7200


def _failure_message(
    message: str,
    job_id: str,
    *,
    exit_code: int | None = None,
    elapsed: float | None = None,
) -> str:
    """Return a guaranteed non-empty error message for a failed job.

    ``ToolError`` must always carry a message: the conversation layer turns an
    empty one into a hard failure ("Error return value should have a message"),
    which aborts the turn instead of telling the model what went wrong.

    A failed job can be known without any human-readable detail — a
    finished-task history entry recorded as a best-effort safety net by
    ``remove_task_id`` has ``message == ""`` (see ``_record_from_stream``) — so
    fall back to a synthesized one-liner built from the task id and the exit
    code, and append the spent time like every other completion message.
    """
    text = (message or "").strip()
    if not text:
        exit_note = f" (exit code {exit_code})" if exit_code is not None else ""
        text = f"Task '{job_id}' failed{exit_note}."
    return _append_elapsed(text, elapsed)


def _exception_message(exc: BaseException) -> str:
    """Return a never-empty description of *exc* for a ``ToolError`` message.

    ``str(exc)`` is empty for argument-less exceptions (``TimeoutError()``,
    ``CancelledError()``, ...), which would otherwise produce an empty tool
    error message and crash the message conversion.
    """
    text = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {text}" if text else f"{name} while reading the job output."


class TaskOutputParams(BaseModel):
    """Parameters for job_output (TaskOutput)."""
    model_config = {"populate_by_name": True}

    job_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("job_id", "task_id"),
        description=(
            "Job id returned by the tool that started the background work. "
            "When None, lists all tasks. "
            + accepts_alias_text("job_id", "task_id", word=False)
        ),
    )
    action: Literal["get", "list", "stop"] = Field(
        default="get",
        description=(
            "'get': Return output from the job specified by `job_id` (default). "
            "'list': List all jobs (when job_id is empty). "
            "'stop': Stop the job specified by `job_id` and return its final output."
        ),
    )
    wait: bool = Field(
        default=False,
        validation_alias=AliasChoices("wait", "block"),
        description=(
            "Block until the job reaches a terminal status or the timeout expires. "
            "A timed-out wait returns [status: running] and leaves the job alive. "
            + accepts_alias_text("wait", "block", word=False)
            + " When False (default), return immediately with whatever output is "
            "available so far."
        ),
    )
    timeout: int = Field(
        default=60,
        validation_alias=AliasChoices("timeout", "timeout_ms"),
        ge=1,
        le=MAX_JOB_OUTPUT_TIMEOUT_SECONDS,
        description=(
            "Max wait in seconds (only meaningful with wait: true), capped "
            "at the schema maximum. "
            + accepts_alias_text("timeout", "timeout_ms", word=False)
        ),
    )
    output_path: str | None = Field(
        default=None,
        description="Output file path."
    )
    wait_for_pattern: str | None = wait_for_pattern_field()

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy(cls, data: dict) -> dict:
        """Fold legacy input shapes into canonical fields.

        * ``timeout_ms`` (milliseconds) -> ``timeout`` (seconds);
        * ``kill=True`` (deprecated boolean alias) -> ``action='kill'``.  It wins
          over an explicitly passed ``action``, as it always did.

        ``kill`` is a legacy input shape only: it is not a declared field any
        more and is allow-listed in ``toolset._LEGACY_ARGUMENT_KEYS``.  Truthiness
        follows ``prompt_common.normalize_mode_validator`` (JSON booleans are the
        expected input).
        """
        if isinstance(data, dict):
            if "timeout" not in data and data.get("timeout_ms") is not None:
                data = {**data, "timeout": max(1, int(data["timeout_ms"]) // 1000)}
            if data.get("kill") or data.get("action") == "kill":
                data = {**data, "action": "stop"}
        return data


class TaskOutput(CallableTool2):
    """Get output from a background task, or list all tasks if no job_id is provided."""
    name: str = "job_output"
    description: str = (
        "Read a background job. Stream jobs return only output since the "
        "previous read; final-output jobs return their result after settlement. "
        "Every response ends with `[status: ...]`. Reads are non-blocking "
        "unless `wait: true`, which waits up to the configured cap. "
        f"Jobs that already finished stay retrievable from a history of "
        f"the last {MAX_FINISHED_TASKS} completed jobs."
    )
    params: type[BaseModel] = TaskOutputParams

    def __del__(self):
        if sys.is_finalizing():
            return
        session = getattr(self, '_session', None)
        if session is not None:
            try:
                loop = asyncio.get_running_loop()
                if loop.is_running():
                    loop.call_soon_threadsafe(
                        lambda: asyncio.ensure_future(discard_all_tasks(session))
                    )
            except RuntimeError:
                pass

    def __init__(self, session: Session):
        super().__init__()
        self._session = session

    async def __call__(self, params: TaskOutputParams) -> ToolReturnValue:
        """Return the output of a task_id, or list all tasks if task_id is None."""
        try:
            tasks = get_all_tasks(self._session)

            # Action: list all tasks (when action='list' OR task_id is None AND action is default)
            if params.action == "list" or (params.job_id is None and params.action == "get"):
                return await self._list_tasks(tasks)

            # Action: kill a specific task
            if params.action == "stop":
                if not params.job_id:
                    return ToolError(
                        message="task_id is required for action='stop'.",
                        output="",
                        brief="Missing task_id",
                    )
                return await self._kill_task(tasks, params)

            # Action: get output (default)
            return await self._get_output(tasks, params)

        except Exception as e:
            return ToolError(
                message=_exception_message(e),
                output="Failed to get task output",
                brief="Task output error"
            )

    async def _list_tasks(self, tasks: dict) -> ToolReturnValue:
        """Return a structured list of all background tasks."""
        tasks_info = []
        for task_id, stream in tasks.items():
            if await stream.is_started():
                alive = await stream.thread_is_alive()
                tasks_info.append({
                    "task_id": task_id,
                    "kind": task_id.split("_")[0] if "_" in task_id else "unknown",
                    "status": "running" if alive else "completed",
                    "elapsed": stream.process_elapsed,
                })

        if not tasks_info:
            return ToolOk(output="No running tasks.", brief="No background tasks")

        # Human-readable markdown table
        lines = ["| Task ID | Kind | Status | Elapsed |", "|---------|------|--------|---------|"]
        for t in tasks_info:
            elapsed_str = f"{t['elapsed']:.1f}s" if t['elapsed'] else "-"
            lines.append(f"| `{t['task_id']}` | {t['kind']} | {t['status']} | {elapsed_str} |")
        output = "\n".join(lines)

        result = ToolOk(output=output, brief=f"{len(tasks_info)} background task(s)")
        result.extras = {"tasks": tasks_info}
        return result

    async def _kill_task(self, tasks: dict, params: TaskOutputParams) -> ToolReturnValue:
        """Kill a specific task and return its final output."""
        job_id = params.job_id.strip()
        stream: BackgroundStream | None = tasks.get(job_id)
        if stream is None:
            record = get_finished_task(self._session, job_id)
            if record is not None:
                # Already finished (and already removed from the active
                # registry): serve the saved result instead of a dead-end.
                return await self._get_history_output(record, params)
            started = [tid for tid, s in tasks.items() if await s.is_started()]
            if not started:
                return ToolError(
                    message="No running task",
                    output="",
                    brief="No running task"
                )
            task_list = ", ".join(started)
            return ToolError(
                message=f"Task '{params.job_id}' not found. Available tasks: [{task_list}]",
                output="",
                brief=f"Task '{params.job_id}' not found"
            )

        # Kill is a force operation for every task kind.  ProcessTask kills the
        # whole process tree; coroutine workers are also cancelled.  Repeat the
        # cancellation while cleanup unwinds, and do not expose a final result
        # or drop the registry entry until the worker thread has actually gone.
        await stream.force_stop()
        while await stream.thread_is_alive():
            await stream.wait(timeout=0.1)
            if await stream.thread_is_alive():
                await stream.force_stop()
        output = await stream.pop_output()

        processed, message, original_path, _output_path, _output_truncated = await self._process_completed_output(
            stream, output, None
        )
        success = await stream.success()
        # Sub-process "spent time": reported in the message (success *and*
        # failure) unless the job finished in under a second.
        spent_seconds = stream.process_elapsed
        record_finished_task(self._session, FinishedTask(
            task_id=job_id,
            output=output,
            processed=processed,
            message=message,
            success=success,
            exit_code=stream.exit_code,
            elapsed=spent_seconds,
        ))
        remove_task_id(self._session, job_id)
        # An explicitly requested kill is a success regardless of the killed
        # process's exit code — a terminated process always exits non-zero,
        # so surfacing ``not success`` here would report every successful
        # kill as an ERROR.  The exit code stays visible in the brief.
        exit_note = (
            f" (exit code {stream.exit_code})" if stream.exit_code is not None else ""
        )
        return ToolOk(
            output=processed if processed else "(no output)",
            message=_append_elapsed(message, spent_seconds),
            brief=f"Task '{params.job_id}' stopped{exit_note}",
        )

    async def _process_completed_output(
        self,
        stream: BackgroundStream,
        output: str,
        wait_matched: bool | None,
    ) -> tuple[str, str, str | None, str | None, bool]:
        """Apply the originating tool's output formatter if one was registered.

        Returns ``(processed_output, message, original_path, output_path,
        output_truncated)``.  When no formatter is available, the legacy generic
        post-processing (rtk export + large-output export) is used.
        """
        if stream.format_output is not None:
            success = await stream.success()
            exit_code = stream.exit_code
            elapsed = stream.process_elapsed
            return await stream.format_output(
                output, success, exit_code, elapsed, wait_matched
            )

        rtk_original_path: str | None = None
        if output:
            rtk_original_path, _ = await _maybe_export_rtk_original_async(output)
        processed = await _maybe_export_output_async(output)
        message = _original_saved_message(rtk_original_path)
        return processed, message, rtk_original_path, None, False

    async def _get_history_output(
        self, record: FinishedTask, params: TaskOutputParams
    ) -> ToolReturnValue:
        """Serve a finished task's saved result from the history queue.

        Applies the caller's ``wait_for_pattern`` (matched against the saved
        raw output) and ``output_path`` (the saved raw output is exported)
        so a history read behaves like a read of the live completed task.
        """
        job_id = record.task_id
        wait_matched: bool | None = None
        if params.wait_for_pattern is not None:
            try:
                pattern = re.compile(params.wait_for_pattern)
            except re.error as exc:
                return ToolError(
                    message=f"Invalid wait_for_pattern: {exc}",
                    output="",
                    brief="Invalid pattern",
                )
            wait_matched = pattern.search(record.output) is not None

        if params.output_path:
            from pathlib import Path

            import anyio
            path = Path(params.output_path)
            async with await anyio.open_file(path, 'w', encoding='utf-8') as f:
                await f.write(record.output)
            display_path = str(path).replace("\\", "/")
            output_text = f"output exported to file `{display_path}`"
        else:
            output_text = record.processed if record.processed else "(no output)"

        if wait_matched is not None:
            output_text += f"\nwait_matched: {str(wait_matched).lower()}"
        elapsed_tag = _elapsed_tag(record.elapsed)
        if elapsed_tag:
            output_text += f"\n{elapsed_tag}"
        output_text += "\n[retrieved from finished-task history]"

        kind = job_id.split("_")[0] if "_" in job_id else "task"
        display_block = BackgroundTaskDisplayBlock(
            task_id=job_id,
            kind=kind,
            status="completed",
            description=output_text[:200] if output_text else "(no output)",
        )
        message = _append_elapsed(record.message, record.elapsed)
        if not record.success:
            return ToolError(
                message=_failure_message(
                    record.message,
                    job_id,
                    exit_code=record.exit_code,
                    elapsed=record.elapsed,
                ),
                output=output_text,
                brief=f"Task '{job_id}' failed",
            )
        return ToolOk(
            output=output_text,
            message=message,
            brief=f"Task '{job_id}' (finished)",
            display_block=display_block,
        )

    async def _get_output(self, tasks: dict, params: TaskOutputParams) -> ToolReturnValue:
        """Get output from a specific task."""
        job_id = params.job_id.strip()
        stream: BackgroundStream | None = tasks.get(job_id)
        if stream is None:
            record = get_finished_task(self._session, job_id)
            if record is not None:
                # Already finished (and already removed from the active
                # registry): serve the saved result instead of a dead-end.
                return await self._get_history_output(record, params)
            started = [tid for tid, s in tasks.items() if await s.is_started()]
            if not started:
                # Name the id, so a typo is obviously the problem instead of a
                # bare "No running task", which reads as "nothing is running
                # anywhere".
                return ToolError(
                    message=(
                        f"Job '{job_id}' not found: no background task of this "
                        "session has that id. Use action='list' for running "
                        "jobs."
                    ),
                    output="",
                    brief=f"Job '{job_id}' not found"
                )
            task_list = ", ".join(started)
            return ToolError(
                message=f"Task '{params.job_id}' not found. Available tasks: [{task_list}]",
                output="",
                brief=f"Task '{params.job_id}' not found"
            )

        timeout = params.timeout
        wait_matched: bool | None = None
        if params.wait_for_pattern is not None:
            try:
                pattern = re.compile(params.wait_for_pattern)
            except re.error as exc:
                return ToolError(
                    message=f"Invalid wait_for_pattern: {exc}",
                    output="",
                    brief="Invalid pattern",
                )
            if params.wait:
                output, wait_matched, _elapsed = await stream.wait_for_output(
                    timeout=timeout,
                    pattern=pattern,
                    inactivity_timeout=None,
                )
                task_alive = await stream.thread_is_alive()
            else:
                output = await stream.pop_output()
                task_alive = await stream.thread_is_alive()
        else:
            if params.wait:
                # Wait for settlement or the caller's actual timeout.  Output
                # inactivity is not task failure and must not silently shorten
                # the requested wait; passing 0 retains periodic draining.
                completed, _elapsed, _inactivity_timed_out = (
                    await stream.wait_with_inactivity_timeout(timeout, 0)
                )
                task_alive = not completed
            else:
                task_alive = await stream.thread_is_alive()

            # Stream jobs consume output; final-output jobs retain their one
            # logical result until the terminal read archives it.
            output = await stream.pop_output()

        if not task_alive:
            processed, message, original_path, _output_path, _output_truncated = await self._process_completed_output(
                stream, output, wait_matched
            )
            success = await stream.success()
            # Sub-process "spent time": appended to the returned message for
            # both success and failure, unless the job ran under a second.
            spent_seconds = stream.process_elapsed
            # Keep the final result in the bounded finished-task history so
            # later job_output calls can retrieve it again after the task
            # leaves the active registry.
            record_finished_task(self._session, FinishedTask(
                task_id=job_id,
                output=output,
                processed=processed,
                message=message,
                success=success,
                exit_code=stream.exit_code,
                elapsed=spent_seconds,
                wait_matched=wait_matched,
                original_path=original_path,
            ))
            remove_task_id(self._session, job_id)
            if not success:
                if params.output_path:
                    from pathlib import Path

                    import anyio
                    path = Path(params.output_path)
                    async with await anyio.open_file(path, 'w', encoding='utf-8') as f:
                        await f.write(output)
                    display_path = str(path).replace("\\", "/")
                    output_text = f"output exported to file `{display_path}`"
                else:
                    output_text = processed if processed else "(no output)"
                return ToolError(
                    message=_failure_message(
                        message,
                        job_id,
                        exit_code=stream.exit_code,
                        elapsed=spent_seconds,
                    ),
                    output=output_text,
                    brief=f"Task '{params.job_id}' failed"
                )
        else:
            processed = await _maybe_export_output_async(output)
            message = ""
            original_path = None
            spent_seconds = None
            if output:
                rtk_original_path, _ = await _maybe_export_rtk_original_async(output)
                if rtk_original_path:
                    message = _original_saved_message(rtk_original_path)
                    original_path = rtk_original_path

        if params.output_path:
            from pathlib import Path

            import anyio
            path = Path(params.output_path)
            async with await anyio.open_file(path, 'w', encoding='utf-8') as f:
                await f.write(output)
            display_path = str(path).replace("\\", "/")
            output_text = f"{f'`{params.job_id}` is still running, call `job_output` again, ' if task_alive else ''}output exported to file `{display_path}`"
        else:
            output_text = processed if processed else "(no output)"
            if not task_alive and original_path:
                display_path = original_path.replace("\\", "/")
                if stream.format_output is not None:
                    output_text += f"\n[original output exported to: {display_path}]"
                else:
                    output_text += f"\n[rtk output exported to: {display_path}]"

        if wait_matched is not None:
            output_text += f"\nwait_matched: {str(wait_matched).lower()}"
        if not task_alive:
            elapsed_tag = _elapsed_tag(spent_seconds)
            if elapsed_tag:
                output_text += f"\n{elapsed_tag}"

        # For completed tasks with a registered formatter, the message already
        # contains the original-saved / command-saved suffixes.  Otherwise,
        # derive it from any exported original path.
        if not message and original_path:
            message = _original_saved_message(original_path)

        kind = params.job_id.split("_")[0] if params.job_id else "task"
        status = "running" if task_alive else "completed"
        return ToolOk(
            output=output_text,
            message=_append_elapsed(message, spent_seconds),
            brief="Task output retrieved",
            display_block=BackgroundTaskDisplayBlock(
                task_id=params.job_id,
                kind=kind,
                status=status,
                description=output_text[:200] if output_text else "(no output)",
            ),
        )



__all__ = [
    # Tool classes
    "TaskOutput",
    "TaskOutputParams",
    # Utility functions
    "generate_task_id",
    "remove_task_id",
    "add_task",
    "get_all_tasks",
    "FinishedTask",
    "record_finished_task",
    "get_finished_task",
]
