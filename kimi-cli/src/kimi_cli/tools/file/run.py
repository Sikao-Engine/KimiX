"""run tool for executing a process from a path."""
import asyncio
import contextlib
import functools
import os
import shlex
import shutil
import sys
from pathlib import Path
from typing import Literal

import anyio
import regex as re
from kimi_cli.session import Session
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.display import ShellDisplayBlock
from pydantic import AliasChoices, BaseModel, Field, model_validator

from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue
from kimi_cli.tools.background.utils import BackgroundStream
from kimi_cli.tools.common import (
    resolve_shell_output_limit,
    ProcessTask,
    _build_session_output_block,
    _create_script_file,
    _env_with_rg_bin_path,
    _export_to_temp_file_async,
    _extract_export_path,
    _interactive_scope_text,
    _is_known_rtk_command,
    _maybe_export_output_async,
    _maybe_export_rtk_original_async,
    _original_saved_message,
    _rtk_binary_path,
    _save_original_output_async,
    _summarize_long_output_async,
    summarize_long_output_enabled,
    _token_filter_output,
)
from kimi_cli.tools.file.bash.output_enhance import (
    annotate_failure,
    classify_exit,
    interpret_exit_code,
    redact_sensitive_output,
)
from kimi_cli.tools.file.bash.safety import (
    foreground_background_guidance,
    validate_workdir,
)
from kimi_cli.tools.file.bash.shell_guards import (
    compile_wait_pattern,
    exit_metadata,
    hardline_blocked,
)
from kimi_cli.tools.prompt_common import (
    max_lines_field,
    mode_field,
    task_id_field,
    timeout_field,
    wait_for_pattern_field,
)

_HUGE_CMD_THRESHOLD = 10000
"""Character count above which command display is culled to only the path."""


def _cd_prefix(cwd: str | None, shell: str) -> str:
    """Return a ``cd`` prefix that changes into *cwd* inside a shell command.

    Bash/Powershell no longer accept a ``cwd``/``workdir`` parameter, so a
    working directory is expressed with the shell's own ``cd`` builtin.  Used
    by ``Run._run_via_shell`` to honor Run's ``cwd`` when delegating to the
    Bash/Powershell tools.  Returns an empty string when *cwd* is falsy.
    """
    if not cwd:
        return ""
    if shell == "pwsh":
        quoted = "'" + cwd.replace("'", "''") + "'"
        return f"cd {quoted}; "
    return f"cd {shlex.quote(cwd)} && "

USE_SYSTEM_PWSH_ON_WINDOWS = True
USE_SYSTEM_SHELL = True

@functools.lru_cache(maxsize=1)
def find_bash() -> str | None:
    """Find the system bash executable."""
    if sys.platform == "darwin":
        # Strategy 1: Homebrew bash (Apple Silicon) – often newer than system bash
        candidate = Path("/opt/homebrew/bin/bash")
        if candidate.exists():
            return str(candidate.resolve())
        # Strategy 2: Homebrew bash (Intel Macs)
        candidate = Path("/usr/local/bin/bash")
        if candidate.exists():
            return str(candidate.resolve())
        # Strategy 3: MacPorts
        candidate = Path("/opt/local/bin/bash")
        if candidate.exists():
            return str(candidate.resolve())
        # Strategy 4: Git bash fallback (official Git installer for macOS)
        git_path = shutil.which("git")
        if git_path:
            git_exe = Path(git_path).resolve()
            git_root = git_exe.parent if git_exe.parent.name.lower() == "bin" else git_exe.parent
            for subpath in ("bin/bash", "usr/bin/bash"):
                bash_candidate = git_root / subpath
                if bash_candidate.exists():
                    return str(bash_candidate.resolve())
        # Strategy 5: System bash (older, but guaranteed to exist)
        candidate = Path("/bin/bash")
        if candidate.exists():
            return str(candidate.resolve())

    bash = shutil.which("bash")
    if bash:
        return bash
    return None

class RunParams(BaseModel):
    model_config = {"populate_by_name": True}

    command: str = Field(
        default="",
        alias="cmd",  # backward compat: old "cmd" still works
        description=(
            "Executable and args — no shell syntax (use `shell=True` for pipes/redirects/&&/variables). "
            "Example: `git status`. Accepts `command` or `cmd`."
        )
    )
    mode: Literal["execute", "send"] = mode_field(
        execute_desc="run the process.",
        send_desc="send `command` to stdin.",
    )
    shell: bool = Field(
        default=False,
        description="True: run via system shell (bash, or powershell on Windows; enables pipes/redirects/variables).",
    )
    timeout: int = timeout_field()
    output_path: str | None = Field(
        default=None,
        description="Output file path."
    )
    cwd: str | None = Field(
        default=None,
        validation_alias=AliasChoices("cwd", "workdir"),  # LLM can use "workdir"
        description="Working directory."
    )
    env: str | list[str] | None = Field(
        default=None,
        description="Env vars to set, 'KEY=VAL' string or list."
    )
    run_in_background: bool = Field(
        default=False,
        description="Start in background; return a task_id immediately."
    )
    task_id: str | None = task_id_field("command")
    wait_for_pattern: str | None = wait_for_pattern_field()
    max_lines: int | None = max_lines_field()

    @model_validator(mode="after")
    def _infer_mode(self) -> "RunParams":
        """Backward compat: when task_id is set but mode is default 'execute', auto-switch to 'send'."""
        if self.task_id is not None and self.mode == "execute":
            object.__setattr__(self, 'mode', 'send')
        return self

    @model_validator(mode="after")
    def _validate_cmd(self) -> "RunParams":
        if self.mode == "execute" and not self.command:
            raise ValueError("command cannot be empty when mode='execute'")
        if self.mode == "send":
            if not self.command:
                raise ValueError("command cannot be empty when mode='send'")
            if not self.task_id:
                raise ValueError("mode='send' requires task_id")
        if self.task_id is not None and self.mode != "send":
            raise ValueError("task_id requires mode='send'")
        return self


class Run(CallableTool2[RunParams]):
    name: str = "Run"
    description: str = (
        "Run an executable or bash command. "
        + _interactive_scope_text("run_in_background=True", sessions=False, close_hint=False)
    )
    params: type[RunParams] = RunParams

    def __init__(self, session: Session):
        super().__init__()
        if USE_SYSTEM_SHELL:
            if sys.platform == "win32" and USE_SYSTEM_PWSH_ON_WINDOWS:
                raise SkipThisTool()
            else:
                if find_bash() is not None:
                    raise SkipThisTool()
        self._session = session
        self._semaphore = asyncio.Semaphore(8)
        self.use_posix = sys.platform != "win32"

        # Pre-normalize forbidden commands once at init time for O(1) per-call lookup.
        raw_forbidden = self._session.custom_config.get(
            "config_json", {}).get("forbidden_commands", [])
        self._forbidden_keywords: list[str] = []
        seen: set[str] = set()
        for cmd in raw_forbidden:
            if not isinstance(cmd, str) or not cmd:
                continue
            normalized = " ".join(cmd.split())
            if normalized not in seen:
                seen.add(normalized)
                self._forbidden_keywords.append(normalized)

        # Config gates for the hardline safety floor and secret redaction
        # (both default on; explicitly set False to disable).
        shell_cfg = self._session.custom_config.get("config_json", {}).get("shell", {})
        if isinstance(shell_cfg, dict):
            self._hardline_enabled = shell_cfg.get("hardline", True)
            self._redact_secrets = shell_cfg.get("redact_secrets", True)
            self._dedup_output_enabled = bool(shell_cfg.get("dedup_output", False))
        else:
            self._hardline_enabled = True
            self._redact_secrets = True
            self._dedup_output_enabled = False

    def _hardline_blocked(self, command: str) -> ToolError | None:
        return hardline_blocked(
            command, enabled=self._hardline_enabled, sanitize_description=False
        )

    async def __call__(self, params: RunParams) -> ToolReturnValue:
        # Hardline safety floor: never spawn a process for destructive commands.
        blocked = self._hardline_blocked(params.command)
        if blocked is not None:
            return blocked

        workdir_err = validate_workdir(params.cwd)
        if workdir_err is not None:
            return ToolError(message=workdir_err, brief="Invalid workdir")

        # Mode-based dispatch
        if params.mode == "send":
            if not params.task_id:
                return ToolError(
                    output="",
                    message="mode='send' requires task_id.",
                    brief="Missing task_id",
                )
            return await self._continue_session(params)

        # Shell mode: delegate to Bash or Powershell
        if params.shell:
            return await self._run_via_shell(params)

        pattern = self._compile_pattern(params.wait_for_pattern)
        if isinstance(pattern, ToolError):
            return pattern

        script_path: str | None = None
        use_posix = self.use_posix

        # Split the full command into parts.
        # Use posix=False on Windows to preserve backslashes in paths;
        # on POSIX systems use posix=True for correct quoting/escaping.
        # double quotes are NOT stripped in posix=False mode, so we strip them below.
        cmd_parts: list[str] = shlex.split(params.command, posix=use_posix)
        if not cmd_parts:
            return ToolError(
                output="",
                message="Empty command.",
                brief="Empty command",
            )

        # -- Resolve the executable: progressive prefix lookup for paths with spaces --
        # First, strip outer double quotes from the first element if present.
        # (Only needed when posix=False; posix=True already strips shell quotes.)
        first = cmd_parts[0]
        if not use_posix and first.startswith('"') and first.endswith('"'):
            first = first[1:-1]
        executable = first
        args_raw: list[str] = cmd_parts[1:]

        if len(cmd_parts) > 1:
            # Try progressively longer prefixes to find an existing file,
            # so unquoted paths with spaces are handled correctly.
            for i in range(2, len(cmd_parts) + 1):
                candidate = " ".join(cmd_parts[:i])
                # Strip outer double quotes if present on the candidate
                if not use_posix and candidate.startswith('"') and candidate.endswith('"'):
                    candidate = candidate[1:-1]
                try:
                    if Path(candidate).is_file():
                        executable = candidate
                        args_raw = cmd_parts[i:]
                        break
                except OSError:
                    pass

        # Strip surrounding double quotes from each arg.
        # Only needed when posix=False, because posix=True already strips them.
        if not use_posix:
            args_list: list[str] = []
            for arg in args_raw:
                if arg.startswith('"') and arg.endswith('"'):
                    args_list.append(arg[1:-1])
                else:
                    args_list.append(arg)
        else:
            args_list = list(args_raw)

        try:
            # Check forbidden commands (pre-normalized in __init__)
            if self._forbidden_keywords:
                full_cmd = params.command
                normalized_cmd = " ".join(full_cmd.split())
                for keyword in self._forbidden_keywords:
                    if keyword in normalized_cmd:
                        return ToolError(
                            output="",
                            message="Command not allowed by config rule.",
                            brief="Command not allowed",
                        )

            # Check if executable is a valid process (in PATH or existing file),
            # then fall back to bash built-in commands.
            # Refresh PATH/PATHEXT from registry so that tools installed
            # since the last command (e.g. via WinGet) are discoverable.
            if sys.platform == "win32":
                from kimix.utils.windows_env import refresh_env_from_registry
                refresh_env_from_registry()

            is_process = False
            is_py = False
            if (executable == 'python' and (shutil.which('python') is None) and (not Path('./python').exists())) or (executable == 'python.exe' and (shutil.which('python.exe') is None) and (not Path('./python.exe').exists())):
                executable = sys.executable
                is_process = True
                is_py = True
            elif os.sep in executable or "/" in executable:
                # Contains path separator - check if it's an existing file
                is_process = Path(executable).is_file()
            else:
                # Bare command name - check if it's in PATH
                is_process = shutil.which(executable) is not None

            if not is_process:
                # Not a real process - check if it's a bash built-in command.
                error_msg = "Not a runnable executable; use the `bash` tool for shell commands."
                return ToolError(
                    output='',
                    message=error_msg,
                    brief='Not an executable.'
                )

            # Direct execution passes operators as data. Only the executable
            # can own this status, never a command spelled out in an argument.
            program = Path(executable).name
            # Rewrite known commands through RTK using the share-bin binary only.
            # Dedup is always enabled (the ``deduplicate_output`` param was removed).
            rtk_rewritten = False
            rtk_path = _rtk_binary_path()
            if (
                rtk_path is not None
                and _is_known_rtk_command(Path(executable).stem)
                and executable not in ("rtk", "rtk.exe")
            ):
                args_list = [executable] + args_list
                executable = str(rtk_path)
                rtk_rewritten = True


            # Handle extremely long python -c scripts via a script file in the
            # shared temp folder (Windows CreateProcessW ~32767 limit).
            if is_py:
                c_idx = next((i for i, a in enumerate(
                    args_list) if a == '-c'), None)
                if c_idx is not None and c_idx + 1 < len(args_list) and len(args_list[c_idx + 1]) > 30000:
                    script_path = _create_script_file(
                        args_list[c_idx + 1], ext='.py')
                    # Replace -c <code> with <script_path>, preserving leading options and trailing args
                    args_list = args_list[:c_idx] + \
                        [script_path] + args_list[c_idx + 2:]

            async with self._semaphore:
                env_dict: dict[str, str] | None = None
                if isinstance(params.env, str):
                    tokens = shlex.split(params.env)
                    env_items = []
                    i = 0
                    while i < len(tokens):
                        if i + 2 < len(tokens) and tokens[i + 1] == '=' and '=' not in tokens[i]:
                            env_items.append(f"{tokens[i]}={tokens[i + 2]}")
                            i += 3
                        else:
                            env_items.append(tokens[i])
                            i += 1
                else:
                    env_items = params.env
                if env_items:
                    env_dict = {}
                    for item in env_items:
                        if '=' in item:
                            key, value = item.split('=', 1)
                            env_dict[key] = value
                        else:
                            env_dict[item] = '1'
                task = ProcessTask(executable, args_list, params.cwd, _env_with_rg_bin_path(env_dict))
                task_id = await task.start(self._session, "run", Path(executable).stem)

                wait_matched: bool | None = None
                elapsed_seconds: float | None = None

                if params.run_in_background:
                    if params.wait_for_pattern is not None and task.stream is not None:
                        output, wait_matched, elapsed_seconds = await task.stream.wait_for_output(
                            timeout=params.timeout, pattern=pattern
                        )
                        return await self._format_session_result(
                            task_id, task.stream, params, output, "running",
                            wait_matched=wait_matched, elapsed_seconds=elapsed_seconds,
                            message=(f"[rtk] Running in background. task_id: `{task_id}`" if rtk_rewritten else f"Running in background. task_id: `{task_id}`"),
                            brief="Background task started",
                            rtk_rewritten=rtk_rewritten,
                        )
                    return ToolOk(
                        output="",
                        message=(f"[rtk] Running in background. task_id: `{task_id}`. Use `job_output` to retrieve output." if rtk_rewritten else f"Running in background. task_id: `{task_id}`. Use `job_output` to retrieve output."),
                        brief="Background task started",
                        display_block=ShellDisplayBlock(language="shell"),
                    )

                # Wait for completion (or a pattern match) with timeout.
                if params.wait_for_pattern is not None and task.stream is not None:
                    output, wait_matched, elapsed_seconds = await task.stream.wait_for_output(
                        timeout=params.timeout, pattern=pattern
                    )
                    if await task.thread_is_alive():
                        return await self._format_session_result(
                            task_id, task.stream, params, output, "running",
                            wait_matched=wait_matched, elapsed_seconds=elapsed_seconds,
                            message=("[rtk] Pattern matched, still running" if rtk_rewritten else "Pattern matched, still running"),
                            brief="Pattern matched",
                            rtk_rewritten=rtk_rewritten,
                        )
                else:
                    wait_timeout = params.timeout
                    await task.wait(wait_timeout)

                if await task.thread_is_alive():
                    output = await task.stream.pop_output() if task.stream else ""
                    output = await _maybe_export_output_async(output, source=self._session)
                    guidance = foreground_background_guidance(params.command)
                    if guidance:
                        message = f"Running in background. task_id: `{task_id}`. {guidance}"
                    else:
                        message = (
                            f"Running in background. task_id: `{task_id}`. "
                            "Use `job_output` to read output or stop it."
                        )
                    return ToolError(
                        output=output,
                        message=message,
                        brief="Timeout",
                    )
                # Clean up foreground task registration
                from kimi_cli.tools.background.utils import remove_task_id
                remove_task_id(self._session, task_id)

                # Get output
                output = await task.stream.pop_output() if task.stream else ""

                # Secret redaction runs first (config-gated) so the dedup/
                # export/summarize pipeline never sees credentials.
                if self._redact_secrets and output:
                    output = redact_sensitive_output(output)
                # Keep the redacted-but-unfiltered stream for
                # structured diagnostic extraction + repeated-command deltas.
                raw_output = output

                # Apply token filter pipeline (dedup, truncate)
                output, original_path, filter_truncated = await _token_filter_output(
                    output,
                    token_kill=bool(getattr(self, "_dedup_output_enabled", False)),
                    max_lines=params.max_lines,
                    rtk_rewritten=rtk_rewritten,
                )
                # Optionally offload a very long output to a sub-agent
                output_truncated = filter_truncated
                if (
                    len(output) > resolve_shell_output_limit(65536, self._session, max_factor=8.0)
                    and not params.output_path
                    and summarize_long_output_enabled(self._session)
                ):
                    original_path = await _save_original_output_async(output, original_path)
                    summarized = await _summarize_long_output_async(
                        self._session, params.command, output
                    )
                    if summarized is not None:
                        output = summarized
                        output_truncated = True

                # Handle output export if needed
                output_path: str | None = None
                if params.output_path:
                    async with await anyio.open_file(params.output_path, 'w', encoding='utf-8', errors='replace') as f:
                        await f.write(output)
                    display_path = params.output_path.replace("\\", "/")
                    output_path = display_path
                    output = f'saved to file `{display_path}`'

                # Check success
                success = await task.stream.success() if task.stream else False
                real_exit_code = task.stream.exit_code if task.stream else None
                reason, meaning = classify_exit(program, real_exit_code)
                hint = annotate_failure(output, params.command, real_exit_code)

                if not success and reason is None:
                    if output and not params.output_path:
                        summarized: str | None = None
                        if (
                            len(output) > resolve_shell_output_limit(65536, self._session, max_factor=8.0)
                            and summarize_long_output_enabled(self._session)
                        ):
                            original_path = await _save_original_output_async(output, original_path)
                            summarized = await _summarize_long_output_async(
                                self._session, params.command, output
                            )
                            if summarized is not None:
                                output = summarized
                                output_truncated = True
                        if summarized is None:
                            temp_path, _ = await _export_to_temp_file_async(key=None, content=output, ext='.txt')
                            display_temp_path = temp_path.replace("\\", "/")
                            output_path = display_temp_path
                            output = f'saved to file `{display_temp_path}`'
                    block = _build_session_output_block(
                        task_id=task_id,
                        status="completed",
                        output=output,
                        exit_code=real_exit_code,
                        exit_code_meaning=meaning,
                        failure_hint=hint,
                        wait_matched=wait_matched,
                        elapsed_seconds=elapsed_seconds,
                        output_path=output_path,
                        output_truncated=output_truncated,
                        original_path=original_path,
                    )
                    try:
                        from kimi_cli.tools.file.cmd_diff import attach_output_footer

                        block = await attach_output_footer(
                            params.command,
                            raw_output,
                            real_exit_code,
                            block,
                            self._session,
                        )
                    except Exception:
                        pass
                    msg = "[rtk] failed" if rtk_rewritten else "failed"
                    if hint:
                        msg += f" Hint: {hint}"
                    suffix = _original_saved_message(original_path)
                    if suffix:
                        msg = f"{msg} {suffix}"
                    error = ToolError(
                        output=block,
                        message=msg,
                        brief="Command execution failed",
                    )
                    error.extras = exit_metadata(real_exit_code, reason)
                    return error

                output = await _maybe_export_output_async(output, source=self._session)
                if not output_path:
                    output_path = _extract_export_path(output)
                block = _build_session_output_block(
                    task_id=task_id,
                    status="completed",
                    output=output,
                    exit_code=real_exit_code,
                    exit_code_meaning=meaning,
                    failure_hint=hint,
                    wait_matched=wait_matched,
                    elapsed_seconds=elapsed_seconds,
                    output_path=output_path,
                    output_truncated=output_truncated,
                    original_path=original_path,
                )
                try:
                    from kimi_cli.tools.file.cmd_diff import attach_output_footer

                    block = await attach_output_footer(
                        params.command,
                        raw_output,
                        real_exit_code,
                        block,
                        self._session,
                    )
                except Exception:
                    pass
                msg = (meaning or "expected non-zero exit") if not success else ("[rtk] success" if rtk_rewritten else "success")
                suffix = _original_saved_message(original_path)
                if suffix:
                    msg = f"{msg} {suffix}"
                result = ToolOk(
                    output=block,
                    message=msg,
                    brief="Command executed successfully",
                    display_block=ShellDisplayBlock(language="shell"),
                )
                result.extras = exit_metadata(real_exit_code, reason)
                return result
        except Exception:
            return ToolError(
                output='',
                message='Internal error: failed to start or wait for the process.',
                brief='Internal error'
            )
        finally:
            if script_path is not None:
                with contextlib.suppress(Exception):
                    os.remove(script_path)

    async def _run_via_shell(self, params: RunParams) -> ToolReturnValue:
        """Execute the command via the system shell (bash/pwsh).

        Bash/Powershell no longer accept a ``cwd`` param, so Run's ``cwd`` is
        translated into a ``cd`` statement inside the shell command instead of
        being passed as the subprocess working directory.
        """
        if sys.platform == "win32":
            from kimi_cli.tools.file.bash.pwsh_tool import Powershell, PowershellParams
            try:
                pwsh = Powershell(self._session)
            except Exception:
                return ToolError(
                    output="",
                    message="PowerShell is not available.",
                    brief="PowerShell unavailable",
                )
            ps_params = PowershellParams(
                cmd=_cd_prefix(params.cwd, shell="pwsh") + params.command,
                timeout=params.timeout,
                max_lines=params.max_lines,
                wait_for_pattern=params.wait_for_pattern,
                interactive=False,
            )
            return await pwsh.__call__(ps_params)
        else:
            from kimi_cli.tools.file.bash.bash_tool import Bash, BashParams
            try:
                bash = Bash(self._session)
            except Exception:
                return ToolError(
                    output="",
                    message="Bash is not available.",
                    brief="Bash unavailable",
                )
            bash_params = BashParams(
                cmd=_cd_prefix(params.cwd, shell="bash") + params.command,
                timeout=params.timeout,
                max_lines=params.max_lines,
                wait_for_pattern=params.wait_for_pattern,
                interactive=False,
            )
            return await bash.__call__(bash_params)

    def _compile_pattern(
        self, wait_for_pattern: str | None
    ) -> re.Pattern[str] | ToolError | None:
        return compile_wait_pattern(wait_for_pattern)

    async def _continue_session(self, params: RunParams) -> ToolReturnValue:
        """Send input to an existing Run session and optionally wait for output."""
        from kimi_cli.tools.background.utils import get_all_tasks

        tasks = get_all_tasks(self._session)
        task_id = params.task_id.strip() if params.task_id else ""
        stream = tasks.get(task_id)
        if stream is None:
            started = [tid for tid, s in tasks.items() if await s.is_started()]
            if not started:
                return ToolError(
                    output="",
                    message=f"Task '{task_id}' not found. No running tasks.",
                    brief="Task not found",
                )
            return ToolError(
                output="",
                message=f"Task '{task_id}' not found. Available: {', '.join(started)}",
                brief=f"Task '{task_id}' not found",
            )

        pattern = self._compile_pattern(params.wait_for_pattern)
        if isinstance(pattern, ToolError):
            return pattern

        # Discard prior output so we only report new output produced after this input.
        await stream.pop_output()

        input_text = params.command
        if not input_text.endswith("\n"):
            input_text += "\n"
        if not await stream.input(input_text):
            return ToolError(
                output="",
                message=f"Failed to send input to task '{task_id}'.",
                brief="Send input failed",
            )

        output, matched, elapsed = await stream.wait_for_output(
            timeout=params.timeout, pattern=pattern
        )
        alive = await stream.thread_is_alive()
        status = "running" if alive else "completed"
        return await self._format_session_result(
            task_id, stream, params, output, status,
            wait_matched=matched, elapsed_seconds=elapsed,
            message=f"Sent to `{task_id}`. Status: {status}.",
            brief="Data sent and output retrieved",
        )

    async def _process_output(
        self, params: RunParams, output: str, rtk_rewritten: bool = False
    ) -> tuple[str, str | None, bool, str | None]:
        """Summarize/export long output. Returns (display_output, path, truncated, original_path)."""
        # Secret redaction runs first (config-gated) so the dedup/export/
        # summarize pipeline never sees credentials.
        if self._redact_secrets and output:
            output = redact_sensitive_output(output)
        # Dedup is always enabled (the ``deduplicate_output`` param was
        # removed), so the rtk full-stream save only applies to commands that
        # rtk itself rewrote — local dedup is skipped for those.
        rtk_original_path: str | None = None
        rtk_truncated = False
        if output and rtk_rewritten and params.max_lines is None:
            rtk_original_path, rtk_truncated = await _maybe_export_rtk_original_async(output)
        # Run token filter pipeline (dedup, truncate)
        output, original_path, filter_truncated = await _token_filter_output(
            output,
            token_kill=bool(getattr(self, "_dedup_output_enabled", False)),
            max_lines=params.max_lines,
            rtk_rewritten=rtk_rewritten,
        )
        if original_path is None:
            original_path = rtk_original_path
        output_truncated = filter_truncated or rtk_truncated
        if (
            len(output) > resolve_shell_output_limit(65536, self._session, max_factor=8.0)
            and summarize_long_output_enabled(self._session)
        ):
            original_path = await _save_original_output_async(output, original_path)
            summarized = await _summarize_long_output_async(
                self._session, params.command, output
            )
            if summarized is not None:
                output = summarized
                output_truncated = True
        output = await _maybe_export_output_async(output, source=self._session)
        output_path = _extract_export_path(output)
        return output, output_path, output_truncated, original_path

    async def _format_session_result(
        self,
        task_id: str,
        stream: BackgroundStream | None,
        params: RunParams,
        output: str,
        status: str,
        *,
        wait_matched: bool | None,
        elapsed_seconds: float | None,
        message: str,
        brief: str,
        rtk_rewritten: bool = False,
        exit_code_meaning: str | None = None,
        failure_hint: str | None = None,
    ) -> ToolReturnValue:
        """Build a ToolOk response with a structured output block."""
        processed, output_path, output_truncated, original_path = await self._process_output(
            params, output, rtk_rewritten=rtk_rewritten
        )
        if status != "completed":
            real_exit_code = None
        else:
            real_exit_code = stream.exit_code if stream else None
            if real_exit_code is None and stream is not None:
                real_exit_code = 0 if await stream.success() else None
        if exit_code_meaning is None and real_exit_code is not None:
            exit_code_meaning = interpret_exit_code(params.command, real_exit_code)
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
        )
        suffix = _original_saved_message(original_path)
        if suffix:
            message = f"{message} {suffix}" if message else suffix
        return ToolOk(output=block, message=message, brief=brief)
