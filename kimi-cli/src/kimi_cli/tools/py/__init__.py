"""Python tool that executes code or runs .py files via the system Python executable."""

import asyncio
import contextlib
import functools
import os
import sys
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, Literal

import regex as re
from kimi_cli.session import Session
from kimi_cli.share import get_share_dir
from pydantic import AliasChoices, BaseModel, Field, model_validator

from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue
from kimi_cli.tools.concurrency import locked_atomic_write_text
from kimi_cli.tools.result_dedup_cache import bump_session_epoch
from kimi_cli.tools.common import (
    ProcessTask,
    read_text_auto_encoding,
    _append_elapsed,
    _build_session_output_block,
    _create_script_file,
    _display_temp_path,
    _extract_export_path,
    _interactive_scope_text,
    _maybe_export_output_async,
    resolve_shell_output_limit,
    _maybe_export_rtk_original_async,
    _original_saved_message,
    _save_original_output_async,
    _subprocess_elapsed,
    _summarize_long_output_async,
    _token_filter_output,
)
from kimi_cli.tools.prompt_common import (
    accepts_alias_text,
    max_lines_field,
    mode_field,
    normalize_mode_validator,
    task_id_field,
    timeout_field,
    wait_for_pattern_field,
)

if TYPE_CHECKING:
    from kimi_cli.soul.agent import Runtime
    from kimi_cli.soul.toolset import KimiToolset
    from kimi_cli.tools.background.utils import BackgroundStream


class Params(BaseModel):
    model_config = {"populate_by_name": True}

    code: str = Field(
        default="",
        validation_alias=AliasChoices("code", "source_code", "file"),
        description="Python code or an existing .py file path.",
    )
    output_path: str | None = Field(
        default=None,
        description="Output file path."
    )
    timeout: int = timeout_field()
    mode: Literal["execute", "send", "interactive", "ptc"] = Field(
        default="execute",
        description="'execute' (wait), 'send' (background), 'interactive' (REPL), or 'ptc' (tools.<name>() / tools.batch()).",
    )
    ptc_tools: list[str] | None = Field(
        default=None,
        description="Allowlisted tool names for mode='ptc' (default: all active non-python tools).",
    )
    ptc_sandbox: bool = Field(
        default=True,
        description="mode='ptc': isolate child env and cwd (default True; local open() cannot see workspace — use tools.read or set False).",
    )
    task_id: str | None = task_id_field("code", tail="running a new script")
    wait_for_pattern: str | None = wait_for_pattern_field()
    max_lines: int | None = max_lines_field()

    @model_validator(mode="before")
    @classmethod
    def _normalize_mode(cls, data: dict) -> dict:
        """Convert deprecated boolean flags and mode aliases to canonical names."""
        return normalize_mode_validator(data)

    @model_validator(mode="after")
    def _validate_source(self) -> "Params":
        if not self.code and self.task_id is None and self.mode != "interactive":
            raise ValueError("`code` required (unless mode='interactive' or task_id set).")
        if self.task_id is not None and not self.code:
            raise ValueError("code cannot be empty when continuing a session via task_id")
        return self


def _venv_python_candidates(venv_dir: Path) -> list[Path]:
    """Return the interpreter paths of *venv_dir* that this host can run.

    Venv layouts are host specific: Windows uses ``Scripts/python.exe`` while
    POSIX uses ``bin/python``.  A checkout shared between the two (e.g. this
    repository mounted into WSL through ``/mnt/c``) can contain a ``Scripts``
    directory holding a Windows ``.exe`` which is *never* runnable on POSIX --
    spawning it goes through interop and fails with a confusing
    "can't open file" error.  So the host's own layout is probed first and the
    foreign one is only kept as a compatibility fallback on Windows (where the
    historical order was ``Scripts/python.exe`` then ``bin/python``).
    """
    posix_layout = [venv_dir / "bin" / "python", venv_dir / "bin" / "python3"]
    if os.name != "nt":
        return posix_layout
    return [venv_dir / "Scripts" / "python.exe", *posix_layout]


class python(CallableTool2[Params]):  # noqa: N801
    name: str = "python"
    description: str = (
        "Execute Python code or a .py file. "
        "mode='ptc' runs Programmatic Tool Calling (loop/batch/filter host tools in one turn, print only the summary): "
        "`tools.<name>(**kw)`, `tools.call(name, **kw)` (for names with `-`/`.`), `tools.batch([(name, args), ...])`, "
        "`tools.signatures()`, `tools.list_names()`, `tools.describe(name)`. "
        "Calls return `ToolCallResult` (`.ok`, `.text`, `.json()`, `.unwrap()`, `.message`, `bool(r)`). "
        "No recursive `python`; second-class/deferred tools need `tool_search` first; "
        "`output_path`/`wait_for_pattern` unsupported in PTC. "
        "Install packages with '<python> -m pip install <pkg>', not bare 'pip install'. "
        + _interactive_scope_text("mode='send'", sessions=False, close_hint=False)
    )
    params: type[Params] = Params

    def __init__(
        self,
        session: Session,
        toolset: "KimiToolset | None" = None,
        runtime: "Runtime | None" = None,
    ):
        super().__init__()
        self._session = session
        self._toolset: KimiToolset | None = toolset
        self._runtime: Runtime | None = runtime
        self._semaphore = asyncio.Semaphore(8)
        self._resolved_python: str | None = None
        self._resolved_python_key: tuple[str, str, str, str] | None = None

    def set_toolset(self, toolset: KimiToolset | None) -> None:
        """Bind or update the host KimiToolset used by ``mode='ptc'``."""
        self._toolset = toolset

    def _workspace_dir(self) -> Path:
        """Return the session's workspace directory (fallback: current dir)."""
        try:
            wd = getattr(self._session, "work_dir", None)
            if wd is not None:
                text = str(wd)
                # Guard against virtual/mock paths (``<MagicMock ...>``).
                if text and not text.startswith("<"):
                    candidate = Path(text)
                    if candidate.is_dir():
                        return candidate
        except Exception:
            pass
        return Path.cwd()

    @staticmethod
    def _is_host_kimix_venv(candidate: Path | str) -> bool:
        """True when *candidate* resolves to Kimix's own runtime interpreter."""
        try:
            return Path(candidate).resolve() == Path(sys.executable).resolve()
        except OSError:
            return False

    def _python_cache_key(self) -> tuple[str, str, str, str]:
        return (
            os.environ.get("KIMIX_PYTHON_EXECUTABLE", ""),
            str(self._workspace_dir()),
            os.environ.get("PATH", ""),
            os.environ.get("VIRTUAL_ENV", ""),
        )

    def _resolve_python(self, params: Params) -> str:
        """Resolve the Python executable used to run scripts.

        Priority order:
          1. ``KIMIX_PYTHON_EXECUTABLE`` env var (explicit override).
          2. A project ``.venv`` at/above the session workspace (walking up),
             probing this host's venv layout first (see
             ``_venv_python_candidates``).
          3. PATH lookup (``python`` then ``python3``), skipping WindowsApps
             Store stubs — picks up an activated/ prepended venv.
          4. ``VIRTUAL_ENV`` env var (active venv).
          5. ``sys.executable`` (fallback, backward compatible).

        The result is cached, but re-resolved whenever the cache key (override,
        workspace, PATH, VIRTUAL_ENV) changes or the cached interpreter vanishes.
        """
        key = self._python_cache_key()
        if (
            self._resolved_python
            and self._resolved_python_key == key
            and Path(self._resolved_python).is_file()
        ):
            return self._resolved_python
        self._resolved_python = self._resolve_python_uncached()
        self._resolved_python_key = key
        return self._resolved_python

    def _resolve_python_uncached(self) -> str:
        # 1. explicit override
        override = os.environ.get("KIMIX_PYTHON_EXECUTABLE")
        if override and Path(override).is_file():
            return override
        # 2. project .venv at/above the session workspace (never fall back to an
        #    unrelated cwd .venv or an ancestor host Kimix .venv ahead of PATH)
        work_dir = self._workspace_dir()
        for parent in (work_dir, *work_dir.parents):
            for candidate in _venv_python_candidates(parent / ".venv"):
                if not candidate.is_file():
                    continue
                if parent != work_dir and self._is_host_kimix_venv(candidate):
                    continue
                return str(candidate)
        # 3. PATH lookup (skip WindowsApps Store stubs)
        import shutil

        from kimi_cli.utils.environment import is_windows_apps_stub

        for name in ("python", "python3"):
            found = shutil.which(name)
            if found and not is_windows_apps_stub(found) and Path(found).is_file():
                return found
        # 4. VIRTUAL_ENV
        venv = os.environ.get("VIRTUAL_ENV")
        if venv:
            for candidate in _venv_python_candidates(Path(venv)):
                if candidate.is_file():
                    return str(candidate)
        # 5. fallback
        return sys.executable

    @staticmethod
    def _build_env(
        python_exe: str,
        scrub_env: bool = False,
        work_dir: Path | None = None,
        force_utf8_io: bool | None = None,
    ) -> dict[str, str] | None:
        """Build a child-process env that pins pip/python to the resolved venv.

        The shared ``bin`` directory is always prepended to PATH so that any
        ``rtk`` invoked from user scripts resolves to our binary first.

        When ``scrub_env`` is True the base snapshot starts from
        ``scrub_child_env(os.environ)`` so credential-looking variables are
        removed *before* the PATH/VIRTUAL_ENV tweaks are applied.  This matters
        because the returned dict is a *complete* environment snapshot: if it
        were built from the raw ``os.environ`` it would re-introduce every
        variable that ``ProcessTask``'s own base scrubbing removed.

        When ``force_utf8_io`` is True, ``PYTHONUTF8=1`` and
        ``PYTHONIOENCODING=utf-8:replace`` are added via ``setdefault`` (explicit
        user values win), and the returned dict is never None so callers that
        treat None as "inherit parent env" never drop the UTF-8 settings.

        Returns None when ``force_utf8_io`` is not True, the interpreter is not
        inside a virtualenv (e.g. the ``sys.executable`` fallback), and the
        shared ``bin`` directory is already first in PATH, preserving the
        zero-copy fast path.
        """
        from kimi_cli.tools.security import scrub_child_env

        base_env = scrub_child_env(dict(os.environ)) if scrub_env else dict(os.environ)
        bin_dir = str(get_share_dir() / "bin")
        path_sep = os.pathsep
        current_path = os.environ.get("PATH", "")
        already_first = (
            current_path.startswith(bin_dir + path_sep) or current_path == bin_dir
        )

        def _prepend(env: dict[str, str]) -> dict[str, str]:
            if already_first:
                return env
            entries = [e for e in current_path.split(path_sep) if e and e != bin_dir]
            env["PATH"] = path_sep.join([bin_dir] + entries)
            return env

        exe = Path(python_exe)
        is_venv = (
            exe.parent.name in ("Scripts", "bin")
            and (exe.parent.parent / "pyvenv.cfg").is_file()
        )

        work_entry: str | None = None
        if work_dir is not None:
            with contextlib.suppress(OSError):
                if Path(work_dir).is_dir():
                    work_entry = str(work_dir)

        def _add_work_dir(env: dict[str, str]) -> dict[str, str]:
            """Prepend the workspace root to PYTHONPATH (dedup first entry)."""
            if work_entry is None:
                return env
            existing = env.get("PYTHONPATH", "")
            parts = [p for p in existing.split(path_sep) if p] if existing else []
            norm = os.path.normcase(work_entry)
            if parts and os.path.normcase(parts[0]) == norm:
                return env
            parts = [p for p in parts if os.path.normcase(p) != norm]
            env["PYTHONPATH"] = path_sep.join([work_entry] + parts)
            return env

        def _apply_utf8_io(env: dict[str, str]) -> dict[str, str]:
            if force_utf8_io:
                env.setdefault("PYTHONUTF8", "1")
                env.setdefault("PYTHONIOENCODING", "utf-8:replace")
            return env

        if not is_venv:
            # A scrubbed env must never degrade to None: callers interpret None
            # as "inherit the unscrubbed parent environment".
            if scrub_env:
                env = base_env if already_first else _prepend(base_env)
                return _apply_utf8_io(_add_work_dir(env))
            if already_first and work_entry is None and not force_utf8_io:
                return None
            env = dict(base_env) if already_first else _prepend(dict(base_env))
            return _apply_utf8_io(_add_work_dir(env))
        env = base_env
        env["VIRTUAL_ENV"] = str(exe.parent.parent)
        venv_bin_dir = str(exe.parent)
        entries = [e for e in current_path.split(path_sep) if e and e != bin_dir]
        env["PATH"] = path_sep.join([bin_dir, venv_bin_dir] + entries)
        return _apply_utf8_io(_add_work_dir(env))

    @staticmethod
    def _module_not_found_hint(
        output: str, python_exe: str, work_dir: Path | None = None
    ) -> str:
        """Return a remediation hint when the output shows ModuleNotFoundError."""
        match = re.search(r"ModuleNotFoundError: No module named ['\"]([^'\"]+)['\"]", output)
        if not match:
            return ""
        module_name = match.group(1)
        top_pkg = module_name.split(".")[0]
        root_dir = work_dir if work_dir is not None else Path.cwd()
        search_roots = [root_dir]
        try:
            cwd = Path.cwd()
            if cwd != root_dir:
                search_roots.append(cwd)
        except OSError:
            pass
        # 1. local workspace module?
        for root in search_roots:
            if (
                (root / f"{top_pkg}.py").is_file()
                or (root / top_pkg).is_dir()
                or (root / "src" / f"{top_pkg}.py").is_file()
                or (root / "src" / top_pkg).is_dir()
                or (root / "lib" / f"{top_pkg}.py").is_file()
            ):
                return (
                    f" Hint: '{module_name}' is a local workspace module (not a PyPI "
                    f"package) — check the import path/module name; the workspace "
                    f"root ({root_dir}) is already on PYTHONPATH."
                )
        # 2. Kimix's own host interpreter?
        if python._is_host_kimix_venv(python_exe):
            return (
                f" Hint: '{python_exe}' is Kimix's own runtime venv; do not pip install "
                f"'{top_pkg}' into it. Use the project's interpreter instead (activate "
                f"its .venv or prepend it to PATH / set KIMIX_PYTHON_EXECUTABLE)."
            )
        # 3. genuine third-party package
        return (
            f" Hint: retry with '{python_exe}' -m pip install {module_name} "
            "(plain 'pip install' may target a different environment)."
        )

    def _python_config(self) -> dict:
        """Read the ``python`` section of the session's ``config_json``.

        Dict-guarded: a missing/undict ``config_json`` (or ``python`` section)
        falls back to ``{}`` so every consumer uses the documented defaults.
        """
        try:
            raw = self._session.custom_config.get("config_json", {})
        except AttributeError:
            return {}
        if not isinstance(raw, dict):
            return {}
        cfg = raw.get("python", {})
        return cfg if isinstance(cfg, dict) else {}

    def _ptc_config(self) -> dict[str, Any]:
        """Resolve PTC settings: loop-control defaults overlaid by legacy config.

        Reads ``Runtime.config.loop_control`` (when attached), ignoring missing
        attributes or non-primitive values (e.g. a ``MagicMock`` in tests) in
        favour of the documented defaults.  Legacy overrides from
        ``session.custom_config["config_json"]["python"]`` are applied last.
        """
        enabled: bool = True
        max_calls: int = 64
        strict_sandbox: bool = False
        max_concurrency: int = 8

        runtime = self._runtime
        config = getattr(runtime, "config", None) if runtime is not None else None
        lc = getattr(config, "loop_control", None) if config is not None else None
        if lc is not None:
            val = getattr(lc, "ptc_enabled", None)
            if isinstance(val, bool):
                enabled = val
            val = getattr(lc, "ptc_max_calls", None)
            if isinstance(val, int) and not isinstance(val, bool):
                max_calls = val
            val = getattr(lc, "ptc_strict_sandbox", None)
            if isinstance(val, bool):
                strict_sandbox = val
            val = getattr(lc, "ptc_max_concurrency", None)
            if isinstance(val, int) and not isinstance(val, bool):
                max_concurrency = val

        cfg = self._python_config()
        if "ptc_enabled" in cfg:
            enabled = bool(cfg["ptc_enabled"])
        if "ptc_max_calls" in cfg:
            max_calls = int(cfg["ptc_max_calls"])
        elif "max_ptc_calls" in cfg:
            max_calls = int(cfg["max_ptc_calls"])
        if "max_ptc_concurrency" in cfg:
            max_concurrency = int(cfg["max_ptc_concurrency"])
        if "ptc_strict_sandbox" in cfg:
            strict_sandbox = bool(cfg["ptc_strict_sandbox"])

        return {
            "enabled": enabled,
            "max_calls": max(1, max_calls),
            "max_concurrency": max(1, max_concurrency),
            "strict_sandbox": strict_sandbox,
        }

    def _syntax_check_error(
        self, params: Params, script_path: str | None, is_file_mode: bool
    ) -> ToolError | None:
        """Fail-fast compile pre-check of the script source.

        Compiles the source (inline ``params.code`` or the file-mode script
        content) before any subprocess spawn, catching ``SyntaxError`` and
        ``ValueError`` (e.g. null bytes) with line/column info.  Gated by the
        ``python.check_syntax`` config (default True).  Never runs for a pure
        interactive REPL (no initial code) and is never called from
        ``_continue_session``.

        Returns a ``ToolError`` when the source is not valid Python, else None.
        """
        cfg = self._python_config()
        if not cfg.get("check_syntax", True):
            return None
        if script_path is None:
            # Pure interactive REPL with no initial code.
            return None
        if is_file_mode:
            try:
                source = read_text_auto_encoding(script_path)
            except (OSError, UnicodeError) as e:
                return ToolError(
                    output="",
                    message=f"Failed to read script for syntax check: {e}",
                    brief="Syntax check failed",
                )
        else:
            source = params.code
        try:
            compile(source, "<inline>" if not is_file_mode else script_path, "exec")
        except (SyntaxError, ValueError) as e:
            location = ""
            lineno = getattr(e, "lineno", None)
            offset = getattr(e, "offset", None)
            if lineno is not None:
                location = f" (line {lineno}"
                if offset is not None:
                    location += f", column {offset}"
                location += ")"
            return ToolError(
                output="",
                message=f"Syntax error detected before execution: {e}{location}",
                brief="Syntax error",
            )
        return None



    def _resolve_script_source(self, params: Params) -> tuple[str | None, bool]:
        """Resolve the script source from params.

        Priority:
          1. ``params.code`` ending with ``.py`` and existing file — file path mode.
          2. ``params.code`` non-empty — inline code, written to a temp file.
          3. None / empty — returns (None, False)

        Returns ``(script_path, is_file_mode)`` where ``is_file_mode`` is True
        when the source is an existing file (not inline code).
        """
        if not params.code:
            return None, False

        # Priority 1: code ending with .py and existing file → file path mode
        code_path = Path(params.code)
        if params.code.endswith('.py') and code_path.is_file():
            return params.code, True

        # Priority 2: inline code — write to the shared temp folder (not the
        # session folder) so generated scripts don't accumulate in session
        # state.  The returned path is absolute (subprocess-ready); display it
        # via ``_display_temp_path`` so messages show the short relative form.
        script_path = _create_script_file(params.code, ext='.py')
        return script_path, False

    async def __call__(self, params: Params) -> ToolReturnValue:
        try:
            return await self._call_impl(params)
        finally:
            # Python code can mutate the workspace arbitrarily; advance the
            # workspace epoch so workspace-level dedup entries stay fresh.
            with contextlib.suppress(Exception):
                bump_session_epoch(getattr(self, "_session", None), "workspace")

    async def _call_impl(self, params: Params) -> ToolReturnValue:
        # Early dispatch: continue an existing session
        if params.task_id is not None:
            return await self._continue_session(params)

        async with self._semaphore:
            if params.mode == "ptc":
                return await self._execute_ptc(params)
            if params.mode == "interactive":
                return await self._start_interactive(params)
            elif params.mode == "send":
                # Execute in background mode
                return await self._execute_code(params, background=True)
            else:
                return await self._execute_code(params, background=False)

    async def _execute_ptc(self, params: Params) -> ToolReturnValue:
        """Execute a Python script in Programmatic Tool Calling (PTC) mode."""
        if self._toolset is None:
            return ToolError(
                output="",
                message=(
                    "Programmatic Tool Calling (mode='ptc') is unavailable because no "
                    "host KimiToolset is attached to the python tool."
                ),
                brief="PTC unavailable",
            )

        ptc_cfg = self._ptc_config()
        if not ptc_cfg["enabled"]:
            return ToolError(
                output="",
                message=(
                    "Programmatic Tool Calling (mode='ptc') is disabled by configuration "
                    "(`ptc_enabled=False`)."
                ),
                brief="PTC disabled",
            )
        if params.output_path:
            return ToolError(
                output="",
                message=(
                    "`output_path` is not supported in mode='ptc'; print a summary or "
                    "write via `tools.write(...)`."
                ),
                brief="Unsupported param",
            )
        if params.wait_for_pattern is not None:
            return ToolError(
                output="",
                message="`wait_for_pattern` is not supported in mode='ptc'.",
                brief="Unsupported param",
            )

        script_path, is_file_mode = self._resolve_script_source(params)
        if script_path is None:
            return ToolError(
                output="",
                message="No code or file provided for mode='ptc'.",
                brief="Missing code/file",
            )
        source_label = "File" if is_file_mode else "Script"
        display_script_path = _display_temp_path(script_path)

        syntax_error = self._syntax_check_error(params, script_path, is_file_mode)
        if syntax_error is not None:
            return syntax_error

        cfg = self._python_config()
        strict_sandbox = ptc_cfg["strict_sandbox"]
        if params.ptc_sandbox and strict_sandbox:
            from kimi_cli.tools.py.ptc_runtime import check_ptc_sandbox_ast

            source_text = (
                read_text_auto_encoding(script_path) if is_file_mode else params.code
            )
            ast_err = check_ptc_sandbox_ast(source_text)
            if ast_err is not None:
                return ToolError(
                    output="",
                    message=ast_err,
                    brief="PTC sandbox check failed",
                )

        from kimi_cli.soul.toolset import current_tool_call
        from kimi_cli.tools.background.utils import remove_task_id
        from kimi_cli.tools.py.ptc_bridge import PTCBridgeServer
        from kimi_cli.tools.py.ptc_runtime import build_ptc_launcher_source

        parent_call = current_tool_call.get()
        parent_call_id = parent_call.id if parent_call is not None else "ptc"
        bridge = PTCBridgeServer(
            self._toolset,
            parent_call_id=parent_call_id,
            allowlist=params.ptc_tools,
            max_calls=ptc_cfg["max_calls"],
            max_concurrency=ptc_cfg["max_concurrency"],
            per_call_timeout=float(params.timeout),
        )
        launcher_path = _create_script_file(
            build_ptc_launcher_source(
                script_path, rpc_timeout=max(30.0, float(params.timeout) + 15.0)
            ),
            ext=".py",
        )
        temp_cwd_ctx: tempfile.TemporaryDirectory[str] | None = (
            tempfile.TemporaryDirectory(prefix="kimix_ptc_") if params.ptc_sandbox else None
        )
        process_task: ProcessTask | None = None
        task_id: str | None = None
        try:
            port = await bridge.start()
            python_exe = self._resolve_python(params)
            scrub_on = True if params.ptc_sandbox else (
                bool(cfg.get("scrub_env", True)) and not bool(cfg.get("env_passthrough", False))
            )
            redact_on = bool(cfg.get("redact_secrets", True))
            ptc_work_dir = None if params.ptc_sandbox else self._workspace_dir()
            base_env = self._build_env(
                python_exe,
                scrub_env=scrub_on,
                work_dir=ptc_work_dir,
                force_utf8_io=bool(
                    cfg.get("force_utf8_io", sys.platform == "win32")
                ),
            )
            if base_env is not None:
                child_env = dict(base_env)
            elif scrub_on:
                from kimi_cli.tools.security import scrub_child_env

                child_env = scrub_child_env(dict(os.environ))
            else:
                child_env = dict(os.environ)
            child_env["KIMIX_PTC_PORT"] = str(port)
            child_env["KIMIX_PTC_TOKEN"] = bridge.token
            child_cwd = temp_cwd_ctx.name if temp_cwd_ctx is not None else (
                str(ptc_work_dir) if ptc_work_dir is not None and ptc_work_dir.is_dir() else None
            )

            process_task = ProcessTask(
                python_exe,
                [launcher_path],
                cwd=child_cwd,
                env=child_env,
                  # ProcessTask starts from os.environ.copy() and update() cannot
                  # delete keys, so scrub the base too; child_env re-adds only the
                  # scrubbed snapshot plus KIMIX_PTC_PORT/TOKEN.
                  scrub_env=scrub_on,
                redact=redact_on,
            )
            task_id = await process_task.start(self._session, "python_ptc")
            try:
                _completed, waited_seconds, _inactivity_timed_out = (
                    await process_task.wait_with_monitor(params.timeout)
                )
            except asyncio.CancelledError:
                await process_task.stop()
                remove_task_id(self._session, task_id)
                raise

            if await process_task.thread_is_alive():
                await process_task.stop()
                remove_task_id(self._session, task_id)
                partial = await process_task.stream.pop_output() if process_task.stream else ""
                partial = await _maybe_export_output_async(partial, source=self._runtime or self._session)
                return ToolError(
                    output=partial,
                    message=(
                        f"PTC execution timed out after {params.timeout}s "
                        f"({bridge.call_count} host tool call(s) executed)."
                    ),
                    brief="PTC timeout",
                )

            remove_task_id(self._session, task_id)
            output = await process_task.stream.pop_output() if process_task.stream else ""
            stream = process_task.stream
            success = await stream.success() if stream else False
            real_exit_code = stream.exit_code if stream else None
            spent_seconds = _subprocess_elapsed(stream, None, waited_seconds)

            processed, output_path, output_truncated, original_path = await self._process_output(
                params, output
            )
            block = _build_session_output_block(
                task_id=task_id,
                status="completed",
                output=processed,
                exit_code=real_exit_code,
                wait_matched=None,
                elapsed_seconds=spent_seconds,
                output_path=output_path,
                output_truncated=output_truncated,
                original_path=original_path,
            )
            summary_note = (
                f"PTC {source_label.lower()}: `{display_script_path}` "
                f"({bridge.call_count} host tool call(s))"
            )
            if not success:
                return ToolError(
                    output=block,
                    message=_append_elapsed(
                        f"PTC execution failed ({bridge.call_count} host tool call(s))",
                        spent_seconds,
                    ),
                    brief="PTC execution error",
                )
            return ToolOk(
                output=block,
                message=_append_elapsed(summary_note, spent_seconds),
                brief=f"PTC completed ({bridge.call_count} tool calls)",
            )
        finally:
            await bridge.stop()
            with contextlib.suppress(OSError):
                Path(launcher_path).unlink(missing_ok=True)
            if temp_cwd_ctx is not None:
                with contextlib.suppress(Exception):
                    temp_cwd_ctx.cleanup()

    async def _start_interactive(self, params: Params) -> ToolReturnValue:
        """Start an interactive Python session."""
        # Determine script path from `code` (auto-detect .py file or inline code)
        script_path, is_file_mode = self._resolve_script_source(params)
        source_label = "File" if is_file_mode else "Script"
        display_script_path = _display_temp_path(script_path) if script_path else ""

        # Fail-fast syntax pre-check before spawning (config-gated).
        syntax_error = self._syntax_check_error(params, script_path, is_file_mode)
        if syntax_error is not None:
            return syntax_error

        if script_path is not None:  # noqa: SIM108 -- the else branch carries an explanatory comment
            args = ["-i", script_path]
        else:
            # Pure interactive REPL (no initial code)
            args = ["-i"]

        pattern = self._compile_pattern(params.wait_for_pattern)
        if isinstance(pattern, ToolError):
            return pattern

        python_exe = self._resolve_python(params)
        cfg = self._python_config()
        scrub_on = bool(cfg.get("scrub_env", True)) and not bool(cfg.get("env_passthrough", False))
        redact_on = bool(cfg.get("redact_secrets", True))
        work_dir = self._workspace_dir()
        process_task = ProcessTask(
            python_exe,
            args,
            cwd=str(work_dir) if work_dir.is_dir() else None,
            env=self._build_env(
                python_exe,
                scrub_env=scrub_on,
                work_dir=work_dir,
                force_utf8_io=bool(
                    cfg.get("force_utf8_io", sys.platform == "win32")
                ),
            ),
            scrub_env=scrub_on,
            redact=redact_on,
            append_newline=True,
        )
        task_id = await process_task.start(self._session, "python")
        if process_task.stream is not None:
            process_task.stream.format_output = functools.partial(
                self._format_background_output,
                params,
                source_label,
                display_script_path,
                python_exe,
            )

        if params.wait_for_pattern is not None and process_task.stream is not None:
            from kimi_cli.tools.background.utils import DEFAULT_INACTIVITY_TIMEOUT
            inactivity_timeout = min(DEFAULT_INACTIVITY_TIMEOUT, float(params.timeout))
            output, matched, elapsed = await process_task.stream.wait_for_output(
                timeout=params.timeout, pattern=pattern,
                inactivity_timeout=inactivity_timeout,
            )
            alive = await process_task.thread_is_alive()
            status = "running" if alive else "completed"
            return await self._format_session_result(
                task_id, process_task.stream, params, output, status,
                wait_matched=matched, elapsed_seconds=elapsed,
                message=(
                    f"Interactive Python started. task_id: `{task_id}`. "
                    "Send 'exit()' to close the session."
                    + self._module_not_found_hint(output, python_exe, work_dir=work_dir)
                ),
                brief="Interactive Python started",
            )

        return ToolOk(
            output="",
            message=(
                f"Interactive Python started. task_id: `{task_id}`. "
                "Send 'exit()' to close the session."
            ),
            brief="Interactive Python started",
        )

    async def _execute_code(self, params: Params, background: bool = False) -> ToolReturnValue:
        """Execute Python code (non-interactive, one-shot).

        Args:
            params: Tool parameters.
            background: If True, start the process and return immediately with task_id.
        """
        # Resolve script source: `file` param takes priority
        script_path, is_file_mode = self._resolve_script_source(params)
        display_script_path = _display_temp_path(script_path) if script_path else ""

        # Fail-fast syntax pre-check before any subprocess spawn (config-gated).
        syntax_error = self._syntax_check_error(params, script_path, is_file_mode)
        if syntax_error is not None:
            return syntax_error

        if is_file_mode:
            source_label = "File"
        elif script_path is not None:
            source_label = "Script"
        else:
            return ToolError(
                output="",
                message="No code or file provided.",
                brief="Missing code/file",
            )

        # Compile/validate the pattern BEFORE spawning: an invalid regex
        # returns a ToolError and the process is never started (mirrors the
        # bash tool's ``_execute_background``).
        pattern = self._compile_pattern(params.wait_for_pattern)
        if isinstance(pattern, ToolError):
            return pattern

        python_exe = self._resolve_python(params)
        args = [script_path]

        cfg = self._python_config()
        scrub_on = bool(cfg.get("scrub_env", True)) and not bool(cfg.get("env_passthrough", False))
        redact_on = bool(cfg.get("redact_secrets", True))
        work_dir = self._workspace_dir()
        process_task = ProcessTask(
            python_exe,
            args,
            cwd=str(work_dir) if work_dir.is_dir() else None,
            env=self._build_env(
                python_exe,
                scrub_env=scrub_on,
                work_dir=work_dir,
                force_utf8_io=bool(
                    cfg.get("force_utf8_io", sys.platform == "win32")
                ),
            ),
            scrub_env=scrub_on,
            redact=redact_on,
        )
        task_id = await process_task.start(self._session, "python")
        if process_task.stream is not None:
            process_task.stream.format_output = functools.partial(
                self._format_background_output,
                params,
                source_label,
                display_script_path,
                python_exe,
            )

        if background:
            if params.wait_for_pattern is not None and process_task.stream is not None:
                # The user explicitly asked to block: poll the task's output
                # until the pattern appears, the task settles, or the timeout
                # expires, then return the output collected so far (mirrors
                # the bash tool's background-wait behavior).  Without a
                # pattern the immediate fire-and-forget return is preserved.
                from kimi_cli.tools.background.utils import DEFAULT_INACTIVITY_TIMEOUT
                inactivity_timeout = min(DEFAULT_INACTIVITY_TIMEOUT, float(params.timeout))
                output, wait_matched, elapsed_seconds = await process_task.stream.wait_for_output(
                    timeout=params.timeout, pattern=pattern,
                    inactivity_timeout=inactivity_timeout,
                )
                alive = await process_task.thread_is_alive()
                status = "running" if alive else "completed"
                return await self._format_session_result(
                    task_id, process_task.stream, params, output, status,
                    wait_matched=wait_matched, elapsed_seconds=elapsed_seconds,
                    message=(
                        f"{source_label} saved to `{display_script_path}`. "
                        f"Running in background. task_id: `{task_id}`. "
                        f"Status: {status}."
                    ),
                    brief="Background task started",
                )
            return ToolOk(
                output=f"{source_label} saved to `{display_script_path}`. Running in background. task_id: `{task_id}`. Use `job_output`.",
                brief="Background task started"
            )

        wait_matched: bool | None = None
        elapsed_seconds: float | None = None
        # Seconds actually waited by the plain (no-pattern) monitor; used as a
        # fallback "spent time" when the stream has not recorded the runtime.
        waited_seconds: float | None = None
        try:
            if params.wait_for_pattern is not None and process_task.stream is not None:
                from kimi_cli.tools.background.utils import DEFAULT_INACTIVITY_TIMEOUT
                inactivity_timeout = min(DEFAULT_INACTIVITY_TIMEOUT, float(params.timeout))
                output, wait_matched, elapsed_seconds = await process_task.stream.wait_for_output(
                    timeout=params.timeout, pattern=pattern,
                    inactivity_timeout=inactivity_timeout,
                )
                if await process_task.thread_is_alive():
                    return await self._format_session_result(
                        task_id, process_task.stream, params, output, "running",
                        wait_matched=wait_matched, elapsed_seconds=elapsed_seconds,
                        message="Pattern matched; still running.",
                        brief="Pattern matched",
                    )
            else:
                # Wait for completion with timeout (allow a small buffer for cleanup)
                _completed, waited_seconds, _inactivity_timed_out = (
                    await process_task.wait_with_monitor(params.timeout)
                )
        except asyncio.CancelledError:
            await process_task.stop()
            from kimi_cli.tools.background.utils import remove_task_id
            remove_task_id(self._session, task_id)
            output = await process_task.stream.get_output() if process_task.stream else ""
            output = await _maybe_export_output_async(output, source=self._runtime or self._session)
            return ToolError(
                output=output,
                message="Cancelled.",
                brief="Execution cancelled",
            )

        if await process_task.thread_is_alive():
            output = await process_task.stream.pop_output() if process_task.stream else ""
            output = await _maybe_export_output_async(output, source=self._runtime or self._session)
            return ToolError(
                output=output,
                message=f"{source_label} saved to `{display_script_path}`. Running in background. task_id: `{task_id}`. Use `job_output`.",
                brief="Timeout"
            )

        # Clean up foreground task registration
        from kimi_cli.tools.background.utils import remove_task_id
        remove_task_id(self._session, task_id)

        # Get output
        output = await process_task.stream.pop_output() if process_task.stream else ""
        stream = process_task.stream
        success = await stream.success() if stream else False
        real_exit_code = stream.exit_code if stream else None
        # Real sub-process "spent time": the runtime recorded when the child
        # exited, falling back to the measured wait for either monitor path.
        spent_seconds = _subprocess_elapsed(stream, elapsed_seconds, waited_seconds)

        # Handle output_path parameter if provided
        if params.output_path:
            await locked_atomic_write_text(
                params.output_path,
                output,
                encoding="utf-8",
                errors="replace",
            )
            display_path = params.output_path.replace("\\", "/")
            output = f'output exported to: {display_path}'
            # Use plain output for legacy output_path — skip structured block
            if not success:
                return ToolError(
                    output=output,
                    message=_append_elapsed(
                        f"Python execution failed (interpreter: {python_exe})"
                        + self._module_not_found_hint(output, python_exe, work_dir=work_dir),
                        spent_seconds,
                    ),
                    brief="Python execution error"
                )
            success_message = f"{source_label}: `{display_script_path}`"
            return ToolOk(
                output=f"{success_message}\n\n{output}",
                message=_append_elapsed(success_message, spent_seconds),
                brief=f"Python executed: {display_script_path}",
            )

        # Process output through token filter and summarization
        processed, output_path, output_truncated, original_path = await self._process_output(
            params, output
        )
        block = _build_session_output_block(
            task_id=task_id,
            status="completed",
            output=processed,
            exit_code=real_exit_code,
            wait_matched=wait_matched,
            elapsed_seconds=spent_seconds,
            output_path=output_path,
            output_truncated=output_truncated,
            original_path=original_path,
        )

        suffix = _original_saved_message(original_path)
        if not success:
            msg = (
                f"{source_label}: `{display_script_path}` failed "
                f"(interpreter: {python_exe})"
                + self._module_not_found_hint(output, python_exe, work_dir=work_dir)
            )
            if suffix:
                msg = f"{msg} {suffix}"
            return ToolError(
                output=block,
                message=_append_elapsed(msg, spent_seconds),
                brief="Python execution error"
            )

        if suffix:
            success_message = (
                f"{source_label}: `{display_script_path}` {suffix}"
            )
            message = _append_elapsed(success_message, spent_seconds)
        else:
            message = ""
        return ToolOk(
            output=block,
            message=message,
            brief=f"Python {'file' if is_file_mode else 'code'} executed"
        )

    def _compile_pattern(self, wait_for_pattern: str | None) -> re.Pattern[str] | ToolError:
        """Compile a regex pattern, returning ToolError on invalid input."""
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

    async def _continue_session(self, params: Params) -> ToolReturnValue:
        """Send input to an existing Python session and optionally wait for output."""
        from kimi_cli.tools.background.utils import get_all_tasks

        tasks = get_all_tasks(self._session)
        task_id = params.task_id.strip() if params.task_id else ""
        stream = tasks.get(task_id)
        if stream is None:
            started = [tid for tid, s in tasks.items() if await s.is_started()]
            if not started:
                return ToolError(
                    output="",
                    message=f"Task '{params.task_id}' not found. No running tasks.",
                    brief="Task not found",
                )
            return ToolError(
                output="",
                message=(
                    f"Task '{params.task_id}' not found. "
                    f"Available tasks: [{', '.join(started)}]"
                ),
                brief=f"Task '{params.task_id}' not found",
            )

        pattern = self._compile_pattern(params.wait_for_pattern)
        if isinstance(pattern, ToolError):
            return pattern

        # Discard prior output so we only report new output produced after this input.
        await stream.pop_output()

        input_text = params.code
        if not input_text.endswith("\n"):
            input_text += "\n"
        if not await stream.input(input_text):
            return ToolError(
                output="",
                message=f"Failed to send input to task '{task_id}'",
                brief="Send input failed",
            )

        from kimi_cli.tools.background.utils import DEFAULT_INACTIVITY_TIMEOUT
        inactivity_timeout = min(DEFAULT_INACTIVITY_TIMEOUT, float(params.timeout))
        output, matched, elapsed = await stream.wait_for_output(
            timeout=params.timeout, pattern=pattern,
            inactivity_timeout=inactivity_timeout,
        )
        alive = await stream.thread_is_alive()
        status = "running" if alive else "completed"
        return await self._format_session_result(
            task_id, stream, params, output, status,
            wait_matched=matched, elapsed_seconds=elapsed,
            message=(
                f"Sent to `{task_id}`. Status: {status}."
                + self._module_not_found_hint(
                    output, self._resolve_python(params), work_dir=self._workspace_dir()
                )
            ),
            brief="Data sent and output retrieved",
        )

    async def _process_output(
        self, params: Params, output: str, source_label: str = "Script"
    ) -> tuple[str, str | None, bool, str | None]:
        """Summarize/export long output. Returns (display_output, path, truncated, original_path)."""
        # When rtk itself folded the output, preserve the full stream so the
        # model can page through the unfiltered results.  This is done before
        # the local token filter so the raw rtk stream is captured even when
        # dedup/max_lines are disabled.
        # Dedup is always enabled (the ``deduplicate_output`` param was
        # removed).  The rtk full-stream save applies whenever markers are
        # present and max_lines is unset, because the Python tool never
        # rewrites commands itself and the local filter may leave the
        # rtk-folded stream unchanged.
        rtk_original_path: str | None = None
        rtk_truncated = False
        if output and params.max_lines is None:
            rtk_original_path, rtk_truncated = await _maybe_export_rtk_original_async(output)
        # Run token filter pipeline (dedup, truncate).
        # Python tool doesn't rewrite commands with RTK binary, so rtk_rewritten=False.
        output, original_path, filter_truncated = await _token_filter_output(
            output,
            token_kill=bool(self._python_config().get("dedup_output", False)),
            max_lines=params.max_lines,
            rtk_rewritten=False,
        )
        if original_path is None:
            original_path = rtk_original_path
        output_truncated = filter_truncated or rtk_truncated
        if len(output) > resolve_shell_output_limit(65536, self._runtime or self._session, max_factor=8.0):
            if self._python_config().get("summarize_long_output", True):
                # Use the source (file path or inline code) as context for summarization
                source_context = params.code
                # Preserve the full stream before replacing it with a summary:
                # the token filter may have left the output unchanged, so no
                # original has been saved yet and the summary would destroy it.
                original_path = await _save_original_output_async(output, original_path)
                output = await _summarize_long_output_async(self._session, source_context, output)
                output_truncated = True
            else:
                # Summarization disabled by config: still export, but don't
                # burn an LLM call on the (already token-filtered) output.
                output_truncated = True
        output = await _maybe_export_output_async(output, source=self._runtime or self._session)
        output_path = _extract_export_path(output)
        return output, output_path, output_truncated, original_path

    async def _format_session_result(
        self,
        task_id: str,
        stream: BackgroundStream | None,
        params: Params,
        output: str,
        status: str,
        *,
        wait_matched: bool | None,
        elapsed_seconds: float | None,
        message: str,
        brief: str,
    ) -> ToolReturnValue:
        """Build a ToolOk response with a structured output block."""
        processed, output_path, output_truncated, original_path = await self._process_output(
            params, output
        )
        if status != "completed":
            real_exit_code = None
        else:
            real_exit_code = stream.exit_code if stream else None
            if real_exit_code is None:
                real_exit_code = 0 if await stream.success() else None
        block = _build_session_output_block(
            task_id=task_id,
            status=status,
            output=processed,
            exit_code=real_exit_code,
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
        if status == "completed":
            # Only a finished sub-process has a meaningful "spent time"; a
            # still-running task would report the wait time instead.
            message = _append_elapsed(
                message, _subprocess_elapsed(stream, elapsed_seconds)
            )
        return ToolOk(output=block, message=message, brief=brief)

    async def _format_background_output(
        self,
        params: Params,
        source_label: str,
        display_script_path: str,
        python_exe: str,
        output: str,
        success: bool,
        exit_code: int | None,
        elapsed_seconds: float | None,
        wait_matched: bool | None,
    ) -> tuple[str, str, str | None, str | None, bool]:
        """Format the output of a background/python task for ``job_output``.

        Mirrors the foreground completion path so that messages about saved
        original output are inherited when a task is retrieved via
        ``job_output``.

        Returns ``(processed_output, message, original_path, output_path,
        output_truncated)``.
        """
        processed, output_path, output_truncated, original_path = await self._process_output(
            params, output
        )
        suffix = _original_saved_message(original_path)
        if not success:
            msg = (
                f"{source_label}: `{display_script_path}` failed "
                f"(interpreter: {python_exe})"
                + self._module_not_found_hint(
                    output, python_exe, work_dir=self._workspace_dir()
                )
            )
            if suffix:
                msg = f"{msg} {suffix}"
        else:
            msg = f"{source_label}: `{display_script_path}`"
            if suffix:
                msg = f"{msg} {suffix}"
        return processed, msg, original_path, output_path, output_truncated


# Module-scope imports so ``typing.get_type_hints`` can resolve the injected
# ``Runtime`` / ``KimiToolset`` annotations on ``Python.__init__``.
from kimi_cli.soul.agent import Runtime  # noqa: E402,F811
from kimi_cli.soul.toolset import KimiToolset  # noqa: E402,F811
