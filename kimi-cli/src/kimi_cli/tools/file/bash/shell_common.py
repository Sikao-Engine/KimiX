"""Shared one-shot shell-execution helpers for the Bash/Powershell tool family.

The Bash tool and the Powershell tool both need to turn a raw command string
into an ``(argv, env)`` pair ready for ``asyncio.create_subprocess_exec``:

* bash: ``_prepare_bash_cmd`` (Windows backslash-path normalization) +
  ``fix_bash_command`` (native-command fallbacks) + ``_with_msystem_neutralized``
  (Git Bash MSYSTEM) run via ``bash [-l] -c`` with ``_bash_subprocess_env``;
* powershell: ``fix_pwsh_command`` (quote-aware validation/repair) +
  ``pwsh_transform`` (PS7 -> PS5.1 downgrade) + ``_PWSH_CONSOLE_INIT`` + the
  try/catch exit-code wrapper and the ``-NoP -NonI -Exec Bypass -NoL`` flags.

This module is the single home for that one-shot machinery.  ``bash_tool`` /
``pwsh_tool`` are imported lazily inside the functions so this module stays
import-safe at any point of the app boot and can be imported from anywhere
  (no import cycle); only the pure fixer modules are imported at top.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

import regex as re
from kosong.tooling import ToolError, ToolOk, ToolReturnValue

from kimi_cli.tools.file.bash import bash_fix, process_pwsh, pwsh_fix
from kimi_cli.utils.environment import (
    is_windows_apps_stub,
    resolve_effective_shell_preference,
    where_exe,
)

__all__ = [
    "MAX_SHELL_RESULT_BYTES",
    "PWSH_ONESHOT_FLAGS",
    "PWSH_WRAP_PRE",
    "inspect_bash_command",
    "prepare_bash_command",
    "bash_argv",
    "bash_file_argv",
    "wrap_pwsh_command",
    "wrap_kx_command",
    "find_powershell_fallback",
    "pwsh_executable",
    "pwsh_argv",
    "pwsh_file_argv",
    "resolve_effective_shell_preference",
    "resolve_tool_workdir",
    "clean_shell_output",
    "cap_shell_output_async",
    "format_shell_foreground_completion",
    "build_shell_timeout_background_result",
    "read_stream_output_async",
]

#: Hard UTF-8 byte budget for a single foreground shell tool return.
MAX_SHELL_RESULT_BYTES = 50 * 1024

# Flags shared by every one-shot PowerShell invocation (pwsh 7 and the
# Windows PowerShell 5.1 fallback alike).
PWSH_ONESHOT_FLAGS = ("-NoP", "-NonI", "-Exec", "Bypass", "-NoL")


def _bash_tool() -> Any:
    """Return the Bash tool module (lazy: import-cycle-safe)."""
    from kimi_cli.tools.file.bash import bash_tool

    return bash_tool


def _pwsh_tool() -> Any:
    """Return the Powershell tool module (lazy: import-cycle-safe)."""
    from kimi_cli.tools.file.bash import pwsh_tool

    return pwsh_tool


# ── Bash ─────────────────────────────────────────────────────────────────────

def inspect_bash_command(command: str) -> bash_fix.BashFix:
    """Normalize a raw command and return the full :class:`BashFix` result.

    Same pipeline as :func:`prepare_bash_command` (backslash normalization +
    native-command fallbacks) but keeps the diagnostics — replacements,
    path changes, and ``unsupported`` command names with their reasons — so
    callers can surface them (the Bash tool turns ``unsupported`` into an
    error message instead of executing a guaranteed "command not found").
    """
    # ``bash_fix.fix_bash_command`` is the single interception point for the
    # whole pipeline (this function is the only caller), so tests patch that
    # name to observe/assert fixer usage.
    return bash_fix.fix_bash_command(_bash_tool()._prepare_bash_cmd(command))


def prepare_bash_command(command: str) -> str:
    """Normalize a raw command for ``bash -c`` on Windows Git Bash.

    Converts unquoted Windows backslash paths to forward slashes
    (``_prepare_bash_cmd``) and adds native-command fallbacks
    (``fix_bash_command``) — the exact pipeline the Bash tool applies to a
    one-shot command before policy checks / RTK rewriting.
    """
    return inspect_bash_command(command).command


def _prepend_inherited_path(command: str, bash_path: str, env: dict[str, str]) -> str:
    """Preserve the caller's PATH across a Git Bash login profile.

    ``bash -l`` sources ``/etc/profile``, which rewrites ``PATH`` from
    ``ORIGINAL_PATH`` and places ``/mingw64/bin:/usr/bin`` ahead of any
    caller-prepended directories.  When running Git Bash in login mode we hand
    the inherited Windows PATH through ``KIMIX_INHERITED_PATH`` and prepend its
    POSIX form (via ``cygpath -up``) so caller toolchains stay first on PATH.
    """
    inherited = env.get("PATH", "")
    if not inherited:
        return command
    from kimi_cli.tools.file.bash import bash_tool as _bt

    if sys.platform != "win32" or not _bt._is_git_bash_install(bash_path):
        return command
    env.setdefault("KIMIX_INHERITED_PATH", inherited)
    prefix = (
        'if [ -n "${KIMIX_INHERITED_PATH:-}" ]; then '
        'export PATH="$(cygpath -up "$KIMIX_INHERITED_PATH"):$PATH"; fi; '
    )
    return prefix + command


def bash_argv(command: str, *, login: bool = False) -> tuple[list[str], dict[str, str]]:
    """Return ``(argv, env)`` executing the *already prepared* *command* via bash.

    ``login`` selects ``bash -l -c`` (login shell; optional) vs ``bash -c``
    (the default — non-login so ``/etc/profile`` cannot clobber a
    caller-prepended PATH).  The command is MSYSTEM-neutralized on Git Bash
    and run with the shared bash subprocess environment.
    """
    tool = _bash_tool()
    bash_path = tool.find_bash() or "bash"
    env = tool._bash_subprocess_env(
        disable_path_conversion=tool._msys_path_conversion_disabled(command)
    )
    neutralized = tool._with_msystem_neutralized(command, bash_path)
    if login:
        neutralized = _prepend_inherited_path(neutralized, bash_path, env)
        args = [bash_path, "-l", "-c", neutralized]
    else:
        args = [bash_path, "-c", neutralized]
    return args, env


def bash_file_argv(script_path: str, *, login: bool = False) -> tuple[list[str], dict[str, str]]:
    """Return ``(argv, env)`` executing a ``.sh`` script file via bash.

    Defaults to a non-login shell (``bash <script>``) so the login profile
    cannot overwrite a caller-prepended PATH.
    """
    tool = _bash_tool()
    bash_path = tool.find_bash() or "bash"
    args = [bash_path, "-l", script_path] if login else [bash_path, script_path]
    # Decide path conversion from the script content when it is readable;
    # an unreadable/unknown script keeps the conservative opt-out.
    disable = True
    try:
        from pathlib import Path

        script = Path(script_path)
        if script.is_file():
            disable = tool._msys_path_conversion_disabled(
                script.read_text(encoding="utf-8", errors="replace")
            )
    except OSError:
        disable = True
    return args, tool._bash_subprocess_env(disable_path_conversion=disable)


# ── PowerShell ───────────────────────────────────────────────────────────────

PWSH_WRAP_PRE = (
    "$ProgressPreference='SilentlyContinue';"
    "$OutputEncoding=[System.Text.UTF8Encoding]::new($false);"
    "try{[Console]::TreatControlCAsInput=$true}catch{};"
)
_PWSH_WRAP_CATCH = "}catch{[Console]::Error.WriteLine($_.Exception.Message);exit 1};"
_PWSH_WRAP_POST = "if(-not $?){if($LASTEXITCODE){exit $LASTEXITCODE};exit 1};exit 0"


def wrap_pwsh_command(fixed_cmd: str) -> str:
    """Wrap an already ``fix_pwsh_command``-repaired command with ``WRAP_KX``.

    Single-line wrapper:

    * Sets ``$ProgressPreference='SilentlyContinue'`` and ``$OutputEncoding``
      (UTF-8 without BOM for strings piped *into* native child stdin) — it
      deliberately does NOT override ``[Console]::OutputEncoding`` so CP936/GBK
      native Windows programs' bytes still pass through unmangled.
    * Catches terminating errors and writes only ``$_.Exception.Message`` to
      stderr via ``[Console]::Error.WriteLine`` (no multi-line ``Line |`` frame,
      no ``Exception: `` / ``Write-Error: `` wrapper prefix).
    * Checks ``$?`` for non-terminating failures and ends with ``exit 0`` when
      the last command succeeded so a stale ``$LASTEXITCODE`` from an earlier
      failed native command cannot leak into the process exit code.
    """
    return PWSH_WRAP_PRE + "try{" + fixed_cmd + _PWSH_WRAP_CATCH + _PWSH_WRAP_POST


wrap_kx_command = wrap_pwsh_command


def find_powershell_fallback() -> str | None:
    """Return the Windows PowerShell 5.1 executable path, or ``None``.

    Resolution order on Windows — ``where.exe`` first, then the other logics:
    the canonical ``where.exe powershell`` lookup (WindowsApps Store stubs
    excluded), then ``shutil.which``.  On POSIX only ``shutil.which`` runs.

    Unlike :func:`pwsh_executable` (which falls back to the bare name
    ``"powershell"`` so an argv can always be built), this returns ``None``
    when no PowerShell executable exists, so callers can decide to skip
    (e.g. the Powershell tool raising ``SkipThisTool``).
    """
    if sys.platform == "win32":
        for candidate in where_exe("powershell"):
            if not is_windows_apps_stub(candidate):
                return candidate
    return shutil.which("powershell.exe") or shutil.which("powershell")


def pwsh_executable() -> str:
    """Return the PowerShell executable to use (pwsh 7 or the PS 5.1 fallback)."""
    pwsh = _pwsh_tool().find_pwsh()
    if pwsh is not None:
        return pwsh
    return shutil.which("powershell.exe") or shutil.which("powershell") or "powershell"


def pwsh_argv(command: str) -> tuple[list[str], str] | None:
    """Return ``(argv, not_found_hint)`` executing *command* via PowerShell.

    Repairs the command with ``fix_pwsh_command`` (``None`` when the command
    cannot be repaired), downgrades PS7 syntax to PS5.1 when no PowerShell 7
    executable is available, wraps it with :func:`wrap_pwsh_command` and builds
    the one-shot argv.
    """
    fix = pwsh_fix.fix_pwsh_command(command)
    if fix is None:
        return None
    inner = fix.command
    pwsh_tool_mod = _pwsh_tool()
    pwsh = pwsh_tool_mod.find_pwsh()
    if pwsh is not None:
        executable = pwsh
    else:
        # PowerShell 7 not available: downgrade PS7 syntax to PS5.1.
        inner, _warnings = process_pwsh.pwsh_transform(inner)
        executable = shutil.which("powershell.exe") or shutil.which("powershell") or "powershell"
    # Single wrapper implementation: the non-terminating-error check must not
    # drift between the tool path and this argv helper.
    raw = wrap_pwsh_command(inner)
    return (
        [executable, *PWSH_ONESHOT_FLAGS, "-Command", raw],
        f"PowerShell executable not found: {executable}",
    )


def pwsh_file_argv(script_path: str) -> tuple[list[str], str]:
    """Return ``(argv, not_found_hint)`` executing a ``.ps1`` script file."""
    executable = pwsh_executable()
    return (
        [executable, *PWSH_ONESHOT_FLAGS, "-File", script_path],
        f"PowerShell executable not found: {executable}",
    )


# ── Shared workdir resolution & S-A foreground return formatting ────────────────

_MSYS_DRIVE_RE = re.compile(r"^/([A-Za-z])(?:/(.*))?$")
_EXIT_TRAILER_RE = re.compile(
    r"^\s*\[(?:Process exited with code -?\d+(?:, error at line \d+)?|Process stopped by user)\]\s*$"
)


def _session_work_dir(session: Any) -> str | None:
    if session is None:
        return None
    wd = getattr(session, "work_dir", None)
    if wd is None:
        return None
    try:
        text = str(wd)
    except Exception:
        return None
    if not text or text.startswith("<"):
        return None
    return text


def resolve_tool_workdir(
    session: Any, raw_workdir: Any
) -> tuple[str | None, ToolError | None]:
    """Resolve and validate a non-persistent per-call shell ``workdir``.

    * Omitted / ``""`` -> ``str(session.work_dir)`` (fallback ``os.getcwd()``).
    * Windows ``/c/...`` MSYS drive spellings -> ``C:/...``; ``~`` expanded.
    * Relative paths resolve against ``session.work_dir`` (never ``os.getcwd()``
      when a session work directory exists).
    * Missing or non-directory targets return a ``ToolError`` — never a silent
      fallback to another directory.
    """
    base_dir = _session_work_dir(session) or os.getcwd()
    if raw_workdir is None or raw_workdir == "":
        return base_dir, None
    text = str(raw_workdir).strip()
    if not text:
        return base_dir, None
    if sys.platform == "win32":
        match = _MSYS_DRIVE_RE.match(text)
        if match:
            text = f"{match.group(1).upper()}:/{match.group(2) or ''}"
    try:
        path = Path(os.path.expanduser(text))
        if not path.is_absolute():
            path = Path(base_dir) / path
        resolved = path.resolve()
        exists = resolved.exists()
        is_dir = resolved.is_dir() if exists else False
    except OSError:
        return None, ToolError(
            message=f"Working directory does not exist: {raw_workdir}",
            output="",
            brief="Invalid workdir",
        )
    if not exists:
        return None, ToolError(
            message=f"Working directory does not exist: {raw_workdir}",
            output="",
            brief="Invalid workdir",
        )
    if not is_dir:
        return None, ToolError(
            message=f"Working directory is not a directory: {raw_workdir}",
            output="",
            brief="Invalid workdir",
        )
    return str(resolved), None


def clean_shell_output(raw: str) -> str:
    """Return ANSI-free combined stdout/stderr without ``[stderr]``/exit trailers."""
    from kimi_cli.tools.common import filter_output

    text = filter_output(raw) if isinstance(raw, str) and raw else ""
    if "[stderr] " in text:
        text = "\n".join(
            line[len("[stderr] ") :] if line.startswith("[stderr] ") else line
            for line in text.split("\n")
        )
    lines = text.split("\n")
    while lines and _EXIT_TRAILER_RE.match(lines[-1]):
        lines.pop()
    return "\n".join(lines)


def _format_size_str(nbytes: int) -> str:
    if nbytes < 1024:
        return f"{nbytes} bytes"
    return f"{nbytes / 1024:.1f} KiB"


def _utf8_prefix(text: str, byte_budget: int) -> str:
    if byte_budget <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= byte_budget:
        return text
    return raw[:byte_budget].decode("utf-8", errors="ignore")


def _utf8_suffix(text: str, byte_budget: int) -> str:
    if byte_budget <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= byte_budget:
        return text
    return raw[-byte_budget:].decode("utf-8", errors="ignore")


def _pick_head_tail(
    text: str, body_budget: int
) -> tuple[str, str, str]:
    """Return ``(head, tail, middle_desc)`` honoring line & byte budgets."""
    lines = text.split("\n")
    total_lines = len(lines)
    max_lines_each = min(1000, max(1, (total_lines - 1) // 2))
    head_budget = max(0, body_budget // 2)
    tail_budget = max(0, body_budget - head_budget)

    h_parts: list[str] = []
    h_bytes = 0
    head_end = 0
    for i in range(min(total_lines, max_lines_each)):
        lb = len(lines[i].encode("utf-8")) + (1 if h_parts else 0)
        if h_bytes + lb > head_budget:
            break
        h_parts.append(lines[i])
        h_bytes += lb
        head_end = i + 1

    t_parts: list[str] = []
    t_bytes = 0
    tail_start = total_lines
    for i in range(total_lines - 1, head_end - 1, -1):
        lb = len(lines[i].encode("utf-8")) + (1 if t_parts else 0)
        if t_bytes + lb > tail_budget:
            break
        if total_lines - tail_start >= max_lines_each:
            break
        t_parts.append(lines[i])
        t_bytes += lb
        tail_start = i

    n_cut = tail_start - head_end
    if n_cut > 0:
        cut_lines = lines[head_end:tail_start]
        cut_bytes = sum(len(l.encode("utf-8")) for l in cut_lines) + max(0, n_cut - 1)
        cut_start = head_end + 1
        cut_end = tail_start
        desc = f"lines {cut_start}-{cut_end} of {total_lines}"
        return "\n".join(h_parts), "\n".join(reversed(t_parts)), desc + f"\x00{_format_size_str(cut_bytes)}"

    # Degenerate single-giant-line case: slice inside the line on UTF-8 boundaries.
    head = _utf8_prefix(text, head_budget)
    tail = _utf8_suffix(text, tail_budget)
    omitted = max(
        0,
        len(text.encode("utf-8"))
        - len(head.encode("utf-8"))
        - len(tail.encode("utf-8")),
    )
    desc = f"output of {total_lines} line(s)\x00{_format_size_str(omitted)}"
    return head, tail, desc


def _build_cut_note(desc_and_size: str, saved_path: str | None) -> str:
    desc, _, size_str = desc_and_size.partition("\x00")
    clause = (
        f"full output saved to {saved_path}"
        if saved_path
        else "full output could not be saved"
    )
    return f"[{desc} cut ({size_str}); {clause}]"


async def _save_full_shell_output(
    text: str,
    *,
    session: Any,
    runtime: Any,
    tool_name: str,
) -> str | None:
    sess = session if session is not None else getattr(runtime, "session", None)
    candidates: list[Path] = []
    raw_dir = getattr(sess, "dir", None)
    if raw_dir is not None:
        sdir = str(raw_dir)
        if sdir and not sdir.startswith("<"):
            candidates.append(Path(sdir) / "tool_output")
    work_dir = _session_work_dir(sess)
    if work_dir:
        candidates.append(Path(work_dir) / ".kimix_cache" / "tool_output")
    candidates.append(Path(".kimix_cache") / f"tmp_{os.getpid()}")

    def _write() -> str | None:
        for directory in candidates:
            try:
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f"{tool_name}_{uuid.uuid4().hex[:12]}.txt"
                path.write_text(text, encoding="utf-8")
                if work_dir:
                    try:
                        rel = path.resolve().relative_to(Path(work_dir).resolve())
                        return rel.as_posix()
                    except (ValueError, OSError):
                        pass
                return path.resolve().as_posix()
            except OSError:
                continue
        return None

    try:
        return await asyncio.to_thread(_write)
    except Exception:
        return None


async def cap_shell_output_async(
    text: str,
    *,
    session: Any,
    runtime: Any = None,
    tool_name: str,
    max_bytes: int = MAX_SHELL_RESULT_BYTES,
    reserve_bytes: int = 0,
) -> str:
    """Cap *text* so total UTF-8 bytes (incl. ``reserve_bytes``) stay ``<= max_bytes``."""
    if len(text.encode("utf-8")) + reserve_bytes <= max_bytes:
        return text
    saved_path = await _save_full_shell_output(
        text, session=session, runtime=runtime, tool_name=tool_name
    )
    budget = max(256, max_bytes - reserve_bytes)
    result = text
    for _ in range(10):
        head, tail, desc0 = _pick_head_tail(text, max(64, budget // 2))
        note_est = _build_cut_note(desc0, saved_path)
        body_budget = max(64, budget - len(note_est.encode("utf-8")) - 4)
        head, tail, desc = _pick_head_tail(text, body_budget)
        note = _build_cut_note(desc, saved_path)
        parts = [p for p in (head, note, tail) if p]
        result = "\n\n".join(parts)
        if len(result.encode("utf-8")) + reserve_bytes <= max_bytes:
            return result
        budget = int(budget * 0.8) - 64
        if budget < 256:
            break
    # Last-resort strict UTF-8 slice on the assembled body.
    allowed = max(0, max_bytes - reserve_bytes)
    return _utf8_prefix(result, allowed)


async def format_shell_foreground_completion(
    *,
    code: int,
    raw_output: str,
    session: Any,
    runtime: Any = None,
    tool_name: str,
    fix_warning: str = "",
    redact: bool = False,
    max_bytes: int = MAX_SHELL_RESULT_BYTES,
    match_expectation: str | None = None,
) -> ToolReturnValue:
    """Build the clean S-A completion return for a foreground ``execute`` call."""
    combined = clean_shell_output(raw_output)
    if redact and combined:
        from kimi_cli.tools.file.bash.output_enhance import redact_sensitive_output

        combined = redact_sensitive_output(combined)
    prefix = ""
    if fix_warning:
        warn_line = " ".join(str(fix_warning).split())
        if warn_line:
            prefix = f"[note] {warn_line}\n"
    body = (prefix + combined) if (prefix or combined) else ""

    ok = code == 0
    if match_expectation is not None:
        expected_code = 0 if match_expectation == "present" else 1
        ok = code == expected_code

    exit_line = f"Exit code: {code}"
    reserve = len(("\n" + exit_line).encode("utf-8")) if not ok else 0
    capped = await cap_shell_output_async(
        body,
        session=session,
        runtime=runtime,
        tool_name=tool_name,
        max_bytes=max_bytes,
        reserve_bytes=reserve,
    )

    extras: dict[str, Any] = {"exit_code": code, "self_bounded": True}
    if match_expectation is not None:
        extras["match_expectation"] = match_expectation

    if ok:
        ret = ToolOk(
            output=capped if capped else "(no output, exit code 0)",
            message="",
            brief="Command succeeded",
        )
    else:
        msg = exit_line
        if match_expectation is not None and code == 0:
            msg = (
                "Expected a match, found none"
                if match_expectation == "present"
                else "Expected no matches, found a match"
            )
        ret = ToolError(
            message=msg,
            output=capped.rstrip(),
            brief=f"Exit code {code}",
        )
    ret.extras = extras
    return ret


def build_shell_timeout_background_result(
    *,
    task_id: str,
    partial_output: str,
    fix_warning: str = "",
    max_bytes: int = MAX_SHELL_RESULT_BYTES,
) -> ToolOk:
    """Build the non-error S-A receipt for a foreground command moved to background."""
    partial = clean_shell_output(partial_output).rstrip()
    shown = partial if partial.strip() else "(no output yet)"
    header = f"Command moved to the background (job_id: {task_id}).\nOutput so far:\n"
    footer = (
        f'\nUse job_output with job_id="{task_id}" to read more '
        "(or job_output with wait=true to wait for completion)."
    )
    note_suffix = ""
    if fix_warning:
        warn_line = " ".join(str(fix_warning).split())
        if warn_line:
            note_suffix = f"\n[note] {warn_line}"
    overhead = (
        len(header.encode("utf-8"))
        + len(footer.encode("utf-8"))
        + len(note_suffix.encode("utf-8"))
        + 64
    )
    shown_budget = max(512, max_bytes - overhead)
    if len(shown.encode("utf-8")) > shown_budget:
        half = shown_budget // 2
        shown = _utf8_prefix(shown, half) + "\n...\n" + _utf8_suffix(shown, half)
    ret = ToolOk(
        output=header + shown + footer + note_suffix,
        message="",
        brief=f"Moved to background ({task_id})",
    )
    ret.extras = {
        "task_id": task_id,
        "job_id": task_id,
        "status": "running",
        "self_bounded": True,
    }
    return ret


async def read_stream_output_async(
    stream: Any, *, non_destructive: bool
) -> str:
    """Read output from a real ``BackgroundStream`` or a test mock stream."""
    if stream is None:
        return ""
    method_names = (
        ("get_output", "pop_output") if non_destructive else ("pop_output", "get_output")
    )
    for name in method_names:
        method = getattr(stream, name, None)
        if not callable(method):
            continue
        try:
            value = method()
        except Exception:
            continue
        if inspect.isawaitable(value):
            try:
                value = await value
            except Exception:
                continue
        if isinstance(value, str):
            return value
    return ""
