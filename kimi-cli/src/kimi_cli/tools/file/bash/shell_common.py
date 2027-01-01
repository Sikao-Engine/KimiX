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

import shutil
import sys
from typing import Any

from kimi_cli.tools.file.bash import bash_fix, process_pwsh, pwsh_fix
from kimi_cli.utils.environment import is_windows_apps_stub, where_exe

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

def wrap_pwsh_command(command: str) -> str:
    """Wrap *command* with the UTF-8 console init and the exit-code wrapper.

    The wrapper sets UTF-8 output encoding, treats Ctrl+C as input, turns
    terminating errors into a non-zero exit code, and preserves a native
    program's real exit code via ``exit $LASTEXITCODE``.

    ``$?`` is checked after the command because a *non-terminating* error
    (``Write-Error``, a failed ``Get-Item``, ...) does not throw: the wrapper
    used to exit ``$LASTEXITCODE`` (``$null`` -> 0) and reported success.  When
    the last command failed without throwing, use the native code if there is
    one, otherwise PowerShell's generic 1.
    """
    return (
        _pwsh_tool()._PWSH_CONSOLE_INIT
        + "try{" + command + "}catch{$_|Out-String|Write-Error;exit 1}"
        + ";if(-not $?){if($LASTEXITCODE){exit $LASTEXITCODE};exit 1}"
        + ";exit $LASTEXITCODE"
    )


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
