"""Bash tool that executes commands via the system bash executable."""


import asyncio
import contextlib
import functools
import ntpath
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import orjson
import regex as re
from kimi_cli.native_loader import (
    get_compat as _native_get_compat,
)
from kimi_cli.session import Session
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.display import ShellDisplayBlock
from kimi_cli.tools.result_dedup_cache import bump_session_epoch
from pydantic import AliasChoices, BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue
from kimi_cli.tools.common import (
    ProcessTask,
    _append_elapsed,
    _build_session_output_block,
    _command_saved_message,
    _env_with_rg_bin_path,
    _extract_export_path,
    _interactive_scope_text,
    _maybe_export_output_async,
    _maybe_export_rtk_original_async,
    _maybe_rewrite_shell_command_with_rtk,
    _original_saved_message,
    _save_original_output_async,
    _subprocess_elapsed,
    _summarize_long_output_async,
    _token_filter_output,
    read_text_auto_encoding,
    resolve_shell_output_limit,
)
from kimi_cli.tools.file.bash.bash_fix import bash_compatibility_prelude
from kimi_cli.tools.file.output_utils import resolve_max_context_size
from kimi_cli.tools.file.bash.output_enhance import (
    classify_exit,
    interpret_exit_code,
    is_expected_exit,
    is_simple_search,
    redact_sensitive_output,
    shell_failure_hint,
)
from kimi_cli.tools.file.bash.preflight import (
    preflight_error,
    suggest_failure_hint,
    suggest_recovery_hint,
)
from kimi_cli.tools.file.bash.safety import (
    foreground_background_guidance,
    neutralize_tool_text,
)
from kimi_cli.tools.file.bash.shell_guards import (
    compile_wait_pattern,
    exit_metadata,
    format_session_result,
    hardline_blocked,
    read_only_blocked,
    self_kill_blocked,
    stop_after_timeout,
)
from kimi_cli.tools.file.bash.workspace_change import (
    diff_workspace_snapshots,
    is_edit_like_command,
    should_skip_noop_warning,
    snapshot_workspace,
    workspace_change_note,
)
from kimi_cli.tools.prompt_common import (
    accepts_alias_text,
    max_lines_field,
    mode_field,
    normalize_mode_validator,
    shell_cmd_required_validator,
    task_id_field,
    timeout_field,
    wait_for_pattern_field,
)
from kimi_cli.utils.environment import (
    EXECUTABLE_PROBE_TIMEOUT_SECONDS,
    is_windows_apps_stub as _is_windows_apps_stub,
    where_exe,
)

if TYPE_CHECKING:
    from kimi_cli.soul.agent import Runtime
    from kimi_cli.tools.background.utils import BackgroundStream

USE_SYSTEM_SHELL = True


#: Environment variable that carries a base64+gzip script payload when the
#: decoded script is too large for the Windows command line (see
#: :func:`_bash_argv_env`).
_PAYLOAD_ENV_VAR = "KIMIX_BASH_PAYLOAD"

#: MSYS2 argument handling corrupts ``bash -c`` command strings whose total
#: length approaches ~8 KB (empirically ~8.2 KB on Git for Windows: the
#: parser fails with an unbalanced-quote error, no matter whether path
#: conversion is disabled).  Prepared commands at or above this threshold
#: are delivered through the environment instead, which has no practical
#: length limit and is never path-converted.
_MAX_INLINE_BASH_ARGV = 6000

#: MSYS2/Cygwin re-parse the single ``-c`` argument with their *own* quoting
#: rules, so an inline script is not delivered byte-for-byte: every run of
#: ``n >= 2`` backslashes arrives as ``ceil(n / 2)`` backslashes (``\\`` ->
#: ``\``, ``\\\`` -> ``\\``, ``\\\\`` -> ``\\``).  Only regions where a
#: backslash is *literal data* are affected -- single quotes, ``$'...'``
#: escapes, heredoc bodies and comments -- and there the extra collapse is
#: not compensated by bash later on: ``sed -E 's/^.*Source\\//'`` reaches
#: ``sed`` as ``s/^.*Source\//`` and dies with ``unknown option to `s'``,
#: while a ``grep``/``sed`` pattern that keeps parsing silently matches
#: something else.  (Inside double quotes bash collapses ``\\`` -> ``\``
#: itself, so the two levels coincide and the result is unchanged.)  A lone
#: backslash survives, so only a *pair* forces the payload path.  This is
#: the same transport channel :func:`_encode_startup_script` already
#: provides for oversized scripts; it round-trips the script exactly.
_ARGV_BACKSLASH_PAIR = "\\\\"


def _encode_startup_script(script: str) -> str:
    """Encode a multi-line script as a single-line base64+gzip payload.

    The payload contains only safe ASCII characters, sidestepping the argv
    quoting heuristics that corrupt multi-line scripts in the Windows command
    line.  Small payloads stay inline inside the command string itself;
    oversized ones travel in :data:`_PAYLOAD_ENV_VAR` and are decoded by
    :func:`_payload_eval_command`.
    """
    import gzip

    import pybase64

    return pybase64.b64encode(gzip.compress(script.encode("utf-8"))).decode("ascii")


def _payload_eval_command() -> str:
    """Return the constant ``bash -c`` string decoding the env-carried payload."""
    return (
        'eval "$(printf "%s" "$' + _PAYLOAD_ENV_VAR + '" | base64 -d | gzip -d)"'
    )


def _bash_argv_env(
    script: str, *, disable_path_conversion: bool | None = None
) -> tuple[list[str], dict[str, str]]:
    """Return ``(argv, env)`` running *script* via ``bash -c``.

    Short scripts are passed inline (historical behavior), but the inline
    channel is lossy for two independent reasons, and either one routes the
    script through the gzip+base64 environment payload instead:

    * length: a ``-c`` argument close to the MSYS2 command-line corruption
      threshold (:data:`_MAX_INLINE_BASH_ARGV`) is truncated/mangled;
    * backslash pairs: MSYS2/Cygwin collapse ``\\\\`` to ``\\`` while
      re-parsing the command line, so script data such as
      ``sed 's/^.*Source\\\\//'`` would reach the tool with one backslash
      missing (:data:`_ARGV_BACKSLASH_PAIR`).

    The payload keeps the command line tiny and ASCII-only; the receiving
    shell decodes and evals the script verbatim.

    ``disable_path_conversion`` defaults to the per-command decision
    (:func:`_msys_path_conversion_disabled`); persistent sessions pass
    ``True`` explicitly (see the ``interactive`` and background branches).
    """
    if disable_path_conversion is None:
        disable_path_conversion = _msys_path_conversion_disabled(script)
    env = _bash_subprocess_env(disable_path_conversion=disable_path_conversion)
    if len(script) <= _MAX_INLINE_BASH_ARGV and _ARGV_BACKSLASH_PAIR not in script:
        return ["-c", script], env
    env[_PAYLOAD_ENV_VAR] = _encode_startup_script(script)
    return ["-c", _payload_eval_command()], env

# Default Windows shell policy: "Git Bash first, PowerShell as fallback".  The
# Bash tool is enabled whenever a real bash (typically shipped with Git for
# Windows) is installed, and the Powershell tool is enabled only when no bash
# exists (no git install).  Set to True to always prefer PowerShell on Windows
# (disabling the Bash tool there).
USE_SYSTEM_PWSH_ON_WINDOWS = False


def _msys_path_conversion_disabled(command: str | None) -> bool:
    """True when *command* invokes a slash-flag native Windows tool.

    Only those commands need MSYS argv path conversion disabled (so `/FO`
    switches reach the tool verbatim).  Every other command keeps conversion
    enabled so POSIX path arguments become native Windows paths before a
    native program (e.g. Python) starts.
    """
    if sys.platform != "win32" or not command:
        return False
    try:
        from kimi_cli.tools.file.bash.bash_fix import msys_path_conversion_disabled

        return msys_path_conversion_disabled(command)
    except Exception:  # pragma: no cover - never break the shell tool
        return False


def _bash_subprocess_env(*, disable_path_conversion: bool = True) -> dict[str, str]:
    """Return the environment for a bash subprocess.

    Starts from ``_env_with_rg_bin_path()`` (shared ``bin`` dir first on
    PATH).  On Windows MSYS argv path conversion is disabled only for commands
    whose ``disable_path_conversion`` is true (commands invoking a known
    slash-flag native tool such as ``tasklist /FO``, ``schtasks /TN``,
    ``wmic``, ``cmd /c``): Git for Windows bash honors ``MSYS_NO_PATHCONV``
    only, while real MSYS2/Cygwin bash honors ``MSYS2_ARG_CONV_EXCL``; ``*``
    disables all conversion.  For every other command conversion stays ON so
    POSIX path arguments held in shell variables are rewritten to native
    Windows paths before a native program (e.g. Python) starts; any inherited
    opt-out variables are removed in that branch.  ``setdefault`` is used in
    the opt-out branch so explicit user settings win.

    On Windows ``PYTHONIOENCODING=utf-8:replace`` is defaulted so Python child
    processes emit UTF-8.  On POSIX, when neither ``LANG`` nor ``LC_ALL`` is
    present, ``LANG`` defaults to a UTF-8 locale (never overriding user or
    locale settings).
    """
    env = _env_with_rg_bin_path()
    if sys.platform == "win32":
        if disable_path_conversion:
            # Opt out only for commands invoking slash-flag native tools.
            env.setdefault("MSYS_NO_PATHCONV", "1")
            env.setdefault("MSYS2_ARG_CONV_EXCL", "*")
        else:
            # Leave conversion ON: drop any inherited opt-out so POSIX path
            # arguments are converted to native paths.
            env.pop("MSYS_NO_PATHCONV", None)
            env.pop("MSYS2_ARG_CONV_EXCL", None)
        # Keep the caller-inherited Windows PATH inside MSYS2 instead of
        # letting /etc/profile discard it (Git for Windows honors
        # MSYS2_PATH_TYPE=inherit).
        env.setdefault("MSYS2_PATH_TYPE", "inherit")
        env.setdefault("PYTHONIOENCODING", "utf-8:replace")
    else:
        if "LANG" not in env and "LC_ALL" not in env:
            lc_ctype = env.get("LC_CTYPE", "")
            if lc_ctype and "utf" in lc_ctype.lower():
                env.setdefault("LANG", lc_ctype)
            else:
                env.setdefault("LANG", _posix_utf8_locale(sys.platform))
    return env


@functools.lru_cache(maxsize=4)
def _posix_utf8_locale(platform_name: str) -> str:
    """Return a UTF-8 locale name available on *platform_name* (cached per platform).

    ``C.UTF-8`` is universally available on modern Linux/glibc and musl, and
    ``en_US.UTF-8`` is universally available on macOS.  Spawns no subprocesses
    and never calls ``locale.setlocale``.
    """
    if platform_name == "darwin":
        return "en_US.UTF-8"
    return "C.UTF-8"


# Probe used to smoke-test a candidate bash: launch *external* MSYS programs,
# not just builtins.  A builtin-only probe (e.g. ``--version``) passes even
# when Git for Windows cannot fork children under system-wide Mandatory ASLR
# (``ForceRelocateImages``) — bash starts, prints a version, and every real
# command then fails.  ``--noprofile --norc`` keeps a broken login
# post-install from falsely condemning an otherwise usable bash.
_BASH_EXTERNAL_PROGRAM_PROBE = "/usr/bin/true; /usr/bin/cat --version >/dev/null"


def _bash_runs(bash_path: str) -> bool:
    """Smoke-test *bash_path*: return True when it can launch external programs.

    Guards against ``bash`` entries that exist on disk but cannot actually run
    (broken installs, WSL launchers without a distribution, corrupt binaries,
    or a Git for Windows install whose MSYS2 runtime cannot fork children
    under Windows Mandatory ASLR).  A bash that fails this probe is treated as
    "no bash" so that PowerShell becomes the fallback shell on Windows.
    """
    try:
        result = subprocess.run(
            [bash_path, "--noprofile", "--norc", "-c", _BASH_EXTERNAL_PROGRAM_PROBE],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            # Generous budget: a probe that times out on a slow system is
            # indistinguishable from "no bash" (see the constant's docs).
            timeout=EXECUTABLE_PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _where_git_executables() -> list[str]:
    """Return candidate git.exe paths reported by ``where.exe git``.

    ``where.exe`` is the canonical Windows executable lookup and therefore the
    *first* step of git-bash resolution; every derived ``bash.exe`` candidate
    is still existence-checked and smoke-tested by the caller before use.
    """
    return where_exe("git")


def _git_bash_candidate_from_git_path(git_path: str) -> Path:
    """Derive ``<gitRoot>/bin/bash.exe`` from the path to ``git.exe``."""
    normalized = ntpath.normpath(ntpath.join(ntpath.dirname(git_path), "..", "bin", "bash.exe"))
    return Path(normalized)


def _git_exec_path(git_path: str) -> str | None:
    """Run ``git --exec-path`` and return the first non-empty line."""
    try:
        result = subprocess.run(
            [git_path, "--exec-path"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=EXECUTABLE_PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        exec_path = line.strip()
        if exec_path:
            return exec_path
    return None


def _git_install_root_from_exec_path(exec_path: str) -> str | None:
    """Return the Git for Windows install root given a ``mingw*/libexec/git-core`` path."""
    current = ntpath.normpath(exec_path)
    while True:
        parent, name = ntpath.split(current)
        if name.casefold() in {"mingw32", "mingw64"}:
            return parent
        if parent == current:
            return None
        current = parent


def _git_bash_candidates_from_exec_path(exec_path: str) -> list[Path]:
    """Return candidate ``bash.exe`` paths derived from ``git --exec-path``."""
    normalized_exec_path = ntpath.normpath(exec_path)
    install_root = _git_install_root_from_exec_path(normalized_exec_path)
    if install_root is not None:
        return [Path(ntpath.join(install_root, "bin", "bash.exe"))]
    return [
        Path(ntpath.normpath(ntpath.join(normalized_exec_path, "..", "..", "bin", "bash.exe")))
    ]


def _is_git_bash_install(bash_path: str) -> bool:
    """Return True when *bash_path* is a bash of a Git for Windows install.

    Both layouts are accepted: the native launcher ``<root>/bin/bash.exe``
    and the real MSYS2 bash ``<root>/usr/bin/bash.exe``.  Git for Windows
    always ships a ``<root>/cmd/git.exe`` marker; MSYS2 (which also ships
    ``usr/bin/bash.exe``) has no such marker, so ``MSYSTEM`` neutralization
    stays limited to Git Bash and never affects real MSYS2 shells.
    """
    if not bash_path:
        return False
    text = ntpath.normpath(bash_path)
    drive, tail = ntpath.splitdrive(text)
    parts = [p.lower() for p in tail.split("\\") if p]
    # expect either ...\usr\bin\bash.exe or ...\bin\bash.exe
    if len(parts) < 3 or parts[-1] != "bash.exe" or parts[-2] != "bin":
        return False
    root = "\\".join(parts[:-3]) if parts[-3] == "usr" else "\\".join(parts[:-2])
    # Probe the marker with an *absolute* path: ``ntpath.join(drive, root, ...)``
    # would produce a drive-relative path ("C:foo") that Windows resolves
    # against the process's current directory on drive C:.  When that per-drive
    # CWD is not the drive root (e.g. after code chdirs into a temp dir on C:),
    # the marker lookup silently fails even for a real Git install and MSYSTEM
    # neutralization gets skipped.  Anchoring the drive makes the check
    # CWD-independent.
    root_path = (drive + "\\" if drive else "") + root
    return os.path.isfile(ntpath.join(root_path, "cmd", "git.exe"))


_MSYSTEM_NEUTRALIZE_PREFIX = "export MSYSTEM=; "

# Enable bash pipefail so a pipeline reports the rightmost non-zero stage's
# exit code instead of the last consumer's (e.g. ``cmd | head`` returned 0 even
# when *cmd* crashed, silently masking real failures from the model).
_PIPEFAIL_PREFIX = "set -o pipefail; "


def _with_msystem_neutralized(cmd: str, bash_path: str | None) -> str:
    """Prepend an ``MSYSTEM``-neutralizing statement to *cmd* on Git Bash.

    Git Bash's ``bin/bash.exe`` launcher unconditionally injects
    ``MSYSTEM=MINGW64`` into the shell (setting ``MSYSTEM`` in the parent
    environment is useless), and the MSYS2 runtime re-injects the variable
    into children when it is *absent* (``unset`` does not stick).  Exporting
    an *empty* value at the start of the command makes xmake — a child
    process — see an empty ``MSYSTEM`` and default to the ``windows``/MSVC
    platform, while the launcher's PATH setup stays intact.  Limited to Git
    for Windows bash on Windows; all other platforms and shells run the
    command unchanged.
    """
    if sys.platform == "win32" and _is_git_bash_install(bash_path or ""):
        return _MSYSTEM_NEUTRALIZE_PREFIX + cmd
    return cmd


def _find_git_bash_windows() -> str | None:
    """Locate a *working* Git Bash on Windows.

    Every candidate must both exist on disk and pass the external-program
    smoke test (``_bash_runs``): a bash entry that cannot launch external
    programs is treated as "no bash", so PowerShell becomes the fallback
    shell.

    Resolution order:
      1. ``KIMIX_GIT_BASH_PATH`` environment variable.
      2. ``where.exe git`` -> ``<gitDir>/../bin/bash.exe``.
      3. ``git --exec-path`` -> Git for Windows install root -> ``bin/bash.exe``.
      4. Common install locations.
      5. ``bash`` on PATH (WindowsApps Store stubs are ignored — they are not
         a real bash, so a machine without git reports "no bash" and
         PowerShell becomes the fallback shell).
    """
    def _usable(candidate: Path) -> bool:
        return candidate.exists() and _bash_runs(str(candidate))

    override = os.environ.get("KIMIX_GIT_BASH_PATH")
    if override:
        candidate = Path(override)
        if _usable(candidate):
            return str(candidate.resolve())

    for git_path in _where_git_executables():
        bash_candidate = _git_bash_candidate_from_git_path(git_path)
        if _usable(bash_candidate):
            return str(bash_candidate.resolve())

        git_exec_path = _git_exec_path(git_path)
        if git_exec_path:
            for bash_candidate in _git_bash_candidates_from_exec_path(git_exec_path):
                if _usable(bash_candidate):
                    return str(bash_candidate.resolve())

    for candidate in (
        Path(r"C:\Program Files\Git\bin\bash.exe"),
        Path(r"C:\Program Files (x86)\Git\bin\bash.exe"),
    ):
        if _usable(candidate):
            return str(candidate.resolve())

    bash = shutil.which("bash")
    if bash and not _is_windows_apps_stub(bash) and _bash_runs(bash):
        return bash
    # A WindowsApps ``bash.exe`` is only a Microsoft Store stub (installs WSL),
    # not a usable bash: report "no bash" so PowerShell takes over as the
    # fallback shell when there is no git install.
    return None


def _git_bash_for_macos() -> str | None:
    """Return bash bundled with the official Git installer for macOS, if any."""
    git_path = shutil.which("git")
    if not git_path:
        return None
    git_exe = Path(git_path).resolve()
    git_root = git_exe.parent.parent if git_exe.parent.name.lower() == "bin" else git_exe.parent
    for subpath in ("bin/bash", "usr/bin/bash"):
        candidate = git_root / subpath
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate.resolve())
    return None


def _bash_candidates_macos() -> list[Path]:
    """Return well-known bash paths for macOS (Homebrew/MacPorts)."""
    return [
        Path("/opt/homebrew/bin/bash"),
        Path("/usr/local/bin/bash"),
        Path("/opt/local/bin/bash"),
    ]


def _bash_candidates_system() -> list[Path]:
    """Return standard system bash locations (Linux and macOS)."""
    return [Path("/bin/bash"), Path("/usr/bin/bash")]


@functools.lru_cache(maxsize=1)
def find_bash() -> str | None:
    """Find the system bash executable.

    Resolution order on Linux/macOS:
      1. Platform-specific well-known locations
         (Homebrew/MacPorts on macOS).
      2. Bash bundled with the official Git installer for macOS (macOS only).
      3. Standard system locations (``/bin/bash`` and ``/usr/bin/bash``).
      4. ``bash`` on PATH.
    """
    platform: str = sys.platform
    if platform == "win32":
        return _find_git_bash_windows()

    if platform == "darwin":
        # Prefer newer Homebrew/MacPorts bash over the aging system bash.
        for candidate in _bash_candidates_macos():
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate.resolve())

        # Git bash fallback (official Git installer for macOS).
        git_bash = _git_bash_for_macos()
        if git_bash:
            return git_bash

    for candidate in _bash_candidates_system():
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate.resolve())

    bash = shutil.which("bash")
    if bash:
        return bash
    return None


def _configured_shell() -> str | None:
    """Return the shell tool chosen by agent config, or ``None``.

    Reads the ``agent.shell`` key (``"bash"`` or ``"powershell"``) from the
    agent file used to build sessions (``kimix.base._default_agent_file``,
    i.e. ``src/kimix/agent_worker.json`` by default).  Returns ``None`` when
    the key is absent, holds an unknown value, or the file cannot be read —
    callers then fall back to the legacy platform-based heuristics.
    """
    try:
        from kimix.base import _default_agent_file
        data = orjson.loads(_default_agent_file.read_text(encoding="utf-8"))
        shell = data.get("agent", {}).get("shell")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(shell, str):
        return None
    shell = shell.strip().lower()
    if shell == "bash":
        return "bash"
    if shell in ("powershell", "pwsh"):
        return "powershell"
    return None


def _should_enable_bash() -> bool:
    """Return True when the Bash tool should be enabled on this platform.

    The ``agent.shell`` config key (e.g. ``"shell": "bash"`` in
    ``agent_worker.json``) takes precedence over the platform heuristics:
    ``"bash"`` enables Bash wherever it is installed; ``"powershell"``
    disables Bash on Windows.

    With no explicit config on Windows, Git Bash is preferred: Bash is enabled
    whenever a real bash (typically shipped with Git for Windows) is found.
    Set ``USE_SYSTEM_PWSH_ON_WINDOWS`` to True to always prefer PowerShell on
    Windows instead.
    """
    if not USE_SYSTEM_SHELL:
        return False
    configured = _configured_shell()
    platform: str = sys.platform
    if configured == "powershell":
        if platform == "win32":
            return False
        return find_bash() is not None
    if configured == "bash":
        return find_bash() is not None
    # No explicit config: legacy platform-based behavior.
    if platform == "win32" and USE_SYSTEM_PWSH_ON_WINDOWS:
        return False
    return find_bash() is not None


# The unquoted-backslash scanner (``_process_unquoted`` + helpers) is the
# canonical pure-Python reference reached through
# ``bin/kimix_native/_shell_compat.py`` (the ``kimix_native`` shim, the stable
# facade over the ``kimix_native.shell_compat`` implementation package), so the
# scanner logic exists in exactly one place.
_shell = _native_get_compat("_shell_compat")
if _shell is None:  # pragma: no cover - shim missing (unbundled install)
    raise ImportError(
        "kimix_native shim unavailable: the pure-Python bash scanner lives in "
        "bin/kimix_native/_shell_compat.py and must be importable. Install the "
        "kimix package with its bundled shim or run from the repository checkout."
    )

_BASH_METACHARACTERS = _shell._BASH_METACHARACTERS
_DQ_ESCAPED = _shell._DQ_ESCAPED
_UNQUOTED_SPECIAL_RE = _shell._UNQUOTED_SPECIAL_RE
_find_ansi_c_end = _shell._find_ansi_c_end
_find_backtick_end = _shell._find_backtick_end
_find_matching_paren = _shell._find_matching_paren
_find_dq_end = _shell._find_dq_end


def _process_unquoted(cmd: str) -> str:
    r"""Convert unquoted backslashes to forward slashes in ``cmd``.

    Walks the string in *unquoted mode* (the same rules that apply at the
    top level of a bash command): a bare ``\`` followed by a non-metachar
    is converted to ``/``, while ``\`` followed by a bash metacharacter,
    or ``\`` inside single / double / ANSI-C quotes, is preserved.

    The function also descends into ``$(...)`` and backtick command
    substitutions, processing their *content* in unquoted mode as well
    (because bash runs the content of ``$(...)`` and `` ` ` `` in a
    subshell where it is parsed unquoted — even when the substitution is
    itself nested inside ``"..."``).

    Always pure Python: the canonical implementation is reached through
    ``bin/kimix_native/_shell_compat.py`` (the stable facade; the implementation
    lives in the ``kimix_native.shell_compat`` package).  The compiled
    ``runtime_py`` kernel is deliberately NOT used for shell parsing — it
    predates the current rules (escaped null-device words, shell-wrapper
    repairs, ...) and diverges from the reference scanner, so routing through
    it can mangle a command (e.g. turning the null-device escape ``\nul`` into
    the absolute path ``/nul``).
    """
    return _shell._process_unquoted(cmd)




def _ends_with_unescaped_backslash(text: str) -> bool:
    r"""Return whether *text* ends in a ``\`` that bash treats as a continuation.

    An odd number of trailing backslashes escapes the newline that follows, so
    bash keeps parsing the next input line as part of the same command.  Such a
    fragment must never be rewritten: the fixer would turn the ``\`` into
    ``/`` and silently change what the shell is still assembling.
    """
    static = text.rstrip(" \t\r\n")
    return (len(static) - len(static.rstrip("\\"))) % 2 == 1


def _data_region_spans(cmd: str) -> tuple[tuple[int, int], ...]:
    r"""Return the ``(start, end)`` spans of the DATA regions in *cmd*.

    Two constructs are data rather than command syntax, so the
    unquoted-backslash fixer must copy them byte-for-byte:

    * **heredoc bodies** (``<<`` / ``<<-``) — bash does no word splitting,
      quote removal or escape processing there (a quoted delimiter disables
      even ``$`` / ``\`` expansion), and MSYS never re-parses them;
    * **comments** — bash never expands or executes them.

    Leaving them alone is not cosmetic.  ``python - <<'PYEDIT'`` bodies
    routinely carry ``\n`` / ``\r\n`` escapes written as ``\\n`` / ``\\r\\n``,
    and the fixer turns every unquoted ``\`` into ``/``, so ``nl = '\\r\\n'``
    reached Python as ``nl = '//r//n'`` — a silently wrong pattern that then
    rewrote files with ``//`` where a newline belonged.  Quotes are equally
    dangerous: an unbalanced ``it's`` in either region used to flip the scanner
    into a quoted region for the rest of the command, so later real paths were
    no longer normalized at all.

    The spans come from the tolerant shell parser
    (:mod:`kimix_native.shell_compat.parser`), the component that already
    models ``<<`` / ``<<-`` redirections (``HeredocNode``), comments and
    heredoc-body tiles (``RawNode``) — so this is not a second shell
    implementation.  An unterminated heredoc's body runs to the end of the
    input, which is exactly what the parser reports (``body_end is None``).
    Any failure (shim unavailable, unparsable input) yields no spans, i.e. the
    historical whole-command behavior.
    """
    # Cheap gate: without a ``<<`` operator and without a ``#`` there is no
    # data region to protect (and no parse to pay for).
    if "<<" not in cmd and "#" not in cmd:
        return ()
    try:
        from kimix_native.shell_compat.models import HeredocNode, RawNode, walk_nodes
        from kimix_native.shell_compat.parser import parse

        script = parse(cmd)
        spans: list[tuple[int, int]] = []
        for node in walk_nodes(script):
            if isinstance(node, HeredocNode):
                start, end = node.body_start, node.body_end
            elif isinstance(node, RawNode) and (
                node.reason == "comment" or node.reason.startswith("heredoc-body")
            ):
                start, end = node.span.start, node.span.end
            else:
                continue
            if end is None:  # unterminated heredoc: the body runs to the end
                end = len(cmd)
            if 0 <= start < end <= len(cmd):
                spans.append((start, end))
    except Exception:  # pragma: no cover - defensive: never break a command
        return ()
    if len(spans) <= 1:
        return tuple(spans)
    # Nested/adjacent regions (e.g. a heredoc inside ``$(...)``) are merged so
    # the copy in :func:`_process_unquoted_preserving_data` stays monotonic.
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for start, end in spans[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _process_unquoted_preserving_data(cmd: str) -> str:
    r"""Normalize unquoted backslashes in *cmd*, copying data regions verbatim.

    A command with no backslash contains nothing this transform can change
    (the data spans only protect backslashes), so return the original object:
    the pass-through identity contract must survive the data-region split for
    an already compatible command.
    """
    if "\\" not in cmd:
        return cmd
    spans = _data_region_spans(cmd)
    if not spans:
        return _process_unquoted(cmd)
    out: list[str] = []
    pos = 0
    for start, end in spans:
        out.append(_process_unquoted(cmd[pos:start]))
        out.append(cmd[start:end])
        pos = end
    out.append(_process_unquoted(cmd[pos:]))
    joined = "".join(out)
    return cmd if joined == cmd else joined


def _prepare_bash_cmd(cmd: str) -> str:
    r"""Prepare a command string for safe use with bash -c.

    On Windows, bash consumes backslashes as escape sequences outside of
    quotes, mangling Windows paths like ``src\kimix\tools\...`` into
    ``srckimixtools...``.  This function converts unquoted backslashes to
    forward slashes so that paths work correctly while preserving backslash
    escapes inside quoted strings (single quotes, double quotes, and ``$'…'``)
    and before bash metacharacters (e.g. ``\(``, ``\)``, ``\|``).

    It also descends into ``$(...)`` and backtick command substitutions
    (including those nested inside double quotes), converting backslashes
    in their content, because bash runs the content of a command
    substitution in a subshell where it is parsed unquoted.

    Heredoc *bodies* are the one region left byte-for-byte untouched: they are
    data, never command syntax, so bash does not consume their backslashes as
    escapes and they must not be rewritten (see
    :func:`_data_region_spans`).

    On non-Windows platforms, returns the command unchanged to preserve
    existing behavior.
    """
    if sys.platform != "win32":
        return cmd
    return _process_unquoted_preserving_data(cmd)


class BashParams(BaseModel):
    """Parameters for the Bash tool — execute a bash command."""

    model_config = {"populate_by_name": True}

    cmd: str = Field(
        default="",
        alias="command",  # LLM can use "command" instead of "cmd"
        description="Bash command or path to an existing `.sh` script file (executed via bash).",
    )
    mode: Literal["execute", "send", "interactive"] = mode_field(execute_desc="run now.", send_desc="background.", interactive_desc="REPL.")
    timeout: int = timeout_field()
    task_id: str | None = task_id_field("cmd")
    wait_for_pattern: str | None = wait_for_pattern_field()
    max_lines: int | None = max_lines_field()
    max_output_tokens: SkipJsonSchema[int | None] = Field(
        default=None,
        description="Accepted for compatibility; ignored (use max_lines to bound output).",
    )
    cwd: str | None = Field(
        default=None,
        validation_alias=AliasChoices("cwd", "workdir"),
        description="Working directory for the command (alias: workdir).",
    )
    match_expectation: Literal["present", "absent"] | None = Field(
        default=None,
        description="Assert a standalone foreground grep/rg must match or must find no matches.",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_mode(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Convert deprecated boolean flags and mode aliases to canonical names."""
        return normalize_mode_validator(data)

    _validate_cmd = shell_cmd_required_validator("cmd")


#: Windows-only suffix appended to the Bash tool description.  The tool
#: rewrites every ``cmd`` through ``_prepare_bash_cmd`` (unquoted backslash
#: paths) + ``fix_bash_command`` (Git Bash fallbacks, path/nul rewrites) before
#: it runs, so the model must know which spellings are translated automatically
#: — and that an unfixable command is rejected up front instead of silently
#: failing with "command not found".  It also points at the ``pwsh`` tool first:
#: on Windows PowerShell is the native shell, and this tool only exists because
#: Git Bash is installed.  Kept to one short sentence pair: the description
#: travels with every request.
_WINDOWS_BASH_FIX_DESCRIPTION = (
    " On Windows prefer the `pwsh` tool. Git Bash `cmd` is auto-fixed before it runs:"
    " unquoted `\\`→`/`, `/tmp/…`, `/c/…`→native paths, `nul`→`/dev/null`, `cd /d`→`cd`,"
    " msiexec-style `//flag`→`/flag` (MSYS path conversion is off; `/flag` passes"
    " verbatim), missing POSIX tools (`open`, `watch`, `sudo`, …)"
    "→fallbacks, cmd.exe forms→bash; unfixable commands are rejected with the reason."
)


class Bash(CallableTool2[BashParams]):
    """Execute a bash command via the system bash, with background task support."""

    name: str = "bash"
    brief_description: ClassVar[str] = "Execute a bash command with background support."
    description: str = (
        "Execute a bash command, ALWAYS native POSIX syntax. "
        + _interactive_scope_text("mode='send' or mode='interactive'")
    )
    params: type[BashParams] = BashParams

    def __init__(self, session: Session, runtime: "Runtime | None" = None):
        super().__init__()
        if not _should_enable_bash():
            raise SkipThisTool()
        self._session = session
        self._runtime = runtime
        bash = find_bash()
        if bash is None:
            raise SkipThisTool()
        self._bash = bash

        # Pre-normalize forbidden commands once at init time for O(1) per-call lookup.
        raw_forbidden = self._session.custom_config.get("config_json", {}).get("forbidden_commands", [])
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
            self._self_kill_guard_enabled = shell_cfg.get("self_kill_guard", True)
            self._dedup_output_enabled = bool(shell_cfg.get("dedup_output", False))
            self._rtk_rewrite_enabled = bool(shell_cfg.get("rtk_rewrite", False))
        else:
            self._hardline_enabled = True
            self._redact_secrets = True
            self._self_kill_guard_enabled = True
            self._dedup_output_enabled = False
            self._rtk_rewrite_enabled = False

        # Windows-only: state the automatic Git Bash fix rules so the model does
        # not hand-roll Windows spellings the fixer already handles (and knows
        # why an unfixable command comes back as an error).
        if sys.platform == "win32":
            self.description += _WINDOWS_BASH_FIX_DESCRIPTION

        # Proactive self-kill hint: make the agent's own PID visible up front
        # so the model avoids targeting it; the guard below blocks attempts.
        self.description += (
            f" Safety: runs in the agent process (PID {os.getpid()}); never stop that PID, "
            "its parents, or this process's image — the agent-process guard blocks it."
        )

    def _is_read_only_shell(self) -> bool:
        """True when this tool instance serves a read-only / explore runtime."""
        runtime = self._runtime
        if runtime is None:
            return False
        if getattr(runtime, "read_only", False):
            return True
        return getattr(runtime, "subagent_type", None) == "explore"

    def _read_only_blocked(
        self, command: str, *, mode: str, task_id: str | None
    ) -> ToolError | None:
        """Enforce the strict read-only command allowlist for explore/read-only runtimes."""
        return read_only_blocked(
            command,
            is_read_only=self._is_read_only_shell(),
            shell="bash",
            mode=mode,
            task_id=task_id,
        )

    def _hardline_blocked(self, command: str) -> ToolError | None:
        return hardline_blocked(command, enabled=self._hardline_enabled)

    def _self_kill_blocked(self, command: str) -> ToolError | None:
        return self_kill_blocked(command, enabled=self._self_kill_guard_enabled)

    @staticmethod
    def _resolve_workdir(raw: str | None) -> tuple[str | None, ToolError | None]:
        """Validate the optional ``cwd``/``workdir`` parameter."""
        if raw is None:
            return None, None
        text = str(raw).strip()
        if not text:
            return None, None
        if os.name == "nt":
            # Accept a Git-Bash style ``/d/path`` spelling as ``D:/path``.
            match = re.match(r"^/([A-Za-z])(?:/(.*))?$", text)
            if match:
                text = f"{match.group(1).upper()}:/{match.group(2) or ''}"
        try:
            path = Path(text).expanduser()
            if not path.is_absolute():
                path = Path(os.getcwd()) / path
            if not path.exists():
                return None, ToolError(
                    output="",
                    message=f"Working directory does not exist: `{raw}`.",
                    brief="Invalid workdir",
                )
            if not path.is_dir():
                return None, ToolError(
                    output="",
                    message=f"Working directory is not a directory: `{raw}`.",
                    brief="Invalid workdir",
                )
            return str(path), None
        except OSError as exc:
            return None, ToolError(
                output="",
                message=f"Invalid working directory `{raw}`: {exc}",
                brief="Invalid workdir",
            )

    def _effective_cwd(self, params: "BashParams") -> str:
        workdir, _error = self._resolve_workdir(params.cwd)
        return workdir or os.getcwd()

    def _workspace_dir(self) -> str | None:
        candidates = (
            getattr(self._session, "work_dir", None),
            getattr(getattr(self._runtime, "builtin_args", None), "KIMI_WORK_DIR", None),
        )
        for candidate in candidates:
            if candidate is None:
                continue
            try:
                text = str(candidate)
                if text and not text.startswith("<") and Path(text).is_dir():
                    return text
            except (OSError, ValueError):
                continue
        return None

    @staticmethod
    def _resolve_script_file(command: str) -> str | ToolError:
        """Read an existing ``.sh`` path; return other input as command text.

        File contents go through the same policy checks and compatibility
        preparation as inline commands. Interactive continuation input is not
        passed here because it is a shell fragment, not a new program.
        """
        if not command.lower().endswith(".sh"):
            return command
        path = Path(command)
        if not path.is_file():
            return command
        try:
            return read_text_auto_encoding(path)
        except (OSError, UnicodeError) as e:
            return ToolError(
                output="",
                message=f"Failed to read Bash script `{command}`: {e}",
                brief="Script read failed",
            )

    async def __call__(self, params: BashParams) -> ToolReturnValue:
        """Execute the bash command via the system bash executable.

        Args:
            params: The parameters specifying the command and its arguments.

        Returns:
            ToolOk on success, ToolError on failure or timeout.
        """
        try:
            return await self._call_impl(params)
        finally:
            # Any shell invocation may mutate the workspace (even a command
            # that exits non-zero or times out); advance the workspace epoch
            # so workspace-level dedup entries are never served stale.
            with contextlib.suppress(Exception):
                bump_session_epoch(getattr(self, "_session", None), "workspace")

    async def _call_impl(self, params: BashParams) -> ToolReturnValue:
        if params.task_id is None:
            command = self._resolve_script_file(params.cmd)
            if isinstance(command, ToolError):
                return command
            params = params.model_copy(update={"cmd": command})

        if params.match_expectation is not None and (
            params.mode != "execute"
            or params.task_id is not None
            or params.wait_for_pattern is not None
            or not is_simple_search(params.cmd)
        ):
            return ToolError(
                message=(
                    "match_expectation requires a single foreground grep/rg search "
                    "without wait_for_pattern."
                ),
                brief="Invalid search assertion",
            )

        # Read-only guard (explore subagent / read-only runtime): strict
        # allowlist of inspection commands; blocks mutations before spawn.
        readonly_blocked = self._read_only_blocked(
            params.cmd, mode=params.mode, task_id=params.task_id
        )
        if readonly_blocked is not None:
            return readonly_blocked

        # Hardline safety floor: never spawn a process for destructive commands.
        blocked = self._hardline_blocked(params.cmd)
        if blocked is not None:
            return blocked
        # Self-kill guard: never run a command that kills the agent process.
        blocked = self._self_kill_blocked(params.cmd)
        if blocked is not None:
            return blocked

        forbidden = self._forbidden_error(params.cmd)
        if forbidden is not None:
            return forbidden

        # Early dispatch: continue an existing session
        if params.task_id is not None:
            return await self._continue_session(params)

        workdir, workdir_error = self._resolve_workdir(params.cwd)
        if workdir_error is not None:
            return workdir_error

        if params.mode == "send":
            return await self._execute_background(params, workdir=workdir)

        if params.mode != "interactive" and not params.cmd:
            return ToolError(
                output="Empty command.",
                message="No command specified.",
                brief="Empty command",
            )

        pattern = self._compile_pattern(params.wait_for_pattern)
        if isinstance(pattern, ToolError):
            return pattern

        # Refresh PATH/PATHEXT from registry so that tools installed
        # since the last command (e.g. via WinGet) are discoverable.
        if sys.platform == "win32":
            from kimix.utils.windows_env import refresh_env_from_registry
            refresh_env_from_registry()

        if params.mode == "interactive":
            rtk_rewritten = False
            bootstrap = bash_compatibility_prelude()
            if params.cmd:
                safe_cmd = self._prepare_command(params.cmd)
                if isinstance(safe_cmd, ToolError):
                    return safe_cmd
                rtk_cmd, rtk_rewritten = _maybe_rewrite_shell_command_with_rtk(
                    safe_cmd, self._rtk_rewrite_enabled, exclude_read=True
                )
                startup_cmd = "\n".join(
                    part for part in (bootstrap, rtk_cmd) if part
                )
            else:
                startup_cmd = bootstrap
            if startup_cmd:
                forbidden = self._forbidden_error(
                    startup_cmd, display_command=params.cmd
                )
                if forbidden is not None:
                    return forbidden
                blocked = self._hardline_blocked(startup_cmd)
                if blocked is not None:
                    return blocked
                blocked = self._self_kill_blocked(startup_cmd)
                if blocked is not None:
                    return blocked
                # The startup script is the full compatibility prelude plus
                # the initial command — far beyond the MSYS2 argv length
                # limit — so it always travels in the payload env var.
                neutralized = _with_msystem_neutralized(startup_cmd, self._bash)
                startup_env = _bash_subprocess_env(
                    # Persistent REPL: later input (sent via _continue_session)
                    # can be any native slash-switch tool (tasklist /FO), so
                    # keep the conservative MSYS path-conversion opt-out the
                    # interactive session has always launched with.
                    disable_path_conversion=True
                )
                startup_env[_PAYLOAD_ENV_VAR] = _encode_startup_script(
                    "unset " + _PAYLOAD_ENV_VAR + "\n" + neutralized
                )
                bash_args = ["-c", _payload_eval_command() + "; exec bash -i"]
            else:
                startup_env = _bash_subprocess_env(
                    # Persistent REPL: later input (sent via _continue_session)
                    # can be any native slash-switch tool (tasklist /FO), so
                    # keep the conservative MSYS path-conversion opt-out the
                    # interactive session has always launched with.
                    disable_path_conversion=True
                )
                bash_args = ["-i"]
            process_task = ProcessTask(self._bash, bash_args, workdir, startup_env, append_newline=True)
            task_id = await process_task.start(self._session, "bash")
            if process_task.stream is not None:
                process_task.stream.format_output = functools.partial(
                    self._format_background_output,
                    params,
                    rtk_rewritten=rtk_rewritten,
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
                        f"Interactive Bash started. task_id: `{task_id}`. "
                        "Send input to it; job_output to read; 'exit' to close."
                    ),
                    brief="Interactive Bash started",
                )
            return ToolOk(
                output="",
                message=(
                    f"Interactive Bash started. task_id: `{task_id}`. "
                    "Send input to it; job_output to read; 'exit' to close."
                ),
                brief="Interactive Bash started",
            )

        # Build the command line to pass to bash -c
        # On Windows, escape backslashes so bash preserves them in paths.
        safe_cmd = self._prepare_command(params.cmd)
        if isinstance(safe_cmd, ToolError):
            return safe_cmd
        # Pre-flight: reject a literal `cd`/`cat` of a missing path with the
        # nearest existing candidate instead of spawning a doomed process
        # (kimix_defection.md K-5).  Anything ambiguous falls through to bash.
        effective_cwd = workdir or os.getcwd()
        preflight = preflight_error(safe_cmd, effective_cwd)
        if preflight is not None:
            return ToolError(
                output="",
                message=preflight,
                brief="Path does not exist",
            )
        rtk_cmd, rtk_rewritten = _maybe_rewrite_shell_command_with_rtk(
            safe_cmd, self._rtk_rewrite_enabled, exclude_read=True
        )
        forbidden = self._forbidden_error(rtk_cmd, display_command=params.cmd)
        if forbidden is not None:
            return forbidden
        blocked = self._hardline_blocked(rtk_cmd)
        if blocked is not None:
            return blocked
        blocked = self._self_kill_blocked(rtk_cmd)
        if blocked is not None:
            return blocked
        # Advisory edit verification: snapshot the workspace before an
        # edit-like command so a silent no-op replacement is caught.
        workspace_root = self._workspace_dir()
        workspace_before = None
        if workspace_root is not None and is_edit_like_command(rtk_cmd):
            try:
                workspace_before = await asyncio.to_thread(
                    snapshot_workspace, workspace_root
                )
            except Exception:
                workspace_before = None
        one_shot_argv, one_shot_env = _bash_argv_env(
            _with_msystem_neutralized(_PIPEFAIL_PREFIX + rtk_cmd, self._bash)
        )
        process_task = ProcessTask(self._bash, one_shot_argv, workdir, one_shot_env)
        task_id = await process_task.start(self._session, "bash")
        if process_task.stream is not None:
            process_task.stream.format_output = functools.partial(
                self._format_background_output,
                params,
                rtk_rewritten=rtk_rewritten,
            )

        wait_matched: bool | None = None
        elapsed_seconds: float | None = None
        # Seconds actually waited by the plain (no-pattern) monitor; used to
        # report an accurate "no output after Ns" hint (the inactivity early
        # return can fire well before ``params.timeout``).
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
                    if wait_matched:
                        return await self._format_session_result(
                            task_id, process_task.stream, params, output, "running",
                            wait_matched=wait_matched, elapsed_seconds=elapsed_seconds,
                            message=(
                                f"Pattern matched; still running. task_id: `{task_id}`. "
                                "Use `job_output` to read more output."
                            ),
                            brief="Pattern matched",
                        )
                    # The pattern never matched within the timeout.  Keep the
                    # task running only for long-running commands; otherwise
                    # kill the tree like the plain-timeout branch so no zombie
                    # background task is left behind.
                    guidance = foreground_background_guidance(params.cmd)
                    if guidance is not None:
                        return await self._format_session_result(
                            task_id, process_task.stream, params, output, "running",
                            wait_matched=wait_matched, elapsed_seconds=elapsed_seconds,
                            message=(
                                f"Running in background. task_id: `{task_id}`. "
                                f"{guidance}"
                            ),
                            brief="Pattern matched",
                        )
                    return await self._stop_after_timeout(
                        process_task,
                        task_id,
                        output,
                        f"Command timed out after {params.timeout}s without matching pattern",
                    )
            else:
                _completed, waited_seconds, _inactivity_timed_out = (
                    await process_task.wait_with_monitor(params.timeout)
                )
        except asyncio.CancelledError:
            # The tool call was cancelled (e.g. by a tool-level timeout or
            # shutdown). Stop the subprocess and return a tool error so the
            # conversation stream can continue.
            with contextlib.suppress(asyncio.CancelledError):
                await process_task.stop()
            from kimi_cli.tools.background.utils import remove_task_id
            remove_task_id(self._session, task_id)
            output = await process_task.stream.pop_output() if process_task.stream else ""
            output = await _maybe_export_output_async(
                output, source=self._runtime or self._session
            )
            return ToolError(
                output=output,
                message="Cancelled",
                brief="Command cancelled",
            )

        if await process_task.thread_is_alive():
            output = await process_task.stream.pop_output() if process_task.stream else ""
            guidance = foreground_background_guidance(params.cmd)
            if guidance is not None:
                # Long-running command (server/watcher/trailing `&`): keep the
                # process running and hand the task id to the model so it can
                # wait for it with ``job_output`` (or stop it).
                output = await _maybe_export_output_async(
                    output, source=self._runtime or self._session
                )
                return ToolError(
                    output=output,
                    message=f"Running in background. task_id: `{task_id}`. {guidance}",
                    brief="Timeout",
                )
            if not output:
                # The command is still running and produced no output at all.
                # That is the signature of a quiet long-running task (build,
                # install, watcher), so keep it in the background and hand the
                # task id over — the model can wait for it with ``job_output``
                # instead of losing the work to a kill.
                waited = waited_seconds if waited_seconds is not None else params.timeout
                return ToolError(
                    output="",
                    message=(
                        f"No output after {waited:.0f}s; command still running. "
                        f"task_id: `{task_id}`. Use `job_output` (wait=true) to "
                        "wait for it."
                    ),
                    brief="Timeout",
                )
            # The command produced output and then stalled: it may be stuck
            # forever (e.g. a pipeline whose EOF is held open by a reparented
            # grandchild never completes on its own), so leaving it running
            # would create a zombie background task that ``job_output`` reports
            # as "running" indefinitely.  Kill the tree and report a definitive
            # timeout instead of silently handing off.
            return await self._stop_after_timeout(
                process_task,
                task_id,
                output,
                f"Command timed out after {params.timeout}s",
            )

        from kimi_cli.tools.background.utils import remove_task_id
        remove_task_id(self._session, task_id)

        output = await process_task.stream.pop_output() if process_task.stream else ""
        stream = process_task.stream
        success = await stream.success() if stream else False
        real_exit_code = stream.exit_code if stream else None
        # Real sub-process "spent time": the runtime recorded when the child
        # exited, falling back to the measured wait for either monitor path.
        spent_seconds = _subprocess_elapsed(stream, elapsed_seconds, waited_seconds)

        # Exit-code semantics + failure hints run on the raw output (the
        # redacted text is what gets displayed/exported below).
        reason, meaning = classify_exit(params.cmd, real_exit_code)
        meaning = neutralize_tool_text(meaning)
        hint = neutralize_tool_text(shell_failure_hint("bash", params.cmd, real_exit_code, output))
        suggestion = neutralize_tool_text(suggest_failure_hint(output, params.cmd, effective_cwd))
        if suggestion:
            hint = f"{hint} {suggestion}" if hint else suggestion
        recovery = neutralize_tool_text(suggest_recovery_hint(output, params.cmd))
        if recovery:
            hint = f"{hint} {recovery}" if hint else recovery
        failed = not success and reason is None
        if params.match_expectation is not None:
            required_code = 0 if params.match_expectation == "present" else 1
            failed = real_exit_code != required_code
            if failed and real_exit_code in (0, 1):
                reason = None
                meaning = (
                    "Expected a match, found none" if required_code == 0
                    else "Expected no matches, found a match"
                )
        extras = exit_metadata(real_exit_code, reason, params.match_expectation)

        # Unify success/error path: always pass the real exit code.
        processed, output_path, output_truncated, original_path = await self._process_output(
            params, output, rtk_rewritten=rtk_rewritten
        )
        block = _build_session_output_block(
            task_id=task_id,
            status="completed",
            output=processed,
            exit_code=real_exit_code,
            exit_code_meaning=meaning,
            failure_hint=hint,
            wait_matched=wait_matched,
            elapsed_seconds=spent_seconds,
            output_path=output_path,
            output_truncated=output_truncated,
            original_path=original_path,
        )
        # Append the structured diagnostics footer and
        # repeated-command delta summary (failure-isolated; normal output kept).
        try:
            from kimi_cli.tools.file.cmd_diff import attach_output_footer

            diagnostic_output = (
                redact_sensitive_output(output) if self._redact_secrets else output
            )
            block = await attach_output_footer(
                params.cmd,
                diagnostic_output,
                real_exit_code,
                block,
                self._session,
            )
        except Exception:
            pass
        if (
            workspace_before is not None
            and workspace_root is not None
            and real_exit_code == 0
        ):
            try:
                workspace_after = await asyncio.to_thread(
                    snapshot_workspace, workspace_root
                )
                if workspace_after is not None:
                    changed = diff_workspace_snapshots(
                        workspace_before, workspace_after
                    )
                    if changed:
                        workspace_note = workspace_change_note(changed)
                    elif should_skip_noop_warning(rtk_cmd, workspace_root):
                        # The command legitimately targets pruned dirs or paths
                        # outside the workspace: the snapshot cannot see them.
                        workspace_note = ""
                    else:
                        workspace_note = workspace_change_note([])
                    if workspace_note:
                        block_text = block.rstrip("\n")
                        block = (
                            f"{block_text}\n\n{workspace_note}"
                            if block_text
                            else workspace_note
                        )
            except Exception:
                pass
        suffix = _original_saved_message(original_path)
        if failed:
            msg = "failed" + (f" Hint: {hint}" if hint else "")
            # Long failing commands are preserved as a re-runnable `.sh` script
            # in the shared temp folder so the exact source is never lost.
            cmd_suffix = _command_saved_message(params.cmd, ".sh", "bash")
            if cmd_suffix:
                msg = f"{msg} {cmd_suffix}"
            if suffix:
                msg = f"{msg} {suffix}"
            error = ToolError(
                output=block,
                message=_append_elapsed(msg, spent_seconds),
                brief="Command execution failed",
            )
            error.extras = extras
            return error

        if not success:
            # Expected/benign non-zero exit (grep "no matches", diff "files
            # differ", truncated pipeline): report the meaning instead of
            # "failed ... run it again" so the agent does not retry a command
            # that ran exactly as intended.
            msg = meaning or "expected non-zero exit"
        else:
            msg = "[rtk] success" if rtk_rewritten else ""
        if suffix:
            msg = f"{msg} {suffix}" if msg else suffix
        result = ToolOk(
            output=block,
            message=_append_elapsed(msg, spent_seconds) if msg else "",
            brief="Command executed successfully",
            display_block=ShellDisplayBlock(language="shell"),
        )
        result.extras = extras
        return result

    def _forbidden_error(
        self, command: str, *, display_command: str | None = None
    ) -> ToolError | None:
        """Return an error when *command* matches a configured policy rule."""
        if not command or not self._forbidden_keywords:
            return None
        normalized = " ".join(command.split())
        for keyword in self._forbidden_keywords:
            if keyword in normalized:
                shown = command if display_command is None else display_command
                return ToolError(
                    output="",
                    message=f"`{shown}` is not allowed by config rule.",
                    brief="Command not allowed",
                )
        return None

    def _prepare_command(self, command: str) -> str | ToolError:
        """Normalize and add Windows fallbacks, enforcing policy on generated text.

        Commands the parser flags as having no Windows Git Bash equivalent
        (``BashFix.unsupported``) are rejected here: the tool returns an error
        carrying the reason (and the native alternatives) in the message
        string instead of spawning a process that is guaranteed to fail with
        a bare "command not found".
        """
        from kimi_cli.tools.file.bash import shell_common

        fix = shell_common.inspect_bash_command(command)
        if fix.unsupported:
            return ToolError(
                output="",
                message=fix.warning,
                brief="Unsupported command on Windows",
            )
        prepared = fix.command
        forbidden = self._forbidden_error(prepared, display_command=command)
        return forbidden if forbidden is not None else prepared

    def _continuation_may_be_incomplete(self, command: str) -> bool:
        """Return whether Bash may combine this fragment with later input.

        Forbidden-command rules are evaluated per API call.  Allowing an
        incomplete fragment while such rules are active would let later calls
        assemble a forbidden command that never appears in any individual
        policy check.  Bash's own no-execute parser handles balanced compound
        commands, arrays, substitutions, and here-documents more faithfully
        than a second hand-written shell parser.
        """
        stripped = command.rstrip(" \t\r\n")
        if not stripped:
            return False

        if _ends_with_unescaped_backslash(stripped):
            return True

        try:
            checked = subprocess.run(
                [self._bash, "--noprofile", "--norc", "-n", "-c", command],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            # Fail closed only while command-policy rules are active.
            return True
        if checked.returncode == 0:
            return False

        error = checked.stderr.lower()
        incomplete_markers = (
            "unexpected end of file",
            "unexpected eof while looking for matching",
            "delimited by end-of-file",
        )
        return any(marker in error for marker in incomplete_markers)

    def _compile_pattern(
        self, wait_for_pattern: str | None
    ) -> re.Pattern[str] | ToolError | None:
        return compile_wait_pattern(wait_for_pattern)

    async def _stop_after_timeout(
        self,
        process_task: ProcessTask,
        task_id: str,
        output: str,
        message: str,
    ) -> ToolError:
        return await stop_after_timeout(
            self._session, process_task, task_id, output, message
        )

    async def _execute_background(
        self, params: BashParams, *, workdir: str | None = None
    ) -> ToolReturnValue:
        """Execute a bash command in background and return immediately with task_id.

        When ``wait_for_pattern`` is set the user explicitly asked to block:
        poll the task's output until the pattern appears, the task settles, or
        ``params.timeout`` expires, then return the output collected so far
        (mirroring the ``run`` tool's background-wait behavior).  Without a
        pattern the previous immediate return is preserved.
        """
        pattern = self._compile_pattern(params.wait_for_pattern)
        if isinstance(pattern, ToolError):
            return pattern
        safe_cmd = self._prepare_command(params.cmd)
        if isinstance(safe_cmd, ToolError):
            return safe_cmd
        rtk_cmd, rtk_rewritten = _maybe_rewrite_shell_command_with_rtk(
            safe_cmd, self._rtk_rewrite_enabled, exclude_read=True
        )
        forbidden = self._forbidden_error(rtk_cmd, display_command=params.cmd)
        if forbidden is not None:
            return forbidden
        blocked = self._hardline_blocked(rtk_cmd)
        if blocked is not None:
            return blocked
        blocked = self._self_kill_blocked(rtk_cmd)
        if blocked is not None:
            return blocked
        background_argv, background_env = _bash_argv_env(
            _with_msystem_neutralized(_PIPEFAIL_PREFIX + rtk_cmd, self._bash),
            # ``mode='send'`` starts a persistent background session whose
            # later input arrives via ``_continue_session``; keep the
            # conservative opt-out because that input is not known here.
            disable_path_conversion=True,
        )
        process_task = ProcessTask(self._bash, background_argv, workdir, background_env)
        task_id = await process_task.start(self._session, "bash")
        if process_task.stream is not None:
            process_task.stream.format_output = functools.partial(
                self._format_background_output,
                params,
                rtk_rewritten=rtk_rewritten,
            )

        if params.wait_for_pattern is not None and process_task.stream is not None:
            output, matched, elapsed = await process_task.stream.wait_for_output(
                timeout=params.timeout,
                pattern=pattern,
                inactivity_timeout=None,
                preserve_on_completion=True,
            )
            alive = await process_task.thread_is_alive()
            status = "running" if alive else "completed"
            action = (
                "Background task completed" if status == "completed" else "Running in background"
            )
            prefix = "[rtk] " if rtk_rewritten else ""
            return await self._format_session_result(
                task_id, process_task.stream, params, output, status,
                wait_matched=matched, elapsed_seconds=elapsed,
                message=f"{prefix}{action}. task_id: `{task_id}`.",
                brief="Background task started",
                rtk_rewritten=rtk_rewritten,
            )

        return ToolOk(
            output=f"Running in background. task_id: `{task_id}`. Use `job_output` to read.",
            message=f"Command started in background. task_id: `{task_id}`",
            brief="Background task started",
        )

    async def _continue_session(self, params: BashParams) -> ToolReturnValue:
        """Send input to an existing Bash session and optionally wait for output."""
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

        if self._forbidden_keywords and self._continuation_may_be_incomplete(params.cmd):
            return ToolError(
                output="",
                message=(
                    "Incomplete interactive Bash input is disabled while "
                    "command-filter rules are configured."
                ),
                brief="Unsafe command fragment",
            )

        # Continuation input is a parser fragment, not a program: an
        # unfinished quote, a compound-command remainder, or a heredoc body.
        # It still goes through the same compatibility fixer as every other
        # execution path (unquoted ``\``-paths, ``/tmp/…``, ``nul``,
        # missing-POSIX-tool fallbacks), because the running shell would
        # otherwise mangle a Windows path exactly like the one-shot path did.
        # A heredoc that is *opened* in the fragment is recognized and its
        # bodies are protected (:func:`_data_region_spans`); a fragment that
        # is only a *body* of a heredoc opened by an earlier call carries no
        # ``<<`` header, so it is indistinguishable from command text here.
        # The one exception is a trailing unescaped ``\``: bash folds that
        # fragment into the *next* input line, and the fixer would rewrite it
        # to ``/`` (``body\`` -> ``body/``), corrupting the continuation.
        if _ends_with_unescaped_backslash(params.cmd):
            rtk_cmd = params.cmd
        else:
            prepared = self._prepare_command(params.cmd)
            if isinstance(prepared, ToolError):
                return prepared
            rtk_cmd = prepared
        # RTK rewrites a whole program, not a fragment: never applied here.
        rtk_rewritten = False

        # Report only output produced after an accepted input command.  Retain
        # the drained buffer so a process that rejects input cannot lose it.
        prior_output = await stream.pop_output()

        input_text = rtk_cmd
        if not input_text.endswith("\n"):
            input_text += "\n"
        if not await stream.input(input_text):
            return ToolError(
                output=prior_output,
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
            message=(f"[rtk] Data sent to `{task_id}`. Status: {status}." if rtk_rewritten else f"Data sent to `{task_id}`. Status: {status}."),
            brief="Data sent and output retrieved",
            rtk_rewritten=rtk_rewritten,
        )

    async def _process_output(
        self, params: BashParams, output: str, rtk_rewritten: bool = False
    ) -> tuple[str, str | None, bool, str | None]:
        """Summarize/export long output. Returns (display_output, path, truncated, original_path)."""
        # Secret redaction runs first (config-gated) so the dedup/export/
        # summarize pipeline never sees credentials.
        if self._redact_secrets and output:
            output = redact_sensitive_output(output)
        # When rtk itself folded the output, preserve the full stream so the
        # model can page through the unfiltered results.  This is done before
        # the local token filter so the raw rtk stream is captured even when
        # dedup/max_lines are disabled.
        # Dedup is always enabled (the ``deduplicate_output`` param was
        # removed), so the rtk full-stream save only applies to commands that
        # rtk itself rewrote — local dedup is skipped for those.
        rtk_original_path: str | None = None
        rtk_truncated = False
        if output and rtk_rewritten and params.max_lines is None:
            rtk_original_path, rtk_truncated = await _maybe_export_rtk_original_async(output)
        # Run token filter post-process pipeline (dedup, truncate)
        output, original_path, filter_truncated = await _token_filter_output(
            output,
            token_kill=bool(getattr(self, "_dedup_output_enabled", False)),
            max_lines=params.max_lines,
            rtk_rewritten=rtk_rewritten,
        )
        if original_path is None:
            original_path = rtk_original_path
        output_truncated = filter_truncated or rtk_truncated
        summarize_threshold = resolve_shell_output_limit(
            65536, self._runtime or self._session, max_factor=8.0
        )
        if len(output) > summarize_threshold:
            # Preserve the full stream before replacing it with a summary: the
            # token filter may have left the output unchanged, so no original
            # has been saved yet and the summary would otherwise destroy it.
            original_path = await _save_original_output_async(output, original_path)
            output = await _summarize_long_output_async(
                self._session,
                params.cmd,
                output,
                max_context_size=resolve_max_context_size(self._runtime),
            )
            output_truncated = True
        output = await _maybe_export_output_async(
            output, source=self._runtime or self._session
        )
        output_path = _extract_export_path(output)
        return output, output_path, output_truncated, original_path

    async def _format_session_result(
        self,
        task_id: str,
        stream: BackgroundStream | None,
        params: BashParams,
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
        return await format_session_result(
            task_id=task_id,
            stream=stream,
            command=params.cmd,
            output=output,
            status=status,
            shell="bash",
            command_ext=".sh",
            wait_matched=wait_matched,
            elapsed_seconds=elapsed_seconds,
            message=message,
            brief=brief,
            rtk_rewritten=rtk_rewritten,
            exit_code_meaning=exit_code_meaning,
            failure_hint=failure_hint,
            process_output=lambda: self._process_output(
                params, output, rtk_rewritten=rtk_rewritten
            ),
        )

    async def _format_background_output(
        self,
        params: BashParams,
        output: str,
        success: bool,
        exit_code: int | None,
        elapsed_seconds: float | None,
        wait_matched: bool | None,
        *,
        rtk_rewritten: bool = False,
    ) -> tuple[str, str, str | None, str | None, bool]:
        """Format the output of a background/bash task for ``job_output``.

        Mirrors the foreground completion path so that messages about saved
        original output and saved command scripts are inherited when a task
        is retrieved via ``job_output``.

        Returns ``(processed_output, message, original_path, output_path,
        output_truncated)``.
        """
        processed, output_path, output_truncated, original_path = await self._process_output(
            params, output, rtk_rewritten=rtk_rewritten
        )
        suffix = _original_saved_message(original_path)
        expected = is_expected_exit(params.cmd, exit_code)
        if not success and not expected:
            hint = neutralize_tool_text(shell_failure_hint("bash", params.cmd, exit_code, output))
            suggestion = neutralize_tool_text(suggest_failure_hint(output, params.cmd, self._effective_cwd(params)))
            if suggestion:
                hint = f"{hint} {suggestion}" if hint else suggestion
            recovery = neutralize_tool_text(suggest_recovery_hint(output, params.cmd))
            if recovery:
                hint = f"{hint} {recovery}" if hint else recovery
            msg = "failed" + (f" Hint: {hint}" if hint else "")
            cmd_suffix = _command_saved_message(params.cmd, ".sh", "bash")
            if cmd_suffix:
                msg = f"{msg} {cmd_suffix}"
            if suffix:
                msg = f"{msg} {suffix}"
        else:
            if not success:
                msg = neutralize_tool_text(interpret_exit_code(params.cmd, exit_code)) or "expected non-zero exit"
            else:
                msg = "[rtk] success" if rtk_rewritten else "success"
            if suffix:
                msg = f"{msg} {suffix}"
        return processed, msg, original_path, output_path, output_truncated


# Module-scope import so ``typing.get_type_hints`` can resolve the injected
# ``Runtime`` annotation on ``Bash.__init__`` (tool dependency gate).
from kimi_cli.soul.agent import Runtime  # noqa: E402,F811
