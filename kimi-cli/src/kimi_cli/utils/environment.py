from __future__ import annotations

import asyncio
import contextlib
import ctypes
import ntpath
import os
import platform
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from types import ModuleType
from typing import Literal

from kaos.path import KaosPath

if sys.platform == "win32":
    import winreg
else:
    # ``winreg`` is Windows-only.  Keep the name bound to ``None`` (instead of
    # leaving it undefined) so the Windows code paths below can be exercised on
    # POSIX hosts -- e.g. tests that force the ``sys.platform == "win32"`` gate
    # or patch ``winreg`` with a fake -- and so ``refresh_windows_env`` degrades
    # to a no-op rather than raising ``NameError``.
    winreg = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Registry helpers (used by refresh_windows_env)
# ---------------------------------------------------------------------------


def _expand_registry_string(value: str) -> str:
    """Expand REG_EXPAND_SZ using the Windows API.

    ``os.path.expandvars`` only expands against the current process
    environment, which may be stale.  The Windows API
    ``ExpandEnvironmentStringsW`` performs a fresh expansion against
    the *system* and *user* environment blocks, giving the correct
    result even for variables that were changed externally.
    """
    if "%" not in value:
        return value
    try:
        nchars = ctypes.windll.kernel32.ExpandEnvironmentStringsW(
            value, None, 0
        )
        if nchars == 0:
            return value
        buf = ctypes.create_unicode_buffer(nchars)
        ctypes.windll.kernel32.ExpandEnvironmentStringsW(
            value, buf, nchars
        )
        return buf.value
    except Exception:
        return os.path.expandvars(value)


def _read_registry_value(hive: int, subkey: str, name: str) -> tuple[str | None, int | None]:
    """Read a named value from the registry.

    Returns ``(value, reg_type)``.  *value* may be ``None`` when the
    value does not exist or cannot be read.  *reg_type* is the Windows
    registry type constant (e.g. ``winreg.REG_SZ``).
    """
    try:
        with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ) as key:
            val, reg_type = winreg.QueryValueEx(key, name)
            if isinstance(val, str):
                return val, reg_type
            return None, None
    except (FileNotFoundError, OSError):
        return None, None


def _merge_dedup_paths(*sources: str) -> str:
    """Merge semicolon-separated sources, dedup case-insensitively.

    The dedup key ignores case and a trailing slash/backslash (so
    ``C:\\Tool`` and ``C:\\Tool\\`` collapse) while the first-seen spelling is
    preserved in the output.
    """
    seen: set[str] = set()
    merged: list[str] = []
    for src in sources:
        for part in src.split(";"):
            part = part.strip()
            if not part:
                continue
            key = part.rstrip("\\/").lower()
            if key not in seen:
                seen.add(key)
                merged.append(part)
    return ";".join(merged)


class GitBashNotFoundError(RuntimeError):
    """Raised when kimi-cli runs on Windows but cannot locate git-bash.

    git-bash (from Git for Windows) is required because kimi-cli's Shell tool
    runs commands through bash, not PowerShell.
    """


_GIT_BASH_INSTALL_HINT = (
    "kimi-cli on Windows requires Git for Windows (https://git-scm.com/downloads/win) "
    "for its bundled bash. If git-bash is installed but not on PATH, set the "
    "KIMI_CLI_GIT_BASH_PATH environment variable to your bash.exe, e.g.:\n"
    "    KIMI_CLI_GIT_BASH_PATH=C:\\Program Files\\Git\\bin\\bash.exe"
)

EXECUTABLE_PROBE_TIMEOUT_SECONDS = 60
"""Timeout (seconds) for every external-executable *detection* probe.

Executable discovery — ``where.exe``, ``git --exec-path``, a bash smoke
test, a pwsh version query — spawns a real process, and on a slow system
(cold start, antivirus scanning, network PATH entries) that can take tens
of seconds.  A probe that times out is indistinguishable from "not
installed": a 3 s pwsh version probe made PowerShell 7 "disappear" and
dropped sessions to the 5.1 fallback.  60 s is generous enough for the
slowest real systems while still bounding a genuinely hung binary.
"""


@dataclass(slots=True, frozen=True, kw_only=True)
class Environment:
    os_kind: Literal["Windows", "Linux", "macOS"] | str
    os_arch: str
    os_version: str
    shell_name: str
    shell_path: KaosPath

    @staticmethod
    async def detect() -> Environment:
        match platform.system():
            case "Darwin":
                os_kind = "macOS"
            case "Windows":
                os_kind = "Windows"
            case "Linux":
                os_kind = "Linux"
            case system:
                os_kind = system

        os_arch = platform.machine()
        os_version = platform.version()

        # Refresh PATH/PATHEXT from the Windows registry so that
        # newly installed tools are visible without a full restart.
        if os_kind == "Windows":
            await asyncio.to_thread(refresh_windows_env)
            candidates: list[tuple[str, KaosPath]] = []

            # Shell discovery is a pure PATH scan (``_which_all``) instead of
            # spawning ``where.exe``: each ``where.exe`` invocation costs tens
            # of milliseconds on Windows and this whole routine runs on every
            # session creation — including ``/clear``, which recreates the CLI.
            #
            # 1. pwsh
            pwsh_path = _which_first("pwsh")
            if pwsh_path:
                candidates.append(("pwsh", KaosPath(pwsh_path)))

            # 2. powershell
            powershell_path = _which_first("powershell")
            if powershell_path:
                candidates.append(("powershell", KaosPath(powershell_path)))

            # 3. git bash
            with contextlib.suppress(GitBashNotFoundError):
                candidates.append(("bash", await _find_git_bash_path()))

            # 4. fallback
            system_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
            candidates.append((
                "powershell",
                KaosPath(os.path.join(system_root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"))
            ))

            shell_name = "powershell"
            shell_path = KaosPath("powershell.exe")
            for name, path in candidates:
                if await path.is_file():
                    shell_name = name
                    shell_path = path
                    break
        else:
            possible_paths = [
                KaosPath("/bin/bash"),
                KaosPath("/usr/bin/bash"),
                KaosPath("/usr/local/bin/bash"),
            ]
            fallback_path = KaosPath("/bin/sh")
            for path in possible_paths:
                if await path.is_file():
                    shell_name = "bash"
                    shell_path = path
                    break
            else:
                shell_name = "sh"
                shell_path = fallback_path

        return Environment(
            os_kind=os_kind,
            os_arch=os_arch,
            os_version=os_version,
            shell_name=shell_name,
            shell_path=shell_path,
        )


def is_windows() -> bool:
    """Return True iff the current process is running on native Windows."""
    return platform.system() == "Windows"


def _lookup_field(obj: object, name: str) -> object:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _normalize_shell_preference(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if normalized == "bash":
        return "bash"
    if normalized in ("pwsh", "powershell"):
        return "powershell"
    return None


def resolve_effective_shell_preference(
    runtime: object = None, agent_spec: object = None
) -> str | None:
    """Resolve the effective shell preference as ``"bash"``, ``"powershell"`` or ``None``.

    Coupling Matrix #8 single source of truth (shared by ``_should_enable_bash``,
    ``_apply_windows_shell_policy`` and prompt ``KIMI_SHELL`` derivation):

    1. ``runtime.config.loop_control.default_shell`` (when non-empty);
    2. ``agent_spec.shell`` or ``runtime.agent_shell_preference`` (set by
       ``load_agent`` from ``agent_spec.shell`` before ``load_tools``);
    3. ``_configured_shell()`` (global default agent manifest ``agent.shell``).

    ``None`` means no explicit preference: callers apply their platform default
    (``pwsh`` on Windows, ``bash`` on POSIX).
    """
    loop_control = _lookup_field(_lookup_field(runtime, "config"), "loop_control")
    configured = _normalize_shell_preference(
        _lookup_field(loop_control, "default_shell")
    )
    if configured is not None:
        return configured

    spec_shell = _normalize_shell_preference(_lookup_field(agent_spec, "shell"))
    if spec_shell is not None:
        return spec_shell
    runtime_shell = _normalize_shell_preference(
        _lookup_field(runtime, "agent_shell_preference")
    )
    if runtime_shell is not None:
        return runtime_shell
    legacy_rt_shell = _normalize_shell_preference(
        _lookup_field(runtime, "agent_spec_shell")
    )
    if legacy_rt_shell is not None:
        return legacy_rt_shell

    from kimi_cli.tools.file.bash.bash_tool import _configured_shell

    return _configured_shell()


def resolve_platform_shell_name(
    os_kind: str,
    configured_shell: str | None = None,
    runtime: object = None,
    agent_spec: object = None,
) -> Literal["bash", "pwsh"]:
    """Resolve the platform-appropriate shell tool name (``bash`` or ``pwsh``).

    Resolution order:
      1. An explicit ``configured_shell`` wins: ``"bash"`` -> ``"bash"``;
         ``"powershell"`` / ``"pwsh"`` -> ``"pwsh"``.
      2. Effective runtime/manifest shell preference (when ``runtime`` or
         ``agent_spec`` is supplied).
      3. Otherwise ``os_kind == "Windows"`` -> ``"pwsh"``; any POSIX OS
         (``"Linux"``, ``"macOS"``, ...) -> ``"bash"``.
    """
    if configured_shell:
        normalized = configured_shell.strip().lower()
        if normalized == "bash":
            return "bash"
        if normalized in ("powershell", "pwsh"):
            return "pwsh"
    if runtime is not None or agent_spec is not None:
        effective = resolve_effective_shell_preference(runtime, agent_spec)
        if effective == "bash":
            return "bash"
        if effective == "powershell":
            return "pwsh"
    return "pwsh" if os_kind == "Windows" else "bash"


def configured_agent_shell_name(
    runtime: object = None, agent_spec: object = None
) -> str | None:
    """Return the configured shell (``"bash"`` / ``"powershell"`` / ``"pwsh"``), or ``None``.

    With ``runtime`` or ``agent_spec`` supplied, honors the unified effective
    shell preference chain (``loop_control.default_shell`` > session
    ``agent_spec.shell`` > global manifest).  With neither supplied, reads the
    default agent manifest (``kimix.base._default_agent_file``) lazily.
    """
    if runtime is not None or agent_spec is not None:
        return resolve_effective_shell_preference(runtime, agent_spec)
    try:
        import orjson

        from kimix.base import _default_agent_file

        data = orjson.loads(_default_agent_file.read_text(encoding="utf-8"))
        shell = data.get("agent", {}).get("shell")
    except Exception:
        return None
    if not isinstance(shell, str):
        return None
    normalized = shell.strip().lower()
    if normalized in ("bash", "powershell", "pwsh"):
        return normalized
    return None


def refresh_windows_env() -> None:
    """Refresh ``os.environ["PATH"]`` and ``os.environ["PATHEXT"]``
    from the Windows registry.

    Reads both the system (HKLM) and user (HKCU) values, expands
    REG_EXPAND_SZ entries via the Windows API, and merges them into the current
    process environment.  Process-inherited PATH/PATHEXT entries take precedence:
    the registry entries are *appended* (deduplicated) rather than overwriting
    the caller's PATH, so caller-prepended toolchain directories (an activated
    virtualenv, a benchmark-provided ``C:\\be\\...\\bin``) survive a refresh.

    After calling this function, ``shutil.which`` and
    ``subprocess.Popen`` can locate binaries installed by
    external package managers (WinGet, MSI, etc.) without
    restarting the process.
    """
    if sys.platform != "win32" or winreg is None:
        return

    # --- PATH ---
    sys_val, sys_type = _read_registry_value(
        winreg.HKEY_LOCAL_MACHINE,
        r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        "Path",
    )
    usr_val, usr_type = _read_registry_value(
        winreg.HKEY_CURRENT_USER,
        r"Environment",
        "Path",
    )

    path_parts: list[str] = []
    if sys_val:
        if sys_type == winreg.REG_EXPAND_SZ:
            sys_val = _expand_registry_string(sys_val)
        path_parts.append(sys_val)
    if usr_val:
        if usr_type == winreg.REG_EXPAND_SZ:
            usr_val = _expand_registry_string(usr_val)
        path_parts.append(usr_val)

    if path_parts:
        existing_path = os.environ.get("PATH", "")
        os.environ["PATH"] = _merge_dedup_paths(existing_path, *path_parts)

    # --- PATHEXT ---
    sys_val, sys_type = _read_registry_value(
        winreg.HKEY_LOCAL_MACHINE,
        r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        "PATHEXT",
    )
    usr_val, usr_type = _read_registry_value(
        winreg.HKEY_CURRENT_USER,
        r"Environment",
        "PATHEXT",
    )

    pathext_parts: list[str] = []
    if sys_val:
        if sys_type == winreg.REG_EXPAND_SZ:
            sys_val = _expand_registry_string(sys_val)
        pathext_parts.append(sys_val)
    if usr_val:
        if usr_type == winreg.REG_EXPAND_SZ:
            usr_val = _expand_registry_string(usr_val)
        pathext_parts.append(usr_val)

    if pathext_parts:
        existing_pathext = os.environ.get("PATHEXT", "")
        os.environ["PATHEXT"] = _merge_dedup_paths(existing_pathext, *pathext_parts)


# Backward-compatibility alias matching the kimix naming convention.
refresh_env_from_registry = refresh_windows_env

# TTL throttling for per-tool-call registry refreshes.  Reading HKLM/HKCU and
# rewriting ``os.environ`` on every shell invocation is wasteful; throttle to at
# most once per TTL window while keeping ``refresh_windows_env`` unthrottled.
_env_refresh_lock = threading.Lock()
_last_refresh_monotonic: float | None = None


def refresh_env_from_registry_throttled(ttl_s: float = 30.0) -> bool:
    """Refresh PATH/PATHEXT from the registry at most once per *ttl_s* seconds.

    Returns ``True`` when a refresh was performed and ``False`` when skipped
    because the last refresh is still within *ttl_s*.  ``refresh_windows_env``
    (and its alias ``refresh_env_from_registry``) remains available for forced,
    unthrottled refreshes.
    """
    global _last_refresh_monotonic
    with _env_refresh_lock:
        now = time.monotonic()
        if (
            ttl_s > 0
            and _last_refresh_monotonic is not None
            and now - _last_refresh_monotonic < ttl_s
        ):
            return False
        refresh_windows_env()
        _last_refresh_monotonic = time.monotonic()
        return True


def reset_env_refresh_throttle() -> None:
    """Reset the throttled registry-refresh timestamp (used by tests)."""
    global _last_refresh_monotonic
    with _env_refresh_lock:
        _last_refresh_monotonic = None


_reset_refresh_throttle_for_tests = reset_env_refresh_throttle


# ── PATH lookups ─────────────────────────────────────────────────────────

_DEFAULT_PATHEXT = ".COM;.EXE;.BAT;.CMD"
"""Fallback ``PATHEXT`` used when the environment does not define one."""


def _which_all(exe: str, path: str | None = None) -> list[str]:
    """Return every PATH match for *exe*, preserving PATH order.

    Pure-Python replacement for ``where.exe``. Spawning ``where.exe`` costs
    tens of milliseconds per call on Windows and ``Environment.detect()``
    runs on every session creation (session start, ``/clear``, subagents),
    so paying for three subprocesses there is pure overhead. Scanning PATH
    ourselves is effectively free and keeps the "check every match"
    semantics the git-bash resolution relies on (e.g. a broken Scoop shim
    shadowing the real Git for Windows install).

    The scan is memoized on the effective PATH/PATHEXT so the repeated
    lookups done by :meth:`Environment.detect` cost nothing after the first
    one. Both are part of the key, so a change (e.g. a tool installed while
    the process is running, picked up by ``refresh_windows_env``) naturally
    invalidates the entry.
    """
    if path is None:
        path = os.environ.get("PATH", "")
    pathext = os.environ.get("PATHEXT") or _DEFAULT_PATHEXT
    return list(_which_all_cached(exe, path, pathext))


@lru_cache(maxsize=64)
def _which_all_cached(exe: str, path: str, pathext: str) -> tuple[str, ...]:
    if not path:
        return ()

    # Build the candidate file names: ``pwsh`` -> ``pwsh.com``, ``pwsh.exe``, ...
    # PATHEXT entries are always separated by ``;`` (it is a Windows variable),
    # even when we are running the scan on another host in a test.
    extensions = [ext.lower() for ext in pathext.split(";") if ext]
    names = [f"{exe}{ext}" for ext in extensions]
    names.append(exe)

    matches: list[str] = []
    seen: set[str] = set()
    for directory in path.split(os.pathsep):
        directory = directory.strip().strip('"')
        if not directory:
            continue
        for name in names:
            candidate = os.path.join(directory, name)
            key = os.path.normcase(candidate)
            if key in seen:
                continue
            seen.add(key)
            if os.path.isfile(candidate):
                matches.append(candidate)
                break
    return tuple(matches)


def _which_first(exe: str, path: str | None = None) -> str | None:
    """Return the first PATH match for *exe*, or ``None``."""
    matches = _which_all(exe, path)
    return matches[0] if matches else None


def where_exe(name: str) -> list[str]:
    """Return every match reported by ``where.exe <name>`` (Windows only).

    ``where.exe`` is the canonical Windows executable lookup: it searches the
    current directory and every ``PATH`` entry, honoring ``PATHEXT``.  The
    tool-level ``find_*`` helpers (bash / git / pwsh / powershell) run it
    *first* on win32 — behind an ``lru_cache``, so once per process — and fall
    back to their own discovery logics when it yields nothing.

    Returns an empty list off Windows, when the probe cannot be spawned or
    times out, or when nothing matches, so callers can always continue with
    their fallback logics.  ``Environment.detect()`` deliberately does NOT use
    this helper: shell detection runs on every session creation and must stay
    subprocess-free (see ``_which_all``).
    """
    if sys.platform != "win32":
        return []
    try:
        result = subprocess.run(
            ["where.exe", name],
            capture_output=True,
            text=True,
            check=False,
            timeout=EXECUTABLE_PROBE_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def is_windows_apps_stub(path: str) -> bool:
    """Return True if *path* points into the WindowsApps directory (Store stub).

    Windows ships ``bash.exe``/``pwsh.exe`` in ``WindowsApps`` as App Execution
    Aliases (Microsoft Store stubs) that only offer to install the real
    product; they must never be treated as the real executable.  Both
    separators are recognized so that classifying a Windows path does not
    depend on the host's ``os.sep``.
    """
    return "WindowsApps" in path.replace("\\", "/").split("/")


# ── Git bash resolution ──────────────────────────────────────────────────

_GIT_BASH_ANCESTOR_DEPTH = 6
"""How many directory levels above ``git.exe`` to probe for a bash sibling."""


async def _find_git_bash_path() -> KaosPath:
    """Locate ``bash.exe`` from Git for Windows.

    Resolution order:
      1. ``KIMI_CLI_GIT_BASH_PATH`` environment variable (validated to exist).
      2. Every ``git`` on PATH -> ``<gitDir>/../bin/bash.exe``.
      3. Every ``git`` on PATH -> ``<ancestor>/bin/bash.exe`` /
         ``<ancestor>/git-bash.exe`` for each ancestor of ``git.exe``.
      4. ``git --exec-path`` -> Git for Windows install root -> ``bin\\bash.exe``.
      5. Common install locations (``C:\\Program Files\\Git\\bin\\bash.exe``).

    Step 3 exists purely for speed: Git for Windows puts ``<Git>\\mingw64\\bin``
    first on PATH, and step 4 would spawn a full git process (> 1 second) to
    discover the install root that step 3 finds by walking up the tree.

    Raises:
        GitBashNotFoundError: if no candidate path resolves to an existing file.
    """
    override = os.environ.get("KIMI_CLI_GIT_BASH_PATH")
    if override:
        candidate = KaosPath(override)
        if await candidate.is_file():
            return candidate
        raise GitBashNotFoundError(
            f"KIMI_CLI_GIT_BASH_PATH points to {override} but no file exists there.\n\n"
            + _GIT_BASH_INSTALL_HINT
        )

    for git_path in await _find_git_executables():
        bash_candidate = _git_bash_candidate_from_git_path(git_path)
        if await bash_candidate.is_file():
            return bash_candidate

        # Probe the ancestors of git.exe for a ``bin/bash.exe`` (or
        # ``git-bash.exe``) sibling. This resolves the extremely common
        # ``<Git>\mingw64\bin\git.exe`` layout without running
        # ``git --exec-path``, which spawns a full Git for Windows process and
        # is by far the slowest step of shell detection (often > 1 second).
        for ancestor_candidate in _git_bash_candidates_from_ancestors(git_path):
            if await ancestor_candidate.is_file():
                return ancestor_candidate

        git_exec_path = await asyncio.to_thread(_git_exec_path, git_path)
        if git_exec_path is None:
            continue

        for bash_candidate in _git_bash_candidates_from_exec_path(git_exec_path):
            if await bash_candidate.is_file():
                return bash_candidate

    fallback_candidates = [
        KaosPath(r"C:\Program Files\Git\bin\bash.exe"),
        KaosPath(r"C:\Program Files (x86)\Git\bin\bash.exe"),
    ]
    for candidate in fallback_candidates:
        if await candidate.is_file():
            return candidate

    raise GitBashNotFoundError(_GIT_BASH_INSTALL_HINT)


def _path_module_for(path: str) -> ModuleType:
    """Return ``ntpath`` or the host ``os.path``, matching the style of *path*.

    git-bash discovery runs on Windows, where every path is Windows style.  The
    helpers below are nevertheless host independent: tests pass Windows-style
    paths on POSIX hosts, and this checkout is also used from WSL with POSIX
    paths.  ``ntpath.join`` applied to a POSIX path would emit
    ``/srv/git\\bin\\bash.exe``, a path that can never exist, so the separator
    flavour has to follow the path that was passed in.
    """
    return ntpath if "\\" in path or bool(ntpath.splitdrive(path)[0]) else os.path


def _git_bash_candidate_from_git_path(git_path: str) -> KaosPath:
    # git.exe usually lives at <git>/cmd/git.exe; bash.exe is at <git>/bin/bash.exe.
    # Use the path flavour of the input so this works regardless of the host OS
    # that imports this module (tests on macOS pass Windows-style paths here).
    pathmod = _path_module_for(git_path)
    return KaosPath(pathmod.join(pathmod.dirname(git_path), "..", "bin", "bash.exe"))


def _git_bash_candidates_from_ancestors(git_path: str) -> list[KaosPath]:
    """Derive bash candidates from the parent directories of ``git.exe``.

    Git for Windows ships ``bash.exe`` at ``<Git>\\bin\\bash.exe`` and a
    launcher at ``<Git>\\git-bash.exe``, but ``git.exe`` is also reachable as
    ``<Git>\\mingw64\\bin\\git.exe`` (the directory Git for Windows puts first
    on PATH). Walking up a few levels finds those siblings without having to
    ask git itself via the very slow ``git --exec-path`` subprocess.
    """
    pathmod = _path_module_for(git_path)
    candidates: list[KaosPath] = []
    current = pathmod.dirname(pathmod.normpath(git_path))
    for _ in range(_GIT_BASH_ANCESTOR_DEPTH):
        if not current:
            break
        candidates.append(KaosPath(pathmod.join(current, "bin", "bash.exe")))
        candidates.append(KaosPath(pathmod.join(current, "git-bash.exe")))
        parent = pathmod.dirname(current)
        if parent == current:
            break
        current = parent
    return candidates


def _git_exec_path(git_path: str) -> str | None:
    try:
        result = subprocess.run(
            [git_path, "--exec-path"],
            capture_output=True,
            text=True,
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


def _git_bash_candidates_from_exec_path(exec_path: str) -> list[KaosPath]:
    pathmod = _path_module_for(exec_path)
    normalized_exec_path = pathmod.normpath(exec_path)
    install_root = _git_install_root_from_exec_path(normalized_exec_path)
    if install_root is not None:
        return [KaosPath(pathmod.join(install_root, "bin", "bash.exe"))]

    fallback = pathmod.join(normalized_exec_path, "..", "..", "bin", "bash.exe")
    return [KaosPath(pathmod.normpath(fallback))]


def _git_install_root_from_exec_path(exec_path: str) -> str | None:
    pathmod = _path_module_for(exec_path)
    current = pathmod.normpath(exec_path)
    while True:
        parent, name = pathmod.split(current)
        if name.casefold() in {"mingw32", "mingw64"}:
            return parent
        if parent == current:
            return None
        current = parent


async def _find_git_executables() -> list[str]:
    """Find candidate git.exe paths on Windows, preserving PATH order."""
    return _dedupe_paths(await asyncio.to_thread(_where_git_executables))


def _where_git_executables() -> list[str]:
    """Return every git executable on PATH, in PATH order.

    Implemented as a pure-Python PATH scan (see ``_which_all``) rather than
    spawning ``where.exe git``: the scan returns the same candidates without a
    subprocess, which matters because shell detection runs on every session
    creation.
    """
    return _which_all("git")


def _dedupe_paths(paths: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for path in paths:
        key = path.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(path)
    return deduped
