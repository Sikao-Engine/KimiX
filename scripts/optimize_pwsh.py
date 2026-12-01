#!/usr/bin/env python3
"""Aggressively optimize Windows PowerShell 7+ (``pwsh``) startup and runtime speed.

This script disables slow PowerShell 7 and .NET runtime switches, updates
PowerShell configuration files, cleans up stale caches / oversized PSReadLine
history, adds Windows Defender exclusions (when elevated), and warms up the
JIT StartupProfileData and ModuleAnalysisCache.

Optimizations applied
---------------------
1. **Persistent Environment Variables** (User registry ``HKCU\\Environment``,
   plus Machine ``HKLM\\...\\Environment`` when elevated, and ``WM_SETTINGCHANGE``
   broadcast):
   - ``POWERSHELL_TELEMETRY_OPTOUT=1`` — disable Application Insights startup/session telemetry
   - ``POWERSHELL_UPDATECHECK=Off`` — disable update notification checks
   - ``POWERSHELL_DIAGNOSTICS_OPTOUT=1`` — disable PS 7.6+ startup diagnostic IPC pipe
   - ``PSDisableModuleAnalysisCacheCleanup=1`` — skip startup cache cleanup scan
   - ``DOTNET_EnableDiagnostics=0`` — disable .NET EventPipe/IPC diagnostic server thread
   - ``DOTNET_CLI_TELEMETRY_OPTOUT=1`` — disable .NET CLI telemetry
   - ``DOTNET_NOLOGO=1`` — disable .NET banner overhead
   - ``DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1`` — skip .NET first-time experience checks
   - ``DOTNET_TieredCompilation=1`` — ensure tiered JIT compilation is enabled
   - ``DOTNET_TC_QuickJit=1`` — ensure Quick JIT is enabled for fast startup
   - ``DOTNET_TC_QuickJitForLoops=1`` — ensure Quick JIT for loops is enabled
   - ``DOTNET_TieredPGO=1`` — enable dynamic profile-guided optimization
   - ``DOTNET_ReadyToRun=1`` — ensure ReadyToRun precompiled AOT images are used
   - ``DOTNET_GCRetainVM=1`` — retain GC virtual memory segments across collections
   - ``COMPlus_EnableDiagnostics=0`` — disable legacy .NET Framework (PS 5.1) diagnostics
2. **PowerShell Configuration (``powershell.config.json``)** — User scope and
   System scope (``$PSHOME\\powershell.config.json`` when writable):
   - ``DisableImplicitWinCompat: true`` — prevent spawning hidden PS 5.1 ``WinPSCompatSession``
   - ``Microsoft.PowerShell:ExecutionPolicy: "Bypass"`` & ``PowerShellPolicies.ScriptExecution``
   - Disable ``ModuleLogging``, ``ScriptBlockLogging``, ``ProtectedEventLogging``,
     ``Transcription``, and ``ConsoleSessionConfiguration`` policies
   - Clear ``ExperimentalFeatures`` overhead unless explicitly kept
   - Optional ``--prune-module-path`` to strip missing/non-existent directories from ``PSModulePath``
3. **Runtime Configuration (``$PSHOME\\pwsh.runtimeconfig.json``)** (when writable):
   - Enable ``System.Runtime.TieredCompilation``, ``QuickJit``, ``QuickJitForLoops``, ``TieredPGO``
   - Set ``System.GC.Server: false``, ``System.GC.RetainVM: true``
   - Disable ``System.Diagnostics.Tracing.EventSource.IsSupported: false``
4. **Windows Defender Exclusions** (when running as Administrator):
   - Exclude ``pwsh.exe``, ``powershell.exe``, ``$PSHOME``, and ``%LOCALAPPDATA%\\Microsoft\\PowerShell``
5. **Cache Hygiene, History Trim, Profile Audit & Warmup**:
   - Remove stale version folders in ``%LOCALAPPDATA%\\Microsoft\\PowerShell``
   - Trim oversized ``ConsoleHost_history.txt`` (> 5 MiB -> tail 20,000 lines, with backup)
   - Warn if WindowsApps 0-byte ``pwsh.exe`` App Execution Alias shadows real ``pwsh.exe``
   - Audit ``$PROFILE`` files and warm up ``StartupProfileData`` & ``ModuleAnalysisCache``

Usage:
    uv run scripts/optimize_pwsh.py
    uv run scripts/optimize_pwsh.py --dry-run
    uv run scripts/optimize_pwsh.py --status
    uv run scripts/optimize_pwsh.py --restore
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import orjson
import regex as re

try:
    import winreg  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - non-Windows hosts
    winreg = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Desired optimization constants
# ---------------------------------------------------------------------------

OPTIMIZED_ENV_VARS: dict[str, str] = {
    "POWERSHELL_TELEMETRY_OPTOUT": "1",
    "POWERSHELL_UPDATECHECK": "Off",
    "POWERSHELL_DIAGNOSTICS_OPTOUT": "1",
    "PSDisableModuleAnalysisCacheCleanup": "1",
    "DOTNET_EnableDiagnostics": "0",
    "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
    "DOTNET_NOLOGO": "1",
    "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1",
    "DOTNET_TieredCompilation": "1",
    "DOTNET_TC_QuickJit": "1",
    "DOTNET_TC_QuickJitForLoops": "1",
    "DOTNET_TieredPGO": "1",
    "DOTNET_ReadyToRun": "1",
    "DOTNET_GCRetainVM": "1",
    "COMPlus_EnableDiagnostics": "0",
}

DEFAULT_COMPAT_DENY_LIST: list[str] = [
    "PSScheduledJob",
    "BestPractices",
    "UpdateServices",
]

RUNTIME_CONFIG_PROPERTIES: dict[str, Any] = {
    "System.Reflection.Metadata.MetadataUpdater.IsSupported": False,
    "System.Runtime.Serialization.EnableUnsafeBinaryFormatterSerialization": False,
    "System.Runtime.TieredCompilation": True,
    "System.Runtime.TieredCompilation.QuickJit": True,
    "System.Runtime.TieredCompilation.QuickJitForLoops": True,
    "System.Runtime.TieredPGO": True,
    "System.GC.Server": False,
    "System.GC.RetainVM": True,
    "System.Diagnostics.Tracing.EventSource.IsSupported": False,
}

_USER_ENV_SUBKEY = r"Environment"
_MACHINE_ENV_SUBKEY = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
_VERSION_DIR_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-.].+)?$")
_SEMVER_RE = re.compile(r"(\d+\.\d+\.\d+)")

_MAX_HISTORY_BYTES = 5 * 1024 * 1024  # 5 MiB
_KEEP_HISTORY_LINES = 20_000


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class EnvChange:
    name: str
    old_value: str | None
    new_value: str
    scope: str
    changed: bool


@dataclass(slots=True)
class ConfigChange:
    path: Path
    status: Literal["updated", "unchanged", "skipped_permission", "dry_run"]
    previous_raw: str | None = None
    error: str | None = None


@dataclass(slots=True)
class BenchmarkResult:
    iterations: int
    avg_ms: float
    min_ms: float
    max_ms: float
    samples_ms: list[float] = field(default_factory=list)


@dataclass(slots=True)
class OptimizationReport:
    pwsh_path: Path | None
    pshome: Path | None
    ps_version: str | None
    is_admin: bool
    env_changes: list[EnvChange] = field(default_factory=list)
    config_changes: list[ConfigChange] = field(default_factory=list)
    removed_cache_dirs: list[Path] = field(default_factory=list)
    trimmed_history_files: list[Path] = field(default_factory=list)
    defender_excluded: bool = False
    defender_note: str | None = None
    warmed_up: bool = False
    path_warnings: list[str] = field(default_factory=list)
    profile_notes: list[str] = field(default_factory=list)
    before_bench: BenchmarkResult | None = None
    after_bench: BenchmarkResult | None = None
    backup_path: Path | None = None


# ---------------------------------------------------------------------------
# Platform & path discovery helpers
# ---------------------------------------------------------------------------


def is_windows() -> bool:
    """Return True when running on Windows."""
    return sys.platform == "win32"


def is_admin() -> bool:
    """Return True if the current process has Administrator privileges on Windows."""
    if not is_windows():
        return os.geteuid() == 0 if hasattr(os, "geteuid") else False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def get_share_dir() -> Path:
    """Return the Kimi share directory (``$KIMI_SHARE_DIR`` or ``~/.kimi``)."""
    if env_dir := os.environ.get("KIMI_SHARE_DIR"):
        return Path(env_dir)
    return Path.home() / ".kimi"


def default_backup_path() -> Path:
    """Return the default backup file path."""
    return get_share_dir() / "pwsh_optimize_backup.json"


def is_app_execution_alias(path: Path) -> bool:
    """Return True for WindowsApps 0-byte App Execution Alias stubs."""
    try:
        return path.is_file() and path.stat().st_size == 0
    except OSError:
        return False


def find_pwsh_executable() -> Path | None:
    """Locate a real PowerShell 7+ ``pwsh`` executable, skipping 0-byte stubs."""
    candidates: list[Path] = []
    if which_hit := shutil.which("pwsh.exe") or shutil.which("pwsh"):
        candidates.append(Path(which_hit))

    if is_windows():
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        candidates.extend(
            [
                Path(program_files) / "PowerShell" / "7" / "pwsh.exe",
                Path(program_files_x86) / "PowerShell" / "7" / "pwsh.exe",
                get_share_dir() / "bin" / "pwsh.exe",
            ]
        )
    else:
        candidates.extend(
            [
                Path("/opt/microsoft/powershell/7/pwsh"),
                Path("/usr/local/bin/pwsh"),
                Path("/usr/bin/pwsh"),
            ]
        )

    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(os.path.abspath(candidate))
        if key in seen:
            continue
        seen.add(key)
        if not candidate.is_file() or is_app_execution_alias(candidate):
            continue
        return candidate
    return None


def query_pwsh_version(pwsh_path: Path, timeout: float = 15.0) -> str | None:
    """Return the semver string reported by ``pwsh --version`` (or None)."""
    try:
        res = subprocess.run(
            [str(pwsh_path), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        output = (res.stdout or res.stderr or "").strip()
        match = _SEMVER_RE.search(output)
        return match.group(1) if match else None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


def detect_pshome(pwsh_path: Path) -> Path:
    """Resolve ``$PSHOME`` for *pwsh_path* (resolving symlinks if needed)."""
    try:
        return pwsh_path.resolve().parent
    except OSError:
        return pwsh_path.parent


def get_user_documents_dir() -> Path:
    """Return the Windows MyDocuments directory (respecting folder/OneDrive redirection)."""
    if is_windows():
        try:
            csidl_personal = 5
            buf = ctypes.create_unicode_buffer(260)
            hr = ctypes.windll.shell32.SHGetFolderPathW(None, csidl_personal, None, 0, buf)
            if hr == 0 and buf.value:
                return Path(buf.value)
        except Exception:
            pass
    return Path.home() / "Documents"


def get_user_config_path() -> Path:
    """Return the CurrentUser ``powershell.config.json`` path."""
    if is_windows():
        return get_user_documents_dir() / "PowerShell" / "powershell.config.json"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "powershell" / "powershell.config.json"


def get_system_config_path(pshome: Path) -> Path:
    """Return the AllUsers ``powershell.config.json`` path inside ``$PSHOME``."""
    return pshome / "powershell.config.json"


def get_cache_root() -> Path:
    """Return the PowerShell cache directory (``%LOCALAPPDATA%\\Microsoft\\PowerShell``)."""
    if is_windows():
        local_appdata = os.environ.get("LOCALAPPDATA")
        if local_appdata:
            return Path(local_appdata) / "Microsoft" / "PowerShell"
        return Path.home() / "AppData" / "Local" / "Microsoft" / "PowerShell"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache) if xdg_cache else Path.home() / ".cache"
    return base / "powershell"


def get_psreadline_history_paths() -> list[Path]:
    """Return candidate PSReadLine ``ConsoleHost_history.txt`` paths."""
    if is_windows():
        appdata = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return [
            appdata / "Microsoft" / "Windows" / "PowerShell" / "PSReadLine" / "ConsoleHost_history.txt",
            appdata / "Microsoft" / "PowerShell" / "PSReadLine" / "ConsoleHost_history.txt",
        ]
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data) if xdg_data else Path.home() / ".local" / "share"
    return [base / "powershell" / "PSReadLine" / "ConsoleHost_history.txt"]


# ---------------------------------------------------------------------------
# JSON config builders & writers
# ---------------------------------------------------------------------------


def _load_json_dict(path: Path) -> tuple[dict[str, Any], str | None]:
    """Read a JSON object from *path*, returning ``(dict, raw_text_or_None)``."""
    if not path.is_file():
        return {}, None
    raw = path.read_text(encoding="utf-8-sig")
    stripped = raw.strip()
    if not stripped:
        return {}, raw
    data = orjson.loads(stripped)
    if not isinstance(data, dict):
        return {}, raw
    return data, raw


def _dump_json(data: dict[str, Any]) -> str:
    """Serialize *data* with pretty 2-space indentation and trailing newline."""
    return orjson.dumps(data, option=orjson.OPT_INDENT_2).decode("utf-8") + "\n"


def _prune_psmodule_path(pshome: Path | None) -> str | None:
    """Build a pruned ``PSModulePath`` keeping only existing directories + ``$PSHOME\\Modules``."""
    candidates: list[Path] = []
    if pshome is not None:
        candidates.append(pshome / "Modules")
    raw_env = os.environ.get("PSModulePath", "")
    for entry in raw_env.split(os.pathsep):
        entry = entry.strip()
        if entry:
            candidates.append(Path(entry))

    kept: list[str] = []
    seen: set[str] = set()
    for p in candidates:
        if not p.is_dir():
            continue
        # Skip empty directories other than $PSHOME\Modules so unused OneDrive/Documents
        # module folders don't incur probing overhead, while preserving non-empty user modules.
        is_pshome_mod = pshome is not None and os.path.normcase(str(p)) == os.path.normcase(
            str(pshome / "Modules")
        )
        if not is_pshome_mod:
            try:
                if not any(p.iterdir()):
                    continue
            except OSError:
                continue
        norm = os.path.normcase(os.path.normpath(str(p)))
        if norm not in seen:
            seen.add(norm)
            kept.append(str(p))
    return os.pathsep.join(kept) if kept else None


def build_powershell_config(
    existing: dict[str, Any],
    *,
    prune_module_path: bool = False,
    pshome: Path | None = None,
) -> dict[str, Any]:
    """Return an aggressively optimized ``powershell.config.json`` dictionary."""
    updated = dict(existing)
    updated["DisableImplicitWinCompat"] = True
    updated["Microsoft.PowerShell:ExecutionPolicy"] = "Bypass"

    if "WindowsPowerShellCompatibilityModuleDenyList" not in updated or not isinstance(
        updated["WindowsPowerShellCompatibilityModuleDenyList"], list
    ):
        updated["WindowsPowerShellCompatibilityModuleDenyList"] = list(DEFAULT_COMPAT_DENY_LIST)

    updated["ExperimentalFeatures"] = []

    policies = dict(updated.get("PowerShellPolicies") or {})
    if not isinstance(policies, dict):
        policies = {}
    policies["ConsoleSessionConfiguration"] = {
        "EnableConsoleSessionConfiguration": False,
    }
    policies["ModuleLogging"] = {
        "EnableModuleLogging": False,
    }
    policies["ProtectedEventLogging"] = {
        "EnableProtectedEventLogging": False,
    }
    policies["ScriptBlockLogging"] = {
        "EnableScriptBlockLogging": False,
        "EnableScriptBlockInvocationLogging": False,
    }
    policies["ScriptExecution"] = {
        "ExecutionPolicy": "Bypass",
    }
    policies["Transcription"] = {
        "EnableTranscripting": False,
        "EnableInvocationHeader": False,
    }
    updated["PowerShellPolicies"] = policies

    if prune_module_path:
        pruned = _prune_psmodule_path(pshome)
        if pruned:
            updated["PSModulePath"] = pruned

    return updated


def build_runtime_config(existing: dict[str, Any]) -> dict[str, Any]:
    """Return an optimized ``pwsh.runtimeconfig.json`` dictionary."""
    updated = dict(existing)
    runtime_options = dict(updated.get("runtimeOptions") or {})
    if not isinstance(runtime_options, dict):
        runtime_options = {}
    config_props = dict(runtime_options.get("configProperties") or {})
    if not isinstance(config_props, dict):
        config_props = {}

    for key, value in RUNTIME_CONFIG_PROPERTIES.items():
        config_props[key] = value

    runtime_options["configProperties"] = config_props
    updated["runtimeOptions"] = runtime_options
    return updated


def apply_json_config(
    path: Path,
    builder: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    dry_run: bool = False,
) -> ConfigChange:
    """Read, transform, and atomically write a JSON configuration file."""
    try:
        existing, raw = _load_json_dict(path)
    except (OSError, orjson.JSONDecodeError) as exc:
        return ConfigChange(path=path, status="skipped_permission", error=str(exc))

    target = builder(existing)
    if target == existing and path.is_file():
        return ConfigChange(path=path, status="unchanged", previous_raw=raw)

    if dry_run:
        return ConfigChange(path=path, status="dry_run", previous_raw=raw)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_dump_json(target), encoding="utf-8")
        return ConfigChange(path=path, status="updated", previous_raw=raw)
    except PermissionError as exc:
        return ConfigChange(
            path=path,
            status="skipped_permission",
            previous_raw=raw,
            error=str(exc),
        )
    except OSError as exc:
        return ConfigChange(
            path=path,
            status="skipped_permission",
            previous_raw=raw,
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# Windows Registry Environment Variable Helpers
# ---------------------------------------------------------------------------


def _reg_hive_and_subkey(scope: Literal["user", "machine"]) -> tuple[int, str]:
    assert winreg is not None
    if scope == "machine":
        return winreg.HKEY_LOCAL_MACHINE, _MACHINE_ENV_SUBKEY
    return winreg.HKEY_CURRENT_USER, _USER_ENV_SUBKEY


def read_registry_env_vars(
    names: Sequence[str],
    *,
    scope: Literal["user", "machine"] = "user",
) -> dict[str, str | None]:
    """Read *names* from the Windows User or Machine registry environment key."""
    if winreg is None:
        return {name: None for name in names}
    hive, subkey = _reg_hive_and_subkey(scope)
    result: dict[str, str | None] = {name: None for name in names}
    try:
        with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ) as key:
            for name in names:
                try:
                    val, _ = winreg.QueryValueEx(key, name)
                    result[name] = str(val)
                except FileNotFoundError:
                    result[name] = None
    except OSError:
        pass
    return result


def set_registry_env_vars(
    vars_map: dict[str, str],
    *,
    scope: Literal["user", "machine"] = "user",
    dry_run: bool = False,
) -> list[EnvChange]:
    """Persist *vars_map* into Windows registry environment variables.

    Also updates ``os.environ`` for immediate effect in the current process and
    any child processes spawned by this script (such as cache warmup/benchmark).
    """
    changes: list[EnvChange] = []
    if winreg is None:
        for name, new_val in vars_map.items():
            old_val = os.environ.get(name)
            changed = old_val != new_val
            if not dry_run:
                os.environ[name] = new_val
            changes.append(
                EnvChange(
                    name=name,
                    old_value=old_val,
                    new_value=new_val,
                    scope="process",
                    changed=changed,
                )
            )
        return changes

    hive, subkey = _reg_hive_and_subkey(scope)
    existing = read_registry_env_vars(list(vars_map.keys()), scope=scope)
    access = winreg.KEY_READ if dry_run else (winreg.KEY_READ | winreg.KEY_WRITE)

    try:
        key = winreg.OpenKey(hive, subkey, 0, access)
    except OSError:
        return changes

    try:
        for name, new_val in vars_map.items():
            old_val = existing.get(name)
            changed = old_val != new_val
            if not dry_run:
                if changed:
                    winreg.SetValueEx(key, name, 0, winreg.REG_SZ, new_val)
                os.environ[name] = new_val
            changes.append(
                EnvChange(
                    name=name,
                    old_value=old_val,
                    new_value=new_val,
                    scope=scope,
                    changed=changed,
                )
            )
    finally:
        winreg.CloseKey(key)

    return changes


def delete_registry_env_var(name: str, *, scope: Literal["user", "machine"] = "user") -> bool:
    """Delete *name* from the Windows registry environment key (for restore)."""
    if winreg is None:
        os.environ.pop(name, None)
        return True
    hive, subkey = _reg_hive_and_subkey(scope)
    try:
        with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ | winreg.KEY_WRITE) as key:
            try:
                winreg.DeleteValue(key, name)
            except FileNotFoundError:
                pass
        return True
    except OSError:
        return False


def broadcast_env_change() -> bool:
    """Broadcast ``WM_SETTINGCHANGE`` so Explorer and new shells reload env vars."""
    if not is_windows():
        return False
    try:
        hwnd_broadcast = 0xFFFF
        wm_settingchange = 0x001A
        smto_abortifhung = 0x0002
        result = ctypes.c_ulong(0)
        rc = ctypes.windll.user32.SendMessageTimeoutW(
            hwnd_broadcast,
            wm_settingchange,
            0,
            "Environment",
            smto_abortifhung,
            2000,
            ctypes.byref(result),
        )
        return bool(rc)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Cache hygiene, history trimming, Defender, PATH & Profile audits
# ---------------------------------------------------------------------------


def cleanup_stale_version_caches(
    cache_root: Path,
    current_version: str | None,
    *,
    dry_run: bool = False,
) -> list[Path]:
    """Remove old version subdirectories (e.g. ``7.5.2``) in PowerShell's cache dir."""
    if not cache_root.is_dir():
        return []
    removed: list[Path] = []
    for entry in sorted(cache_root.iterdir()):
        if not entry.is_dir():
            continue
        if not _VERSION_DIR_RE.match(entry.name):
            continue
        if current_version and entry.name == current_version:
            continue
        if dry_run:
            removed.append(entry)
            continue
        try:
            shutil.rmtree(entry)
            removed.append(entry)
        except OSError:
            pass
    return removed


def trim_psreadline_history(
    history_path: Path,
    *,
    max_bytes: int = _MAX_HISTORY_BYTES,
    keep_lines: int = _KEEP_HISTORY_LINES,
    dry_run: bool = False,
) -> bool:
    """Trim *history_path* to its last *keep_lines* if size exceeds *max_bytes*.

    Saves a ``.bak`` copy once before truncating. Returns True if trimmed (or
    would trim in dry-run).
    """
    try:
        if not history_path.is_file() or history_path.stat().st_size <= max_bytes:
            return False
    except OSError:
        return False

    if dry_run:
        return True

    try:
        backup = history_path.with_suffix(history_path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(history_path, backup)
        lines = history_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        tail = lines[-keep_lines:] if len(lines) > keep_lines else lines
        history_path.write_text("".join(tail), encoding="utf-8")
        return True
    except OSError:
        return False


def add_defender_exclusions(
    pwsh_path: Path,
    pshome: Path,
    cache_root: Path,
    *,
    dry_run: bool = False,
) -> tuple[bool, str]:
    """Add Windows Defender process & path exclusions (requires Administrator)."""
    if not is_windows():
        return False, "Skipped (non-Windows)"
    if not is_admin():
        return False, "Requires Administrator privileges (run from elevated shell to apply)"
    if dry_run:
        return True, "Dry-run: would add Defender process/path exclusions"

    proc_targets = [str(pwsh_path), "pwsh.exe", "powershell.exe"]
    path_targets = [str(pshome), str(cache_root)]
    user_mod_dir = get_user_documents_dir() / "PowerShell" / "Modules"
    if user_mod_dir.is_dir():
        path_targets.append(str(user_mod_dir))

    ps_procs = ",".join(f"'{p.replace(chr(39), chr(39) * 2)}'" for p in proc_targets)
    ps_paths = ",".join(f"'{p.replace(chr(39), chr(39) * 2)}'" for p in path_targets)
    script = (
        f"Add-MpPreference -ExclusionProcess {ps_procs} -ErrorAction Stop; "
        f"Add-MpPreference -ExclusionPath {ps_paths} -ErrorAction Stop"
    )
    try:
        res = subprocess.run(
            [str(pwsh_path), "-NoP", "-NonI", "-NoL", "-C", script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if res.returncode == 0:
            return True, f"Added Defender exclusions for {len(proc_targets)} processes and {len(path_targets)} paths"
        err = (res.stderr or res.stdout or "").strip()
        return False, f"Add-MpPreference failed: {err}"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"Add-MpPreference error: {exc}"


def audit_path_order(pshome: Path) -> list[str]:
    """Check if WindowsApps 0-byte stub shadows real ``pwsh.exe`` on ``PATH``."""
    warnings: list[str] = []
    if not is_windows():
        return warnings
    path_entries = [p.strip() for p in os.environ.get("PATH", "").split(";") if p.strip()]
    pshome_norm = os.path.normcase(os.path.normpath(str(pshome)))
    pshome_idx: int | None = None
    stub_idx: int | None = None
    for idx, entry in enumerate(path_entries):
        norm = os.path.normcase(os.path.normpath(entry))
        if norm == pshome_norm and pshome_idx is None:
            pshome_idx = idx
        candidate = Path(entry) / "pwsh.exe"
        if "windowsapps" in norm and is_app_execution_alias(candidate) and stub_idx is None:
            stub_idx = idx
    if stub_idx is not None and (pshome_idx is None or stub_idx < pshome_idx):
        warnings.append(
            f"WindowsApps pwsh.exe stub appears before {pshome} on PATH; "
            "consider moving $PSHOME ahead of WindowsApps in User/Machine PATH."
        )
    return warnings


def audit_profiles(pwsh_path: Path) -> list[str]:
    """Inspect existing PowerShell profile scripts that may slow down interactive startup."""
    notes: list[str] = []
    cmd = (
        "@($PROFILE.AllUsersAllHosts, $PROFILE.AllUsersCurrentHost, "
        "$PROFILE.CurrentUserAllHosts, $PROFILE.CurrentUserCurrentHost) | "
        "Where-Object { $_ -and (Test-Path $_) } | ForEach-Object { $_ }"
    )
    try:
        res = subprocess.run(
            [str(pwsh_path), "-NoP", "-NonI", "-NoL", "-C", cmd],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        for line in res.stdout.splitlines():
            p = line.strip()
            if p:
                size = Path(p).stat().st_size if Path(p).is_file() else 0
                notes.append(f"Profile present ({size} bytes): {p}")
    except (OSError, subprocess.TimeoutExpired):
        pass
    return notes


def warmup_pwsh_caches(pwsh_path: Path) -> bool:
    """Warm up ``StartupProfileData-NonInteractive`` and ``ModuleAnalysisCache``."""
    try:
        res = subprocess.run(
            [
                str(pwsh_path),
                "-NoProfile",
                "-NonInteractive",
                "-NoLogo",
                "-Command",
                "Get-Command Get-Date | Out-Null; 1",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def benchmark_pwsh_startup(pwsh_path: Path, *, iterations: int = 5) -> BenchmarkResult | None:
    """Measure ``pwsh -NoLogo -NonInteractive -NoProfile -Command 1`` startup latency."""
    if iterations <= 0:
        return None
    cmd = [str(pwsh_path), "-NoLogo", "-NonInteractive", "-NoProfile", "-Command", "1"]
    try:
        # One untimed warmup to eliminate cold page-fault noise
        subprocess.run(cmd, capture_output=True, timeout=30, check=False)
        samples: list[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            res = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if res.returncode != 0:
                return None
            samples.append(dt_ms)
        return BenchmarkResult(
            iterations=iterations,
            avg_ms=statistics.fmean(samples),
            min_ms=min(samples),
            max_ms=max(samples),
            samples_ms=samples,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


# ---------------------------------------------------------------------------
# Backup & Restore
# ---------------------------------------------------------------------------


def _capture_backup_snapshot(
    *,
    env_names: Sequence[str],
    user_config: Path,
    system_config: Path | None,
    runtime_config: Path | None,
) -> dict[str, Any]:
    """Capture current state so ``--restore`` can revert changes."""
    files: dict[str, str | None] = {}
    for p in (user_config, system_config, runtime_config):
        if p is None:
            continue
        files[str(p)] = p.read_text(encoding="utf-8") if p.is_file() else None

    return {
        "env": {
            "user": read_registry_env_vars(env_names, scope="user"),
            "machine": read_registry_env_vars(env_names, scope="machine") if is_admin() else {},
        },
        "files": files,
    }


def save_backup(backup_path: Path, snapshot: dict[str, Any], *, overwrite: bool = False) -> bool:
    """Write *snapshot* to *backup_path* unless one already exists and *overwrite* is False."""
    if backup_path.is_file() and not overwrite:
        return False
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path.write_text(_dump_json(snapshot), encoding="utf-8")
    return True


def restore_backup(backup_path: Path, *, dry_run: bool = False) -> bool:
    """Restore environment variables and config files from *backup_path*."""
    if not backup_path.is_file():
        print(f"Backup file not found: {backup_path}", file=sys.stderr)
        return False

    snapshot = orjson.loads(backup_path.read_text(encoding="utf-8"))
    env_data = snapshot.get("env", {})

    for scope in ("user", "machine"):
        scope_map = env_data.get(scope) or {}
        if not scope_map:
            continue
        if scope == "machine" and not is_admin():
            print("Skipping machine env restore (requires Administrator).")
            continue
        to_set = {k: v for k, v in scope_map.items() if v is not None}
        to_del = [k for k, v in scope_map.items() if v is None]
        if not dry_run:
            if to_set:
                set_registry_env_vars(to_set, scope=scope)
            for name in to_del:
                delete_registry_env_var(name, scope=scope)

    for path_str, raw_content in (snapshot.get("files") or {}).items():
        p = Path(path_str)
        if dry_run:
            action = "restore" if raw_content is not None else "remove"
            print(f"[dry-run] Would {action} {p}")
            continue
        try:
            if raw_content is None:
                if p.is_file():
                    p.unlink()
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(raw_content, encoding="utf-8")
        except OSError as exc:
            print(f"Warning: could not restore {p}: {exc}", file=sys.stderr)

    if not dry_run:
        broadcast_env_change()
    return True


# ---------------------------------------------------------------------------
# Status inspection & main orchestrator
# ---------------------------------------------------------------------------


def collect_status(pwsh_path: Path | None) -> dict[str, Any]:
    """Inspect current PowerShell optimization status without mutating anything."""
    pshome = detect_pshome(pwsh_path) if pwsh_path else None
    user_cfg_path = get_user_config_path()
    sys_cfg_path = get_system_config_path(pshome) if pshome else None
    rt_cfg_path = (pshome / "pwsh.runtimeconfig.json") if pshome else None

    user_env = read_registry_env_vars(list(OPTIMIZED_ENV_VARS.keys()), scope="user")
    mach_env = read_registry_env_vars(list(OPTIMIZED_ENV_VARS.keys()), scope="machine")

    def _safe_json(p: Path | None) -> dict[str, Any] | None:
        if p is None or not p.is_file():
            return None
        try:
            return _load_json_dict(p)[0]
        except Exception:
            return None

    return {
        "pwsh_path": str(pwsh_path) if pwsh_path else None,
        "pshome": str(pshome) if pshome else None,
        "ps_version": query_pwsh_version(pwsh_path) if pwsh_path else None,
        "is_admin": is_admin(),
        "env_user": user_env,
        "env_machine": mach_env,
        "user_config_path": str(user_cfg_path),
        "user_config": _safe_json(user_cfg_path),
        "system_config_path": str(sys_cfg_path) if sys_cfg_path else None,
        "system_config": _safe_json(sys_cfg_path),
        "runtime_config_path": str(rt_cfg_path) if rt_cfg_path else None,
        "runtime_config": _safe_json(rt_cfg_path),
    }


def optimize_pwsh(
    *,
    scope: Literal["auto", "user", "all"] = "auto",
    dry_run: bool = False,
    prune_module_path: bool = False,
    defender: bool = True,
    benchmark: bool = True,
    iterations: int = 5,
    backup_path: Path | None = None,
    overwrite_backup: bool = False,
) -> OptimizationReport:
    """Run all aggressive PowerShell 7 optimizations and return a structured report."""
    pwsh_path = find_pwsh_executable()
    pshome = detect_pshome(pwsh_path) if pwsh_path else None
    ps_version = query_pwsh_version(pwsh_path) if pwsh_path else None
    admin = is_admin()
    report = OptimizationReport(
        pwsh_path=pwsh_path,
        pshome=pshome,
        ps_version=ps_version,
        is_admin=admin,
    )

    user_cfg_path = get_user_config_path()
    sys_cfg_path = get_system_config_path(pshome) if pshome else None
    rt_cfg_path = (pshome / "pwsh.runtimeconfig.json") if pshome else None

    if benchmark and pwsh_path is not None:
        report.before_bench = benchmark_pwsh_startup(pwsh_path, iterations=iterations)

    b_path = backup_path or default_backup_path()
    if not dry_run:
        snapshot = _capture_backup_snapshot(
            env_names=list(OPTIMIZED_ENV_VARS.keys()),
            user_config=user_cfg_path,
            system_config=sys_cfg_path,
            runtime_config=rt_cfg_path,
        )
        if save_backup(b_path, snapshot, overwrite=overwrite_backup):
            report.backup_path = b_path

    # 1. Persistent environment variables
    report.env_changes.extend(
        set_registry_env_vars(OPTIMIZED_ENV_VARS, scope="user", dry_run=dry_run)
    )
    apply_system = scope == "all" or (scope == "auto" and admin)
    if apply_system and is_windows() and admin:
        report.env_changes.extend(
            set_registry_env_vars(OPTIMIZED_ENV_VARS, scope="machine", dry_run=dry_run)
        )
    if not dry_run:
        broadcast_env_change()

    # 2. powershell.config.json (User + System when writable)
    cfg_builder = lambda existing: build_powershell_config(  # noqa: E731
        existing, prune_module_path=prune_module_path, pshome=pshome
    )
    report.config_changes.append(apply_json_config(user_cfg_path, cfg_builder, dry_run=dry_run))
    if apply_system and sys_cfg_path is not None:
        report.config_changes.append(apply_json_config(sys_cfg_path, cfg_builder, dry_run=dry_run))

    # 3. pwsh.runtimeconfig.json (when writable)
    if apply_system and rt_cfg_path is not None and rt_cfg_path.is_file():
        report.config_changes.append(
            apply_json_config(rt_cfg_path, build_runtime_config, dry_run=dry_run)
        )

    # 4. Windows Defender exclusions
    cache_root = get_cache_root()
    if defender and pwsh_path is not None and pshome is not None:
        ok, note = add_defender_exclusions(pwsh_path, pshome, cache_root, dry_run=dry_run)
        report.defender_excluded = ok
        report.defender_note = note

    # 5. Cache cleanup & PSReadLine history trimming
    report.removed_cache_dirs = cleanup_stale_version_caches(
        cache_root, ps_version, dry_run=dry_run
    )
    for hist_path in get_psreadline_history_paths():
        if trim_psreadline_history(hist_path, dry_run=dry_run):
            report.trimmed_history_files.append(hist_path)

    # 6. PATH & profile audits
    if pshome is not None:
        report.path_warnings = audit_path_order(pshome)
    if pwsh_path is not None:
        report.profile_notes = audit_profiles(pwsh_path)

    # 7. Cache warmup & post-optimization benchmark
    if not dry_run and pwsh_path is not None:
        report.warmed_up = warmup_pwsh_caches(pwsh_path)
    if benchmark and pwsh_path is not None and not dry_run:
        report.after_bench = benchmark_pwsh_startup(pwsh_path, iterations=iterations)

    return report


def _print_report(report: OptimizationReport, *, dry_run: bool) -> None:
    prefix = "[DRY-RUN] " if dry_run else ""
    print(f"\n=== {prefix}PowerShell 7 (pwsh) Optimization Report ===")
    print(f"pwsh:       {report.pwsh_path or 'NOT FOUND'}")
    print(f"pshome:     {report.pshome or 'N/A'}")
    print(f"version:    {report.ps_version or 'unknown'}")
    print(f"elevated:   {report.is_admin}")
    if report.backup_path:
        print(f"backup:     {report.backup_path}")

    changed_env = [c for c in report.env_changes if c.changed]
    print(f"\n[Environment Variables] {len(changed_env)}/{len(report.env_changes)} updated:")
    for c in report.env_changes:
        mark = "*" if c.changed else "="
        print(f"  {mark} [{c.scope}] {c.name}={c.new_value} (was: {c.old_value!r})")

    print("\n[Config Files]")
    for cfg in report.config_changes:
        detail = f" ({cfg.error})" if cfg.error else ""
        print(f"  - {cfg.path}: {cfg.status}{detail}")

    if report.defender_note:
        print(f"\n[Windows Defender] {report.defender_note}")

    print(f"\n[Cache Cleanup] Removed {len(report.removed_cache_dirs)} stale version folder(s)")
    for d in report.removed_cache_dirs:
        print(f"  - {d}")

    if report.trimmed_history_files:
        print(f"\n[PSReadLine History] Trimmed {len(report.trimmed_history_files)} oversized file(s)")
        for h in report.trimmed_history_files:
            print(f"  - {h}")

    if report.path_warnings:
        print("\n[PATH Warnings]")
        for w in report.path_warnings:
            print(f"  ! {w}")

    if report.profile_notes:
        print("\n[Profile Audit]")
        for n in report.profile_notes:
            print(f"  - {n}")

    if report.warmed_up:
        print("\n[Cache Warmup] StartupProfileData & ModuleAnalysisCache warmed.")

    if report.before_bench:
        b = report.before_bench
        print(f"\n[Benchmark Before] avg={b.avg_ms:.1f} ms  min={b.min_ms:.1f} ms  max={b.max_ms:.1f} ms")
    if report.after_bench:
        a = report.after_bench
        print(f"[Benchmark After]  avg={a.avg_ms:.1f} ms  min={a.min_ms:.1f} ms  max={a.max_ms:.1f} ms")
        if report.before_bench and report.before_bench.avg_ms > 0:
            delta = report.before_bench.avg_ms - a.avg_ms
            pct = (delta / report.before_bench.avg_ms) * 100.0
            print(f"[Speedup]          {delta:+.1f} ms ({pct:+.1f}%)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggressively optimize Windows PowerShell 7+ (pwsh) startup and runtime config."
    )
    parser.add_argument(
        "--scope",
        choices=("auto", "user", "all"),
        default="auto",
        help="Target scope: 'user' (HKCU + user config), 'all' (also $PSHOME + HKLM), or 'auto' (default).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show all planned changes without modifying registry or files.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print current pwsh optimization status as JSON and exit.",
    )
    parser.add_argument(
        "--restore",
        action="store_true",
        help="Restore settings from the saved backup snapshot.",
    )
    parser.add_argument(
        "--prune-module-path",
        action="store_true",
        help="Set pruned PSModulePath in powershell.config.json (drops missing/empty module dirs).",
    )
    parser.add_argument(
        "--no-defender",
        action="store_true",
        help="Skip adding Windows Defender exclusions even when elevated.",
    )
    parser.add_argument(
        "--no-benchmark",
        action="store_true",
        help="Skip before/after pwsh startup latency benchmarks.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
        help="Number of benchmark iterations (default: 5).",
    )
    parser.add_argument(
        "--backup-path",
        type=Path,
        default=None,
        help="Custom path for backup snapshot JSON.",
    )
    parser.add_argument(
        "--overwrite-backup",
        action="store_true",
        help="Overwrite an existing backup snapshot before applying changes.",
    )
    args = parser.parse_args(argv)

    if args.status:
        status = collect_status(find_pwsh_executable())
        print(orjson.dumps(status, option=orjson.OPT_INDENT_2).decode("utf-8"))
        return 0

    b_path = args.backup_path or default_backup_path()
    if args.restore:
        ok = restore_backup(b_path, dry_run=args.dry_run)
        if ok:
            print(f"{'[DRY-RUN] Would restore' if args.dry_run else 'Restored'} settings from {b_path}.")
            return 0
        return 1

    report = optimize_pwsh(
        scope=args.scope,
        dry_run=args.dry_run,
        prune_module_path=args.prune_module_path,
        defender=not args.no_defender,
        benchmark=not args.no_benchmark,
        iterations=args.iterations,
        backup_path=b_path,
        overwrite_backup=args.overwrite_backup,
    )
    _print_report(report, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
