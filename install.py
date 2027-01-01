#!/usr/bin/env python3
"""Install script for the project using uv."""

import argparse
import contextlib
import csv
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple


def _get_rg_version() -> str:
    """Return the expected ripgrep version from kimi_cli._ripgrep_common."""
    try:
        from kimi_cli._ripgrep_common import RG_VERSION
        return RG_VERSION
    except ImportError:
        pass
    # If a partial kimi_cli is already cached in sys.modules (e.g. from a global
    # Python environment that has an unrelated kimi_cli), Python will not re-import
    # it even after adding the source path.  Clean up before retrying.
    for key in list(sys.modules):
        if key == "kimi_cli" or key.startswith("kimi_cli."):
            del sys.modules[key]
    src_path = Path(__file__).resolve().parent / "kimi-cli" / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))
    from kimi_cli._ripgrep_common import RG_VERSION
    return RG_VERSION


def _get_rtk_version() -> str:
    """Return the expected rtk version from kimi_cli._rtk_common."""
    try:
        from kimi_cli._rtk_common import RTK_VERSION
        return RTK_VERSION
    except ImportError:
        pass
    # Clean up any partial kimi_cli in sys.modules (same rationale as above).
    for key in list(sys.modules):
        if key == "kimi_cli" or key.startswith("kimi_cli."):
            del sys.modules[key]
    src_path = Path(__file__).resolve().parent / "kimi-cli" / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))
    from kimi_cli._rtk_common import RTK_VERSION
    return RTK_VERSION


def command_exists(cmd: str) -> bool:
    return shutil.which(cmd) is not None


# Set to True when the script is invoked with ``-y``/``--yes``: every yes/no
# prompt is then answered affirmatively without user input.
_ASSUME_YES = False


def _ask_yes_no(prompt: str, default: bool = True) -> bool:
    """Ask the user a yes/no question.

    When the script was invoked with ``-y``/``--yes`` (or in non-interactive
    environments such as CI pipelines) the affirmative answer is returned
    immediately so the script does not hang.
    """
    if _ASSUME_YES:
        return True
    if not sys.stdin.isatty():
        return default

    suffix = " [Y/n]: " if default else " [y/N]: "
    try:
        answer = input(prompt + suffix).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return default

    if not answer:
        return default
    return answer in ("y", "yes")


def run_command(
    cmd: list[str],
    description: str,
    env: dict[str, str] | None = None,
) -> bool:
    """Run *cmd*, returning True on exit code 0.

    *env* replaces the child environment (pass ``None`` to inherit).  The
    installer uses it to strip index overrides or to request the OS certificate
    store for a single retry without mutating ``os.environ``.
    """
    print(f"\n▶ {description} ...")
    try:
        result = subprocess.run(cmd, check=False, env=env)
        if result.returncode != 0:
            print(f"\n❌ Command failed: {' '.join(cmd)}")
            return False
        print(f"✅ {description} completed.")
        return True
    except Exception as e:
        print(f"\n❌ Error running command: {' '.join(cmd)}")
        print(f"   Details: {e}")
        return False


def _install_coreutils() -> tuple[bool, bool]:
    """Check existence and install coreutils (Windows only).

    Returns (was_installed, should_restart_shell).
    """
    if sys.platform != "win32":
        return False, False

    if command_exists("cat.exe"):
        print("✅ Coreutils is already installed, skipping.")
        return False, False

    if not _ask_yes_no("Microsoft Coreutils was not found. Install Coreutils?"):
        print("⏭️  Skipping Coreutils installation.")
        return False, False

    coreutils_script = Path(__file__).parent / "scripts" / "install_coreutils.py"
    if not coreutils_script.exists():
        print(f"⚠️  install_coreutils.py not found at {coreutils_script}, skipping.")
        return False, False

    try:
        scripts_dir = str(coreutils_script.parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import install_coreutils  # type: ignore[import-untyped]

        print("\n▶ Installing coreutils ...")
        result = install_coreutils.install_coreutils()
        if result:
            print(f"✅ Coreutils installed at {result}.")
            return True, True
        else:
            print("⚠️  Coreutils installation was not successful (non-fatal).")
            return False, False
    except Exception as e:
        print(f"⚠️  Could not install coreutils: {e}")
        return False, False

def _install_git() -> tuple[bool, bool]:
    """Prompt for and install Git if needed (cross-platform).

    If ``git`` is already on PATH it is skipped without any version check.
    Otherwise ``scripts/install_git.py`` installs it into a directory that
    is already on PATH (e.g. ``/usr/bin`` or ``C:\\Windows``) and reports
    where it was installed.

    Returns (was_installed, should_restart_shell).
    """
    if command_exists("git"):
        print("✅ Git is already installed, skipping.")
        return False, False

    if not _ask_yes_no("Git was not found. Install Git?"):
        print("⏭️  Skipping Git installation.")
        return False, False

    git_script = Path(__file__).parent / "scripts" / "install_git.py"
    if not git_script.exists():
        print(f"⚠️  install_git.py not found at {git_script}, skipping.")
        return False, False

    try:
        scripts_dir = str(git_script.parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import install_git

        print("\n▶ Installing Git ...")
        result = install_git.install_git()
        if result:
            print(f"✅ Git installed at {result}.")
            return True, True
        else:
            print("⚠️  Git installation was not successful (non-fatal).")
            return False, False
    except Exception as e:
        print(f"⚠️  Could not install Git: {e}")
        return False, False


def _shared_bin_path(bin_name: str) -> Path:
    """Return the expected shared bin path for *bin_name*."""
    if share_dir := os.getenv("KIMI_SHARE_DIR"):
        return Path(share_dir) / "bin" / bin_name
    return Path.home() / ".kimi" / "bin" / bin_name


def _get_installed_binary_version(binary: Path, timeout: float = 5.0) -> str | None:
    """Run ``binary --version`` and extract a semver version string."""
    try:
        result = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        output = result.stdout or result.stderr
        if not output:
            return None
        # Match first occurrence of X.Y.Z
        m = re.search(r"(\d+\.\d+\.\d+)", output)
        return m.group(1) if m else None
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return None


def _install_ripgrep() -> tuple[bool, bool]:
    """Prompt for and install ripgrep if needed (cross-platform).

    Returns (was_installed, should_restart_shell).
    """
    bin_name = "rg.exe" if sys.platform == "win32" else "rg"
    share_bin = _shared_bin_path(bin_name)

    if share_bin.is_file():
        expected_version = _get_rg_version()
        installed_version = _get_installed_binary_version(share_bin)
        if installed_version == expected_version:
            print(f"✅ Ripgrep {expected_version} is already installed in shared bin, skipping.")
            return False, False
        else:
            installed_str = installed_version or "unknown"
            print(f"⚠️  Ripgrep found but version is {installed_str}, expected {expected_version}.")
            if not _ask_yes_no("Reinstall Ripgrep to the expected version?"):
                print("⏭️  Skipping Ripgrep reinstall.")
                return False, False
            # Remove the stale binary so the install function actually replaces it.
        try:
            share_bin.unlink()
        except OSError:
            pass

        # Fall through to the download/install block below

    if not _ask_yes_no("Ripgrep was not found. Install Ripgrep?"):
        print("⏭️  Skipping Ripgrep installation.")
        return False, False

    rg_script = Path(__file__).parent / "scripts" / "install_ripgrep.py"
    if not rg_script.exists():
        print(f"⚠️  install_ripgrep.py not found at {rg_script}, skipping.")
        return False, False

    try:
        scripts_dir = str(rg_script.parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import install_ripgrep

        print("\n▶ Installing Ripgrep ...")
        result = install_ripgrep.install_ripgrep()
        if result:
            expected_version = _get_rg_version()
            print(f"✅ Ripgrep installed at {result} (version {expected_version}).")
            return True, True
        else:
            print("⚠️  Ripgrep installation was not successful (non-fatal).")
            return False, False
    except Exception as e:
        print(f"⚠️  Could not install Ripgrep: {e}")
        return False, False


def _install_rtk() -> tuple[bool, bool]:
    """Prompt for and install rtk if needed (cross-platform).

    Returns (was_installed, should_restart_shell).
    """
    bin_name = "rtk.exe" if sys.platform == "win32" else "rtk"
    share_bin = _shared_bin_path(bin_name)

    if share_bin.is_file():
        expected_version = _get_rtk_version()
        installed_version = _get_installed_binary_version(share_bin)
        if installed_version == expected_version:
            print(f"✅ rtk {expected_version} is already installed in shared bin, skipping.")
            return False, False
        else:
            installed_str = installed_version or "unknown"
            print(f"⚠️  rtk found but version is {installed_str}, expected {expected_version}.")
            if not _ask_yes_no("Reinstall rtk to the expected version?"):
                print("⏭️  Skipping rtk reinstall.")
                return False, False
            # Remove the stale binary so the install function actually replaces it.
        try:
            share_bin.unlink()
        except OSError:
            pass

        # Fall through to the download/install block below

    if not _ask_yes_no("rtk (reasoning toolkit) was not found. Install rtk?"):
        print("⏭️  Skipping rtk installation.")
        return False, False

    rtk_script = Path(__file__).parent / "scripts" / "install_rtk.py"
    if not rtk_script.exists():
        print(f"⚠️  install_rtk.py not found at {rtk_script}, skipping.")
        return False, False

    try:
        scripts_dir = str(rtk_script.parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import install_rtk

        print("\n▶ Installing rtk ...")
        result = install_rtk.install_rtk()
        if result:
            expected_version = _get_rtk_version()
            print(f"✅ rtk installed at {result} (version {expected_version}).")
            return True, True
        else:
            print("⚠️  rtk installation was not successful (non-fatal).")
            return False, False
    except Exception as e:
        print(f"⚠️  Could not install rtk: {e}")
        return False, False


# ---------------------------------------------------------------------------
# Package-index fallbacks (PyPI mirrors) for uv / pip
# ---------------------------------------------------------------------------
# Every network step of the installer (``uv sync``, ``uv tool install`` and the
# ``pip install uv`` bootstrap) needs a reachable PyPI index.  The project
# declares ``mirrors.aliyun.com`` as its default index, and real installs fail
# when that mirror answers ``403 Forbidden`` (throttling / region rules) or when
# ``pypi.org`` aborts the TLS handshake behind a filtering proxy — the exact
# errors reported by users.  Instead of failing the whole install, the installer
# probes the well-known PyPI endpoints over HTTP and retries the command against
# every reachable one, then falls back to a resolve-free (``--frozen``) and
# finally a cache-only (``--offline``) sync.
_UV_PYPI_INDEX = "https://pypi.org/simple"
_INDEX_PROBE_TIMEOUT = 6.0
# How many mirrors a single fallback stage will try before giving up (keeps the
# worst case — every index broken — under a couple of minutes).
_MAX_INDEX_FALLBACKS = 4

# (display name, simple-index URL); the declared order is the fallback order.
# Official PyPI comes first (most complete), then the mirrors most used in the
# networks where pypi.org is filtered.
_UV_INDEX_MIRRORS: tuple[tuple[str, str], ...] = (
    ("PyPI", _UV_PYPI_INDEX),
    ("Tsinghua TUNA", "https://pypi.tuna.tsinghua.edu.cn/simple"),
    ("USTC", "https://mirrors.ustc.edu.cn/pypi/simple"),
    ("Tencent Cloud", "https://mirrors.cloud.tencent.com/pypi/simple"),
    ("Huawei Cloud", "https://repo.huaweicloud.com/repository/pypi/simple"),
    ("BFSU", "https://mirrors.bfsu.edu.cn/pypi/web/simple"),
    ("Aliyun", "https://mirrors.aliyun.com/pypi/simple"),
    ("Douban", "https://pypi.doubanio.com/simple"),
)

# Environment variables that would otherwise override or duplicate an index
# passed explicitly by the installer.
_UV_INDEX_ENV_VARS = (
    "UV_INDEX",
    "UV_INDEX_URL",
    "UV_DEFAULT_INDEX",
    "UV_EXTRA_INDEX_URL",
)

# Hosts the user explicitly allowed to skip TLS verification (``--insecure-host``);
# applied to uv (``--allow-insecure-host``) and pip (``--trusted-host``).
_INSECURE_HOSTS: list[str] = []

# Cached reachability probe result (None = not probed yet in this process).
_INDEX_PROBE_CACHE: list[tuple[str, str]] | None = None


class _UvAttempt(NamedTuple):
    """One ``uv`` command line tried by the installer."""

    description: str
    args: list[str]
    clear_index_env: bool = False
    system_certs: bool = False
    index_ref: tuple[str, str] | None = None


def _normalize_index(url: str) -> str:
    """Return a comparable form of an index URL (trailing slash / case blind)."""
    return url.strip().rstrip("/").lower()


def _uv_insecure_args() -> list[str]:
    """Return ``--allow-insecure-host`` flags for the user-provided hosts."""
    args: list[str] = []
    for host in _INSECURE_HOSTS:
        args.extend(["--allow-insecure-host", host])
    return args


def _run_env(*, clear_index_env: bool = False, system_certs: bool = False) -> dict[str, str]:
    """Return the child environment for a ``uv`` / ``pip`` invocation.

    *clear_index_env* drops the ``UV_*`` index variables so the index passed on
    the command line is the only candidate.  *system_certs* asks uv to trust the
    OS certificate store instead of its bundled webpki roots — required behind
    corporate TLS-interception proxies, where the bundled roots do not match.
    Both spellings (``UV_SYSTEM_CERTS`` / the older ``UV_NATIVE_TLS``) are set so
    every uv vintage honours the request.
    """
    env = dict(os.environ)
    if system_certs:
        env["UV_SYSTEM_CERTS"] = "1"
        env["UV_NATIVE_TLS"] = "1"
    if clear_index_env:
        for name in _UV_INDEX_ENV_VARS:
            env.pop(name, None)
    return env


def _index_probe_url(index_url: str) -> str:
    """Return the URL used to probe *index_url*."""
    return index_url.rstrip("/") + "/pip/"


def _probe_index(index_url: str, timeout: float = _INDEX_PROBE_TIMEOUT) -> bool:
    """Return True when *index_url* is reachable over the network.

    The probe answers "can this host be talked to at all?" — DNS, TCP and TLS
    must work.  HTTP status codes are deliberately not interpreted strictly:
    mirrors throttle the probe path (aliyun answers ``403`` to some clients while
    serving uv fine), so any status below 500 still proves the route works.
    Server errors (5xx) mean the index itself is broken, and connection-level
    failures (TLS handshake aborts, timeouts, DNS errors) mean it is unreachable.
    """
    url = _index_probe_url(index_url)
    headers = {"User-Agent": "kimi-agent-install/1.0"}
    for method in ("HEAD", "GET"):
        try:
            request = urllib.request.Request(url, headers=headers, method=method)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = int(getattr(response, "status", 0) or response.getcode() or 0)
                return status < 500
        except urllib.error.HTTPError as exc:
            # The host answered, so TCP/TLS work; only a 5xx means it is broken.
            return exc.code < 500
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            # Some mirrors drop ``HEAD``: retry once with ``GET`` before writing
            # the index off.
            continue
    return False


def _probe_indexes(
    candidates: Sequence[tuple[str, str]] | None = None,
    timeout: float = _INDEX_PROBE_TIMEOUT,
) -> list[tuple[str, str]]:
    """Probe *candidates* concurrently, returning the reachable ones in order."""
    pool_candidates = list(_UV_INDEX_MIRRORS if candidates is None else candidates)
    if not pool_candidates:
        return []

    results: dict[str, bool] = {}
    with ThreadPoolExecutor(max_workers=min(8, len(pool_candidates))) as executor:
        futures = {
            executor.submit(_probe_index, url, timeout): url for _, url in pool_candidates
        }
        for future in as_completed(futures):
            url = futures[future]
            try:
                results[url] = bool(future.result())
            except Exception:  # pragma: no cover - a probe must never break install
                results[url] = False
    return [(name, url) for name, url in pool_candidates if results.get(url)]


def _reachable_indexes(
    *,
    refresh: bool = False,
    candidates: Sequence[tuple[str, str]] | None = None,
) -> list[tuple[str, str]]:
    """Return the reachable PyPI endpoints, probing at most once per run."""
    global _INDEX_PROBE_CACHE
    if _INDEX_PROBE_CACHE is None or refresh:
        pending = list(_UV_INDEX_MIRRORS if candidates is None else candidates)
        print("🔎 Probing package indexes: " + ", ".join(name for name, _ in pending))
        _INDEX_PROBE_CACHE = _probe_indexes(candidates)
        if _INDEX_PROBE_CACHE:
            print("   ✅ Reachable: " + ", ".join(name for name, _ in _INDEX_PROBE_CACHE))
        else:
            print("   ⚠️  No package index answered the reachability probe.")
    return list(_INDEX_PROBE_CACHE)


def _reset_index_probe_cache() -> None:
    """Forget the probe result (used by tests and by ``--index-url`` runs)."""
    global _INDEX_PROBE_CACHE
    _INDEX_PROBE_CACHE = None


def _print_index_hint(index: tuple[str, str]) -> None:
    """Tell the user which mirror rescued the install and how to pin it."""
    name, url = index
    shown = url if name == url else f"{name} ({url})"
    print(f"\n💡 Dependencies were resolved through {shown}.")
    print("   If your default index keeps failing, pin this one:")
    print(f"     uv sync --default-index {url}")
    print(f"     UV_DEFAULT_INDEX={url}")


def _print_index_troubleshooting() -> None:
    """Print the actionable summary shown when every index attempt failed."""
    mirrors = "\n".join(
        f"        python install.py --index-url {url}   # {name}"
        for name, url in _UV_INDEX_MIRRORS[1:4]
    )
    print(
        "\n❌ Every package-index attempt failed.\n"
        "   The machine cannot reach a PyPI index (or a proxy is intercepting TLS).\n"
        "   Things to try, in order:\n"
        "   1. Pick a mirror that works in your network:\n"
        f"{mirrors}\n"
        "   2. Behind a proxy: set HTTPS_PROXY / HTTP_PROXY and NO_PROXY for internal\n"
        "      hosts (PowerShell: $env:HTTPS_PROXY=\"http://host:port\").\n"
        "   3. Corporate TLS interception: re-run with --insecure-host <mirror-host>\n"
        "      (or run `uv sync --system-certs` manually).\n"
        "   4. Already synced once: python install.py --offline (uses the uv cache only).\n"
        "   5. Skip mirror probing: python install.py --no-index-fallback\n"
    )


def _pip_preamble_candidates() -> list[list[str]]:
    """Return the pip command lines to try, most specific first."""
    candidates: list[list[str]] = [[sys.executable, "-m", "pip"]]
    for name in ("pip3", "pip"):
        # Skip pip executables that are not on PATH (sys.executable always exists).
        if shutil.which(name) is not None:
            candidates.append([name])
    return candidates


def _pip_install_packages(
    packages: Sequence[str],
    description: str,
    *,
    index_url: str | None = None,
    extra_args: Sequence[str] = (),
    use_mirrors: bool = True,
) -> bool:
    """``pip install`` *packages*, retrying over the same mirrors as uv.

    The TLS failures seen with ``pip install uv`` (``SSL: UNEXPECTED_EOF``)
    happen before any uv code runs, so the bootstrap needs the same index
    fallback as the sync itself.
    """
    indexes: list[tuple[str, str | None]] = []
    if index_url:
        indexes.append((f"index {index_url}", index_url))
    indexes.append(("default index", None))
    if use_mirrors:
        for mirror_name, mirror_url in _reachable_indexes():
            if index_url and _normalize_index(index_url) == _normalize_index(mirror_url):
                continue
            indexes.append((f"mirror {mirror_name}", mirror_url))
            if len(indexes) >= _MAX_INDEX_FALLBACKS:
                break

    for index_name, candidate_url in indexes:
        for preamble in _pip_preamble_candidates():
            cmd = [
                *preamble,
                "install",
                *packages,
                "--timeout",
                "30",
                "--disable-pip-version-check",
            ]
            if candidate_url:
                cmd += ["--index-url", candidate_url]
            for host in _INSECURE_HOSTS:
                cmd += ["--trusted-host", host]
            cmd += list(extra_args)
            if run_command(cmd, f"{description} ({index_name})"):
                return True
    return False


def _install_uv(index_url: str | None = None, *, use_mirrors: bool = True) -> bool:
    """Ensure ``uv`` is available, installing it with pip if necessary.

    Detection order:
    1. ``uv`` already on PATH -> done.
    2. ``<current python> -m pip install uv`` (falls back to ``pip3`` / ``pip``),
       retried against every reachable PyPI mirror.
    3. Re-check PATH after installation.

    Returns True if uv is (or became) available.
    """
    if command_exists("uv"):
        return True

    print("⚠️  'uv' is not installed. Trying 'pip install uv' ...")

    installed = _pip_install_packages(
        ["uv"],
        "Installing uv with pip",
        index_url=index_url,
        use_mirrors=use_mirrors,
    )

    if not installed:
        print(
            "⚠️  Could not install uv via pip.\n"
            "   Please install uv manually: https://docs.astral.sh/uv"
        )
        return False

    if command_exists("uv"):
        print("✅ uv is now installed.")
        return True

    # pip reported success but uv is not on PATH yet (e.g. user-base Scripts/bin
    # dir is missing from PATH). Give the user a concrete hint.
    print(
        "⚠️  uv was installed by pip but is not on PATH yet.\n"
        "   Try restarting your shell, or install uv manually: https://docs.astral.sh/uv"
    )
    return False


# ---------------------------------------------------------------------------
# kimix_base native runtime (download + unpack into bin/)
# ---------------------------------------------------------------------------

# Release metadata for the kimix_base native runtime (runtime_py.pyd on
# Windows / runtime_py.so on Linux & macOS).
# The release asset naming rule is:
#   kimix_base-<platform>-<arch>-<version>.zip
# e.g. kimix_base-windows-x64-0.1.0.zip under
# https://github.com/Sikao-Engine/KimiX-native/releases/download/Release/...

KIMIX_BASE_VERSION = (Path(__file__).parent / 'KIMIX_NATIVE_VERSION').read_text(encoding='utf-8', errors='replace').strip()
KIMIX_BASE_RELEASE_URL = (
    "https://github.com/Sikao-Engine/KimiX-native/releases/download/Release"
)


def _native_files() -> tuple[str, ...]:
    """Compiled-extension file name(s) shipped by kimix_base for this platform.

    Mirrors kimix-base publish.py: Windows ships the CPython extension under
    its native ``.pyd`` name; Linux/macOS must use the ``.so`` suffix (CPython
    on those platforms only imports ``*.so`` modules).
    """
    if sys.platform == "win32":
        return ("runtime_py.pyd",)
    return ("runtime_py.so",)


KIMIX_BASE_NATIVE_FILES = _native_files()


def _kimix_native_version_path() -> Path:
    """Return the path to the repo-root ``KIMIX_NATIVE_VERSION`` config file.

    The shim and loader fallback version strings read this file so the
    pure-Python fallback reports the same version as the compiled runtime.
    """
    return Path(__file__).resolve().parent / "KIMIX_NATIVE_VERSION"


def _sync_kimix_native_version(version: str) -> bool:
    """Write *version* to the repo-root version config file.

    Keeping this file in sync with ``KIMIX_BASE_VERSION`` lets runtime code
    report a consistent version when the native extension is unavailable.
    The file is only touched when the version actually changes.
    """
    path = _kimix_native_version_path()
    try:
        current = path.read_text(encoding="utf-8").strip() if path.exists() else None
        if current == version:
            return True
        path.write_text(f"{version}\n", encoding="utf-8")
        print(f"✅ Synced kimix-native version file: {path.name} -> {version}")
        return True
    except OSError as exc:
        print(f"⚠️  Could not write {path}: {exc}")
        return False


def _kimix_base_platform_arch() -> tuple[str, str]:
    """Detect ``(platform, arch)`` for the kimix_base archive name rule.

    Supported platforms: windows / macos / linux.
    Supported architectures: x64 / x86 / arm64.
    """
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        arch = "x64"
    elif machine in ("aarch64", "arm64"):
        arch = "arm64"
    elif machine in ("x86", "i386", "i686"):
        arch = "x86"
    else:
        raise RuntimeError(f"Unsupported architecture for kimix_base: {machine}")

    if sys.platform == "win32":
        os_name = "windows"
    elif sys.platform == "darwin":
        os_name = "macos"
    elif sys.platform.startswith("linux"):
        os_name = "linux"
    else:
        raise RuntimeError(f"Unsupported platform for kimix_base: {sys.platform}")
    return os_name, arch


def _kimix_base_archive_name(
    os_name: str, arch: str, version: str = KIMIX_BASE_VERSION
) -> str:
    """Return the release archive file name (``kimix_base-<platform>-<arch>-<version>.zip``)."""
    return f"kimix_base-{os_name}-{arch}-{version}.zip"


def _kimix_base_download_url(
    os_name: str, arch: str, version: str = KIMIX_BASE_VERSION
) -> str:
    """Return the full download URL for the kimix_base release archive."""
    return f"{KIMIX_BASE_RELEASE_URL}/{_kimix_base_archive_name(os_name, arch, version)}"


def _download_request(
    url: str,
    extra_headers: dict[str, str] | None = None,
    method: str | None = None,
) -> "urllib.request.Request":
    """Build an HTTP request with the installer's User-Agent."""
    headers = {"User-Agent": "kimi-agent-install/1.0"}
    if extra_headers:
        headers.update(extra_headers)
    return urllib.request.Request(url, headers=headers, method=method)


def _download_once(
    url: str,
    dest: Path,
    timeout: float = 300.0,
    extra_headers: dict[str, str] | None = None,
) -> None:
    """Download *url* to *dest* with a progress indicator.

    *extra_headers* are merged into the request (the fallback needs
    ``Accept: application/octet-stream`` for the GitHub API asset endpoint).

    Raises urllib.error.HTTPError / urllib.error.URLError on failure.
    """
    with urllib.request.urlopen(
        _download_request(url, extra_headers), timeout=timeout
    ) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        with open(dest, "wb") as fh:
            while True:
                chunk = resp.read(64 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = min(100, int(downloaded * 100 / total))
                    sys.stdout.write(f"\r  {pct}%")
                    sys.stdout.flush()
        print()  # newline after the progress line


def _kimix_base_api_release_url() -> str:
    """Return the GitHub API URL for the kimix_base ``Release`` tag.

    ``github.com`` release downloads redirect to Azure blob storage.  From some
    networks the *github.com* hop itself is intermittently unreachable (connect
    timeouts / resets) while ``api.github.com`` stays healthy, so the fallback
    resolves the asset through the GitHub API and downloads from the CDN host
    directly (bypassing the flaky ``github.com`` hop).
    """
    return (
        "https://api.github.com/repos/Sikao-Engine/KimiX-native/releases/tags/Release"
    )


def _kimix_base_fallback_url(archive_name: str) -> str | None:
    """Resolve *archive_name* to a direct CDN download URL via the GitHub API.

    Returns the release *asset* API URL (``/releases/assets/<id>``).  That
    endpoint redirects straight to ``release-assets.githubusercontent.com`` when
    opened with ``Accept: application/octet-stream`` — unlike
    ``browser_download_url``, which points back at the same flaky
    ``github.com`` download hop that the primary attempts already failed on.
    """
    api_url = _kimix_base_api_release_url()
    print("   Looking up direct asset URL via GitHub API ...")
    try:
        with urllib.request.urlopen(_download_request(api_url), timeout=30) as resp:
            release = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"   ⚠️  GitHub API lookup failed: {exc}")
        return None
    for asset in release.get("assets", []):
        if asset.get("name") == archive_name:
            asset_url = asset.get("url")
            if isinstance(asset_url, str) and asset_url:
                print(f"   Resolved direct asset URL: {asset_url}")
                return asset_url
    print(f"   ⚠️  Asset {archive_name!r} not found in the Release tag.")
    return None


def _download_file(url: str, dest: Path) -> None:
    """Download *url* to *dest*, retrying on transient network failures.

    The primary source (``github.com`` release redirect) is retried because
    from some networks the route to ``github.com`` is intermittently
    blackholed (connect timeouts / connection resets) — the exact failure seen
    downloading the kimix_base native runtime.  After the retries are
    exhausted a GitHub-API-resolved direct CDN URL is attempted as a fallback
    that bypasses the flaky ``github.com`` hop entirely.

    Raises urllib.error.HTTPError / urllib.error.URLError on failure.
    """
    max_attempts = 3
    backoff = 1.0
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            if attempt == 1:
                print(f"   Downloading {url}")
            else:
                print(f"   Retry {attempt}/{max_attempts} ...")
            _download_once(url, dest)
            return
        except urllib.error.HTTPError:
            # Authoritative response (e.g. 404/403): not transient, propagate.
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            print(f"   ⚠️  Download attempt {attempt}/{max_attempts} failed: {exc}")
            if attempt < max_attempts:
                time.sleep(backoff)
                backoff *= 2
    # Transient-route escape hatch: resolve the asset through the GitHub API and
    # download straight from the CDN blob host, bypassing the flaky github.com hop.
    archive_name = Path(url).name
    fallback = _kimix_base_fallback_url(archive_name)
    if fallback is None:
        if last_error is None:
            last_error = urllib.error.URLError(f"failed to download {url}")
        raise last_error
    print(f"   Downloading via direct CDN fallback: {fallback}")
    try:
        _download_once(
            fallback, dest, extra_headers={"Accept": "application/octet-stream"}
        )
        return
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise exc from last_error


def _extract_zip(archive: Path, dest: Path) -> None:
    """Extract a ``.zip`` archive into *dest* (created if missing).

    Uses the standard-library ``zipfile`` module — the same dependency-free
    approach as the ripgrep/rtk installers
    (``kimi_cli._ripgrep_common._extract_rg_archive``) — so no third-party
    package is required.
    """
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(path=dest)
    except zipfile.BadZipFile as exc:
        raise RuntimeError(
            f"Failed to extract {archive.name}: not a valid zip archive"
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to extract {archive.name}") from exc


# ---------------------------------------------------------------------------
# PowerShell 7 (``pwsh``) — required by the Windows shell tools
# ---------------------------------------------------------------------------
#
# ``kimi_cli`` drives agent shell commands through PowerShell 7 on Windows;
# Windows PowerShell 5.1 (``powershell.exe``) lacks the operators and native
# error handling the generated commands rely on.  The installer therefore makes
# a 7.x ``pwsh`` available:
#
#   1. already installed (``PATH``, ``C:\Program Files\PowerShell\7`` or the
#      shared ``bin`` directory) -> nothing to do;
#   2. ``winget install --id Microsoft.PowerShell --source winget`` -> the
#      official package installs and registers ``pwsh.exe`` itself;
#   3. winget missing/failed -> download the latest release ``.zip`` from GitHub
#      and unpack it into the shared ``bin`` directory (``<share>/bin``), which
#      is the directory the kimi shell tools already put first on their PATH.

POWERSHELL_MIN_MAJOR = 7
# Used when the newest release cannot be resolved (GitHub API rate limit, a
# blocked ``api.github.com``, ...).  Verified to exist:
# https://github.com/PowerShell/PowerShell/releases/download/v7.7.0/PowerShell-7.7.0-win-x64.zip
POWERSHELL_FALLBACK_VERSION = "7.7.0"
POWERSHELL_RELEASES_LATEST_URL = "https://github.com/PowerShell/PowerShell/releases/latest"
POWERSHELL_API_LATEST_URL = "https://api.github.com/repos/PowerShell/PowerShell/releases/latest"
POWERSHELL_RELEASE_DOWNLOAD_URL = (
    "https://github.com/PowerShell/PowerShell/releases/download/v{version}"
    "/PowerShell-{version}-win-{arch}.zip"
)
# The GUI-less archive is ~115 MB, so give the transfer and the MSI room.
POWERSHELL_DOWNLOAD_TIMEOUT = 900.0
POWERSHELL_DOWNLOAD_ATTEMPTS = 3
WINGET_POWERSHELL_INSTALL_TIMEOUT = 900.0
_POWERSHELL_COMPAT_LAYER_WARNING = (
    "⚠️  WARNING: The pwsh tool will go through the PowerShell 5.1 compatibility layer "
    "(powershell.exe with PowerShell 7 syntax downgraded via pwsh_transform), which may "
    "change command behavior."
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse to follow redirects so the ``Location`` header stays readable."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


def _parse_version(text: str) -> tuple[int, int, int] | None:
    """Extract ``(major, minor, patch)`` from *text* (first ``X.Y[.Z]``)."""
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", text or "")
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)


def _format_version(version: tuple[int, int, int]) -> str:
    """Render a ``(major, minor, patch)`` tuple as ``X.Y.Z``."""
    return ".".join(str(part) for part in version)


def _powershell_arch() -> str:
    """Map :func:`platform.machine` to the PowerShell release asset arch."""
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "x64"
    if machine in ("aarch64", "arm64"):
        return "arm64"
    if machine in ("x86", "i386", "i686"):
        return "x86"
    raise RuntimeError(f"Unsupported architecture for PowerShell 7: {platform.machine()}")


def _powershell_archive_name(version: str, arch: str) -> str:
    """Return the release asset name (``PowerShell-<version>-win-<arch>.zip``)."""
    return f"PowerShell-{version}-win-{arch}.zip"


def _powershell_download_url(version: str, arch: str) -> str:
    """Return the release download URL for *version* and *arch*."""
    return POWERSHELL_RELEASE_DOWNLOAD_URL.format(version=version, arch=arch)


def _powershell_install_dir() -> Path:
    """Directory the zip fallback unpacks into (the shared ``bin`` directory).

    ``_shared_bin_path("pwsh.exe")`` names the executable, so its parent is the
    directory that has to receive the whole distribution — ``pwsh.exe`` plus its
    sibling ``*.dll`` files and ``Modules`` tree.
    """
    return _shared_bin_path("pwsh.exe").parent


def _powershell_candidate_paths() -> list[Path]:
    """Return well-known ``pwsh.exe`` locations, most authoritative first.

    ``PATH`` wins so an MSI/Store install is preferred, then the versioned
    ``PowerShell\7`` install directories, then the shared ``bin`` directory
    used by the zip fallback.
    """
    candidates: list[Path] = []
    if on_path := shutil.which("pwsh.exe") or shutil.which("pwsh"):
        candidates.append(Path(on_path))
    candidates.append(Path(r"C:\Program Files\PowerShell\7\pwsh.exe"))
    candidates.append(Path(r"C:\Program Files (x86)\PowerShell\7\pwsh.exe"))
    candidates.append(_shared_bin_path("pwsh.exe"))
    return candidates


def _powershell_version(binary: Path, timeout: float = 30.0) -> tuple[int, int, int] | None:
    """Return the version reported by ``binary --version``, or None."""
    try:
        result = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return None
    return _parse_version(result.stdout or result.stderr or "")


def _is_app_execution_alias(path: Path) -> bool:
    """Return True for Store *app execution alias* stubs (0-byte reparse points).

    Running such a stub without the backing package launches the Microsoft
    Store, so it must never be probed like a real executable.
    """
    try:
        return path.is_file() and path.stat().st_size == 0
    except OSError:
        return False


def _find_powershell7() -> tuple[Path, tuple[int, int, int]] | None:
    """Return the first usable PowerShell 7+ executable, or None.

    Each existing candidate is asked for its version (``pwsh --version``), so a
    legacy 5.1 install or a stale binary cannot satisfy the check.
    """
    seen: set[str] = set()
    for candidate in _powershell_candidate_paths():
        try:
            key = os.path.normcase(os.path.abspath(candidate))
        except (OSError, ValueError):
            key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if not candidate.is_file() or _is_app_execution_alias(candidate):
            continue
        version = _powershell_version(candidate)
        if version is None:
            continue
        if version[0] >= POWERSHELL_MIN_MAJOR:
            return candidate, version
        print(
            f"⚠️  Found {candidate} but it reports PowerShell "
            f"{_format_version(version)}; PowerShell {POWERSHELL_MIN_MAJOR}.x or "
            "newer is required."
        )
    return None


def _refresh_windows_path_from_registry() -> None:
    """Append ``PATH`` entries from the Windows registry to this process.

    ``winget`` updates the *persistent* environment, so a freshly installed
    ``pwsh.exe`` is invisible to ``shutil.which`` inside the already-running
    installer.  Existing entries keep their order (and therefore their
    precedence); only missing ones are appended.
    """
    if sys.platform != "win32":
        return
    current = os.environ.get("PATH", "")
    known = {
        os.path.normcase(os.path.normpath(os.path.expandvars(entry.strip())))
        for entry in current.split(os.pathsep)
        if entry.strip()
    }
    extra: list[str] = []
    for hive, sub_key in (("user", _USER_PATH_REG_KEY), ("system", _SYSTEM_PATH_REG_KEY)):
        value, _ = _read_registry_path(hive, sub_key)
        for entry in (value or "").split(os.pathsep):
            entry = entry.strip()
            if not entry:
                continue
            expanded = os.path.expandvars(entry)
            key = os.path.normcase(os.path.normpath(expanded))
            if key in known:
                continue
            known.add(key)
            extra.append(expanded)
    if extra:
        os.environ["PATH"] = (
            os.pathsep.join([current, *extra]) if current else os.pathsep.join(extra)
        )


def _powershell_latest_version_from_redirect() -> str | None:
    """Resolve the newest release from the ``releases/latest`` redirect.

    Preferred over the REST API: no authentication and no rate limit.
    """
    request = _download_request(POWERSHELL_RELEASES_LATEST_URL, method="HEAD")
    opener = urllib.request.build_opener(_NoRedirectHandler())
    location: str | None = None
    try:
        with opener.open(request, timeout=30) as response:
            location = response.headers.get("Location")
    except urllib.error.HTTPError as exc:
        # A 3xx surfaces here because redirects are deliberately not followed.
        location = exc.headers.get("Location") if exc.headers else None
    if not location:
        return None
    match = re.search(r"/tag/v?(\d+\.\d+\.\d+)", location)
    return match.group(1) if match else None


def _powershell_latest_version_from_api() -> str | None:
    """Resolve the newest release version through the GitHub REST API."""
    with urllib.request.urlopen(
        _download_request(POWERSHELL_API_LATEST_URL), timeout=30
    ) as response:
        release = json.loads(response.read().decode("utf-8"))
    tag = release.get("tag_name") if isinstance(release, dict) else None
    if not isinstance(tag, str):
        return None
    version = _parse_version(tag)
    return _format_version(version) if version else None


def _powershell_latest_version() -> str:
    """Resolve the latest PowerShell release version (e.g. ``7.7.0``)."""
    for resolver in (
        _powershell_latest_version_from_redirect,
        _powershell_latest_version_from_api,
    ):
        try:
            version = resolver()
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            print(f"   ⚠️  {resolver.__name__} failed: {exc}")
            continue
        if version:
            return version
    print(
        "   ⚠️  Could not resolve the latest PowerShell release; "
        f"falling back to {POWERSHELL_FALLBACK_VERSION}."
    )
    return POWERSHELL_FALLBACK_VERSION


def _download_powershell_archive(url: str, dest: Path) -> None:
    """Download the PowerShell release zip, retrying transient failures.

    Raises urllib.error.HTTPError / urllib.error.URLError on failure (the HTTP
    status is authoritative, e.g. 404 for a release without that asset).
    """
    backoff = 1.0
    last_error: Exception | None = None
    for attempt in range(1, POWERSHELL_DOWNLOAD_ATTEMPTS + 1):
        if attempt == 1:
            print(f"   Downloading {url}")
        else:
            print(f"   Retry {attempt}/{POWERSHELL_DOWNLOAD_ATTEMPTS} ...")
        try:
            _download_once(url, dest, timeout=POWERSHELL_DOWNLOAD_TIMEOUT)
            return
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            print(f"   ⚠️  Download attempt {attempt}/{POWERSHELL_DOWNLOAD_ATTEMPTS} failed: {exc}")
            if attempt < POWERSHELL_DOWNLOAD_ATTEMPTS:
                time.sleep(backoff)
                backoff *= 2
    if last_error is None:
        last_error = urllib.error.URLError(f"failed to download {url}")
    raise last_error


def _ensure_shared_bin_on_path(bin_dir: Path) -> bool:
    """Make *bin_dir* reachable through ``PATH`` so ``pwsh`` resolves by name.

    On Windows the per-user ``Path`` is updated (no admin rights needed);
    elsewhere a hint is printed because the installer never edits shell
    profiles.  Returns True when the directory is reachable.
    """
    if os.name == "nt":
        return _register_tool_bin_on_windows_path(
            bin_dir, purpose="so 'pwsh' works from any directory"
        )
    return _report_tool_bin_not_on_path(bin_dir)


def _install_powershell_from_github(
    install_dir: Path | None = None,
    *,
    register_path: bool = True,
) -> bool:
    """Download the latest PowerShell release zip and unpack it into ``bin``.

    The archive is extracted into *install_dir* (default:
    :func:`_powershell_install_dir`, i.e. the shared ``bin`` directory), so
    ``pwsh.exe`` lands next to its sibling ``*.dll`` files and ``Modules`` tree.
    ``register_path=False`` skips the persistent PATH registry edit (the caller
    resolves ``pwsh.exe`` by absolute path or already prepends the shared bin
    directory to child ``PATH``).

    Returns True when a working PowerShell 7.x was installed.
    """
    try:
        arch = _powershell_arch()
    except RuntimeError as exc:
        print(f"⚠️  {exc}")
        return False

    target_dir = install_dir if install_dir is not None else _powershell_install_dir()
    versions = [_powershell_latest_version()]
    if POWERSHELL_FALLBACK_VERSION not in versions:
        versions.append(POWERSHELL_FALLBACK_VERSION)

    for version in versions:
        url = _powershell_download_url(version, arch)
        print(f"\n▶ Downloading PowerShell {version} ({arch}) from GitHub ...")
        with tempfile.TemporaryDirectory(prefix="kimi-pwsh-") as tmp_dir:
            archive = Path(tmp_dir) / _powershell_archive_name(version, arch)
            try:
                _download_powershell_archive(url, archive)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                print(f"   ⚠️  Could not download {url}: {exc}")
                continue
            print(f"▶ Unpacking PowerShell into {target_dir} ...")
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                _extract_zip(archive, target_dir)
            except (RuntimeError, OSError) as exc:
                print(f"   ⚠️  Could not unpack the archive: {exc}")
                continue

        pwsh = target_dir / "pwsh.exe"
        installed = _powershell_version(pwsh)
        if installed is None or installed[0] < POWERSHELL_MIN_MAJOR:
            print(f"   ⚠️  {pwsh} was not usable after unpacking.")
            continue
        print(f"✅ PowerShell {_format_version(installed)} unpacked into {target_dir} ({pwsh}).")
        if register_path:
            _ensure_shared_bin_on_path(target_dir)
        return True

    print("⚠️  Could not install PowerShell 7 from GitHub.")
    return False


@contextlib.contextmanager
def _powershell_local_install_lock(timeout: float = 900.0):
    """Serialize local PowerShell zip installs across concurrent processes.

    Uses a 1-byte ``msvcrt`` lock on a lock file in the temp directory on Windows
    (a no-op elsewhere).  Prevents two agents starting for the first time from
    extracting the ~115 MB distribution into the same local directory at once.
    """
    if sys.platform != "win32" or os.name != "nt":
        yield
        return

    import msvcrt

    lock_path = Path(tempfile.gettempdir()) / "kimi-pwsh-local-install.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    locked = False
    try:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            fh.write(b"\0")
            fh.flush()
        deadline = time.monotonic() + timeout
        while True:
            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for the PowerShell install lock.")
                time.sleep(0.5)
        yield
    finally:
        if locked:
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        fh.close()


def install_powershell_local(
    install_dir: Path | None = None,
    *,
    register_path: bool = False,
) -> str | None:
    """Download and install PowerShell 7.x into a local directory (no winget/UAC).

    This is the non-interactive entry point used by both ``install.py
    --install-powershell-local`` and the runtime ``pwsh`` tool on its first
    process start when PowerShell 7 is missing.  The default target is the local
    shared ``bin`` directory (``$KIMI_SHARE_DIR/bin`` or ``~/.kimi/bin``), which
    is already first on ``PATH`` for processes spawned by the agent tools.

    The caller is responsible for asking the user's consent beforehand.  The
    function is idempotent and safe across concurrent processes (cross-process
    file lock + re-check of an existing local ``pwsh.exe``).

    Returns the path to the usable ``pwsh.exe`` on success, or ``None`` on failure.
    """
    if sys.platform != "win32":
        print("⚠️  Local PowerShell zip installation is only supported on Windows.")
        return None

    target_dir = install_dir if install_dir is not None else _powershell_install_dir()
    local_pwsh = target_dir / "pwsh.exe"

    try:
        with _powershell_local_install_lock():
            if local_pwsh.is_file() and not _is_app_execution_alias(local_pwsh):
                existing = _powershell_version(local_pwsh)
                if existing is not None and existing[0] >= POWERSHELL_MIN_MAJOR:
                    print(
                        f"✅ PowerShell {_format_version(existing)} is already installed "
                        f"locally at {local_pwsh}, skipping download."
                    )
                    return str(local_pwsh)

            if not _install_powershell_from_github(
                install_dir=target_dir, register_path=register_path
            ):
                return None
    except (TimeoutError, OSError, RuntimeError) as exc:
        print(f"⚠️  Local PowerShell installation failed: {exc}")
        return None

    if local_pwsh.is_file():
        return str(local_pwsh)
    return None


def _install_powershell_with_winget() -> bool:
    """Install PowerShell 7 through winget (the default, quickest path)."""
    if not command_exists("winget"):
        print("⏭️  winget is not available on this system.")
        return False

    command = [
        "winget",
        "install",
        "--id",
        "Microsoft.PowerShell",
        "--source",
        "winget",
        "--accept-package-agreements",
        "--accept-source-agreements",
    ]
    print(f"\n▶ {' '.join(command)} ...")
    try:
        result = subprocess.run(command, check=False, timeout=WINGET_POWERSHELL_INSTALL_TIMEOUT)
    except subprocess.TimeoutExpired:
        print("   ⚠️  winget timed out.")
        return False
    except (OSError, ValueError) as exc:
        print(f"   ⚠️  Could not run winget: {exc}")
        return False
    if result.returncode != 0:
        print(f"   ⚠️  winget exited with code {result.returncode}.")
        return False

    # winget only updates the persistent environment: refresh this process so the
    # freshly installed pwsh.exe is discoverable without a shell restart.
    _refresh_windows_path_from_registry()
    found = _find_powershell7()
    if found is None:
        print("   ⚠️  winget reported success but no PowerShell 7.x executable was found.")
        return False
    path, version = found
    print(f"✅ PowerShell {_format_version(version)} installed at {path}.")
    return True


def _install_powershell() -> tuple[bool, bool]:
    """Check for and install PowerShell 7.x (``pwsh``) on Windows.

    Tries winget first and falls back to unpacking the latest GitHub release zip
    into the shared ``bin`` directory.  Non-Windows platforms are a no-op.

    Returns (was_installed, should_restart_shell).
    """
    if sys.platform != "win32":
        return False, False

    found = _find_powershell7()
    if found is not None:
        path, version = found
        print(f"✅ PowerShell {_format_version(version)} is already installed ({path}), skipping.")
        return False, False

    print(
        "\n⚠️  PowerShell 7.x (pwsh) was not found; the pwsh tool prefers PowerShell 7.x "
        "over Windows PowerShell 5.1 (powershell.exe)."
    )
    if not _ask_yes_no("Install PowerShell 7.x?"):
        print("⏭️  Skipping PowerShell installation.")
        print(_POWERSHELL_COMPAT_LAYER_WARNING)
        return False, False

    installed = _install_powershell_with_winget()
    if not installed:
        print(
            "\n⚠️  winget could not install PowerShell 7; downloading the latest release instead ..."
        )
        installed = _install_powershell_from_github()
    if not installed:
        print(
            "⚠️  PowerShell 7 was not installed (non-fatal).\n"
            "   Install it manually: https://github.com/PowerShell/PowerShell/releases"
        )
        print(_POWERSHELL_COMPAT_LAYER_WARNING)
        return False, False
    return True, True


def _unlink_with_retry(path: Path, attempts: int = 5, delay: float = 1.0) -> None:
    """Delete *path*, retrying on transient Windows file locks (e.g. AV scans)."""
    for attempt in range(attempts):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


def _stage_native_files(src_dir: Path, dest_dir: Path) -> list[str]:
    """Copy the native artifacts found under *src_dir* into *dest_dir*.

    The release archive may place the compiled extension (``runtime_py.pyd``
    on Windows / ``runtime_py.so`` on Linux & macOS) at the archive root or
    inside a sub-directory, so the directory holding it is located by walking
    *src_dir*. The extension and any sibling ``*.dll`` runtime dependencies are
    then copied into *dest_dir* (the same layout contract as
    tools/sync_native.py: the extension at the root of ``bin/``). Returns the
    list of copied file names.
    """
    native_files = KIMIX_BASE_NATIVE_FILES
    pyd_dirs = sorted(
        d for d in src_dir.rglob("*") if d.is_dir() and (d / native_files[0]).is_file()
    )
    source = pyd_dirs[0] if pyd_dirs else src_dir
    if not (source / native_files[0]).is_file():
        raise RuntimeError(
            f"archive does not contain {' or '.join(native_files)} (checked {source})"
        )
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    locked: list[str] = []
    for name in sorted(os.listdir(source)):
        path = source / name
        if not path.is_file():
            continue
        if name in KIMIX_BASE_NATIVE_FILES or name.lower().endswith(".dll"):
            try:
                shutil.copy2(path, dest_dir / name)
                copied.append(name)
            except OSError:
                locked.append(name)
    if locked:
        raise RuntimeError(
            "cannot overwrite "
            + ", ".join(locked)
            + f" in {dest_dir}: the file(s) are in use by a running process "
            "(e.g. a kimix/agent session that loaded the native runtime from bin/). "
            "Close that process and re-run."
        )
    return copied


def _verify_native_binaries(bin_dir: Path) -> tuple[bool, str]:
    """Verify the staged native runtime in *bin_dir*.

    Checks that the compiled extension (``runtime_py.pyd`` on Windows /
    ``runtime_py.so`` on Linux & macOS) exists and that the ``kimix_native``
    shim can import it. ``KIMIX_NATIVE=1`` is forced so a broken/mismatched
    extension is an error instead of a silent pure-Python fallback.
    Returns ``(ok, version_or_error)``.
    """
    for name in KIMIX_BASE_NATIVE_FILES:
        if not (bin_dir / name).is_file():
            return False, f"missing {name}"
    code = (
        "import sys;"
        f"sys.path.insert(0, {str(bin_dir)!r});"
        "import kimix_native;"
        "assert kimix_native._native is not None, 'native extension failed to load';"
        "print(kimix_native.version())"
    )
    env = dict(os.environ)
    env["KIMIX_NATIVE"] = "1"
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env=env,
        )
    except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
        return False, f"verification command failed: {exc}"
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        return False, (detail[-1] if detail else f"exit code {result.returncode}")
    return True, result.stdout.strip()


def _install_kimix_native(bin_dir: Path | None = None, force: bool = False) -> bool:
    """Download the kimix_base native runtime and unpack it into ``bin/``.

    The archive name follows the rule
    ``kimix_base-<platform>-<arch>-<version>.zip`` (e.g.
    ``kimix_base-windows-x64-0.1.0.zip``). The ``.zip`` is downloaded to a
    temporary location, extracted, staged into *bin_dir* (default
    ``<repo>\bin`` — the same layout as the compiled extension
    ``runtime_py.pyd`` / ``runtime_py.so``), verified by importing the
    extension, and the downloaded archive is deleted on success.

    When the staged runtime already loads and its version matches
    ``KIMIX_BASE_VERSION`` the download is skipped; a version mismatch prompts
    a reinstall. Pass ``force=True`` to always re-download and re-install.

    Returns True when the runtime is installed (or was already installed and
    verified); False when skipped or failed (non-fatal, matching the other
    optional binary installers in this script).
    """
    if bin_dir is None:
        bin_dir = Path(__file__).resolve().parent / "bin"

    already, installed_version = _verify_native_binaries(bin_dir)
    if already and not force:
        if KIMIX_BASE_VERSION in installed_version:
            print("✅ kimix_base native runtime is already installed and verified, skipping.")
            return True
        print(
            f"⚠️  kimix_base native runtime found but version is {installed_version!r}, "
            f"expected {KIMIX_BASE_VERSION}."
        )
        if not _ask_yes_no("Reinstall kimix_base native runtime to the expected version?"):
            print("⏭️  Skipping kimix_base reinstall.")
            return False

    if not _ask_yes_no(
        f"kimix_base native runtime ({' or '.join(_native_files())}) was not "
        "found/verified. Download and install it?"
    ):
        print("⏭️  Skipping kimix_base native runtime installation.")
        return False

    try:
        os_name, arch = _kimix_base_platform_arch()
    except RuntimeError as exc:
        print(f"⚠️  {exc}")
        return False

    archive_name = _kimix_base_archive_name(os_name, arch)
    url = _kimix_base_download_url(os_name, arch)
    print(f"\n▶ Downloading kimix_base native runtime {KIMIX_BASE_VERSION} ({os_name}-{arch}) ...")
    print(f"   {url}")

    tmpdir: Path | None = None
    try:
        tmpdir = Path(tempfile.mkdtemp(prefix="kimi-kimix-base-"))
        archive_path = tmpdir / archive_name
        extract_dir = tmpdir / "extract"

        _download_file(url, archive_path)
        print(f"\n▶ Extracting {archive_name} ...")
        _extract_zip(archive_path, extract_dir)
        copied = _stage_native_files(extract_dir, bin_dir)
        print(f"   staged into {bin_dir}: {', '.join(copied)}")

        ok, message = _verify_native_binaries(bin_dir)
        if not ok:
            raise RuntimeError(f"verification failed: {message}")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        print(f"❌ Failed to download kimix_base native runtime: {exc}")
        if tmpdir is not None and archive_path.exists():
            print(f"   Downloaded archive kept at {archive_path} for debugging.")
        return False
    except (RuntimeError, OSError) as exc:
        print(f"❌ Failed to install kimix_base native runtime: {exc}")
        if tmpdir is not None and archive_path.exists():
            print(f"   Downloaded archive kept at {archive_path} for debugging.")
        return False

    # Success: delete the downloaded archive (only on success), then clean up.
    _unlink_with_retry(archive_path)
    print(f"🗑️  Removed downloaded archive {archive_path.name}.")
    shutil.rmtree(tmpdir, ignore_errors=True)

    print(f"✅ kimix_base native runtime {KIMIX_BASE_VERSION} installed and verified: {message}")
    return True


# ---------------------------------------------------------------------------
# PATH registration for the uv tool bin dir (``~/.local/bin``)
# ---------------------------------------------------------------------------

# ``uv tool install`` drops the ``kimix`` console script into uv's *tool bin
# directory*, which is ``<home>/.local/bin`` on every platform
# (``%USERPROFILE%\.local\bin`` on Windows).  When that directory is missing
# from the persistent ``Path`` environment variable, ``kimix`` only runs from
# inside the checkout — ``_ensure_tool_bin_on_path`` fixes that on Windows by
# registering the directory in the per-user environment (no admin rights),
# then notifying running processes so new shells pick it up right away.
_USER_PATH_REG_KEY = "Environment"
_SYSTEM_PATH_REG_KEY = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
# ctypes/ctypes.windll constants used by _broadcast_environment_change().
_HWND_BROADCAST = 0xFFFF
_WM_SETTINGCHANGE = 0x001A
_SMTO_ABORTIFHUNG = 0x0002
# Legacy tooling (and Windows versions before 10 1703) truncate the per-user
# ``Path`` value at 2047 characters — warn before silently making it longer.
_LEGACY_PATH_LIMIT = 2047


def _uv_tool_bin_dir() -> Path:
    """Return the directory ``uv tool install`` puts executables into.

    ``UV_TOOL_BIN_DIR`` wins (that is what uv itself honours), then uv's own
    answer (``uv tool dir --bin``, so customised uv config is respected), then
    the platform default: ``%USERPROFILE%\\.local\\bin`` on Windows and
    ``~/.local/bin`` / ``$XDG_BIN_HOME`` / ``$XDG_DATA_HOME/../bin`` elsewhere.
    """
    if override := os.getenv("UV_TOOL_BIN_DIR"):
        return Path(override).expanduser()

    uv = shutil.which("uv")
    if uv:
        try:
            result = subprocess.run(
                [uv, "tool", "dir", "--bin"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
            if result.returncode == 0 and lines:
                return Path(lines[-1]).expanduser()
        except (subprocess.TimeoutExpired, OSError, ValueError):
            pass  # fall back to the documented default below

    if sys.platform == "win32":
        # uv always uses ``%USERPROFILE%\.local\bin`` on Windows.
        return Path.home() / ".local" / "bin"
    if xdg_bin := os.getenv("XDG_BIN_HOME"):
        return Path(xdg_bin).expanduser()
    if xdg_data := os.getenv("XDG_DATA_HOME"):
        return Path(xdg_data).expanduser().parent / "bin"
    return Path.home() / ".local" / "bin"


def _path_entry_matches(entry: str, target: Path) -> bool:
    """Return True when the PATH *entry* points at *target*.

    Surrounding quotes, ``~``/``%VAR%`` references and redundant separators are
    tolerated; the comparison is case-insensitive on Windows (via
    :func:`os.path.normcase`).
    """
    entry = entry.strip().strip('"').strip()
    if not entry:
        return False
    try:
        candidate = Path(os.path.expandvars(entry)).expanduser()
        resolved_candidate = os.path.normpath(os.path.abspath(candidate))
        resolved_target = os.path.normpath(os.path.abspath(target))
    except (OSError, ValueError):
        return False
    return os.path.normcase(resolved_candidate) == os.path.normcase(resolved_target)


def _path_value_contains(path_value: str | None, target: Path) -> bool:
    """Return True when the ``;``/``:`` separated *path_value* lists *target*."""
    return any(_path_entry_matches(entry, target) for entry in (path_value or "").split(os.pathsep))


def _read_registry_path(hive: str, sub_key: str) -> tuple[str | None, int]:
    """Read the ``Path`` value of a registry environment key.

    *hive* is ``"user"`` (``HKCU``) or ``"system"`` (``HKLM``); importing
    :mod:`winreg` happens here so callers (and tests) never need it.  Returns
    ``(value, value_type)`` where the value is ``None`` when the key/value is
    missing or unreadable.  The value is returned *unexpanded* so
    ``%VAR%``-style references survive a read/modify/write cycle.
    """
    import winreg

    hive_handle = winreg.HKEY_CURRENT_USER if hive == "user" else winreg.HKEY_LOCAL_MACHINE
    try:
        with winreg.OpenKey(hive_handle, sub_key, 0, winreg.KEY_READ) as key:
            value, value_type = winreg.QueryValueEx(key, "Path")
    except OSError:
        return None, winreg.REG_EXPAND_SZ
    if not isinstance(value, str):
        return None, winreg.REG_EXPAND_SZ
    return value, int(value_type)


def _append_to_user_path(bin_dir: Path) -> bool:
    """Append *bin_dir* to the persistent per-user ``Path`` registry value.

    The existing value (and its registry type, ``REG_SZ`` vs ``REG_EXPAND_SZ``)
    is preserved verbatim — only the new entry is appended, so hand-crafted
    ``%USERPROFILE%`` references keep working.  Returns True on success.
    """
    import winreg

    current, current_type = _read_registry_path("user", _USER_PATH_REG_KEY)
    current = current or ""
    separator = "" if not current or current.endswith(os.pathsep) else os.pathsep
    new_value = f"{current}{separator}{bin_dir}"
    if len(new_value) > _LEGACY_PATH_LIMIT:
        print(
            f"⚠️  Your user PATH would grow to {len(new_value)} characters; legacy tools "
            f"truncate it at {_LEGACY_PATH_LIMIT}. Consider pruning unused entries."
        )
    value_type = current_type if current else winreg.REG_EXPAND_SZ
    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, _USER_PATH_REG_KEY, 0, winreg.KEY_SET_VALUE
        ) as key:
            winreg.SetValueEx(key, "Path", 0, value_type, new_value)
    except OSError as exc:
        print(f"⚠️  Could not write the user PATH registry value: {exc}")
        return False
    return True


def _broadcast_environment_change() -> bool:
    """Tell running processes (Explorer, terminals) that the environment changed.

    Best-effort: shells that are already running only re-read the environment
    when they receive ``WM_SETTINGCHANGE``.  Returns True when the broadcast was
    delivered; Windows-only and never raises.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        send_message_timeout = ctypes.windll.user32.SendMessageTimeoutW
        send_message_timeout.restype = ctypes.c_void_p
        send_message_timeout.argtypes = [
            ctypes.c_void_p,  # HWND
            ctypes.c_uint,  # UINT msg
            ctypes.c_size_t,  # WPARAM
            ctypes.c_wchar_p,  # LPARAM
            ctypes.c_uint,  # UINT fuFlags
            ctypes.c_uint,  # UINT uTimeout
            ctypes.POINTER(ctypes.c_size_t),  # PDWORD_PTR lpdwResult
        ]
        result = ctypes.c_size_t()
        delivered = send_message_timeout(
            _HWND_BROADCAST,
            _WM_SETTINGCHANGE,
            0,
            "Environment",
            _SMTO_ABORTIFHUNG,
            5000,
            ctypes.byref(result),
        )
        return bool(delivered)
    except Exception:
        # Locked-down ctypes / missing user32: the registry entry is still in
        # place, only already-running shells will need a manual restart.
        return False


def _register_tool_bin_on_windows_path(
    bin_dir: Path, purpose: str = "so 'kimix' works from any directory"
) -> bool:
    """Make sure *bin_dir* is on the persistent Windows ``Path``.

    Both the per-user and the machine-wide ``Path`` are inspected (a shell
    inherits their merged value); the directory is added to the per-user value
    because that needs no administrator rights.  Returns True when *bin_dir* is
    (now) on PATH.
    """
    if not bin_dir.is_dir():
        print(f"⏭️  {bin_dir} does not exist, skipping PATH registration.")
        return False

    user_path, _ = _read_registry_path("user", _USER_PATH_REG_KEY)
    if _path_value_contains(user_path, bin_dir):
        print(f"✅ {bin_dir} is already registered in your user PATH, skipping.")
        return True

    system_path, _ = _read_registry_path("system", _SYSTEM_PATH_REG_KEY)
    if _path_value_contains(system_path, bin_dir):
        print(f"✅ {bin_dir} is already provided by the system PATH, skipping.")
        return True

    print(f"\n▶ Registering {bin_dir} in your user PATH {purpose} ...")
    if not _append_to_user_path(bin_dir):
        print(
            "⚠️  Could not update the user PATH automatically.\n"
            f'   Add it manually: setx PATH "%PATH%;{bin_dir}"\n'
            "   or via System Properties → Environment Variables, then reopen your terminal."
        )
        return False

    _broadcast_environment_change()
    # Let the remainder of this process (and any tool it spawns) use it too.
    current = os.environ.get("PATH", "")
    if not _path_value_contains(current, bin_dir):
        os.environ["PATH"] = f"{current}{os.pathsep if current else ''}{bin_dir}"
    print(f"✅ Registered {bin_dir} in the user PATH environment variable.")
    print("   Open a new terminal (or restart your shell) for it to take effect.")
    return True


def _report_tool_bin_not_on_path(bin_dir: Path) -> bool:
    """POSIX fallback: only warn, never edit the user's shell rc files."""
    if _path_value_contains(os.environ.get("PATH"), bin_dir):
        print(f"✅ {bin_dir} is already on your PATH.")
        return True
    print(
        f"⚠️  {bin_dir} is not on your PATH, so 'kimix' will not run from other directories.\n"
        f'   Add it to your shell profile: export PATH="{bin_dir}:$PATH"'
    )
    return False


def _ensure_tool_bin_on_path(bin_dir: Path | None = None) -> bool:
    """Ensure the uv tool bin dir (holding the ``kimix`` executable) is on PATH.

    On Windows the directory is registered in the persistent user ``Path``
    environment variable automatically; on other platforms a hint is printed.
    Passing *bin_dir* is only used by tests.  Returns True when the directory is
    reachable without a manual change.
    """
    if bin_dir is None:
        bin_dir = _uv_tool_bin_dir()
    if sys.platform == "win32":
        return _register_tool_bin_on_windows_path(bin_dir)
    return _report_tool_bin_not_on_path(bin_dir)


# ---------------------------------------------------------------------------
# Removing a pre-existing ``kimix`` executable before ``uv tool install``
# ---------------------------------------------------------------------------
#
# ``uv tool install`` refuses to touch an executable it does not own::
#
#     error: Executable already exists: kimix.exe (use `--force` to overwrite)
#
# That happens whenever ``<uv tool bin dir>/kimix.exe`` survives from an older
# install (a manual copy, an uninstalled tool, an interrupted upgrade, …).  On
# Windows the file cannot be deleted while a process is still running it, so the
# stale copy is removed *before* the install: every running kimix process is
# force-terminated, then the executable is deleted forcibly (read-only attribute
# cleared, transient AV/handle locks retried).


def _kimix_executable_names() -> tuple[str, ...]:
    """Candidate file names of the ``kimix`` console script on this platform."""
    if sys.platform == "win32":
        # ``uv`` installs ``kimix.exe``; a stale POSIX-style wrapper may exist too.
        return ("kimix.exe", "kimix")
    return ("kimix",)


def _uv_tool_bin_dir_or_none() -> Path | None:
    """Return ``_uv_tool_bin_dir()`` or None when uv cannot be interrogated."""
    try:
        return _uv_tool_bin_dir()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _iter_kimix_executables(bin_dir: Path | None = None) -> list[Path]:
    """Locate existing kimix executables that would block ``uv tool install``.

    Only the *uv tool bin dir* is inspected — that is where uv's
    ``Executable already exists: kimix.exe`` collision happens.  Unrelated
    console scripts (e.g. this checkout's ``.venv/Scripts/kimix.exe``) live
    elsewhere and must not be touched.  Passing *bin_dir* is only used by tests.
    Never raises: an unreadable directory yields an empty list.
    """
    if bin_dir is None:
        bin_dir = _uv_tool_bin_dir_or_none()
        if bin_dir is None:
            return []

    wanted = {name.lower() for name in _kimix_executable_names()}
    try:
        entries = sorted(Path(bin_dir).iterdir())
    except OSError:
        return []

    found: list[Path] = []
    seen: set[str] = set()
    for entry in entries:
        # Windows file names are case-insensitive: match on the folded name.
        if entry.name.lower() not in wanted:
            continue
        try:
            if not entry.is_file():
                continue
            key = os.path.normcase(os.path.abspath(entry))
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        found.append(entry)
    return found


def _windows_kimix_pids() -> list[int]:
    """Parse ``tasklist`` for running ``kimix.exe`` process ids (best effort)."""
    pids: list[int] = []
    for image in ("kimix.exe", "kimix"):
        try:
            result = subprocess.run(
                ["tasklist", "/FI", f"IMAGENAME eq {image}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                errors="replace",  # tasklist/ps output is OEM-codepage
                timeout=30,
                check=False,
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
        for row in csv.reader((result.stdout or "").splitlines()):
            # Rows look like ``"kimix.exe","1234","Console","1","12,345 K"``;
            # the "no tasks are running" notice is a single non-CSV field.
            if len(row) < 2:
                continue
            if row[0].strip().strip('"').lower() != image:
                continue
            try:
                pids.append(int(row[1].strip().strip('"')))
            except ValueError:
                continue
    return sorted(set(pids))


def _posix_kimix_pids() -> list[int]:
    """Parse ``ps`` for running ``kimix`` process ids (best effort)."""
    try:
        result = subprocess.run(
            ["ps", "-A", "-o", "pid=,comm="],
            capture_output=True,
            text=True,
            errors="replace",  # ps output may contain non-UTF-8 locales
            timeout=30,
            check=False,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    pids: list[int] = []
    for line in (result.stdout or "").splitlines():
        pid_str, _, comm = line.strip().partition(" ")
        comm = comm.strip()
        if not comm or Path(comm).name.lower() != "kimix":
            continue
        try:
            pids.append(int(pid_str))
        except ValueError:
            continue
    return sorted(set(pids))


def _find_running_kimix_pids() -> list[int]:
    """Return the PIDs of every running kimix process (empty list on error)."""
    if sys.platform == "win32":
        return _windows_kimix_pids()
    return _posix_kimix_pids()


def _terminate_pid(pid: int) -> bool:
    """Force-terminate *pid*; returns True when the kill command succeeded."""
    if sys.platform == "win32":
        cmd = ["taskkill", "/F", "/T", "/PID", str(pid)]
    else:
        cmd = ["kill", "-9", str(pid)]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, errors="replace", timeout=30, check=False
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def _kill_running_kimix_processes(settle: float = 1.5) -> list[int]:
    """Force-terminate every running kimix process.

    Windows keeps an executable locked while a process runs it, so the processes
    holding the stale ``kimix.exe`` must die before it can be replaced.  A short
    *settle* pause lets the OS release the file handles.  Returns the PIDs that
    were successfully terminated.
    """
    pids = _find_running_kimix_pids()
    if not pids:
        return []
    joined = ", ".join(str(pid) for pid in pids)
    print(f"\n🛑 Force-terminating {len(pids)} running kimix process(es): {joined}")
    killed = [pid for pid in pids if _terminate_pid(pid)]
    failed = [pid for pid in pids if pid not in killed]
    if failed:
        print("   ⚠️  Could not terminate: " + ", ".join(str(pid) for pid in failed))
    if killed and settle > 0:
        time.sleep(settle)
    return killed


def _remove_file_forced(path: Path, attempts: int = 5, delay: float = 1.0) -> bool:
    """Delete *path* forcibly, surviving the read-only flag and transient locks."""
    for attempt in range(attempts):
        try:
            if sys.platform == "win32":
                # Clear the read-only attribute: ``unlink`` fails on it on Windows.
                try:
                    os.chmod(path, stat.S_IWRITE)
                except OSError:
                    pass
            _unlink_with_retry(path, attempts=1)
            return True
        except FileNotFoundError:
            return True
        except PermissionError:
            if attempt == attempts - 1:
                return False
            time.sleep(delay)
        except OSError:
            return False
    return False


def _force_remove_kimix_executable(bin_dir: Path | None = None) -> bool:
    """Remove stale kimix executables so ``uv tool install`` can recreate them.

    Terminates every running kimix process (their executables are locked on
    Windows) and then deletes each discovered ``kimix``/``kimix.exe`` file
    forcibly.  Returns True when no kimix executable is left behind, i.e. when
    ``uv tool install -e .`` no longer trips over
    ``Executable already exists: kimix.exe``.  Passing *bin_dir* is only used by
    tests.
    """
    targets = _iter_kimix_executables(bin_dir)
    if not targets:
        return True

    print("\n🧹 Removing pre-existing kimix executable(s) before uv tool install:")
    for target in targets:
        print(f"   • {target}")

    _kill_running_kimix_processes()

    remaining: list[Path] = []
    for target in targets:
        if _remove_file_forced(target):
            print(f"   ✅ deleted {target}")
        else:
            print(f"   ❌ could not delete {target}")
            remaining.append(target)
    return not remaining


def _repair_stale_venv_scripts(project_dir: Path) -> None:
    """Drop venv scripts left behind by a since-removed interpreter.

    A venv created by a since-removed Python installation retains the old
    interpreter path in pyvenv.cfg.  uv then fails while querying the venv
    before it can repair it.  Removing only Scripts lets uv rebuild the venv
    without unnecessarily discarding the rest of the project environment.
    """
    scripts_dir = project_dir / ".venv" / "Scripts"
    print(f"\n⚠️  uv sync failed. Removing stale virtual environment scripts: {scripts_dir}")
    try:
        shutil.rmtree(scripts_dir)
        print(f"✅ Removed {scripts_dir}.")
    except FileNotFoundError:
        print(f"ℹ️  {scripts_dir} does not exist; nothing to remove.")
    except OSError as exc:
        print(f"⚠️  Could not remove {scripts_dir}: {exc}")


def _uv_sync_index_attempts(
    *,
    index_url: str | None = None,
    reachable: Sequence[tuple[str, str]] = (),
) -> list[_UvAttempt]:
    """Post-repair ``uv sync`` attempts: the default index, then every mirror."""
    attempts: list[_UvAttempt] = []
    insecure = _uv_insecure_args()

    def add(
        description: str,
        extra: Sequence[str],
        *,
        clear_index_env: bool = False,
        index_ref: tuple[str, str] | None = None,
    ) -> None:
        attempts.append(
            _UvAttempt(
                description,
                ["uv", "sync", *extra, *insecure],
                clear_index_env,
                False,
                index_ref,
            )
        )

    add("Retrying dependency sync with uv", [])
    if index_url:
        add(
            f"Retrying dependency sync with uv (index: {index_url})",
            ["--default-index", index_url],
            clear_index_env=True,
            index_ref=(index_url, index_url),
        )
    seen = {_normalize_index(url) for url in ([index_url] if index_url else [])}
    for name, url in list(reachable)[:_MAX_INDEX_FALLBACKS]:
        if _normalize_index(url) in seen:
            continue
        seen.add(_normalize_index(url))
        add(
            f"Retrying dependency sync with uv (mirror: {name})",
            ["--default-index", url],
            clear_index_env=True,
            index_ref=(name, url),
        )
    return attempts


def _uv_sync_recovery_attempts(
    *,
    reachable: Sequence[tuple[str, str]] = (),
    lockfile_present: bool = False,
) -> list[_UvAttempt]:
    """Last-resort ``uv sync`` attempts: OS certs, lock-only, cache-only."""
    attempts: list[_UvAttempt] = []
    insecure = _uv_insecure_args()
    seen: set[str] = set()
    for name, url in list(reachable)[:_MAX_INDEX_FALLBACKS]:
        if _normalize_index(url) in seen:
            continue
        seen.add(_normalize_index(url))
        attempts.append(
            _UvAttempt(
                f"Retrying dependency sync with uv (mirror: {name}, OS certificate store)",
                ["uv", "sync", "--default-index", url, *insecure],
                True,
                True,
                (name, url),
            )
        )

    if lockfile_present:
        frozen_args = ["uv", "sync", "--frozen"]
        frozen_index: tuple[str, str] | None = None
        if reachable:
            frozen_index = (reachable[0][0], reachable[0][1])
            frozen_args += ["--default-index", reachable[0][1]]
        attempts.append(
            _UvAttempt(
                "Retrying dependency sync with uv (lock file only, --frozen)",
                [*frozen_args, *insecure],
                bool(frozen_index),
                False,
                frozen_index,
            )
        )

    attempts.append(
        _UvAttempt(
            "Retrying dependency sync with uv from the local cache (--offline)",
            ["uv", "sync", "--offline", *insecure],
        )
    )
    return attempts


def _sync_dependencies_with_uv(
    index_url: str | None = None,
    *,
    offline: bool = False,
    use_mirrors: bool = True,
) -> bool:
    """Sync dependencies, retrying across package indexes and cache-only modes.

    A plain ``uv sync`` (or the index the user passed) is always tried first so
    a healthy network behaves exactly as before.  Only when that fails does the
    installer repair the venv, probe the mirror list and retry against every
    reachable endpoint — from some networks ``pypi.org`` aborts the TLS
    handshake while every mirror works, and from others a single mirror answers
    ``403 Forbidden`` while PyPI is fine.
    """
    insecure = _uv_insecure_args()
    project_dir = Path(__file__).resolve().parent

    if offline:
        return run_command(
            ["uv", "sync", "--offline", *insecure],
            "Syncing dependencies with uv from the local cache (--offline)",
            env=_run_env(),
        )

    if index_url and run_command(
        ["uv", "sync", "--default-index", index_url, *insecure],
        f"Syncing dependencies with uv (index: {index_url})",
        env=_run_env(clear_index_env=True),
    ):
        return True

    if run_command(
        ["uv", "sync", *insecure],
        "Syncing dependencies with uv",
        env=_run_env(),
    ):
        return True

    _repair_stale_venv_scripts(project_dir)

    reachable = _reachable_indexes() if use_mirrors else []
    attempts = _uv_sync_index_attempts(index_url=index_url, reachable=reachable)
    attempts += _uv_sync_recovery_attempts(
        reachable=reachable,
        lockfile_present=(project_dir / "uv.lock").is_file(),
    )
    for attempt in attempts:
        if run_command(
            attempt.args,
            attempt.description,
            env=_run_env(
                clear_index_env=attempt.clear_index_env,
                system_certs=attempt.system_certs,
            ),
        ):
            if attempt.index_ref:
                _print_index_hint(attempt.index_ref)
            return True

    _print_index_troubleshooting()
    return False


def _install_tool_with_uv(
    index_url: str | None = None,
    *,
    offline: bool = False,
    use_mirrors: bool = True,
) -> bool:
    """Install the editable tool, retrying across package indexes.

    The retry order mirrors ``_sync_dependencies_with_uv``: the configured index
    first, then every reachable mirror, then the uv cache; a stale uv is only
    reinstalled with pip after all network attempts failed.
    """
    insecure = _uv_insecure_args()
    command = ["uv", "tool", "install", "-e", ".", *insecure]

    if offline:
        ok = run_command(
            [*command, "--offline"],
            "Installing tool in editable mode from the local cache (--offline)",
            env=_run_env(),
        )
        if not ok:
            print("\n💔 The tool could not be installed from the uv cache.")
        return ok

    if index_url and run_command(
        [*command, "--default-index", index_url],
        f"Installing tool in editable mode (index: {index_url})",
        env=_run_env(clear_index_env=True),
    ):
        return True

    if run_command(command, "Installing tool in editable mode", env=_run_env()):
        return True

    reachable = _reachable_indexes() if use_mirrors else []
    for name, url in reachable:
        if index_url and _normalize_index(index_url) == _normalize_index(url):
            continue
        if run_command(
            [*command, "--default-index", url],
            f"Installing tool in editable mode (mirror: {name})",
            env=_run_env(clear_index_env=True),
        ):
            _print_index_hint((name, url))
            return True

    if run_command(
        [*command, "--offline"],
        "Installing tool in editable mode from the local cache (--offline)",
        env=_run_env(),
    ):
        return True

    print(
        "\n⚠️  Tool installation failed on every package index. "
        "Reinstalling uv with pip before retrying ..."
    )
    if not _pip_install_packages(
        ["--upgrade", "uv"],
        "Reinstalling uv with pip",
        index_url=index_url,
        use_mirrors=use_mirrors,
    ):
        return False

    return run_command(command, "Retrying tool installation in editable mode", env=_run_env())


def main(argv: list[str] | None = None) -> int:
    global _ASSUME_YES

    parser = argparse.ArgumentParser(
        prog="install.py",
        description="Install script for the project using uv.",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Automatically answer 'yes' to all prompts.",
    )
    parser.add_argument(
        "--index-url",
        "--mirror",
        dest="index_url",
        metavar="URL",
        default=None,
        help=(
            "Prefer this PyPI-compatible index, e.g. "
            "https://pypi.tuna.tsinghua.edu.cn/simple (alias: --mirror). "
            "The other mirrors are still tried when it fails."
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Sync/install from the local uv cache only (no network access).",
    )
    parser.add_argument(
        "--no-index-fallback",
        dest="no_index_fallback",
        action="store_true",
        help="Do not probe or retry alternative PyPI mirrors when an index fails.",
    )
    parser.add_argument(
        "--insecure-host",
        dest="insecure_hosts",
        action="append",
        default=[],
        metavar="HOST",
        help=(
            "Allow TLS verification to be skipped for HOST (uv: "
            "--allow-insecure-host, pip: --trusted-host). Repeatable. Use it for "
            "corporate MITM proxies whose CA uv does not trust."
        ),
    )
    parser.add_argument(
        "--install-powershell-local",
        dest="install_powershell_local",
        action="store_true",
        help=(
            "Only download and unpack PowerShell 7.x into a local directory "
            "(default: shared bin dir ~/.kimi/bin or KIMI_SHARE_DIR/bin) without "
            "winget or interactive prompts, print PWSH_PATH=<exe>, and exit."
        ),
    )
    parser.add_argument(
        "--powershell-dir",
        dest="powershell_dir",
        metavar="DIR",
        default=None,
        help="Target directory for --install-powershell-local.",
    )
    args = parser.parse_args(argv)
    if args.yes:
        _ASSUME_YES = True
        print("🟢 '-y' detected: automatically accepting all prompts.")
    if args.install_powershell_local:
        target_dir = (
            Path(args.powershell_dir).expanduser() if args.powershell_dir else None
        )
        installed_pwsh = install_powershell_local(target_dir)
        if installed_pwsh:
            print(f"PWSH_PATH={installed_pwsh}")
            return 0
        return 1
    if args.insecure_hosts:
        _INSECURE_HOSTS.extend(args.insecure_hosts)
        print(f"🔓 TLS verification disabled for host(s): {', '.join(args.insecure_hosts)}")
    if args.index_url:
        print(f"🧭 Preferring package index: {args.index_url}")
    if args.offline:
        print("📴 Offline mode: only the local uv/pip cache will be used.")

    use_mirrors = not args.no_index_fallback

    # 1. Check if python or uv exists
    has_python = command_exists("python") or command_exists("python3")
    has_uv = command_exists("uv")

    if not has_python and not has_uv:
        print(
            "❌ Neither 'python' nor 'uv' was found in your environment.\n"
            "   Please install Python (https://python.org) or uv (https://docs.astral.sh/uv) manually,\n"
            "   then re-run this script."
        )
        return 1

    if not has_uv:
        if args.offline:
            print(
                "⚠️  Offline mode was requested but uv is missing; "
                "it can only be installed from the network or a local wheel."
            )
        has_uv = _install_uv(args.index_url, use_mirrors=use_mirrors)

    if not has_uv:
        print(
            "⚠️  'uv' is not installed. Attempting to proceed anyway...\n"
            "   For best results, consider installing uv: https://docs.astral.sh/uv"
        )

    # 2. Optional binary installations (before uv sync so they are available)
    coreutils_installed, cu_restart = _install_coreutils()
    # PowerShell 7 is the shell the Windows tools drive, so it is checked before
    # anything that may shell out to it.
    pwsh_installed, pwsh_restart = _install_powershell()
    rg_installed, rg_restart = _install_ripgrep()
    rtk_installed, rtk_restart = _install_rtk()
    git_installed, git_restart = _install_git()

    any_binary_installed = (
        coreutils_installed
        or pwsh_installed
        or git_installed
        or rg_installed
        or rtk_installed
    )
    needs_restart = cu_restart or pwsh_restart or git_restart or rg_restart or rtk_restart

    if any_binary_installed and needs_restart:
        print(
            "\n💡 One or more tools were freshly installed, which may have modified your PATH.\n"
            "   Please **restart your current shell/CLI process** before using these tools,\n"
            "   so that the updated PATH environment variable is loaded."
        )

    # 3. Run uv sync
    if _ask_yes_no("Sync dependencies with uv?"):
        if not _sync_dependencies_with_uv(
            args.index_url,
            offline=args.offline,
            use_mirrors=use_mirrors,
        ):
            print(
                "\n💔 Oops! Something went wrong while syncing dependencies.\n"
                "   Please check the error messages above and try again.\n"
                "   If your network blocks PyPI, retry with a mirror:\n"
                "     python install.py --index-url https://pypi.tuna.tsinghua.edu.cn/simple\n"
                "   If the issue persists, you may need to install dependencies manually."
            )
            return 1
    else:
        print("⏭️  Skipping uv sync. Dependencies may be out of date.")

    # 4. Keep the runtime version config in sync with KIMIX_BASE_VERSION so
    #    the Python fallback reports the same version as the compiled runtime.
    _sync_kimix_native_version(KIMIX_BASE_VERSION)

    # 5. Install the kimix_base native runtime (download + unpack into bin/)
    _install_kimix_native()

    # 6. Run uv tool install -e .
    if _ask_yes_no("Install tool in editable mode?"):
        # uv refuses to overwrite an executable it does not own:
        #   error: Executable already exists: kimix.exe (use `--force` to overwrite)
        # so kill the processes still running the old executable and force-delete
        # it before reinstalling.
        if not _force_remove_kimix_executable():
            print(
                "\n⚠️  A kimix executable could not be removed.\n"
                "   `uv tool install` may fail with 'Executable already exists';\n"
                "   close every kimix process and re-run, or use "
                "`uv tool install -e . --force`."
            )
        if not _install_tool_with_uv(
            args.index_url,
            offline=args.offline,
            use_mirrors=use_mirrors,
        ):
            print(
                "\n💔 Oops! Something went wrong while installing the tool.\n"
                "   Please check the error messages above and try again.\n"
                "   If the issue persists, you may need to install the tool manually."
            )
            return 1
    else:
        print("⏭️  Skipping uv tool install. The tool may not be available on PATH.")

    # 7. Make the ``kimix`` entry point reachable from any directory.  On
    #    Windows the uv tool bin dir (~/.local/bin) is registered in the
    #    persistent user PATH when it is missing, so ``kimix`` works in a new
    #    terminal without a manual environment-variable change.
    path_registered = _ensure_tool_bin_on_path()

    print("\n🎉 All done! The project has been installed successfully.")
    if path_registered:
        print(
            "💡 If 'kimix' is not recognised yet, open a new terminal so the "
            "updated PATH is loaded."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
