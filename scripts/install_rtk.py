"""Install rtk (reasoning toolkit) into the KIMI share directory.

This mirrors the download-and-extract logic used by ``kimi_cli.install`` so
that the same binary can be made available system-wide during project install.

Usage:
    python install_rtk.py                          # default install
    python install_rtk.py --version 0.43.0         # pin version
    python install_rtk.py --dir "D:\\Tools"         # custom bin dir
"""

from __future__ import annotations

import http.client
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

# ============================================================
# Import shared helpers. When this script is run before the
# package is installed (e.g. from the root install.py), locate
# the in-repo source tree and add it to sys.path.
# ============================================================


def _import_rtk_common():
    """Import ``kimi_cli._rtk_common`` from the installed package or source tree."""
    try:
        from kimi_cli import _rtk_common

        return _rtk_common
    except ImportError:
        pass

    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    src_path = repo_root / "kimi-cli" / "src"
    if src_path.is_dir():
        sys.path.insert(0, str(src_path))

    from kimi_cli import _rtk_common

    return _rtk_common


_rtk_common = _import_rtk_common()

# Global configuration
RTK_VERSION: str = _rtk_common.RTK_VERSION
"""rtk version to install when using the direct-download strategy."""

RTK_BASE_URL = _rtk_common.RTK_BASE_URL

_rtk_binary_name = _rtk_common._rtk_binary_name
_detect_target = _rtk_common._detect_rtk_target
_rtk_archive_name = _rtk_common._rtk_archive_name
_rtk_download_url = _rtk_common._rtk_download_url
_extract_rtk_archive = _rtk_common._extract_rtk_archive


def _get_share_dir() -> Path:
    """Get the KIMI share directory path."""
    if share_dir := os.getenv("KIMI_SHARE_DIR"):
        return Path(share_dir)
    return Path.home() / ".kimi"


INSTALL_DIR = _get_share_dir() / "bin"
"""Default directory for the rtk binary."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


_DOWNLOAD_CHUNK_SIZE = 64 * 1024
_DOWNLOAD_TIMEOUT = 60.0
_DOWNLOAD_MAX_ATTEMPTS = 10
_DOWNLOAD_MAX_BACKOFF = 15.0


def _content_range_start(value: str | None) -> int | None:
    """Extract the start offset from a ``Content-Range`` header (``bytes 10-99/100``)."""
    if not value or not value.startswith("bytes ") or "-" not in value:
        return None
    try:
        return int(value[len("bytes ") :].split("-", 1)[0])
    except ValueError:
        return None


def _content_range_total(value: str | None) -> int | None:
    """Extract the full size from a ``Content-Range`` header (``bytes 10-99/100`` or ``*/100``)."""
    if not value or not value.startswith("bytes ") or "/" not in value:
        return None
    raw = value.rsplit("/", 1)[1].strip()
    if not raw.isdigit():
        return None
    return int(raw)


def _download_once(url: str, dest: Path, timeout: float) -> None:
    """Download *url* to *dest*, resuming any bytes already present in *dest*.

    Keeps partial data on failure. If the server answers a ``Range`` request
    with ``200 OK`` (ranges unsupported), restarts cleanly from byte 0.
    """
    offset = dest.stat().st_size if dest.exists() else 0
    headers = {"User-Agent": "kimi-agent-install/1.0"}
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        range_start = _content_range_start(resp.headers.get("Content-Range"))

        if offset > 0 and status == 206 and range_start in (None, offset):
            mode = "ab"
            downloaded = offset
            total = _content_range_total(resp.headers.get("Content-Range"))
            if total is None:
                length = int(resp.headers.get("Content-Length") or 0)
                total = offset + length if length > 0 else None
        else:
            # Fresh download, or server ignored Range / mismatched Content-Range:
            # truncate partial file so we never mix bytes from two transfers.
            mode = "wb"
            downloaded = 0
            length = int(resp.headers.get("Content-Length") or 0)
            total = length if length > 0 else None

        showed_progress = False
        with open(dest, mode) as fh:
            while True:
                chunk = resp.read(_DOWNLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = min(100, int(downloaded * 100 / total))
                    sys.stdout.write(f"\r  {pct}%")
                    sys.stdout.flush()
                    showed_progress = True
        if showed_progress:
            print()  # newline after progress

        if total is not None and downloaded != total:
            raise urllib.error.ContentTooShortError(
                f"retrieval incomplete: got only {downloaded} out of {total} bytes",
                None,
            )


def _download_file(
    url: str,
    dest: Path,
    max_attempts: int = _DOWNLOAD_MAX_ATTEMPTS,
    timeout: float = _DOWNLOAD_TIMEOUT,
) -> None:
    """Download *url* to *dest* with HTTP Range resume, retry and backoff.

    Interrupted transfers keep the bytes already written to *dest* and resume
    from that offset on the next attempt. Authoritative 4xx responses (other
    than retryable 429 and stale-range 416) fail immediately.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: BaseException | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            _download_once(url, dest, timeout)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                # Local partial size no longer satisfies the server (or local
                # file is already complete). Check size; otherwise restart.
                total = _content_range_total(exc.headers.get("Content-Range"))
                local_size = dest.stat().st_size if dest.exists() else 0
                if total is not None and local_size == total:
                    print()
                    return
                if dest.exists():
                    dest.unlink()
            elif exc.code != 429 and exc.code < 500:
                raise
            last_error = exc
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
        ) as exc:
            last_error = exc

        if attempt < max_attempts:
            size = dest.stat().st_size if dest.exists() else 0
            print()
            print(
                f"  Download interrupted ({last_error}); "
                f"resuming from {size} bytes "
                f"(attempt {attempt + 1}/{max_attempts}) ...",
                file=sys.stderr,
            )
            time.sleep(min(2 ** (attempt - 1), _DOWNLOAD_MAX_BACKOFF))

    assert last_error is not None
    raise last_error


def _ensure_in_user_path(dirpath: str) -> None:
    """Add *dirpath* to the current user's PATH environment variable (persistent).

    Updates both the registry (Windows, for new processes) and the current
    process's ``os.environ`` so that ``shutil.which`` picks it up immediately.
    """
    # --- current process (immediate) ---
    current_path = os.environ.get("PATH", "")
    current_entries = [p.strip() for p in current_path.split(os.pathsep) if p.strip()]
    if dirpath not in current_entries:
        current_entries.append(dirpath)
        os.environ["PATH"] = os.pathsep.join(current_entries)

    # --- registry (persistent, Windows only) ---
    if sys.platform != "win32":
        return

    import winreg

    try:
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Environment",
            0,
            winreg.KEY_READ | winreg.KEY_WRITE,
        )
    except FileNotFoundError:
        return

    try:
        path_val, _ = winreg.QueryValueEx(key, "Path")
    except FileNotFoundError:
        path_val = ""

    entries = [p.strip() for p in path_val.split(";") if p.strip()]
    if dirpath in entries:
        winreg.CloseKey(key)
        return

    entries.append(dirpath)
    new_path = ";".join(entries)
    winreg.SetValueEx(key, "Path", 0, winreg.REG_EXPAND_SZ, new_path)
    winreg.CloseKey(key)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def install_rtk(
    version: str = RTK_VERSION,
    install_dir: str | Path | None = INSTALL_DIR,
) -> str | None:
    """Download and install rtk into *install_dir*.

    Parameters
    ----------
    version:
        rtk version string.
    install_dir:
        Directory to place the ``rtk`` / ``rtk.exe`` binary in.
        Defaults to ``<share_dir>/bin``.

    Returns
    -------
    The directory path on success, or ``None`` on failure.
    """
    bin_name = _rtk_binary_name()
    target_dir = Path(install_dir) if install_dir else INSTALL_DIR
    destination = target_dir / bin_name

    # Already installed in the target directory?
    if destination.is_file():
        print(f"rtk is already installed at {destination}.")
        _ensure_in_user_path(str(target_dir))
        return str(target_dir)

    # Already on PATH?  Still add target dir so the share binary takes priority.
    if shutil.which(bin_name):
        print(f"rtk is already on PATH ({shutil.which(bin_name)}).")
        _ensure_in_user_path(str(target_dir))
        return str(target_dir)

    try:
        target = _detect_target()
    except RuntimeError as exc:
        print(f"{exc}", file=sys.stderr)
        return None

    filename = _rtk_archive_name(target)
    url = _rtk_download_url(version, target)

    print(f"Downloading rtk {version} for {target} ...")
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory(prefix="kimi-rtk-") as tmpdir:
            archive_path = Path(tmpdir) / filename
            _download_file(url, archive_path)

            print(f"Extracting rtk to {target_dir} ...")
            _extract_rtk_archive(archive_path, destination, target, bin_name)
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        print(f"Failed to download rtk: {exc}", file=sys.stderr)
        return None
    except RuntimeError as exc:
        print(f"Failed to extract rtk archive: {exc}", file=sys.stderr)
        return None

    _ensure_in_user_path(str(target_dir))
    print(f"rtk installed at {destination}.")
    return str(target_dir)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Install rtk into the KIMI share directory.",
    )
    parser.add_argument(
        "--version",
        default=RTK_VERSION,
        help=f"rtk version (default: {RTK_VERSION})",
    )
    parser.add_argument(
        "--dir",
        dest="install_dir",
        default=INSTALL_DIR,
        help="Custom bin directory (default: <share_dir>/bin)",
    )
    args = parser.parse_args()

    result = install_rtk(version=args.version, install_dir=args.install_dir)
    sys.exit(0 if result else 1)
