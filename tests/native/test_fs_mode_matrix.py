"""Subprocess mode matrix for the FS kernel (kimix_native.fs + app helpers).

Modes: KIMIX_NATIVE=0, auto, 1, KIMIX_NATIVE_FS=0, missing binary, version
mismatch, stale extension lacking runtime_py.fs.  For each mode a small script
runs deterministic atomic write/append/encoding-failure operations through the
kimi-agent shared helpers (kimi_cli.utils.io / kaos.local / kimix_native.fs)
and prints a JSON digest of outputs/files/exception types:
  * pure-Python baseline (KIMIX_NATIVE=0) is the reference;
  * auto / 1 (fresh staged binary) produce identical output with native active;
  * KIMIX_NATIVE_FS=0 produces identical output with FS inactive;
  * missing binary / version mismatch / stale extension produce identical
    output to the pure-Python baseline (fallback);
  * KIMIX_NATIVE=1 with a missing binary still raises ImportError.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_BIN = _REPO / "bin"
_NATIVE_FILE = "runtime_py.pyd" if sys.platform == "win32" else "runtime_py.so"

pytestmark = pytest.mark.skipif(
    not (_BIN / _NATIVE_FILE).is_file(),
    reason="native runtime not staged — run 'python tools\\sync_native.py' first",
)

_MARKER = (_REPO / "KIMIX_NATIVE_VERSION").read_text(encoding="utf-8").strip()

_SCRIPT = r"""
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

repo = Path(sys.argv[1])
work = Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
sys.path.insert(0, str(repo / "kimi-cli" / "src"))

import kimi_cli.native_loader as _loader  # inserts the staged/default bin on sys.path
import kimix_native
from kimix_native import fs as fsmod

from kimi_cli.utils import io as io_mod
from kaos import local as local_mod

result = {}
try:
    result["io_active"] = bool(io_mod._fs_native_active())
except Exception:
    result["io_active"] = "error"
try:
    result["local_active"] = local_mod._native_fs_active() is not None
except Exception:
    result["local_active"] = "error"
result["shim_active"] = bool(fsmod.native_active())
result["disable_reason"] = bool(kimix_native.DISABLE_REASON)

d = work / "w"
d.mkdir(parents=True, exist_ok=True)

p = d / "f.bin"
result["w1"] = io_mod.atomic_write_bytes(p, b"alpha") is None
result["b1"] = p.read_bytes().decode("latin-1")
result["w2"] = io_mod.atomic_write_bytes(p, b"\x00\xff") is None
result["b2"] = p.read_bytes().hex()
result["w3"] = local_mod._atomic_write_bytes_sync(d / "l.txt", b"local")
result["lb"] = (d / "l.txt").read_bytes().decode("latin-1")

(d / "enc.txt").write_bytes(b"old")
try:
    io_mod.atomic_write_text(d / "enc.txt", "caf\u00e9", encoding="ascii")
    result["enc_err"] = "none"
except Exception as exc:
    result["enc_err"] = type(exc).__name__
result["enc_after"] = (d / "enc.txt").read_bytes().decode("latin-1")

try:
    io_mod.atomic_write_bytes(d / "missing" / "x.bin", b"x")
    result["missing_err"] = "none"
except Exception as exc:
    result["missing_err"] = type(exc).__name__
result["missing_exists"] = (d / "missing").exists()

adir = d / "adir"
adir.mkdir()
try:
    io_mod.atomic_write_bytes(adir, b"x")
    result["dir_err"] = "none"
except Exception as exc:
    result["dir_err"] = type(exc).__name__

result["app1"] = fsmod.atomic_append_text(d / "a.txt", "h\u00e9llo")
result["app2"] = fsmod.atomic_append_bytes(d / "a.txt", b"+b")
result["ab"] = (d / "a.txt").read_bytes().hex()
result["canon"] = fsmod.canonical_key(d / "a.txt").startswith("file:")
result["entries"] = sorted(x.name for x in d.iterdir())
result["tmp_free"] = not [n for n in result["entries"] if n.endswith(".tmp")]
digest = hashlib.sha256()
for name in result["entries"]:
    f = d / name
    if f.is_file():
        digest.update(name.encode() + b"\x00" + f.read_bytes())
result["tree_digest"] = digest.hexdigest()
print(json.dumps(result, sort_keys=True))
"""


def _clean_env(extra: dict[str, str]) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("KIMIX_NATIVE")}
    env.update(extra)
    return env


def _run_mode(work: Path, env_extra: dict[str, str]) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(_REPO), str(work)],
        capture_output=True,
        text=True,
        env=_clean_env(env_extra),
        cwd=str(_REPO),
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _copy_dlls(dst: Path) -> None:
    for pattern in ("*.dll", "*.so", "*.dylib"):
        for lib in _BIN.glob(pattern):
            if lib.name != _NATIVE_FILE:
                shutil.copy2(lib, dst / lib.name)


def _stage_tree(tmp_path: Path, name: str, *, native: str, marker: str | None) -> Path:
    """Create a repo-shaped staging tree.

    native: "real" (copy extension + DLLs), "missing" (no extension),
    "stale" (fake runtime_py.py reporting the matching version, no fs),
    "fake" is implemented below by writing runtime_py.py.
    """
    root = tmp_path / name
    stage_bin = root / "bin"
    stage_bin.mkdir(parents=True)
    shutil.copytree(
        _BIN / "kimix_native",
        stage_bin / "kimix_native",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    if native == "real":
        shutil.copy2(_BIN / _NATIVE_FILE, stage_bin / _NATIVE_FILE)
        _copy_dlls(stage_bin)
    elif native == "stale":
        (stage_bin / "runtime_py.py").write_text(
            "def version():\n"
            f"    return 'kimix-runtime {_MARKER}'\n"
            "def use_native(kernel):\n"
            "    return True\n",
            encoding="utf-8",
        )
    if marker is not None:
        (root / "KIMIX_NATIVE_VERSION").write_text(marker, encoding="utf-8")
    return root


def _run_staged(root: Path, work: Path, env_extra: dict[str, str]) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    env = _clean_env(env_extra)
    env["KIMIX_NATIVE_PATH"] = str(root / "bin")
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(_REPO), str(work)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(root),
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _strip_flags(res: dict) -> dict:
    return {
        k: v
        for k, v in res.items()
        if k not in ("io_active", "local_active", "shim_active", "disable_reason")
    }


def test_mode_matrix_identical(tmp_path):
    baseline = _run_mode(tmp_path / "m0", {"KIMIX_NATIVE": "0"})
    assert baseline["io_active"] is False
    assert baseline["local_active"] is False
    assert baseline["shim_active"] is False
    assert baseline["w1"] is True
    assert baseline["b1"] == "alpha"
    assert baseline["b2"] == "00ff"
    assert baseline["w3"] == 5
    assert baseline["lb"] == "local"
    assert baseline["enc_err"] == "UnicodeEncodeError"
    assert baseline["enc_after"] == "old"
    assert baseline["missing_err"] == "FileNotFoundError"
    assert baseline["missing_exists"] is False
    assert baseline["dir_err"] in ("IsADirectoryError", "PermissionError")
    assert baseline["app1"] == 5
    assert baseline["app2"] == 2
    assert baseline["ab"] == "68c3a96c6c6f2b62"
    assert baseline["canon"] is True
    assert baseline["tmp_free"] is True

    for name, extra in (
        ("auto", {"KIMIX_NATIVE": "auto"}),
        ("native1", {"KIMIX_NATIVE": "1"}),
        ("fs0", {"KIMIX_NATIVE": "auto", "KIMIX_NATIVE_FS": "0"}),
    ):
        res = _run_mode(tmp_path / name, extra)
        assert _strip_flags(res) == _strip_flags(baseline), name
        if name == "fs0":
            assert res["io_active"] is False
            assert res["local_active"] is False
            assert res["shim_active"] is False
        else:
            assert res["io_active"] is True, name
            assert res["local_active"] is True, name
            assert res["shim_active"] is True, name


def test_missing_binary_and_mismatch_and_stale(tmp_path):
    baseline = _strip_flags(_run_mode(tmp_path / "m0", {"KIMIX_NATIVE": "0"}))

    # missing binary, auto -> pure fallback
    missing_root = _stage_tree(tmp_path, "missing", native="missing", marker=_MARKER)
    res = _run_staged(missing_root, tmp_path / "missing_work", {"KIMIX_NATIVE": "auto"})
    assert _strip_flags(res) == baseline
    assert res["shim_active"] is False
    assert res["io_active"] is False
    assert res["local_active"] is False

    # missing binary, KIMIX_NATIVE=1 -> ImportError contract
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); import kimix_native",
            str(missing_root / "bin"),
        ],
        capture_output=True,
        text=True,
        env=_clean_env(
            {
                "KIMIX_NATIVE": "1",
                "KIMIX_NATIVE_PATH": str(missing_root / "bin"),
            }
        ),
        cwd=str(missing_root),
        timeout=120,
    )
    assert proc.returncode != 0
    assert "ImportError" in proc.stderr or "No module named" in proc.stderr

    # version mismatch -> native disabled, pure fallback
    mismatch_root = _stage_tree(
        tmp_path, "mismatch", native="real", marker="9.9.9-mismatch"
    )
    res = _run_staged(mismatch_root, tmp_path / "mismatch_work", {"KIMIX_NATIVE": "auto"})
    assert _strip_flags(res) == baseline
    assert res["shim_active"] is False
    assert res["io_active"] is False
    assert res["local_active"] is False
    assert res["disable_reason"] is True

    # stale extension lacking runtime_py.fs (matching version) -> FS disabled
    stale_root = _stage_tree(tmp_path, "stale", native="stale", marker=_MARKER)
    res = _run_staged(stale_root, tmp_path / "stale_work", {"KIMIX_NATIVE": "auto"})
    assert _strip_flags(res) == baseline
    assert res["shim_active"] is False
    assert res["io_active"] is False
    assert res["local_active"] is False
    assert res["disable_reason"] is False
