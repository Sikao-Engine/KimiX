"""Gate tests for the FS kernel (kimix_native.fs / runtime_py.fs).

- use_native("FS") respects KIMIX_NATIVE_FS=0 and KIMIX_NATIVE=0
- native_active() is false when the runtime_py.fs submodule is absent (stale
  extension simulation)
- native_loader.get_module("fs") returns the shim module when available
- the effective gate is true with the synced binary, and the loader's kernel
  list includes FS
"""

from __future__ import annotations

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


def _clean_env(extra: dict[str, str]) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("KIMIX_NATIVE")}
    env.update(extra)
    return env


def _probe(env_extra: dict[str, str]) -> dict:
    code = (
        "import json\n"
        "import kimi_cli.native_loader as n\n"
        "import kimix_native.fs as f\n"
        "mod = n.get_module('fs')\n"
        "print(json.dumps({\n"
        "  'use_fs': bool(n.use_native('FS')),\n"
        "  'active': bool(f.native_active()),\n"
        "  'has_fs_in_kernels': 'FS' in n._KERNELS,\n"
        "  'module_is_shim': mod is f,\n"
        "  'loader_available': bool(n.NATIVE_AVAILABLE),\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_clean_env(env_extra),
        cwd=str(_REPO),
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    import json

    return json.loads(proc.stdout.strip())


def test_fs_gate_toggles_and_loader_module():
    auto = _probe({"KIMIX_NATIVE": "auto"})
    assert auto["loader_available"] is True
    assert auto["has_fs_in_kernels"] is True
    assert auto["use_fs"] is True
    assert auto["active"] is True
    assert auto["module_is_shim"] is True

    fs0 = _probe({"KIMIX_NATIVE": "auto", "KIMIX_NATIVE_FS": "0"})
    assert fs0["use_fs"] is False
    assert fs0["active"] is False
    assert fs0["has_fs_in_kernels"] is True
    # The shim module itself is still importable regardless of the toggle.
    assert fs0["module_is_shim"] is True

    native0 = _probe({"KIMIX_NATIVE": "0"})
    assert native0["loader_available"] is False
    assert native0["use_fs"] is False
    assert native0["active"] is False

    native1 = _probe({"KIMIX_NATIVE": "1"})
    assert native1["loader_available"] is True
    assert native1["use_fs"] is True
    assert native1["active"] is True


def test_fs_gate_stale_submodule_absent(tmp_path):
    """A version-matching fake extension without runtime_py.fs => inactive."""
    stage_bin = tmp_path / "bin"
    stage_bin.mkdir()
    shutil.copytree(
        _BIN / "kimix_native",
        stage_bin / "kimix_native",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (tmp_path / "KIMIX_NATIVE_VERSION").write_text(_MARKER, encoding="utf-8")
    (stage_bin / "runtime_py.py").write_text(
        "def version():\n"
        f"    return 'kimix-runtime {_MARKER}'\n"
        "def use_native(kernel):\n"
        "    return True\n",
        encoding="utf-8",
    )
    code = (
        "import json\n"
        "import kimi_cli.native_loader as n\n"
        "import kimix_native\n"
        "import kimix_native.fs as f\n"
        "import runtime_py\n"
        "print(json.dumps({\n"
        "  'use_fs': bool(n.use_native('FS')),\n"
        "  'native_loaded': kimix_native._native is not None,\n"
        "  'has_fs_attr': hasattr(runtime_py, 'fs'),\n"
        "  'active': bool(f.native_active()),\n"
        "  'disable_reason': kimix_native.DISABLE_REASON is not None,\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_clean_env(
            {
                "KIMIX_NATIVE": "auto",
                "KIMIX_NATIVE_PATH": str(stage_bin),
            }
        ),
        cwd=str(tmp_path),
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    import json

    res = json.loads(proc.stdout.strip())
    assert res["native_loaded"] is True
    assert res["disable_reason"] is False
    assert res["has_fs_attr"] is False
    assert res["use_fs"] is True
    assert res["active"] is False


def test_io_import_respects_require_native_contract(tmp_path):
    """KIMIX_NATIVE=1 with a missing binary must raise ImportError even when
    kimi_cli.utils.io is the first consumer imported (no silent fallback)."""
    stage_bin = tmp_path / "bin"
    stage_bin.mkdir()
    shutil.copytree(
        _BIN / "kimix_native",
        stage_bin / "kimix_native",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (tmp_path / "KIMIX_NATIVE_VERSION").write_text(_MARKER, encoding="utf-8")
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(_REPO / 'kimi-cli' / 'src')!r})\n"
        "import kimi_cli.utils.io\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_clean_env(
            {
                "KIMIX_NATIVE": "1",
                "KIMIX_NATIVE_PATH": str(stage_bin),
            }
        ),
        cwd=str(tmp_path),
        timeout=180,
    )
    assert proc.returncode != 0
    assert "ImportError" in proc.stderr or "No module named" in proc.stderr


def test_kaos_local_before_loader_does_not_shadow_staged_shim(tmp_path):
    """A LocalKaos write/gate probe before native_loader runs must not cache a
    stale wheel shim and disable native loading later in the same process."""
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(_REPO / 'kimi-cli' / 'src')!r})\n"
        "from kaos import local as local_mod\n"
        "pre = local_mod._native_fs_active()\n"
        "import kimi_cli.native_loader as n\n"
        "post = local_mod._native_fs_active() is not None\n"
        "print(json.dumps({'pre': pre is not None, "
        "'loader_available': bool(n.NATIVE_AVAILABLE), "
        "'use_fs': bool(n.use_native('FS')), 'post': bool(post)}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_clean_env({"KIMIX_NATIVE": "auto", "KIMIX_NATIVE_PATH": str(_BIN)}),
        cwd=str(tmp_path),
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    import json

    res = json.loads(proc.stdout.strip())
    assert res["loader_available"] is True
    assert res["use_fs"] is True
    assert res["post"] is True
