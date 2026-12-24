"""Gate tests for the RepoMem C++ kernel/backend (kimix_native.memory).

Verifies:
- KIMIX_NATIVE_MEMORY=0 and KIMIX_NATIVE=0 force the Python fallback.
- Missing runtime_py.memory submodule (stale binary) disables native cleanly.
- Version mismatch gate disables native in auto mode and raises in KIMIX_NATIVE=1.
- Native kernel errors propagate and are never silently replayed in Python.
- Native service domain errors map to matching Python exception classes once.
- Git-only hard gate applies to native mode with zero disk side effects.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_BIN = _REPO / "bin"
_NATIVE_FILE = "runtime_py.pyd" if sys.platform == "win32" else "runtime_py.so"


def _clean_env(extra: dict[str, str]) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("KIMIX_NATIVE")}
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO / "src"), str(_BIN), str(_REPO / "kimi-cli" / "src")])
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(extra)
    return env


def _probe(code: str, env_extra: dict[str, str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_clean_env(env_extra),
        cwd=str(cwd or _REPO),
        timeout=120,
    )


pytestmark = pytest.mark.skipif(
    not (_BIN / _NATIVE_FILE).is_file(),
    reason="native runtime not staged in bin/",
)


@pytest.mark.parametrize(
    ("extra", "expected_active"),
    [
        ({"KIMIX_NATIVE": "1", "KIMIX_NATIVE_MEMORY": "0"}, False),
        ({"KIMIX_NATIVE": "1", "KIMIX_NATIVE_MEMORY": "false"}, False),
        ({"KIMIX_NATIVE": "0", "KIMIX_NATIVE_MEMORY": "1"}, False),
        ({"KIMIX_NATIVE": "auto", "KIMIX_NATIVE_MEMORY": "1"}, True),
        ({"KIMIX_NATIVE": "1", "KIMIX_NATIVE_MEMORY": "1"}, True),
    ],
)
def test_toggle_matrix_for_memory_shim(extra: dict[str, str], expected_active: bool) -> None:
    code = (
        "import json, kimix_native.memory as m\n"
        "print(json.dumps({'active': m.native_active()}))\n"
    )
    p = _probe(code, extra)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout.strip())["active"] is expected_active


def test_missing_memory_submodule_falls_back_without_raising(tmp_path: Path) -> None:
    code = (
        "import json, sys\n"
        "sys.path.insert(0, " + repr(str(_BIN)) + ")\n"
        "import runtime_py\n"
        "delattr(runtime_py, 'memory')\n"
        "import kimix_native.memory as m\n"
        "print(json.dumps({'active': m.native_active(), 'hash': m.blob_hash(b'abc')}))\n"
    )
    p = _probe(code, {"KIMIX_NATIVE": "1", "KIMIX_NATIVE_MEMORY": "1"}, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip())
    assert out["active"] is False
    assert out["hash"] == "xxh128:06b05ab6733a618578af5f94892f3950"


def test_version_mismatch_disables_native_or_raises_in_strict_mode(tmp_path: Path) -> None:
    code_auto = (
        "import json, sys\n"
        "sys.path.insert(0, " + repr(str(_BIN)) + ")\n"
        "import runtime_py\n"
        "runtime_py.version = lambda: 'kimix-runtime 0.0.0'\n"
        "import kimix_native\n"
        "import kimix_native.memory as m\n"
        "print(json.dumps({'native': kimix_native._native is not None, 'active': m.native_active(),\n"
        "                  'reason': kimix_native.DISABLE_REASON}))\n"
    )
    p = _probe(code_auto, {"KIMIX_NATIVE": "auto", "KIMIX_NATIVE_MEMORY": "1"}, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    d = json.loads(p.stdout.strip())
    assert d["native"] is False and d["active"] is False
    assert "version mismatch" in (d["reason"] or "")

    code_strict = (
        "import sys\n"
        "sys.path.insert(0, " + repr(str(_BIN)) + ")\n"
        "import runtime_py\n"
        "runtime_py.version = lambda: 'kimix-runtime 0.0.0'\n"
        "import kimix_native\n"
    )
    p2 = _probe(code_strict, {"KIMIX_NATIVE": "1", "KIMIX_NATIVE_MEMORY": "1"}, cwd=tmp_path)
    assert p2.returncode != 0
    assert "ImportError" in p2.stderr


def test_native_kernel_error_never_replayed_in_python(tmp_path: Path) -> None:
    code = (
        "import json, sys\n"
        "sys.path.insert(0, " + repr(str(_BIN)) + ")\n"
        "import runtime_py\n"
        "calls = {'n': 0}\n"
        "def boom(data):\n"
        "    calls['n'] += 1\n"
        "    raise RuntimeError('native kernel exploded')\n"
        "orig = runtime_py.memory.blob_hash\n"
        "runtime_py.memory.blob_hash = boom\n"
        "import kimix_native.memory as m\n"
        "caught = None\n"
        "try:\n"
        "    m.blob_hash(b'abc')\n"
        "except RuntimeError as e:\n"
        "    caught = str(e)\n"
        "finally:\n"
        "    runtime_py.memory.blob_hash = orig\n"
        "print(json.dumps({'caught': caught, 'calls': calls['n'], 'active': m.native_active()}))\n"
    )
    p = _probe(code, {"KIMIX_NATIVE": "1", "KIMIX_NATIVE_MEMORY": "1"}, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    d = json.loads(p.stdout.strip())
    assert d["caught"] == "native kernel exploded"
    assert d["calls"] == 1
    assert d["active"] is True


def test_service_domain_error_mapped_without_double_execution(tmp_path: Path) -> None:
    code = (
        "import json, subprocess\n"
        "from pathlib import Path\n"
        "from kimix.memory import open_repomem\n"
        "from kimix.memory.errors import ConflictError, NotFoundError, PermissionDeniedError\n"
        "r = Path(" + repr(str(tmp_path / "repo")) + ")\n"
        "r.mkdir()\n"
        "subprocess.run(['git', 'init', '-q', '-b', 'main'], cwd=r, check=True)\n"
        "subprocess.run(['git', 'config', 'user.email', 'a@b.c'], cwd=r, check=True)\n"
        "subprocess.run(['git', 'config', 'user.name', 'T'], cwd=r, check=True)\n"
        "(r / 'm.py').write_text('x = 1\\n')\n"
        "subprocess.run(['git', 'add', '.'], cwd=r, check=True)\n"
        "subprocess.run(['git', 'commit', '-qm', 'c1'], cwd=r, check=True)\n"
        "out = {}\n"
        "with open_repomem(r, native=True, actor_role='agent', actor='agent:t') as svc:\n"
        "    out['backend'] = svc.backend_name\n"
        "    svc.add(kind='fact', id='k1', title='locked', lifecycle='active', body={'statement': 'a'}, locked_by_human=True, actor_role='human')\n"
        "    try:\n"
        "        svc.patch('k1', base_version=1, changes={'title': 'bad'})\n"
        "    except Exception as e:\n"
        "        out['locked_err'] = type(e).__name__\n"
        "    try:\n"
        "        svc.delete(['k1'], 'xxh128:' + '0'*32)\n"
        "    except Exception as e:\n"
        "        out['del_err'] = type(e).__name__\n"
        "    try:\n"
        "        svc.get('missing-id')\n"
        "    except Exception as e:\n"
        "        out['nf_err'] = type(e).__name__\n"
        "    out['k1_version'] = svc.get('k1')['version']\n"
        "print(json.dumps(out))\n"
    )
    p = _probe(code, {"KIMIX_NATIVE": "1", "KIMIX_NATIVE_MEMORY": "1"})
    assert p.returncode == 0, p.stderr
    d = json.loads(p.stdout.strip())
    assert d["backend"] == "cpp"
    assert d["locked_err"] == "LockedMemoryError"
    assert d["del_err"] == "PermissionDeniedError"
    assert d["nf_err"] == "NotFoundError"
    assert d["k1_version"] == 1  # failed writes never bumped version (no replay, no partial write)


def test_git_only_hard_gate_in_native_mode_zero_side_effects(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    bare = tmp_path / "bare.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    code = (
        "import json\n"
        "from pathlib import Path\n"
        "from kimix.memory import open_repomem, NotAGitRepoError\n"
        "res = []\n"
        "for p in [" + repr(str(plain)) + ", " + repr(str(bare)) + "]:\n"
        "    try:\n"
        "        open_repomem(p, native=True)\n"
        "        res.append('NO_ERROR')\n"
        "    except NotAGitRepoError as e:\n"
        "        res.append(e.code)\n"
        "print(json.dumps(res))\n"
    )
    p = _probe(code, {"KIMIX_NATIVE": "1", "KIMIX_NATIVE_MEMORY": "1"}, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout.strip()) == ["not_a_git_repo", "not_a_git_repo"]
    assert list(plain.iterdir()) == []
    assert not (plain / ".git").exists()
