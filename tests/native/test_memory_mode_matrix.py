"""Mode matrix for RepoMem across KIMIX_NATIVE / KIMIX_NATIVE_MEMORY settings.

Runs core CRUD, search, reverse_lookup and impact operations in fresh subprocesses
under auto / 0 / 1 modes, asserting identical domain outputs and expected backend.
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

pytestmark = pytest.mark.skipif(
    not (_BIN / _NATIVE_FILE).is_file(),
    reason="native runtime not staged in bin/",
)

_MATRIX_SCRIPT = r"""
import json, os, re, subprocess
from pathlib import Path
from kimix.memory import open_repomem

os.environ["GIT_AUTHOR_DATE"] = "2024-03-04T05:06:07Z"
os.environ["GIT_COMMITTER_DATE"] = "2024-03-04T05:06:07Z"
work = Path(os.environ["_MM_WORK"])
repo = work / "repo"
repo.mkdir(parents=True)
for c in (
    ["git", "init", "-q", "-b", "main"],
    ["git", "config", "user.email", "a@b.c"],
    ["git", "config", "user.name", "T"],
    ["git", "config", "core.autocrlf", "false"],
):
    subprocess.run(c, cwd=repo, check=True, capture_output=True)
(repo / "mod.py").write_bytes(b"def alpha():\n    x = 1\n    return x\n")
subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
subprocess.run(["git", "commit", "-qm", "c1"], cwd=repo, check=True, capture_output=True)

ts_re = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|\+00:00)")
def clean(x):
    if isinstance(x, str):
        return re.sub(r"wt_[0-9a-f]{32}", "<WT>", ts_re.sub("<TS>", x))
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in ("root", "db_path", "git_common_dir", "backend", "native_active")}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x

out = {}
with open_repomem(repo, native=None, actor_role="human") as svc:
    backend_val = svc.backend_name
    out["add"] = svc.add(kind="lesson", id="m1", title="mode lesson", lifecycle="active",
                         body={"when": "paging", "rule": "bound check"},
                         anchors=[{"id": "a1", "path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}])
    out["search"] = svc.search("paging", top_k=5)
    out["lookup"] = svc.reverse_lookup("mod.py", 1, 3)
    (repo / "mod.py").write_bytes(b"# header\n" + (repo / "mod.py").read_bytes())
    out["impact"] = svc.evaluate_change("HEAD", "worktree")
    out["keep"] = svc.keep("m1", base_version=1)
    out["archive"] = svc.archive("m1", base_version=2)
    out["restore"] = svc.restore("m1", base_version=3)
res_obj = clean(out)
res_obj["backend"] = backend_val
print(json.dumps(res_obj, ensure_ascii=True))
"""


def _run_mode(work: Path, extra_env: dict[str, str]) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("KIMIX_NATIVE")}
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO / "src"), str(_BIN), str(_REPO / "kimi-cli" / "src")])
    env["KIMIX_NATIVE_PATH"] = str(_BIN)
    env["PYTHONIOENCODING"] = "utf-8"
    env["_MM_WORK"] = str(work)
    env.update(extra_env)
    p = subprocess.run([sys.executable, "-c", _MATRIX_SCRIPT], cwd=str(_REPO), env=env, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert p.returncode == 0, f"mode {extra_env} failed:\n{p.stderr}"
    return json.loads(p.stdout.strip())


@pytest.mark.parametrize(
    ("extra_env", "expected_backend"),
    [
        ({"KIMIX_NATIVE": "auto", "KIMIX_NATIVE_MEMORY": "0"}, "python"),
        ({"KIMIX_NATIVE": "0", "KIMIX_NATIVE_MEMORY": "1"}, "python"),
        ({"KIMIX_NATIVE": "auto"}, "cpp"),
        ({"KIMIX_NATIVE": "1", "KIMIX_NATIVE_MEMORY": "1"}, "cpp"),
        ({"KIMIX_NATIVE": "1", "KIMIX_NATIVE_MEMORY": "0"}, "python"),
    ],
    ids=["auto-k0", "global0-k1", "auto-default", "1-k1", "1-k0"],
)
def test_memory_mode_matrix(tmp_path: Path, extra_env: dict[str, str], expected_backend: str) -> None:
    res = _run_mode(tmp_path / "case", extra_env)
    assert res["backend"] == expected_backend
    # All functional results must be identical regardless of backend or toggle.
    ref_env = {"KIMIX_NATIVE": "1", "KIMIX_NATIVE_MEMORY": "0"}
    ref = _run_mode(tmp_path / f"ref_{abs(hash(expected_backend))}", ref_env)
    for k in ("add", "search", "lookup", "impact", "keep", "archive", "restore"):
        assert res[k] == ref[k], f"mode {extra_env} diverged on {k}"
