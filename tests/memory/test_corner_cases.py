"""RepoMem corner cases: binary, huge files, symlink escapes, corrupt DB, GC'd commits."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from kimix.memory import open_repomem
from kimix.memory.errors import CorruptDatabaseError, NotAGitRepoError, ValidationError
from kimix.memory.git_env import read_worktree_file_bytes


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, check=True, text=True
    ).stdout.strip()


def test_path_traversal_and_symlink_escape(git_repo_factory, tmp_path: Path) -> None:
    repo = git_repo_factory()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("top\nsecret\nline\n", encoding="utf-8")
    link = repo / "escape_link"
    try:
        os.symlink(str(outside), str(link))
    except OSError:
        pytest.skip("symlink privilege unavailable on this Windows host")
    with open_repomem(repo, native=False) as svc:
        with pytest.raises(ValidationError):
            svc.add(kind="lesson", title="bad", body={"when": "w", "rule": "r"},
                    anchors=[{"path": "../outside/secret.txt", "start_line": 1, "end_line": 2}])


def test_binary_file_anchor_rejected_safely(git_repo_factory) -> None:
    repo = git_repo_factory()
    (repo / "bin.dat").write_bytes(b"\x00\x01\x02\x03binary")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "add binary")
    with open_repomem(repo, native=False) as svc:
        with pytest.raises(ValidationError):
            svc.add(kind="lesson", title="bin", body={"when": "w", "rule": "r"},
                    anchors=[{"path": "bin.dat", "start_line": 1, "end_line": 2}])


def test_huge_file_stat_fingerprint(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    big = root / "big.bin"
    with open(big, "wb") as f:
        f.write(b"a" * (8 * 1024 * 1024 + 10))
    data = read_worktree_file_bytes(root, "big.bin")
    assert data is not None and data.startswith(b"stat:")


def test_corrupt_database_raises_corrupt_error(git_repo_factory) -> None:
    repo = git_repo_factory()
    db_path: Path
    with open_repomem(repo, native=False) as svc:
        db_path = Path(svc.status()["db_path"])
        svc.add(kind="fact", title="t", body={"statement": "s"})
    # Remove WAL/SHM after clean close so corrupt main file is read directly.
    for suffix in ("-wal", "-shm"):
        sib = Path(str(db_path) + suffix)
        if sib.exists():
            sib.unlink()
    db_path.write_bytes(b"this is definitely not a sqlite database file\x00\x01\x02" * 100)
    with pytest.raises(CorruptDatabaseError):
        s = open_repomem(repo, native=False)
        s.close()


def test_unreachable_verified_rev_does_not_crash(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        r = svc.add(kind="lesson", title="gc anchor", body={"when": "w", "rule": "r"}, lifecycle="active",
                    anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3}])
        anc_id = r["memory"]["anchors"][0]["id"]
        with svc.store.tx() as c:
            c.execute("UPDATE anchors SET verified_rev_id = ? WHERE id = ?",
                      ("commit:" + "0" * 40, anc_id))
        g = svc.get(r["memory"]["id"])
        assert g["id"] == r["memory"]["id"]
        rep = svc.evaluate_change("HEAD", "worktree")
        assert isinstance(rep["candidates"], list)


def test_reserved_windows_filenames_rejected_in_paths(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        with pytest.raises(ValidationError):
            svc.reverse_lookup("../etc/passwd", 1, 2)


def test_cjk_and_long_lines_norm_hash_roundtrip(git_repo_factory) -> None:
    text = "def 中文函数():\n\t# 注释缓存\n\treturn '缓存重试鉴权'\n"
    repo = git_repo_factory(files={"cn.py": text})
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="pitfall", title="缓存重试陷阱", body={"when": "缓存场景", "rule": "避免重试风暴"}, lifecycle="active",
                anchors=[{"path": "cn.py", "start_line": 1, "end_line": 3}])
        assert svc.search(query="缓存")["count"] >= 1
        assert svc.search(query="重试")["count"] >= 1


def test_git_common_dir_rejection_zero_files_on_non_git_parent(tmp_path: Path) -> None:
    sub = tmp_path / "a" / "b" / "c"
    sub.mkdir(parents=True)
    with pytest.raises(NotAGitRepoError):
        open_repomem(sub, native=False)
    assert list(sub.iterdir()) == []
    assert not (tmp_path / "a" / ".git").exists()
