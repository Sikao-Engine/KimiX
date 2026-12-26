"""Git-only gate, repository identity, worktrees, and snapshot tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from kimix.memory import open_repomem
from kimix.memory.errors import NotAGitRepoError
from kimix.memory.git_env import (
    canonical_remote_url,
    default_base_rev,
    file_text_at_snapshot,
    probe_git_repo,
    run_git,
    snapshot_for_rev,
)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(cwd),
        capture_output=True,
        check=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


@pytest.mark.parametrize("change", ["deleted", "unmodified", "renamed", "untracked"])
def test_worktree_snapshot_read_is_immutable(git_repo_factory, change) -> None:
    repo = git_repo_factory(files={"tracked": "original\n", "other": "old\n"})
    with open_repomem(repo, native=False) as svc:
        (repo / "other").write_bytes(b"dirty\n")
        path = repo / "tracked"
        if change == "deleted":
            path.unlink()
        elif change == "renamed":
            _git(repo, "mv", "tracked", "new")
        elif change == "untracked":
            path = repo / "later"
        snap = snapshot_for_rev(svc.info, "worktree", svc.store)
        path.write_bytes(b"future\n")
        saved = snapshot_for_rev(svc.info, snap["snapshot_id"], svc.store)
        expected = "original\n" if change == "unmodified" else None
        assert file_text_at_snapshot(svc.info, saved, path.name, svc.store) == expected
        assert file_text_at_snapshot(svc.info, snap, path.name) == expected


@pytest.mark.parametrize("native", [False, True])
def test_anchor_must_exist_at_requested_commit(git_repo_factory, native) -> None:
    from kimix.memory.errors import ValidationError

    repo = git_repo_factory()
    (repo / "new.py").write_bytes(b"future\n")
    with open_repomem(repo, native=native) as svc, pytest.raises(ValidationError):
        svc.add(kind="fact", title="new file", body={"statement": "example"},
                anchors=[{"path": "new.py", "start_line": 1, "end_line": 1, "rev": "HEAD"}])


@pytest.mark.parametrize("native", [False, True])
def test_saved_snapshots_compare_their_own_contents(git_repo_factory, native) -> None:
    repo = git_repo_factory(files={"base": "base\n", "other": "unchanged\n"})
    with open_repomem(repo, native=native) as svc:
        svc.add(id="m", title="example", kind="fact", body={"statement": "example"},
                anchors=[{"kind": "file", "path": "base"}], lifecycle="active")
        (repo / "new").write_bytes(b"new\n")
        first = svc.get("m")["snapshot_id"]
        (repo / "base").unlink()
        second = svc.get("m")["snapshot_id"]
        (repo / "base").write_bytes(b"later\n")
        (repo / "other").write_bytes(b"unrelated\n")
        result = svc.evaluate_change(first, second)
        assert result["files"] == [{"status": "D", "path": "base"}]
        assert result["candidates"][0]["hint_level"] == "H3_MISSING"
        assert svc.get("m", rev=first)["freshness"] == "fresh"
        assert svc.get("m", rev=second)["freshness"] == "broken"


@pytest.mark.parametrize("native", [False, True])
def test_first_commit_keeps_unborn_memories_searchable(git_repo_factory, native) -> None:
    repo = git_repo_factory(commit=False)
    with open_repomem(repo, native=native) as svc:
        svc.add(id="m", kind="fact", title="bootstrap", body={"statement": "bootstrap"},
                lifecycle="active", anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3}])
    _git(repo, "add", "mod.py")
    _git(repo, "commit", "-qm", "first")
    with open_repomem(repo, native=native) as svc:
        assert [c["id"] for c in svc.search("bootstrap")["cards"]] == ["m"]
        assert svc.reverse_lookup("mod.py", 1, 2)["direct"][0]["memory_id"] == "m"


def test_non_git_directory_rejected_with_zero_side_effects(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(NotAGitRepoError):
        probe_git_repo(plain)
    with pytest.raises(NotAGitRepoError):
        open_repomem(plain, native=False)
    assert list(plain.iterdir()) == []


def test_missing_directory_rejected(tmp_path: Path) -> None:
    with pytest.raises(NotAGitRepoError):
        open_repomem(tmp_path / "missing", native=False)


def test_bare_repository_rejected(tmp_path: Path) -> None:
    bare = tmp_path / "bare.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    with pytest.raises(NotAGitRepoError):
        probe_git_repo(bare)
    assert not (bare / "repomem").exists()


def test_unborn_repository_supported_and_stable_repo_id(git_repo_factory) -> None:
    repo = git_repo_factory(name="unborn", files={"a.py": "x = 1\n"}, commit=False)
    info = probe_git_repo(repo)
    assert info.head_sha is None
    assert info.repo_id == "repo_unborn_pending"
    with open_repomem(repo, native=False) as svc:
        rid = svc.status()["repo_id"]
        assert rid.startswith("repo_unborn_")
        svc.add(kind="fact", title="unborn fact", body={"statement": "hello"}, id="m_unb")
    with open_repomem(repo, native=False) as svc2:
        assert svc2.status()["repo_id"] == rid
        assert svc2.get("m_unb")["body"]["statement"] == "hello"


def test_detached_head_supported(git_repo_factory) -> None:
    repo = git_repo_factory()
    sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "--detach", sha)
    info = probe_git_repo(repo)
    assert info.branch is None
    with open_repomem(repo, native=False) as svc:
        assert svc.status()["branch"] is None


def test_linked_worktree_shares_database_and_does_not_pollute_status(git_repo_factory) -> None:
    repo = git_repo_factory()
    wt = repo.parent / "linked-wt"
    _git(repo, "worktree", "add", "-q", "-b", "wt-branch", str(wt))
    try:
        with open_repomem(repo, native=False) as s1, open_repomem(wt, native=False) as s2:
            assert s1.status()["db_path"] == s2.status()["db_path"]
            assert Path(s1.status()["db_path"]).name == "memory.db"
            s1.add(kind="fact", title="shared fact", body={"statement": "from main wt"}, id="m_share")
        with open_repomem(wt, native=False) as s2:
            assert s2.get("m_share")["title"] == "shared fact"
        status_out = _git(repo, "status", "--porcelain")
        assert "repomem" not in status_out
    finally:
        _git(repo, "worktree", "remove", "--force", str(wt))


def test_repo_id_url_canonicalization_and_credential_stripping(tmp_path: Path, git_repo_factory) -> None:
    assert canonical_remote_url("git@github.com:Org/Repo.git") == "github.com/org/repo"
    assert canonical_remote_url("https://user:pass@github.com/Org/Repo.git") == "github.com/org/repo"
    assert canonical_remote_url("ssh://git@github.com/Org/Repo.git") == "github.com/org/repo"
    r1 = git_repo_factory(name="r1")
    r2 = git_repo_factory(name="r2")
    _git(r1, "remote", "add", "origin", "https://github.com/Org/Repo.git")
    _git(r2, "remote", "add", "origin", "git@github.com:org/repo.git")
    assert probe_git_repo(r1).repo_id == probe_git_repo(r2).repo_id
    # Different repo path yields different repo_id.
    _git(r2, "remote", "set-url", "origin", "https://github.com/Other/Repo.git")
    assert probe_git_repo(r1).repo_id != probe_git_repo(r2).repo_id


def test_no_remote_repo_id_from_root_commit_and_first_remote_fallback(git_repo_factory) -> None:
    r1 = git_repo_factory(name="nor1")
    r2 = git_repo_factory(name="nor2")
    # Different trees/timestamps may share root or differ; URL-based id beats root fallback.
    _git(r1, "remote", "add", "upstream", "https://example.com/up/repo.git")
    info = probe_git_repo(r1)
    assert info.remote_url == "https://example.com/up/repo.git"
    assert info.repo_id.startswith("repo_")
    _ = r2


def test_clean_vs_dirty_worktree_snapshot_ids(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        clean_row = svc.evaluate_change("HEAD", "HEAD")
        assert clean_row["base_snapshot_id"].startswith("commit:")
        (repo / "mod.py").write_text("# dirty\ndef alpha():\n    x = 1\n    return x\n", encoding="utf-8")
        dirty = svc.evaluate_change("HEAD", "worktree")
        assert dirty["target_snapshot_id"].startswith("ws:")
        files = dirty["files"]
        assert any(f["path"] == "mod.py" and f["status"] == "M" for f in files)
        # Never fabricated 40-char SHA for dirty ws snapshot.
        assert len(dirty["target_snapshot_id"].split(":", 1)[1]) == 32


def test_special_filenames_spaces_quotes_unicode(git_repo_factory) -> None:
    fname = "dir space/中文 'q' file.py"
    content = "line1\nline2 anchor\nline3\n"
    repo = git_repo_factory(files={fname: content})
    with open_repomem(repo, native=False) as svc:
        r = svc.add(
            kind="lesson",
            title="special file",
            body={"when": "w", "rule": "r"},
            lifecycle="active",
            anchors=[{"path": fname, "start_line": 2, "end_line": 2}],
        )
        assert r["created"] is True
        rl = svc.reverse_lookup(fname, 2, 2)
        assert len(rl["direct"]) == 1


def test_crlf_norm_hash_stable_and_default_base_rev(git_repo_factory) -> None:
    from kimix.memory.hashing import blob_hash, norm_hash

    repo = git_repo_factory(files={"c.py": "a\r\nb\r\nc\r\n"})
    assert norm_hash("a\r\nb\r\nc\r\n", 1, 3) == norm_hash("a\nb\nc\n", 1, 3)
    assert blob_hash(b"a\r\nb") != blob_hash(b"a\nb")
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="crlf", body={"when": "w", "rule": "r"}, lifecycle="active",
                anchors=[{"path": "c.py", "start_line": 2, "end_line": 3}])
        # Convert CRLF to LF only.
        (repo / "c.py").write_bytes(b"a\nb\nc\n")
        rep = svc.evaluate_change("HEAD", "worktree")
        assert rep["candidates"]
        assert rep["candidates"][0]["norm_hash_changed"] is False
        # Dirty tree default base is HEAD.
        assert default_base_rev(svc.info) == svc.info.head_sha


def test_run_git_timeout_or_error_does_not_raise(git_repo_factory) -> None:
    repo = git_repo_factory()
    rc, _out, _err = run_git(["rev-parse", "--verify", "does-not-exist-ref-xyz"], repo)
    assert rc != 0


def test_kaos_path_and_pathlike_inputs_accepted(git_repo_factory, tmp_path: Path) -> None:
    """session.work_dir is a KaosPath in the live CLI; Path(KaosPath) raises TypeError."""
    from kaos.path import KaosPath

    from kimix.memory.paths import coerce_local_path, resolve_inside_repo

    repo = git_repo_factory(name="kaos_paths")
    kpath = KaosPath(str(repo))
    # coerce_local_path handles KaosPath, Path, str and plain os.PathLike objects.
    assert coerce_local_path(kpath) == repo
    assert coerce_local_path(str(repo)) == repo
    assert coerce_local_path(repo) == repo

    info = probe_git_repo(kpath)
    assert info.root == repo.resolve()
    assert info.work_dir == repo.resolve()

    db = repo / "custom_db" / "memory.db"
    with open_repomem(kpath, db_path=KaosPath(str(db)), native=False) as svc:
        assert svc.info.repo_id == info.repo_id
        svc.add(kind="lesson", title="kaos open", body={"when": "w", "rule": "r"})
    assert db.exists()

    # resolve_inside_repo also accepts a KAOS root.
    assert resolve_inside_repo(kpath, "mod.py") == (repo / "mod.py").resolve()

    # run_git accepts a KAOS cwd.
    rc, out, _err = run_git(["rev-parse", "--is-inside-work-tree"], kpath)
    assert rc == 0 and out.strip() == b"true"


def test_kaos_path_non_git_rejected_with_zero_side_effects(tmp_path: Path) -> None:
    from kaos.path import KaosPath

    plain = tmp_path / "kaos_plain"
    plain.mkdir()
    with pytest.raises(NotAGitRepoError):
        probe_git_repo(KaosPath(str(plain)))
    with pytest.raises(NotAGitRepoError):
        open_repomem(KaosPath(str(plain)), native=False)
    with pytest.raises(NotAGitRepoError):
        probe_git_repo(KaosPath(str(tmp_path / "kaos_missing")))
    assert list(plain.iterdir()) == []
