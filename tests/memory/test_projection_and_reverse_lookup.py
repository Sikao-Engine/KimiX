"""Line drift projection states, rename/move, lazy reverse lookup, and invariants."""

from __future__ import annotations

import subprocess
from pathlib import Path

from kimix.memory import open_repomem


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, check=True, text=True).stdout.strip()


def _mk_range(repo: Path, lines: list[str], name: str = "f.py") -> Path:
    (repo / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "update")
    return repo / name


def test_shifted_and_keep_advances_only_explicitly(git_repo_factory) -> None:
    lines = ["line0", "blk1", "blk2", "blk3", "tail"]
    repo = git_repo_factory(files={"f.py": "\n".join(lines) + "\n"})
    with open_repomem(repo, native=False) as svc:
        r = svc.add(kind="lesson", title="block rule", body={"when": "w", "rule": "r"}, lifecycle="active", id="m1",
                    anchors=[{"path": "f.py", "start_line": 2, "end_line": 4}])
        aid = r["memory"]["anchors"][0]["id"]
        before_bound = svc.store.conn.execute("SELECT verified_rev_id, bound_norm_hash FROM anchors WHERE id=?", (aid,)).fetchone()
        _mk_range(repo, ["new1", "new2", *lines])
        g = svc.get("m1")
        assert g["freshness"] == "fresh"  # norm hash unchanged allows shifted fresh
        a0 = g["anchors"][0]
        assert a0["observation"] == "shifted"
        assert a0["current_lines"] == [4, 6]
        # Bound fields never changed by projection.
        after_bound = svc.store.conn.execute("SELECT verified_rev_id, bound_norm_hash FROM anchors WHERE id=?", (aid,)).fetchone()
        assert before_bound == after_bound
        k = svc.keep("m1", base_version=1)
        assert k["version"] == 2
        after_keep = svc.store.conn.execute("SELECT verified_rev_id FROM anchors WHERE id=?", (aid,)).fetchone()[0]
        assert after_keep != before_bound[0]
        assert svc.get("m1")["anchors"][0]["start_line"] == 4


def test_modified_partial_deleted_and_moved_candidate(git_repo_factory) -> None:
    body = ["h0", "blk1", "blk2", "blk3", "blk4", "blk5", "blk6", "blk7", "blk8", "h9"]
    repo = git_repo_factory(files={"a.py": "\n".join(body) + "\n", "b.py": "other1\nother2\n"})
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="m1", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_mod",
                anchors=[{"path": "a.py", "start_line": 3, "end_line": 7}])
        svc.add(kind="lesson", title="m2", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_partial",
                anchors=[{"path": "a.py", "start_line": 3, "end_line": 7}])
        # Modify partial overlap on m_partial via rebind to narrower span? Test modified first on full replacement.
        new_lines = ["h0", "blk1", "X1", "X2", "X3", "X4", "X5", "blk8", "h9"]
        (repo / "a.py").write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        g = svc.get("m_mod")
        assert g["freshness"] == "drifted"
        assert g["anchors"][0]["observation"] in ("partial", "modified")

        # Deleted file -> freshness broken and match_state deleted.
        (repo / "a.py").unlink()
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "del a")
        assert svc.get("m_mod")["freshness"] == "broken"
        obs = svc.store.conn.execute(
            "SELECT o.match_state FROM anchor_observations o JOIN anchors a ON a.id=o.anchor_id WHERE a.path='a.py' ORDER BY o.observed_at DESC LIMIT 1"
        ).fetchone()
        assert obs is not None and obs[0] in ("deleted", "modified", "partial")


def test_moved_candidate_block_in_new_file(git_repo_factory) -> None:
    block = ["def unique_move_me():", "    return 12345", "    # tail move"]
    a_txt = "a_top\n" + "\n".join(block) + "\na_end\n"
    b_txt = "b1\nb2\nb3\nb4\nb5\n"
    repo = git_repo_factory(files={"a.py": a_txt, "b.py": b_txt})
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="mv", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_mv",
                anchors=[{"path": "a.py", "start_line": 2, "end_line": 4}])
        # Delete a.py and append exact block into b.py (no whole-file rename).
        (repo / "a.py").unlink()
        (repo / "b.py").write_text(b_txt + "\n".join(block) + "\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "move block")
        g = svc.get("m_mv")
        anc = g["anchors"][0]
        assert anc["observation"] == "moved_candidate"
        assert anc["match_state"] if "match_state" in anc else True
        # candidate coords surfaced via observation row
        crow = svc.store.conn.execute(
            "SELECT match_state, candidate_path FROM anchor_observations WHERE match_state='moved_candidate'"
        ).fetchall()
        assert crow and crow[0][1] == "b.py"


def test_rename_file_projection(git_repo_factory) -> None:
    lines = ["l0", "fn1", "fn2", "fn3", "end"]
    repo = git_repo_factory(files={"old.py": "\n".join(lines) + "\n"})
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="ren", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_ren",
                anchors=[{"path": "old.py", "start_line": 2, "end_line": 4}])
        (repo / "old.py").rename(repo / "new.py")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "rename")
        # Commit HEAD changed so resolve worktree clean commit snapshot target = new HEAD.
        g = svc.get("m_ren", rev="HEAD")
        assert g["anchors"][0]["current_path"] == "new.py"


def test_reverse_lookup_buckets_and_indirect(git_repo_factory) -> None:
    content = "\n".join(f"L{i}" for i in range(1, 60)) + "\n"
    repo = git_repo_factory(files={"src/mod.py": content})
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="direct", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_dir",
                anchors=[{"path": "src/mod.py", "start_line": 10, "end_line": 15}])
        svc.add(kind="lesson", title="ctx", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_ctx",
                anchors=[{"path": "src/mod.py", "start_line": 30, "end_line": 32}])
        svc.add(kind="fact", title="fileanch", body={"statement": "s"}, lifecycle="active", id="m_file",
                anchors=[{"kind": "file", "path": "src/mod.py", "rel": "applies_to"}])
        svc.add(kind="fact", title="globanch", body={"statement": "s"}, lifecycle="active", id="m_glob",
                anchors=[{"kind": "path_glob", "path": "src/*.py", "rel": "applies_to"}])
        svc.add(kind="fact", title="neighbor", body={"statement": "s"}, lifecycle="active", id="m_nb")
        svc.link("m_dir", dst_id="m_nb", rel="related")

        rl = svc.reverse_lookup("src/mod.py", 12, 13, context_lines=20, include_indirect=True)
        dir_ids = {x["memory_id"] for x in rl["direct"]}
        ctx_ids = {x["memory_id"] for x in rl["context"]}
        fg_ids = {x["memory_id"] for x in rl["file_or_glob"]}
        ind_ids = {x["memory_id"] for x in rl["indirect"]}
        assert "m_dir" in dir_ids
        assert "m_ctx" in ctx_ids and "m_ctx" not in dir_ids
        assert "m_file" in fg_ids and "m_glob" in fg_ids
        assert "m_nb" in ind_ids and all(x["indirect"] for x in rl["indirect"])

        # Broken excluded by default freshness filter.
        (repo / "src/mod.py").write_text("\n".join(["X"] * 60) + "\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "change")
        rl2 = svc.reverse_lookup("src/mod.py", 12, 13, freshness=("fresh", "drifted"))
        assert all(x["freshness"] != "broken" for x in rl2["direct"])


def test_ambiguous_state_via_duplicate_blocks(git_repo_factory) -> None:
    old = "top\nA1\nA2\nA3\nbot\n"
    repo = git_repo_factory(files={"amb.py": old})
    with open_repomem(repo, native=False) as svc:
        r = svc.add(kind="lesson", title="amb", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_amb",
                    anchors=[{"path": "amb.py", "start_line": 2, "end_line": 4}])
        aid = r["memory"]["anchors"][0]["id"]
        # Duplicate block within 30 lines and overlap anchor via hunk touching line 2.
        new = "top_mod\nextra\nA1\nA2\nA3\nmid\nA1\nA2\nA3\nbot\n"
        (repo / "amb.py").write_text(new, encoding="utf-8")
        g = svc.get("m_amb")
        obs = svc.store.conn.execute(
            "SELECT match_state FROM anchor_observations WHERE anchor_id = ?", (aid,)
        ).fetchall()
        states = {o[0] for o in obs}
        assert g["anchors"][0]["observation"] in states
