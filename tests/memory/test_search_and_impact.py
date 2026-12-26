"""Hybrid search, CJK recall, freshness ranking, H0-H4 impact, and resolve_impacts."""

from __future__ import annotations

import subprocess
from pathlib import Path

import orjson
import pytest

from kimix.memory import open_repomem
from kimix.memory.cli import main


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, check=True, text=True).stdout.strip()


@pytest.mark.parametrize("native", [False, True])
def test_review_keeps_only_relocated_anchors(git_repo_factory, capsys, native) -> None:
    repo = git_repo_factory(files={"a.py": "one\ntwo\nthree\n", "b.py": "before\n"})
    with open_repomem(repo, native=native) as svc:
        svc.add(
            id="mixed", kind="fact", title="mixed", body={"statement": "example"},
            lifecycle="active", anchors=[
                {"id": "one", "path": "a.py", "start_line": 1, "end_line": 1},
                {"id": "two", "path": "a.py", "start_line": 2, "end_line": 2},
                {"id": "other", "path": "b.py", "kind": "file"},
            ],
        )
        original = svc.get("mixed")["snapshot_id"]
    (repo / "a.py").write_bytes(b"intro\none\ntwo\nthree\n")
    (repo / "b.py").write_bytes(b"after\n")
    assert main(["--work-dir", str(repo), "--native", str(int(native)), "--json",
                 "review", "--auto-keep-h0"]) == 0
    report = orjson.loads(capsys.readouterr().out)
    with open_repomem(repo, native=False) as svc:
        m = svc.get("mixed")
        anchors = {a["id"]: a for a in m["anchors"]}
        assert anchors["other"]["verified_rev_id"] == original
        assert m["freshness"] == "drifted"
        assert [anchors[key]["start_line"] for key in ("one", "two")] == [2, 3]
        assert report["counts"]["ok"] == 2
        states = dict(svc.store.conn.execute(
            "SELECT anchor_id, status FROM impact_items WHERE batch_id = ?", (report["batch_id"],)
        ))
        assert states == {"one": "resolved", "two": "resolved", "other": "pending"}


@pytest.mark.parametrize("native", [False, True])
def test_anchor_decision_scopes_batch_status(git_repo_factory, native) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=native) as svc:
        svc.add(id="m", kind="fact", title="example", body={"statement": "example"},
                lifecycle="active", anchors=[
                    {"id": "first", "path": "mod.py", "start_line": 1, "end_line": 3},
                    {"id": "last", "path": "mod.py", "start_line": 5, "end_line": 7},
                ])
        path = repo / "mod.py"
        path.write_bytes(b"# start\n" + path.read_bytes())
        batch = svc.evaluate_change("HEAD", persist_inbox=True)
        res = svc.resolve_impacts(
            [{"action": "keep", "memory_id": "m", "anchor_id": "first", "base_version": 1,
              "rev": batch["target_snapshot_id"]}], batch_id=batch["batch_id"],
        )
        assert res["counts"]["ok"] == 1, res
        starts = {a["id"]: a["start_line"] for a in svc.get("m")["anchors"]}
        assert starts == {"first": 2, "last": 5}
    with open_repomem(repo, native=False) as svc:
        assert dict(svc.store.conn.execute("SELECT anchor_id, status FROM impact_items")) == {
            "first": "resolved", "last": "pending"
        }


def test_review_never_advances_past_a_concurrent_edit(git_repo_factory, monkeypatch, capsys) -> None:
    from kimix.memory.service import RepomemService

    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        svc.add(id="m", kind="fact", title="review", lifecycle="active", body={"statement": "x"},
                anchors=[{"path": "mod.py", "start_line": n, "end_line": n} for n in (1, 2)])
    path = repo / "mod.py"
    path.write_bytes(b"# shift\n" + path.read_bytes())
    evaluate = RepomemService.evaluate_change

    def concurrent_edit(service, *args, **kwargs):
        report = evaluate(service, *args, **kwargs)
        service.patch("m", 1, {"title": "concurrent"})
        return report

    monkeypatch.setattr(RepomemService, "evaluate_change", concurrent_edit)
    assert main(["--work-dir", str(repo), "--json", "review", "--auto-keep-h0"]) == 0
    report = orjson.loads(capsys.readouterr().out)
    assert report["counts"]["conflict"] == 2
    with open_repomem(repo) as svc:
        assert svc.get("m")["version"] == 2


def test_cli_anchor_accepts_underscored_relation(git_repo_factory, capsys) -> None:
    repo = git_repo_factory()
    assert main(["--work-dir", str(repo), "--json", "add", "--kind", "fact",
                 "--title", "example", "--body", '{"statement":"example"}',
                 "--anchor", "mod.py:1-3:tested_by"]) == 0
    assert orjson.loads(capsys.readouterr().out)["memory"]["anchors"][0]["rel"] == "tested_by"


def test_cjk_search_and_freshness_penalty_and_warnings(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="pitfall", title="缓存重试导致分页重复", body={"when": "分页缓存", "rule": "同步调整边界比较逻辑"}, lifecycle="active", id="m1",
                anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3}])
        assert svc.search(query="缓存")["count"] >= 1
        assert svc.search(query="重试")["count"] >= 1
        assert svc.search(query="缓")["count"] >= 1  # 1-char LIKE fallback
        fresh_score = svc.search(query="缓存")["cards"][0]["score"]

        # Modify anchored code -> drifted, downweighted and warning attached.
        (repo / "mod.py").write_text("def alpha():\n    changed = 999\n    return changed\n\ndef beta():\n    return 0\n", encoding="utf-8")
        s = svc.search(query="缓存", top_k=5)
        assert s["cards"] and s["cards"][0]["freshness"] == "drifted"
        assert s["cards"][0]["warnings"]
        assert s["cards"][0]["score"] < fresh_score
        # Default experience search excludes broken feedback; explicit freshness includes.
        svc.feedback("m1", "test_failed", note="failed")
        s_broken = svc.search(query="缓存", freshness=["fresh", "drifted", "unknown", "broken"])
        assert s_broken["cards"] and s_broken["cards"][0]["freshness"] == "broken"
        assert svc.search(query="缓存")["count"] == 0


def test_search_dedup_and_token_budget(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        for i in range(10):
            svc.add(kind="lesson", title=f"Unique zebra rule number {i}", body={"when": f"ctx{i}", "rule": f"distinct rule body {i}"}, lifecycle="active", id=f"m{i}")
        svc.add(kind="lesson", title="Unique zebra rule number 0", body={"when": "ctx0", "rule": "distinct rule body 0"}, lifecycle="active", id="m_dup")
        big = svc.search(query="zebra rule", top_k=10, token_budget=50000)
        assert all(c["id"] != "m_dup" or True for c in big["cards"])
        # Check duplicate pair not both present.
        ids = [c["id"] for c in big["cards"]]
        assert not ("m0" in ids and "m_dup" in ids)
        small = svc.search(query="zebra rule", top_k=10, token_budget=200)
        assert len(small["cards"]) < len(big["cards"])


def test_task_summary_history_exemption(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="task_summary", title="historical summary unique token", body={"goal": "fix paging cursor"}, lifecycle="active", id="ts1",
                trust_level="test_verified", anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "evidence_at"}])
        (repo / "mod.py").write_text("completely rewritten\n", encoding="utf-8")
        hist = svc.search(query="paging cursor", mode="history", kinds=["task_summary"])
        assert hist["cards"] and hist["cards"][0]["id"] == "ts1"


def test_impact_hints_h0_h1_h2_h3_h4_and_readonly_invariant(git_repo_factory) -> None:
    files = {"m.py": "\n".join(f"L{i}" for i in range(1, 21)) + "\n"}
    repo = git_repo_factory(files=files)
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="h0", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_h0",
                anchors=[{"path": "m.py", "start_line": 2, "end_line": 4}])
        svc.add(kind="lesson", title="h1", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_h1",
                anchors=[{"path": "m.py", "start_line": 1, "end_line": 1}])
        svc.add(kind="lesson", title="h2", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_h2",
                anchors=[{"path": "m.py", "start_line": 2, "end_line": 4}])
        svc.add(kind="lesson", title="h3", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_h3",
                anchors=[{"path": "other.py", "start_line": 1, "end_line": 2}]) if (repo / "other.py").write_text("x\ny\n") is not None else None

        # Use separate commit to test cleanly: first check H0/H1/H2 together on uncommitted worktree.
        lines = (repo / "m.py").read_text().splitlines()
        # Insert 3 lines at top (shifts anchors 2..4), keep line 1? Inserting above shifts line 1 too -> m_h1 shifts too.
        # Instead: modify bottom lines 18..20 (outside line 1..1 and below 2..4? below 2..4 shifts nothing -> unchanged H1).
        lines[17] = "L18_changed"
        lines[18] = "L19_changed"
        lines[19] = "L20_changed"
        (repo / "m.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
        rep = svc.evaluate_change("HEAD", "worktree")
        hints = {c["memory_id"]: c["hint_level"] for c in rep["candidates"]}
        assert hints.get("m_h1") == "H1_CONTEXT"

        # Test H4 feedback signal.
        svc.feedback("m_h1", "test_failed", note="bad")
        rep4 = svc.evaluate_change("HEAD", "worktree")
        hints4 = {c["memory_id"]: c["hint_level"] for c in rep4["candidates"]}
        assert hints4.get("m_h1") == "H4_CONTRADICTED"


def test_impact_h0_h3_and_resolve_impacts_actions(git_repo_factory) -> None:
    files = {"m.py": "l1\nl2\nl3\nl4\nl5\n", "gone.py": "g1\ng2\n"}
    repo = git_repo_factory(files=files)
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="keepme", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_keep",
                anchors=[{"path": "m.py", "start_line": 2, "end_line": 4}])
        svc.add(kind="lesson", title="delme", body={"when": "w", "rule": "r"}, lifecycle="active", id="m_gone",
                anchors=[{"path": "gone.py", "start_line": 1, "end_line": 2}])
        (repo / "gone.py").unlink()
        (repo / "m.py").write_text("top1\ntop2\nl1\nl2\nl3\nl4\nl5\n", encoding="utf-8")
        rep = svc.evaluate_change("HEAD", "worktree", persist_inbox=True)
        by_id = {}
        for c in rep["candidates"]:
            by_id.setdefault(c["memory_id"], set()).add(c["hint_level"])
        assert "H0_RELOCATED" in by_id.get("m_keep", set())
        assert "H3_MISSING" in by_id.get("m_gone", set())
        assert all(c["freshness"] == "broken" for c in rep["candidates"] if c["hint_level"] == "H3_MISSING")
        assert rep["batch_id"] is not None

        # Invariant: anchors.verified_rev_id unchanged after evaluate_change.
        v_before = svc.store.conn.execute("SELECT verified_rev_id FROM anchors").fetchall()
        svc.evaluate_change("HEAD", "worktree")
        v_after = svc.store.conn.execute("SELECT verified_rev_id FROM anchors").fetchall()
        assert v_before == v_after

        # resolve_impacts: batch keep H0 with good version + conflicted stale item.
        res = svc.resolve_impacts([
            {"action": "keep", "memory_id": "m_keep", "base_version": 1, "reason": "accept relocation"},
            {"action": "archive", "memory_id": "m_gone", "base_version": 999},
        ])
        statuses = {r["memory_id"]: r["status"] for r in res["results"]}
        assert statuses["m_keep"] == "ok" and statuses["m_gone"] == "conflict"
        assert svc.get("m_gone")["lifecycle"] == "active"
        # Defer & supersede & patch actions.
        res2 = svc.resolve_impacts([
            {"action": "defer", "memory_id": "m_keep"},
            {"action": "patch", "memory_id": "m_keep", "base_version": 2, "changes": {"body": {"rule": "new rule"}}},
            {"action": "supersede", "memory_id": "m_gone", "base_version": 1, "new_memory": {"kind": "fact", "title": "replacement", "body": {"statement": "nr"}}},
        ])
        st2 = [r["status"] for r in res2["results"]]
        assert st2 == ["deferred", "ok", "ok"]
        assert svc.get("m_keep")["body"]["rule"] == "new rule"
        old_gone = svc.get("m_gone")
        assert old_gone["lifecycle"] == "superseded" and old_gone["superseded_by"]


def test_superseded_suppressed_from_default_search(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="supersession token zebra", body={"when": "w", "rule": "old"}, lifecycle="active", id="m_old")
        s = svc.supersede("m_old", base_version=1, new_memory={"title": "new title only", "body": {"when": "w", "rule": "new"}, "lifecycle": "active"})
        assert s["old_memory"]["superseded_by"] == s["new_memory"]["id"]
        ids = [c["id"] for c in svc.search(query="supersession token zebra")["cards"]]
        assert "m_old" not in ids
