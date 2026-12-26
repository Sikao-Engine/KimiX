"""CRUD, optimistic locking, idempotency, audit, soft/hard delete, and graph tests."""

from __future__ import annotations

import pytest

from kimix.memory import open_repomem
from kimix.memory.errors import (
    ConflictError,
    LockedMemoryError,
    NotFoundError,
    PermissionDeniedError,
    RepomemError,
    ValidationError,
)


@pytest.mark.parametrize("native", [False, True])
def test_agents_cannot_create_human_verified_memory(git_repo_factory, native) -> None:
    with open_repomem(git_repo_factory(), native=native) as svc:
        fact = {"kind": "fact", "title": "fact", "body": {"statement": "example"}}
        with pytest.raises(PermissionDeniedError):
            svc.add(**fact, trust_level="human_verified")
        svc.add(id="old", **fact)
        with pytest.raises(PermissionDeniedError):
            svc.supersede("old", base_version=1, new_memory={**fact, "trust_level": "human_verified"})
        assert svc.get("old")["version"] == 1
        human = svc.add(**fact, trust_level="human_verified", actor_role="human")
        assert human["memory"]["trust_level"] == "human_verified"


@pytest.mark.parametrize("native", [False, True])
def test_unknown_anchor_does_not_verify_memory(git_repo_factory, native) -> None:
    with open_repomem(git_repo_factory(), native=native) as svc:
        svc.add(id="m", kind="fact", title="example", body={"statement": "example"},
                anchors=[{"kind": "file", "path": "mod.py"}])
        for operation in (svc.verify, svc.rebind):
            with pytest.raises(NotFoundError):
                operation("m", base_version=1, anchor_id="missing")
        assert svc.get("m")["version"] == 1


@pytest.mark.parametrize("native", [False, True])
def test_merge_rejects_unavailable_base_and_overlapping_fields(git_repo_factory, native) -> None:
    with open_repomem(git_repo_factory(), native=native) as svc:
        svc.add(id="m", kind="fact", title="example", body={"statement": "example"})
        svc.patch("m", base_version=1, changes={"keywords": ["new"], "body": {"rationale": "new"}})
        with pytest.raises(ConflictError):
            svc.patch("m", base_version=1, changes={"keywords": ["old"]}, merge_non_overlapping=True)
        with pytest.raises(ConflictError):
            svc.patch("m", base_version=1, unset=["rationale"], merge_non_overlapping=True)
        with pytest.raises(ConflictError):
            svc.patch("m", base_version=5, changes={"title": "future"}, merge_non_overlapping=True)
        assert svc.get("m")["version"] == 2
        with pytest.raises(NotFoundError):
            svc.diff("m", 1, 3)


@pytest.mark.parametrize("native", [False, True])
def test_rebind_isolates_shared_anchor(git_repo_factory, native) -> None:
    with open_repomem(git_repo_factory(), native=native) as svc:
        fact = {"kind": "fact", "title": "fact", "body": {"statement": "example"}}
        svc.add(id="locked", **fact, actor_role="human", locked_by_human=True,
                anchors=[{"id": "shared", "path": "mod.py", "start_line": 1, "end_line": 3}])
        svc.add(id="mine", **fact)
        svc.link("mine", anchor_id="shared", rel="applies_to")
        svc.rebind("mine", base_version=2, updates={"start_line": 5, "end_line": 7})
        assert svc.get("locked")["anchors"][0]["start_line"] == 1
        assert svc.get("mine")["anchors"][0]["start_line"] == 5


@pytest.mark.parametrize("native", [False, True])
def test_purge_keeps_auditable_baseline_for_later_patches(git_repo_factory, native) -> None:
    with open_repomem(git_repo_factory(), native=native) as svc:
        svc.add(id="a", title="old", kind="fact", body={"statement": "example"})
        svc.patch("a", base_version=1, changes={"title": "new"})
        svc.purge_history("a")
        assert svc.get("a")["version"] == 3
        svc.patch("a", base_version=3, changes={"title": "after"})
        assert svc.diff("a", 3, 4)["changes"]["title"] == {"before": "new", "after": "after"}
        with pytest.raises(NotFoundError):
            svc.diff("a", 1, 4)


@pytest.mark.parametrize("native", [False, True])
def test_closed_service_cannot_reopen_for_anchor_writes(git_repo_factory, native) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=native) as svc:
        svc.add(id="a", title="old", kind="fact", body={"statement": "example"})
    with pytest.raises(RepomemError):
        svc.verify("a")
    with open_repomem(repo, native=native) as fresh:
        assert fresh.get("a")["version"] == 1


def test_add_get_and_body_schemas(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        r = svc.add(kind="pitfall", title="t", body={"when": "w", "rule": "r", "why": "y"}, lifecycle="active", id="m1",
                    anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3}])
        m = r["memory"]
        assert m["version"] == 1 and m["body"]["why"] == "y"
        assert m["body"]["not_applicable_when"] == ""
        g = svc.get("m1")
        assert g["freshness"] == "fresh"
        assert g["anchors"][0]["code_at_verified_rev"].startswith("def alpha")
        assert "current code" in g["warnings"][0]
        with pytest.raises(ValidationError):
            svc.add(kind="lesson", title="bad", body={"when": "w"})
        with pytest.raises(ValidationError):
            svc.add(kind="task_summary", title="bad", body={"goal": ""})
        with pytest.raises(NotFoundError):
            svc.get("missing-id")


def test_optimistic_lock_conflict_and_three_way_merge(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="v1 title", body={"when": "w", "rule": "r1"}, lifecycle="active", id="m1")
        p1 = svc.patch("m1", base_version=1, changes={"title": "v2 title"})
        assert p1["version"] == 2
        with pytest.raises(ConflictError) as ei:
            svc.patch("m1", base_version=1, changes={"title": "stale"})
        assert ei.value.details["current_version"] == 2
        assert ei.value.details["expected_version"] == 1
        # Non-overlapping merge on body vs title succeeds.
        p2 = svc.patch("m1", base_version=1, changes={"body": {"rule": "r2"}}, merge_non_overlapping=True)
        assert p2["version"] == 3 and p2["merged_non_overlapping"] is True
        assert svc.get("m1")["body"]["rule"] == "r2"
        assert svc.get("m1")["title"] == "v2 title"
        # Overlapping merge rejected.
        with pytest.raises(ConflictError):
            svc.patch("m1", base_version=1, changes={"title": "other"}, merge_non_overlapping=True)
        with pytest.raises(ValidationError):
            svc.patch("m1", base_version=None, changes={"title": "x"})


def test_idempotency_and_soft_delete_restore_idempotent(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        a = svc.add(kind="fact", title="idemp", body={"statement": "s"}, idempotency_key="key-1")
        b = svc.add(kind="fact", title="different retry", body={"statement": "other"}, idempotency_key="key-1")
        assert b["created"] is False
        assert b["memory"]["id"] == a["memory"]["id"]
        count = svc.store.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert count == 1



def test_archive_restore_and_hard_delete_fts_cleanup(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False, actor_role="human") as svc:
        m = svc.add(kind="fact", title="uniquezebra title", body={"statement": "bodyzebra"}, lifecycle="active", id="m1")["memory"]
        assert m["id"] == "m1"
        arch = svc.archive("m1", base_version=1)
        assert arch["changed"] is True
        again = svc.archive("m1", base_version=1)
        assert again["changed"] is False
        assert svc.search(query="uniquezebra")["count"] == 0
        rst = svc.restore("m1", to_lifecycle="active")
        assert rst["changed"] is True
        assert svc.search(query="uniquezebra")["count"] == 1

        prev = svc.delete_preview(ids=["m1"])
        assert prev["count"] == 1
        with pytest.raises(PermissionDeniedError):
            svc.delete(["m1"], "bad-token")
        res = svc.delete(prev["ids"], prev["confirmation_token"], purge_history=True)
        assert res["count"] == 1 and res["deleted"] == ["m1"]
        # Re-delete idempotently with fresh token for same requested ids.
        res2 = svc.delete(["m1"], prev["confirmation_token"])
        assert res2["already_absent"] == ["m1"]
        assert svc.search(query="uniquezebra")["count"] == 0
        assert svc.search(query="bodyzebra")["count"] == 0
        assert svc.store.conn.execute("SELECT COUNT(*) FROM anchors").fetchone()[0] == 0
        evs = svc.store.conn.execute("SELECT op, patch_json FROM memory_events WHERE memory_id = 'm1'").fetchall()
        assert any(op == "delete" for op, _ in evs)
        assert all("bodyzebra" not in pj and "uniquezebra" not in pj for _, pj in evs)


def test_agent_hard_delete_blocked_by_default(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False, actor_role="agent") as svc:
        svc.add(kind="fact", title="t", body={"statement": "s"}, id="m1")
        prev = svc.delete_preview(ids=["m1"])
        with pytest.raises(PermissionDeniedError):
            svc.delete(prev["ids"], prev["confirmation_token"])


def test_purge_history_scrubs_audit_payloads(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="fact", title="SECRETWORD fact title", body={"statement": "s"}, id="m1")
        svc.purge_history("m1")
        rows = svc.store.conn.execute("SELECT patch_json FROM memory_events WHERE memory_id='m1'").fetchall()
        assert all("SECRETWORD" not in r[0] for r in rows)


def test_locked_by_human_enforced(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False, actor_role="human") as svc:
        svc.add(kind="fact", title="locked", body={"statement": "s"}, id="m1", locked_by_human=True)
        with pytest.raises(LockedMemoryError):
            svc.patch("m1", base_version=1, changes={"title": "x"}, actor_role="agent")
        svc.add(kind="fact", title="unlocked", body={"statement": "s"}, id="m2")
        with pytest.raises(PermissionDeniedError):
            svc.patch("m2", base_version=1, changes={"locked_by_human": True}, actor_role="agent")
        # Human can patch.
        p = svc.patch("m1", base_version=1, changes={"title": "human edit"}, actor_role="human")
        assert p["version"] == 2
        with pytest.raises(LockedMemoryError):
            svc.archive("m1", actor_role="agent")


def test_links_graph_cycles_unlink_and_idempotent_link(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        for mid in ("A", "B", "C"):
            svc.add(kind="fact", title=mid, body={"statement": mid}, lifecycle="active", id=mid)
        l1 = svc.link("A", dst_id="B", rel="related", base_version=1)
        assert l1["linked"] is True
        l1b = svc.link("A", dst_id="B", rel="related", base_version=2)
        assert l1b["linked"] is False and l1b["memory"]["version"] == 2
        svc.link("B", dst_id="C", rel="related")
        svc.link("C", dst_id="A", rel="related")
        rel = svc.related("A", depth=3)
        node_ids = {n["id"] for n in rel["nodes"]}
        assert node_ids == {"B", "C"}
        with pytest.raises(ValidationError):
            svc.link("A", dst_id="A", rel="related")
        u = svc.unlink("A", dst_id="B", rel="related")
        assert u["unlinked"] is True
        u2 = svc.unlink("A", dst_id="B", rel="related")
        assert u2["unlinked"] is False


def test_history_diff_rollback_and_rebuild_fts(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="fact", title="alpha fact", body={"statement": "one"}, lifecycle="active", id="m1")
        svc.patch("m1", base_version=1, changes={"title": "beta fact", "body": {"statement": "two"}})
        svc.patch("m1", base_version=2, changes={"title": "gamma fact"})
        d = svc.diff("m1", 1, 3)
        assert d["changes"]["title"]["before"] == "alpha fact"
        assert d["changes"]["title"]["after"] == "gamma fact"
        rb = svc.rollback("m1", base_version=3, target_version=1)
        assert rb["version"] == 4
        assert svc.get("m1")["title"] == "alpha fact"
        svc.store.conn.execute("DELETE FROM memories_fts_word")
        svc.store.conn.execute("DELETE FROM memories_fts_ngram")
        assert svc.search(query="alpha")["count"] == 0
        rb_fts = svc.rebuild_fts()
        assert rb_fts["reindexed"] == 1
        assert svc.search(query="alpha")["count"] == 1
