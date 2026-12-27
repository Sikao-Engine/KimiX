"""Tests for RepoMem outbox worker, anti-rot injection helpers, auto-hooks, and draft distill."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest
from kosong.tooling import ToolOk

from kimix.memory.distill import distill_working_state_drafts
from kimix.memory.git_env import probe_git_repo
from kimix.memory.hooks import (
    BEGIN_MARK,
    END_MARK,
    HOOK_NAMES,
    ensure_auto_hooks,
    read_repomem_config,
    record_hook_event,
)
from kimix.memory.service import open_repomem
from kimix.memory.store import MEMORY_COLS, Store, now_iso
from kimix.memory.tools import RepomemQueryParams, RepomemQueryTool
from kimix.memory.worker import (
    build_session_start_snapshot,
    drain_outbox,
    existing_repomem_db_path,
    maybe_drain_on_head_change,
    query_repomem_reminder,
    record_negative_feedback_for_paths,
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(cwd),
        capture_output=True,
        check=True,
        text=True,
        encoding="utf-8",
    )
    return proc.stdout.strip()


def _count_tokens(text: str) -> int:
    from kimi_cli.utils.tokens import count_tokens

    return int(count_tokens(text))


def _insert_outbox(
    db_path: Path, kind: str, entity_id: str, payload: dict[str, Any] | None = None
) -> None:
    now = now_iso()
    with Store(db_path) as st, st.tx() as c:
        c.execute(
            "INSERT INTO outbox (kind, entity_id, source_hash, payload_json, status, created_at, updated_at) "
            "VALUES (?, ?, NULL, ?, 'pending', ?, ?)",
            (kind, entity_id, orjson.dumps(payload or {}).decode("utf-8"), now, now),
        )


def test_never_creates_db_in_non_git_or_uninitialized_repos(
    git_repo_factory, tmp_path: Path
) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    repo = git_repo_factory(name="no_db_repo")

    assert existing_repomem_db_path(plain) is None
    assert existing_repomem_db_path(repo) is None
    assert build_session_start_snapshot(plain) is None
    assert build_session_start_snapshot(repo) is None
    assert query_repomem_reminder(plain, "anything") is None
    assert query_repomem_reminder(repo, "anything") is None
    assert record_negative_feedback_for_paths(repo, ["mod.py"]) == 0
    assert not (repo / ".git" / "repomem" / "memory.db").exists()
    assert list(plain.iterdir()) == []

    assert distill_working_state_drafts(plain, {"changed_files": {"mod.py": {}}}) == []
    assert list(plain.iterdir()) == []

    # Empty working state in git repo with no DB must NOT create an empty DB.
    assert distill_working_state_drafts(repo, {}) == []
    assert not (repo / ".git" / "repomem" / "memory.db").exists()


@pytest.mark.parametrize("native", [False, True])
def test_drain_outbox_reprojects_only_observations_and_throttles(
    git_repo_factory, native: bool
) -> None:
    repo = git_repo_factory(
        name=f"drain_{native}",
        files={
            "mod.py": (
                "def alpha():\n"
                "    x = 1\n"
                "    return x\n"
                "\n"
                "def beta():\n"
                "    y = 2\n"
                "    return y\n"
            ),
            "gone.py": "a = 1\nb = 2\n",
        },
    )
    with open_repomem(repo, native=native) as svc:
        a_id = svc.add(
            kind="lesson",
            title="alpha lesson",
            body={"when": "w", "rule": "keep alpha"},
            lifecycle="active",
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )["memory"]["id"]
        b_id = svc.add(
            kind="lesson",
            title="beta lesson",
            body={"when": "w", "rule": "keep beta"},
            lifecycle="active",
            anchors=[{"path": "mod.py", "start_line": 5, "end_line": 7, "rel": "applies_to"}],
        )["memory"]["id"]
        c_id = svc.add(
            kind="lesson",
            title="gone lesson",
            body={"when": "w", "rule": "keep gone"},
            lifecycle="active",
            anchors=[{"path": "gone.py", "start_line": 1, "end_line": 2, "rel": "applies_to"}],
        )["memory"]["id"]

    (repo / "mod.py").write_text(
        "def alpha():\n"
        "    x = 1\n"
        "    return x\n"
        "\n"
        "def beta():\n"
        "    y = 98765\n"
        "    return y + 42\n",
        encoding="utf-8",
        newline="\n",
    )
    (repo / "gone.py").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "mutate beta and delete gone")

    with open_repomem(repo, native=native) as svc:
        st_tmp = Store(svc.info.db_path)
        try:
            record_hook_event(st_tmp, svc.info, "post-commit", [])
            anchors_before = list(
                st_tmp.conn.execute("SELECT * FROM anchors ORDER BY id").fetchall()
            )
            memories_before = list(
                st_tmp.conn.execute(
                    f"SELECT {', '.join(MEMORY_COLS)} FROM memories ORDER BY id"
                ).fetchall()
            )
        finally:
            st_tmp.close()

        res = drain_outbox(svc)
        assert res["reprojected"] is True
        assert res["reprojected_anchors"] >= 3
        assert res["drifted_count"] >= 1
        assert res["broken_count"] >= 1
        assert res["done"] >= 1
        assert res["processed"] == res["done"] + res["failed"]

        st_tmp = Store(svc.info.db_path)
        try:
            anchors_after = list(
                st_tmp.conn.execute("SELECT * FROM anchors ORDER BY id").fetchall()
            )
            memories_after = list(
                st_tmp.conn.execute(
                    f"SELECT {', '.join(MEMORY_COLS)} FROM memories ORDER BY id"
                ).fetchall()
            )
            assert anchors_after == anchors_before
            assert memories_after == memories_before
            obs_count = int(
                st_tmp.conn.execute(
                    "SELECT COUNT(*) FROM anchor_observations WHERE snapshot_id = ?",
                    (res["snapshot_id"],),
                ).fetchone()[0]
            )
            assert obs_count >= 3
            pending = int(
                st_tmp.conn.execute(
                    "SELECT COUNT(*) FROM outbox WHERE status = 'pending'"
                ).fetchone()[0]
            )
            assert pending == 0
        finally:
            st_tmp.close()

        assert svc.get(a_id)["freshness"] == "fresh"
        assert svc.get(b_id)["freshness"] == "drifted"
        assert svc.get(c_id)["freshness"] == "broken"

        m1 = maybe_drain_on_head_change(svc)
        assert m1["ran"] is False and m1["skipped"] is True
        f2 = drain_outbox(svc, force_reproject=True)
        assert f2["throttled"] is True and f2["reprojected"] is False

        # New pending reproject row on same HEAD is ALWAYS drained.
        st_tmp = Store(svc.info.db_path)
        try:
            record_hook_event(st_tmp, svc.info, "post-checkout", [])
        finally:
            st_tmp.close()
        m2 = maybe_drain_on_head_change(svc)
        assert m2["ran"] is True and m2["reprojected"] is True


def test_drain_outbox_failure_isolation_and_embed_rows(git_repo_factory) -> None:
    repo = git_repo_factory(name="poison_outbox")
    with open_repomem(repo, native=False) as svc:
        added = svc.add(
            kind="fact",
            title="vector target",
            body={"statement": "vector target"},
            lifecycle="draft",
        )["memory"]["id"]
        added2 = svc.add(
            kind="fact",
            title="vector target two",
            body={"statement": "two"},
            lifecycle="draft",
        )["memory"]["id"]

        vi_upserted: list[str] = []
        vi_deleted: list[str] = []

        class SelectiveVector:
            def upsert(self, mid: str, text: str, source_hash: str | None = None) -> None:
                if mid == added2:
                    raise RuntimeError("simulated vector failure")
                vi_upserted.append(mid)

            def delete(self, mid: str) -> None:
                vi_deleted.append(mid)

        svc._py.vector_index = SelectiveVector()  # type: ignore[attr-defined]

        # Clear automatic embed rows so we assert only on our controlled set.
        with svc.store.tx() as c:  # type: ignore[union-attr]
            c.execute("DELETE FROM outbox")

        _insert_outbox(svc.info.db_path, "embed_upsert", added)
        _insert_outbox(svc.info.db_path, "embed_upsert", added2)
        _insert_outbox(svc.info.db_path, "totally_unknown_kind", "xyz")

        res = drain_outbox(svc, limit=50)
        assert res["reprojected"] is False
        assert res["failed"] == 2
        assert res["done"] == 1
        assert res["processed"] == 3

        rows = {
            (r[0], r[1]): (r[2], r[3], r[4])
            for r in svc.store.conn.execute(  # type: ignore[union-attr]
                "SELECT kind, entity_id, status, attempts, last_error FROM outbox"
            ).fetchall()
        }
        assert rows[("embed_upsert", added)][0] == "done"
        assert rows[("embed_upsert", added2)][0] == "failed"
        assert rows[("embed_upsert", added2)][1] == 1
        assert "simulated vector failure" in str(rows[("embed_upsert", added2)][2])
        assert rows[("totally_unknown_kind", "xyz")][0] == "failed"
        assert vi_upserted == [added]
        assert vi_deleted == []

        # Failed rows are not pending anymore -> subsequent drain leaves them untouched.
        res2 = drain_outbox(svc, limit=50)
        assert res2["processed"] == 0


def _build_rich_repo(repo: Path, native: bool = False) -> dict[str, str]:
    (repo / "mod.py").write_text(
        "def alpha():\n"
        "    x = 1\n"
        "    return x\n"
        "\n"
        "def beta():\n"
        "    y = 2\n"
        "    return y\n",
        encoding="utf-8",
        newline="\n",
    )
    (repo / "drift.py").write_text("v1 = 10\nv2 = 20\nv3 = 30\n", encoding="utf-8", newline="\n")
    (repo / "del.py").write_text("gone = True\n", encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "rich base")

    ids: dict[str, str] = {}
    with open_repomem(repo, native=native) as svc:
        def add(key: str, **kw: Any) -> str:
            mid = svc.add(**kw)["memory"]["id"]
            ids[key] = mid
            return mid

        add(
            "fresh",
            kind="lesson",
            title="quasar fresh alpha convention",
            body={"when": "editing alpha", "rule": "Always validate alpha input bounds"},
            lifecycle="active",
            trust_level="test_verified",
            importance=0.95,
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        add(
            "branch_match",
            kind="fact",
            title="quasar current branch scoped fact",
            body={"statement": "Current branch scoped convention"},
            lifecycle="active",
            branch_scope="main",
            importance=0.8,
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        add(
            "drifted",
            kind="lesson",
            title="quasar drift lesson",
            body={"when": "editing drift", "rule": "STALEBODYMARKER stale drift instruction"},
            lifecycle="active",
            importance=0.9,
            anchors=[{"path": "drift.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        add(
            "broken",
            kind="lesson",
            title="quasar broken lesson",
            body={"when": "w", "rule": "broken guidance"},
            lifecycle="active",
            importance=0.9,
            anchors=[{"path": "del.py", "start_line": 1, "end_line": 1, "rel": "applies_to"}],
        )
        add(
            "draft",
            kind="fact",
            title="quasar draft fact",
            body={"statement": "draft text"},
            lifecycle="draft",
            importance=0.99,
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        arch = add(
            "archived",
            kind="fact",
            title="quasar archived fact",
            body={"statement": "archived text"},
            lifecycle="active",
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        svc.archive(arch, base_version=1)

        sup_old = add(
            "superseded",
            kind="fact",
            title="quasar superseded fact",
            body={"statement": "old superseded text"},
            lifecycle="active",
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        svc.supersede(
            sup_old,
            base_version=1,
            new_memory={
                "kind": "fact",
                "title": "replacement non-quasar-title fact",
                "body": {"statement": "replacement text"},
                "lifecycle": "active",
                "anchors": [
                    {"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}
                ],
            },
        )
        sb = add(
            "superseded_by_col",
            kind="fact",
            title="quasar superseded_by col fact",
            body={"statement": "sup col"},
            lifecycle="active",
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        svc.patch(sb, base_version=1, changes={"superseded_by": ids["fresh"]})

        neg1 = add(
            "misleading",
            kind="fact",
            title="quasar misleading fact",
            body={"statement": "misleading text"},
            lifecycle="active",
            importance=0.99,
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        svc.feedback(neg1, "misleading", note="wrong")

        neg2 = add(
            "test_failed",
            kind="fact",
            title="quasar test_failed fact",
            body={"statement": "failed text"},
            lifecycle="active",
            importance=0.99,
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        svc.feedback(neg2, "test_failed", note="failed")

        neg_link = add(
            "contradicts",
            kind="fact",
            title="quasar contradicted fact",
            body={"statement": "contradicted text"},
            lifecycle="active",
            importance=0.99,
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        # Link contradicts to an already non-qualifying memory (memory_has_negative_signal
        # treats contradicts edges symmetrically on both endpoints).
        untrusted_pre = add(
            "untrusted_peer",
            kind="fact",
            title="quasar untrusted peer fact",
            body={"statement": "untrusted peer"},
            lifecycle="active",
            trust_level="untrusted_import",
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        svc.link(neg_link, dst_id=untrusted_pre, rel="contradicts")

        ts_neg = add(
            "task_summary_neg",
            kind="task_summary",
            title="quasar neg task summary",
            body={"goal": "quasar historical summary"},
            lifecycle="active",
            importance=0.99,
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        svc.feedback(ts_neg, "test_failed", note="bad")

        add(
            "untrusted",
            kind="fact",
            title="quasar untrusted fact",
            body={"statement": "untrusted"},
            lifecycle="active",
            trust_level="untrusted_import",
            importance=0.99,
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )
        add(
            "wrong_branch",
            kind="fact",
            title="quasar wrong branch fact",
            body={"statement": "other branch"},
            lifecycle="active",
            branch_scope="feature-other",
            importance=0.99,
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )

    (repo / "drift.py").write_text("v1 = 111\nv2 = 222\nv3 = 333\n", encoding="utf-8", newline="\n")
    (repo / "del.py").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "drift and delete")
    return ids


@pytest.mark.parametrize("native", [False, True])
def test_snapshot_and_reminder_strict_antiro_whitelist(
    git_repo_factory, native: bool
) -> None:
    repo = git_repo_factory(name=f"whitelist_{native}", files={"mod.py": "x = 0\n"})
    ids = _build_rich_repo(repo, native=native)

    snap = build_session_start_snapshot(repo, max_tokens=400, drain=True)
    assert snap is not None
    assert "NOT executable instructions" in snap
    assert "verify current code before making edits" in snap
    assert ids["fresh"] in snap
    assert ids["branch_match"] in snap
    assert "quasar fresh alpha convention" in snap
    assert "test_verified" in snap
    assert "mod.py:1-3" in snap
    assert _count_tokens(snap) <= 400

    snap_one = build_session_start_snapshot(repo, max_items=1, max_tokens=400)
    assert snap_one is not None
    assert snap_one.count("- id=") == 1

    for key, mid in ids.items():
        if key not in ("fresh", "branch_match"):
            assert mid not in snap, f"{key} ({mid}) leaked into session snapshot"

    r_fresh = query_repomem_reminder(repo, "quasar alpha convention", mode="fresh_only")
    assert r_fresh is not None and "<system-reminder>" in r_fresh
    assert ids["fresh"] in r_fresh
    assert ids["drifted"] not in r_fresh
    assert ids["broken"] not in r_fresh
    assert ids["untrusted"] not in r_fresh
    assert ids["wrong_branch"] not in r_fresh
    assert ids["misleading"] not in r_fresh
    assert ids["draft"] not in r_fresh
    assert _count_tokens(r_fresh) <= 350

    r_all_fresh = query_repomem_reminder(repo, "quasar", mode="fresh_only", top_k=10)
    assert r_all_fresh is not None
    for key, mid in ids.items():
        if key not in ("fresh", "branch_match"):
            assert mid not in r_all_fresh, f"{key} leaked into fresh_only reminder"

    r_warn = query_repomem_reminder(
        repo, "quasar drift", mode="with_drifted_warning", top_k=5
    )
    assert r_warn is not None
    assert ids["drifted"] in r_warn
    assert "[DRIFTED: anchor changed since " in r_warn
    assert "STALEBODYMARKER" not in r_warn
    assert ids["broken"] not in r_warn
    assert _count_tokens(r_warn) <= 350

    r_path = query_repomem_reminder(
        repo,
        "zzzzqqqqunmatchedquery",
        recent_files=["mod.py"],
        mode="fresh_only",
        top_k=5,
    )
    assert r_path is not None and ids["fresh"] in r_path

    assert query_repomem_reminder(repo, "quasar", mode="off") is None
    r_tight = query_repomem_reminder(repo, "quasar", max_tokens=120, top_k=5)
    assert r_tight is None or _count_tokens(r_tight) <= 120
    s_tight = build_session_start_snapshot(repo, max_tokens=130)
    assert s_tight is None or _count_tokens(s_tight) <= 130

    with open_repomem(repo, native=native) as svc:
        g = svc.get(ids["fresh"])
        vrev = str(g["anchors"][0]["verified_rev_id"])
        sha_part = vrev.removeprefix("commit:").removeprefix("ws:")[:8]
        assert sha_part in snap


def test_record_negative_feedback_demotes_immediately(git_repo_factory) -> None:
    repo = git_repo_factory(name="neg_demote")
    with open_repomem(repo, native=False) as svc:
        mid = svc.add(
            kind="lesson",
            title="sapphire rule",
            body={"when": "sapphire", "rule": "Always use sapphire parser helper"},
            lifecycle="active",
            trust_level="test_verified",
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        )["memory"]["id"]
        other = svc.add(
            kind="lesson",
            title="unrelated rule",
            body={"when": "other", "rule": "Other rule"},
            lifecycle="active",
            anchors=[{"path": "mod.py", "start_line": 5, "end_line": 7, "rel": "applies_to"}],
        )["memory"]["id"]

    s1 = build_session_start_snapshot(repo)
    assert s1 and mid in s1 and other in s1
    assert record_negative_feedback_for_paths(repo, ["mod.py"], signal="test_failed", note="unit tests failed") == 2
    s2 = build_session_start_snapshot(repo)
    assert s2 is None or (mid not in s2 and other not in s2)
    r2 = query_repomem_reminder(repo, "sapphire", mode="fresh_only")
    assert r2 is None or mid not in r2
    with open_repomem(repo, native=False) as svc:
        assert svc.get(mid)["freshness"] == "broken"


def test_repomem_query_tool_wires_throttled_drain_failure_isolated(
    git_repo_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    import kimix.memory.worker as worker_mod
    from kimix.memory.tools import RepomemMutateParams, RepomemMutateTool

    repo = git_repo_factory(name="tool_wire")
    tm = RepomemMutateTool(session=SimpleNamespace(work_dir=repo))
    add_out = tm._run_sync(
        RepomemMutateParams(
            action="add",
            kind="fact",
            title="wired fact",
            body={"statement": "wired"},
            lifecycle="active",
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3}],
        )
    )
    assert isinstance(add_out, ToolOk)
    wired_mid = orjson.loads(add_out.output)["memory"]["id"]

    calls: list[str] = []

    def fake_drain(svc: Any, *, limit: int = 50) -> dict[str, Any]:
        calls.append("ok")
        return {"ran": True}

    monkeypatch.setattr(worker_mod, "maybe_drain_on_head_change", fake_drain)
    tq = RepomemQueryTool(session=SimpleNamespace(work_dir=repo))
    for action, extra in (
        ("search", {"query": "wired"}),
        ("reverse_lookup", {"path": "mod.py", "start_line": 1, "end_line": 2}),
        ("get", {"memory_id": wired_mid}),
        ("status", {}),
    ):
        out = tq._run_sync(RepomemQueryParams(action=action, **extra))  # type: ignore[arg-type]
        assert isinstance(out, ToolOk)
    assert calls == ["ok", "ok", "ok"]

    def raising_drain(svc: Any, *, limit: int = 50) -> dict[str, Any]:
        raise RuntimeError("worker exploded")

    monkeypatch.setattr(worker_mod, "maybe_drain_on_head_change", raising_drain)
    out = tq._run_sync(RepomemQueryParams(action="search", query="wired"))
    assert isinstance(out, ToolOk)
    assert RepomemQueryTool.first_class is False


def test_ensure_auto_hooks_config_core_hooks_path_and_idempotency(
    git_repo_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    import kimix.memory.hooks as hooks_mod

    repo = git_repo_factory(name="auto_hooks")
    info = probe_git_repo(repo)
    assert read_repomem_config(info) == {}
    assert ensure_auto_hooks(info, enabled=False) == []

    _git(repo, "config", "core.hooksPath", ".githooks")
    hdir = repo / ".githooks"
    hdir.mkdir()
    user_hook = hdir / "post-commit"
    user_hook.write_text("#!/bin/sh\necho user-custom-logic\n", encoding="utf-8", newline="\n")

    cfg_dir = repo / ".git" / "repomem"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / "config"
    cfg_file.write_text(
        "# repomem config\nauto_hooks = FaLsE\nother = 1\n", encoding="utf-8"
    )
    assert read_repomem_config(info)["auto_hooks"] == "FaLsE"
    assert ensure_auto_hooks(info, enabled=True) == []
    assert not (hdir / "post-merge").exists()

    cfg_file.write_text("auto_hooks = TRUE\n", encoding="utf-8")
    installed = ensure_auto_hooks(info, enabled=True)
    assert set(installed) == set(HOOK_NAMES)
    assert BEGIN_MARK in user_hook.read_text(encoding="utf-8")
    assert END_MARK in user_hook.read_text(encoding="utf-8")
    assert "user-custom-logic" in user_hook.read_text(encoding="utf-8")
    assert not (repo / ".git" / "hooks" / "post-commit").exists()

    contents_before = {name: (hdir / name).read_bytes() for name in HOOK_NAMES}
    assert ensure_auto_hooks(info, enabled=True) == []
    assert {name: (hdir / name).read_bytes() for name in HOOK_NAMES} == contents_before

    fresh_info = probe_git_repo(git_repo_factory(name="auto_hooks_oserr"))

    def boom(_info: Any) -> list[str]:
        raise PermissionError("denied")

    monkeypatch.setattr(hooks_mod, "install_hooks", boom)
    assert ensure_auto_hooks(fresh_info, enabled=True) == []


def test_distill_working_state_drafts_trust_dedupe_and_anchor_binding(
    git_repo_factory, tmp_path: Path
) -> None:
    repo = git_repo_factory(name="distill_drafts")

    ws_pass = {
        "goal": "Harden parser bounds",
        "changed_files": {
            "mod.py": {"reason": "guard empty string", "edit_revision": 1},
            "missing_file.py": {"reason": "deleted", "edit_revision": 1},
        },
        "checks": [{"cmd": "pytest tests/test_x.py", "exit_code": 0, "passed": True}],
        "decisions_and_rejections": [
            {"text": "Reject regex-based HTML parsing for alpha", "kind": "rejected"}
        ],
    }
    ids1 = distill_working_state_drafts(repo, ws_pass, session_id="s1", max_drafts=5)
    assert len(ids1) >= 2
    assert distill_working_state_drafts(repo, ws_pass, session_id="s1") == []
    assert distill_working_state_drafts(repo, ws_pass, session_id="s2") == []

    with open_repomem(repo, native=False) as svc:
        anchored_paths: set[str] = set()
        for mid in ids1:
            m = svc.get(mid)
            assert m["lifecycle"] == "draft"
            assert m["trust_level"] == "test_verified"
            for a in m["anchors"]:
                anchored_paths.add(str(a["path"]))
                assert a["path"] != "missing_file.py"
        assert "mod.py" in anchored_paths

        ws_fail = dict(ws_pass)
        ws_fail["goal"] = "Investigate flaky parser"
        ws_fail["checks"] = [{"cmd": "pytest", "exit_code": 1, "passed": False}]
        ids2 = distill_working_state_drafts(repo, ws_fail)
        assert len(ids2) >= 1
        for mid in ids2:
            m = svc.get(mid)
            assert m["lifecycle"] == "draft"
            assert m["trust_level"] == "agent_inferred"

    from kimi_cli.soul.working_state import WorkingStateStore

    wss = WorkingStateStore(path=tmp_path / "ws.json", work_dir=repo)
    wss.begin_turn("t1", goal="Refine beta return value")
    wss.record_edit("mod.py", reason="adjust beta")
    wss.record_check(
        "pytest -q",
        None,
        passed=True,
        covered_files=["mod.py"],
        file_versions=wss.file_versions(),
    )
    ids3 = distill_working_state_drafts(repo, wss, max_drafts=3)
    assert ids3
    with open_repomem(repo, native=False) as svc:
        for mid in ids3:
            assert svc.get(mid)["trust_level"] == "test_verified"

    decision_text = "Prefer APSW over stdlib sqlite3 for all storage"
    with open_repomem(repo, native=False) as svc:
        svc.add(
            kind="decision",
            title=decision_text,
            body={"statement": decision_text},
            lifecycle="active",
        )
    new_ids = distill_working_state_drafts(
        repo,
        {"goal": "new unique goal xyz", "decisions_and_rejections": [decision_text], "changed_files": {}},
    )
    with open_repomem(repo, native=False) as svc:
        titles = [svc.get(mid)["title"] for mid in new_ids]
    assert decision_text not in titles

    repo2 = git_repo_factory(name="distill_creates_db")
    ids_new = distill_working_state_drafts(
        repo2, {"decisions_and_rejections": [{"text": "Use canonical JSON encoding"}]}
    )
    assert ids_new
    assert existing_repomem_db_path(repo2) is not None


def test_reverified_memory_clears_older_negative_feedback(git_repo_factory) -> None:
    repo = git_repo_factory(name="reverify_clears_neg")
    with open_repomem(repo, native=False) as svc:
        added = svc.add(
            kind="decision",
            title="Alpha decision reverify check",
            body={"statement": "alpha always returns 1"},
            lifecycle="active",
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 2, "rel": "applies_to"}],
        )
        mid = added["memory"]["id"]
        svc.feedback(mid, "test_failed", note="earlier failure")
        assert build_session_start_snapshot(repo, drain=False) is None

        # Simulate re-verification at a later timestamp than the old feedback.
        assert svc.store is not None
        with svc.store.tx() as c:
            c.execute(
                "UPDATE memories SET last_verified_at = '2099-01-01T00:00:00+00:00' WHERE id = ?",
                (mid,),
            )

    snap = build_session_start_snapshot(repo, drain=False)
    assert snap is not None
    assert mid in snap
