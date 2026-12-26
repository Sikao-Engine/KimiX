"""Export/import round-trips, conflict checks, and git hooks manager tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import orjson
import pytest

from kimix.memory import open_repomem
from kimix.memory.errors import ValidationError
from kimix.memory.hooks import BEGIN_MARK, END_MARK, HOOK_NAMES


@pytest.mark.parametrize("native", [False, True])
def test_import_roundtrips_links_and_updates_in_place(git_repo_factory, tmp_path, native) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=native) as src:
        for mid in ("a", "b"):
            src.add(kind="fact", id=mid, title=mid, body={"statement": mid})
        src.link("a", dst_id="b", rel="supports", weight=0.75)
        text = src.export_jsonl()
        src.patch("a", base_version=2, changes={"title": "new"})
        updated = src.export_jsonl()
    with open_repomem(repo, db_path=tmp_path / "copy.db", native=native) as dst:
        dst.import_jsonl(text)
        links = dst.get("a")["links"]
        assert [(link["src_id"], link["dst_id"], link["rel"], link["weight"]) for link in links] == [
            ("a", "b", "supports", 0.75)
        ]
        assert dst.import_jsonl(updated, allow_update=True)["count"] == 2
        assert dst.get("a")["title"] == "new"
        assert len(dst.get("a")["links"]) == 1


@pytest.mark.parametrize("native", [False, True])
def test_import_invalid_later_record_rolls_back(git_repo_factory, native) -> None:
    with open_repomem(git_repo_factory(), native=native) as svc:
        text = (
            '{"id":"a","kind":"fact","title":"good","body":{"statement":"ok"}}\n'
            '{"id":"b","kind":"fact","title":"bad","body":{"statement":"ok"},"lifecycle":"invalid"}\n'
        )
        with pytest.raises(ValidationError):
            svc.import_jsonl(text)
        assert svc.export_jsonl() == ""


@pytest.mark.parametrize("native", [False, True])
def test_update_import_preserves_history_and_moves_anchor(git_repo_factory, tmp_path, native) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=native) as src:
        src.add(id="a", title="old", kind="fact", body={"statement": "a"},
                anchors=[{"id": "location", "path": "mod.py", "start_line": 1, "end_line": 3}])
        first = src.export_jsonl()
        src.rebind("a", updates={"start_line": 5, "end_line": 7})
        src.patch("a", base_version=2, changes={"title": "updated"})
        second = src.export_jsonl()
    with open_repomem(repo, db_path=tmp_path / "copy.db", native=native) as dst:
        dst.import_jsonl(first)
        dst.import_jsonl(second, allow_update=True)
        updated = dst.get("a")
        assert updated["anchors"][0]["start_line"] == 5
        assert updated["title"] == "updated"
        assert updated["version"] == 2
        assert dst.diff("a", 1, 2)["changes"]["title"]["before"] == "old"
        collision = orjson.loads(first)
        collision["memory"]["id"] = "other"
        with pytest.raises(ValidationError):
            dst.import_jsonl(orjson.dumps(collision).decode())
        assert dst.get("a")["anchors"][0]["start_line"] == 5
        assert dst.batch_get(["other"])["missing"] == ["other"]
        broken = orjson.loads(second)
        broken["anchors"][0]["rel"] = "not_a_relation"
        with pytest.raises(ValidationError):
            dst.import_jsonl(orjson.dumps(broken).decode(), allow_update=True)
        assert dst.get("a")["version"] == 2
        assert dst.get("a")["anchors"][0]["start_line"] == 5


def test_jsonl_export_import_roundtrip_and_conflicts(git_repo_factory, tmp_path: Path) -> None:
    repo = git_repo_factory()
    db2 = tmp_path / "second_db" / "memory.db"
    with open_repomem(repo, native=False) as s1:
        s1.add(kind="lesson", title="export lesson one", body={"when": "w", "rule": "r1"}, lifecycle="active", id="e1",
               keywords=["k1"], scope={"path_globs": ["*.py"]},
               anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}])
        s1.add(kind="task_summary", title="export summary", body={"goal": "g"}, lifecycle="active", id="e2")
        s1.link("e1", dst_id="e2", rel="derived_from")
        text = s1.export_jsonl()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        assert len(lines) == 2

        # Same repo, separate DB file -> clean import.
        with open_repomem(repo, db_path=db2, native=False) as s2:
            dry = s2.import_jsonl(text, dry_run=True)
            assert dry["dry_run"] is True and dry["count"] == 2
            assert s2.store.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0

            res = s2.import_jsonl(text)
            assert res["count"] == 2 and set(res["imported"]) == {"e1", "e2"}
            g = s2.get("e1")
            assert g["title"] == "export lesson one" and g["body"]["rule"] == "r1"
            assert len(g["anchors"]) == 1 and g["anchors"][0]["bound_norm_hash"]

            # Importing again conflicts and does not overwrite.
            res2 = s2.import_jsonl(text)
            assert len(res2["conflicts"]) == 2
            assert res2["count"] == 0

        # Malformed JSONL and invalid schema fail with zero partial writes.
        with open_repomem(repo, db_path=db2, native=False) as s3:
            before = s3.store.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            with pytest.raises(ValidationError):
                s3.import_jsonl('{"broken": \n')
            bad_rec = '{"schema_version":1,"type":"memory","memory":{"id":"bad1","kind":"lesson","title":"x","body":{"when":"only-when-no-rule"},"keywords":[],"scope":{}}}\n'
            with pytest.raises(ValidationError):
                s3.import_jsonl(bad_rec)
            after = s3.store.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            assert after == before


def test_markdown_export_import_roundtrip(git_repo_factory, tmp_path: Path) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as s1:
        s1.add(kind="decision", title="Use SQLite", body={"statement": "WAL mode locally", "rationale": "fast"}, lifecycle="active", id="dec1")
        md = s1.export_markdown()
        assert md.startswith("---\n") and "record_json" in md
        with open_repomem(repo, db_path=tmp_path / "md_db" / "memory.db", native=False) as s2:
            out = s2.import_markdown(md)
            assert out["count"] == 1
            assert s2.get("dec1")["body"]["statement"] == "WAL mode locally"


def test_hooks_install_uninstall_chain_and_lf_endings(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        hooks_dir = svc.info.git_common_dir / "hooks"
        hooks_dir.mkdir(parents=True, exist_ok=True)
        user_hook = hooks_dir / "post-commit"
        user_hook.write_text("#!/bin/sh\necho custom-hook-body\n", encoding="utf-8", newline="\n")

        installed = svc.install_hooks()
        assert set(installed) == set(HOOK_NAMES)
        status = svc.hooks_status()
        assert all(status.values())
        for name in HOOK_NAMES:
            raw = (hooks_dir / name).read_bytes()
            assert b"\r\n" not in raw
            txt = raw.decode("utf-8")
            assert txt.startswith("#!/bin/sh\n")
            assert BEGIN_MARK in txt and END_MARK in txt
            assert "kimix.memory.cli hooks-event" in txt
            assert "prompt(" not in txt
        # Idempotent install does not duplicate blocks.
        svc.install_hooks()
        assert user_hook.read_text(encoding="utf-8").count(BEGIN_MARK) == 1
        assert "custom-hook-body" in user_hook.read_text(encoding="utf-8")

        removed = svc.uninstall_hooks()
        assert set(removed) == set(HOOK_NAMES)
        assert "custom-hook-body" in user_hook.read_text(encoding="utf-8")
        assert BEGIN_MARK not in user_hook.read_text(encoding="utf-8")
        assert not (hooks_dir / "post-merge").exists() or BEGIN_MARK not in (hooks_dir / "post-merge").read_text()
        assert not any(svc.hooks_status().values())


def test_hooks_respect_core_hooks_path(git_repo_factory) -> None:
    repo = git_repo_factory()
    subprocess.run(["git", "config", "core.hooksPath", ".myhooks"], cwd=repo, check=True)
    with open_repomem(repo, native=False) as svc:
        svc.install_hooks()
        custom = repo / ".myhooks"
        assert (custom / "post-commit").is_file()
        assert (svc.info.git_common_dir / "hooks" / "post-commit").exists() is False
        svc.uninstall_hooks()


def test_hook_event_cli_always_exit_zero_and_records_outbox(git_repo_factory, monkeypatch) -> None:
    from kimix.memory.hooks import run_hooks_event_cli

    repo = git_repo_factory()
    monkeypatch.chdir(repo)
    rc = run_hooks_event_cli(["post-commit", "HEAD"])
    assert rc == 0
    with open_repomem(repo, native=False) as svc:
        rows = svc.store.conn.execute("SELECT kind, entity_id FROM outbox WHERE kind='reproject'").fetchall()
        assert len(rows) >= 1 and rows[0][1] == "post-commit"


