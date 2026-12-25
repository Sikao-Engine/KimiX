"""/distill slash command registration, guards, flags, validation, and application tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import orjson
import pytest

from kimix.cli_impl import commands, constants
from kimix.memory import open_repomem
from kimix.memory.distill import parse_distill_args, parse_distill_bundle
from kimix.memory.errors import ValidationError


@pytest.fixture
def git_repo_factory(tmp_path: Path):
    import subprocess

    def _make(name: str | None = None, files: dict[str, str] | None = None, commit: bool = True) -> Path:
        idx = len(list(tmp_path.glob("repo_*"))) + 1
        repo = tmp_path / (name or f"repo_{idx}")
        repo.mkdir(parents=True, exist_ok=True)
        for cmd in (
            ["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"],
            ["config", "core.autocrlf", "false"], ["branch", "-M", "main"],
        ):
            subprocess.run(["git", *cmd], cwd=repo, check=True, capture_output=True)
        files_map = files if files is not None else {
            "mod.py": "def alpha():\n    x = 1\n    return x\n\ndef beta():\n    y = 2\n    return y\n"
        }
        for rel, text in files_map.items():
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8", newline="\n")
        if commit:
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-qm", "c1"], cwd=repo, check=True, capture_output=True)
        return repo

    return _make


def _make_session(work_dir: Path, history: list | None = None) -> SimpleNamespace:
    hist = history if history is not None else [{"role": "user", "content": "fix bug"}]
    return SimpleNamespace(
        status=SimpleNamespace(context_usage=0.5),
        _cli=SimpleNamespace(
            session=SimpleNamespace(work_dir=str(work_dir), id="sess-test-1"),
            soul=SimpleNamespace(context=SimpleNamespace(history=hist, token_count=120)),
        ),
    )


def _db_counts(repo: Path) -> tuple[int, dict[str, str]]:
    with open_repomem(repo, native=False) as svc:
        n = svc.store.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        rows = svc.store.conn.execute("SELECT title, lifecycle FROM memories").fetchall()
        return int(n), dict(rows)


VALID_BUNDLE = {
    "schema_version": 1,
    "task_summary": {
        "title": "Fixed alpha bounds",
        "body": {"goal": "Fix alpha bounds"},
        "trust_level": "agent_inferred",
        "anchors": [{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "evidence_at"}],
    },
    "items": [
        {
            "action": "ADD",
            "kind": "pitfall",
            "title": "Cursor cache trap",
            "body": {"when": "editing cursor", "rule": "check bounds"},
            "trust_level": "test_verified",
            "anchors": [{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}],
        },
        {
            "action": "ADD",
            "kind": "lesson",
            "title": "Inferred lesson",
            "body": {"when": "w", "rule": "r"},
            "trust_level": "agent_inferred",
            "anchors": [{"path": "mod.py", "start_line": 5, "end_line": 7, "rel": "applies_to"}],
        },
    ],
}


def _fenced(obj) -> str:
    return "```repomem-distill-v1\n" + orjson.dumps(obj).decode("utf-8") + "\n```"


def test_distill_registered_and_help_and_args() -> None:
    assert "distill" in commands._command_map
    assert "distill" in commands._command_map_keys
    assert commands._command_map["distill"] is commands._cmd_distill
    assert "/distill" in constants.HELP_STR
    assert "distill" not in commands._MULTILINE_COMMANDS

    d0 = parse_distill_args("")
    assert d0.lifecycle_mode == "draft" and d0.dry_run is False and d0.base_rev is None
    assert parse_distill_args("active").lifecycle_mode == "active"
    assert parse_distill_args("draft").lifecycle_mode == "draft"
    assert parse_distill_args("dry-run").dry_run is True
    a = parse_distill_args("active base=HEAD~2 focus on lock retry")
    assert a.lifecycle_mode == "active" and a.base_rev == "HEAD~2" and "lock retry" in a.focus
    b = parse_distill_args("base=origin/main")
    assert b.base_rev == "origin/main"


def test_parse_distill_bundle_validation_cases() -> None:
    assert parse_distill_bundle('{"schema_version":1,"items":[]}')["items"] == []
    with pytest.raises(ValidationError):
        parse_distill_bundle("no fence at all")
    with pytest.raises(ValidationError):
        parse_distill_bundle("```repomem-distill-v1\n{broken\n```")
    with pytest.raises(ValidationError):
        parse_distill_bundle(orjson.dumps({"items": [{"action": "BOGUS"}]}).decode())
    with pytest.raises(ValidationError):
        parse_distill_bundle(orjson.dumps({"items": [{"action": "PATCH_DELTA", "target_memory_id": "x", "changes": {"a": 1}}]}).decode())
    with pytest.raises(ValidationError):
        parse_distill_bundle(orjson.dumps({"items": [{"action": "ADD", "kind": "lesson", "title": "t", "body": {"when": "w"}}]}).decode())


def test_guards_no_session_empty_context_non_git(tmp_path: Path, monkeypatch, git_repo_factory) -> None:
    # 1) No active session
    monkeypatch.setattr(commands, "get_default_session", lambda: None)
    assert commands._cmd_distill(["/distill"], []) == (None, False)

    # 2) Empty context
    sess = _make_session(git_repo_factory())
    monkeypatch.setattr(commands, "get_default_session", lambda: sess)
    monkeypatch.setattr(commands, "_context_is_non_empty", lambda s: False)
    called = {"n": 0}
    monkeypatch.setattr(commands, "prompt", lambda *a, **k: called.__setitem__("n", called["n"] + 1))
    assert commands._cmd_distill(["/distill"], []) == (None, False)
    assert called["n"] == 0

    # 3) Non-git directory -> zero disk side effects
    plain = tmp_path / "non_git_plain"
    plain.mkdir()
    sess2 = _make_session(plain)
    monkeypatch.setattr(commands, "get_default_session", lambda: sess2)
    monkeypatch.setattr(commands, "_context_is_non_empty", lambda s: True)
    assert commands._cmd_distill(["/distill"], []) == (None, False)
    assert list(plain.iterdir()) == []
    assert called["n"] == 0


def test_dry_run_collects_evidence_without_llm_or_writes(git_repo_factory, monkeypatch, capsys) -> None:
    repo = git_repo_factory()
    sess = _make_session(repo)
    monkeypatch.setattr(commands, "get_default_session", lambda: sess)
    monkeypatch.setattr(commands, "_context_is_non_empty", lambda s: True)
    called = {"n": 0}
    monkeypatch.setattr(commands, "prompt", lambda *a, **k: called.__setitem__("n", called["n"] + 1))

    assert commands._cmd_distill(["/distill", "dry-run"], []) == (None, False)
    assert called["n"] == 0
    out = capsys.readouterr().out
    assert "repomem-distill-v1" in out or "base_rev_id" in out
    n, _ = _db_counts(repo)
    assert n == 0


def test_distill_persists_draft_default_and_active_policy_and_idempotency(git_repo_factory, monkeypatch) -> None:
    repo = git_repo_factory()
    hist = [{"role": "user", "content": "fix bug"}]
    sess = _make_session(repo, hist)
    monkeypatch.setattr(commands, "get_default_session", lambda: sess)
    monkeypatch.setattr(commands, "_context_is_non_empty", lambda s: True)

    def fake_prompt(prompt_str, session=None, format_output=False, **kw):
        assert "repomem-distill-v1" in prompt_str
        hist.append({"role": "assistant", "content": _fenced(VALID_BUNDLE)})

    monkeypatch.setattr(commands, "prompt", fake_prompt)

    # Default: draft for all.
    assert commands._cmd_distill(["/distill"], []) == (None, False)
    n1, life = _db_counts(repo)
    assert n1 == 3  # 1 summary + 2 lessons
    assert all(lc == "draft" for lc in life.values())

    # Re-run with identical git state & session id: idempotency prevents duplicates.
    assert commands._cmd_distill(["/distill"], []) == (None, False)
    n2, _ = _db_counts(repo)
    assert n2 == n1

    # /distill:active with a fresh session id -> only test_verified with explicit anchor promoted.
    sess._cli.session.id = "sess-test-2"
    assert commands._cmd_distill(["/distill", "active"], []) == (None, False)
    with open_repomem(repo, native=False) as svc:
        rows = svc.store.conn.execute("SELECT title, lifecycle FROM memories").fetchall()
    # Two batches now: first batch all draft, second batch promoted selectively.
    active_titles = {t for t, lc in rows if lc == "active"}
    draft_titles = {t for t, lc in rows if lc == "draft"}
    assert "Cursor cache trap" in active_titles
    assert "Inferred lesson" in draft_titles
    assert len(draft_titles) >= 3


def test_distill_zero_lesson_bundle_succeeds(git_repo_factory, monkeypatch) -> None:
    repo = git_repo_factory()
    hist: list = [{"role": "user", "content": "typo fix"}]
    sess = _make_session(repo, hist)
    monkeypatch.setattr(commands, "get_default_session", lambda: sess)
    monkeypatch.setattr(commands, "_context_is_non_empty", lambda s: True)
    monkeypatch.setattr(
        commands, "prompt",
        lambda prompt_str, session=None, format_output=False, **kw: hist.append(
            {"role": "assistant", "content": _fenced({"schema_version": 1, "task_summary": None, "items": []})}
        ),
    )
    assert commands._cmd_distill(["/distill"], []) == (None, False)
    assert _db_counts(repo)[0] == 0


def test_malformed_json_and_stale_patch_version_roll_back_atomically(git_repo_factory, monkeypatch) -> None:
    repo = git_repo_factory()
    hist: list = [{"role": "user", "content": "task"}]
    sess = _make_session(repo, hist)
    monkeypatch.setattr(commands, "get_default_session", lambda: sess)
    monkeypatch.setattr(commands, "_context_is_non_empty", lambda s: True)

    # Malformed JSON block.
    monkeypatch.setattr(
        commands, "prompt",
        lambda *a, **kw: hist.append({"role": "assistant", "content": "```repomem-distill-v1\n{not-json\n```"}),
    )
    assert commands._cmd_distill(["/distill"], []) == (None, False)
    assert _db_counts(repo)[0] == 0

    # Valid existing memory at version 1.
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="existing", body={"when": "w", "rule": "r"}, lifecycle="active", id="ex1")

    # Bundle has an ADD followed by PATCH_DELTA with stale base_version=99 -> whole tx rolls back.
    bundle = {
        "schema_version": 1,
        "task_summary": None,
        "items": [
            {"action": "ADD", "kind": "fact", "title": "should rollback", "body": {"statement": "s"}},
            {"action": "PATCH_DELTA", "target_memory_id": "ex1", "base_version": 99, "changes": {"body": {"rule": "x"}}},
        ],
    }
    monkeypatch.setattr(
        commands, "prompt",
        lambda *a, **kw: hist.append({"role": "assistant", "content": _fenced(bundle)}),
    )
    assert commands._cmd_distill(["/distill"], []) == (None, False)
    n, _ = _db_counts(repo)
    assert n == 1  # only pre-existing ex1 remains
    with open_repomem(repo, native=False) as svc:
        assert svc.get("ex1")["version"] == 1


def test_distill_patch_delta_link_only_and_secret_redaction(git_repo_factory, monkeypatch) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="target lesson", body={"when": "w", "rule": "old"}, lifecycle="active", id="tgt1")
        svc.add(kind="lesson", title="linked lesson", body={"when": "w", "rule": "l"}, lifecycle="active", id="lnk1")

    bundle = {
        "schema_version": 1,
        "task_summary": None,
        "items": [
            {"action": "PATCH_DELTA", "target_memory_id": "tgt1", "base_version": 1,
             "changes": {"body": {"rule": "updated with API_KEY=topsecret99999"}}, "trust_level": "test_verified"},
            {"action": "LINK_ONLY", "target_memory_id": "tgt1", "link": {"dst_id": "lnk1", "rel": "related"}},
            {"action": "SKIP", "reason": "low value"},
        ],
        "feedback": [{"memory_id": "tgt1", "signal": "helpful"}],
    }
    from kimix.memory.distill import apply_distill_bundle

    with open_repomem(repo, native=False) as svc:
        out = apply_distill_bundle(svc, bundle, parse_distill_args("active"), session_id="s")
        assert out["counts"]["patched"] == 1 and out["counts"]["linked"] == 1 and out["counts"]["skipped"] == 1
        body = svc.get("tgt1")["body"]
        assert "topsecret99999" not in body["rule"]
        rel = svc.related("tgt1", depth=1)
        edge_pairs = {(e["src_id"], e["dst_id"]) for e in rel["edges"]}
        assert ("tgt1", "lnk1") in edge_pairs


def test_distill_clamps_task_summary_trust_and_preserves_same_start_anchors(git_repo_factory) -> None:
    repo = git_repo_factory()
    from kimix.memory.distill import apply_distill_bundle

    with open_repomem(repo, native=False) as svc:
        svc.add(kind="lesson", title="target", body={"when": "w", "rule": "r"}, lifecycle="active", id="a_tgt")
        bundle = {
            "schema_version": 1,
            "task_summary": {
                "title": "Claimed human verified",
                "body": {"goal": "g"},
                "trust_level": "human_verified",
                "anchors": [{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "evidence_at"}],
            },
            "items": [
                {
                    "action": "LINK_ONLY",
                    "target_memory_id": "a_tgt",
                    "anchors": [
                        {"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"},
                        {"path": "mod.py", "start_line": 1, "end_line": 6, "rel": "tested_by"},
                    ],
                },
            ],
        }
        out = apply_distill_bundle(svc, bundle, parse_distill_args("active"), session_id="s-clamp")
        ts_id = out["task_summary_id"]
        assert ts_id is not None
        assert svc.get(ts_id)["trust_level"] == "agent_inferred"
        rels = {a["rel"] for a in svc.get("a_tgt")["anchors"]}
        assert {"applies_to", "tested_by"}.issubset(rels)


def test_distill_with_kaos_path_work_dir(git_repo_factory, monkeypatch, capsys) -> None:
    """Live CLI sessions expose session.work_dir as a KaosPath (not os.PathLike)."""
    from kaos.path import KaosPath

    repo = git_repo_factory()
    hist: list = [{"role": "user", "content": "fix bug"}]
    sess = _make_session(repo, hist)
    # Mirror the real CLI: work_dir is a KaosPath, which Path() cannot consume.
    sess._cli.session.work_dir = KaosPath(str(repo))
    monkeypatch.setattr(commands, "get_default_session", lambda: sess)
    monkeypatch.setattr(commands, "_context_is_non_empty", lambda s: True)
    monkeypatch.setattr(
        commands, "prompt",
        lambda prompt_str, session=None, format_output=False, **kw: hist.append(
            {"role": "assistant", "content": _fenced(VALID_BUNDLE)}
        ),
    )

    assert commands._cmd_distill(["/distill", "dry-run"], []) == (None, False)
    out = capsys.readouterr().out
    assert "repomem-distill-v1" in out or "base_rev_id" in out

    assert commands._cmd_distill(["/distill"], []) == (None, False)
    n, life = _db_counts(repo)
    assert n == 3
    assert all(lc == "draft" for lc in life.values())


def test_distill_with_kaos_path_non_git_dir_reports_error(tmp_path: Path, monkeypatch, capsys) -> None:
    from kaos.path import KaosPath

    plain = tmp_path / "kaos_non_git"
    plain.mkdir()
    sess = _make_session(plain)
    sess._cli.session.work_dir = KaosPath(str(plain))
    monkeypatch.setattr(commands, "get_default_session", lambda: sess)
    monkeypatch.setattr(commands, "_context_is_non_empty", lambda s: True)
    assert commands._cmd_distill(["/distill"], []) == (None, False)
    out = capsys.readouterr()
    assert "only supported inside an initialized Git repository" in (out.out + out.err)
    assert list(plain.iterdir()) == []
