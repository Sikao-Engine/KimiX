"""/distill slash command registration, guards, flags, validation, and application tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import orjson
import pytest

from kimix.cli_impl import commands, constants
from kimix.memory import open_repomem
from kimix.memory.distill import (
    apply_distill_bundle,
    build_distill_prompt,
    build_evidence_package,
    parse_distill_args,
    parse_distill_bundle,
)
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


def test_evidence_redacts_commands_and_focus(git_repo_factory, monkeypatch) -> None:
    from kimix import utils

    repo = git_repo_factory()
    inv = SimpleNamespace(
        arguments={}, tool_name="shell", command="API_KEY=secret123456 pytest",
        output="exit 1", message="", is_error=True,
    )
    monkeypatch.setattr(utils, "collect_tool_invocations", lambda session: [inv])
    opts = parse_distill_args("focus PASSWORD=secret123456")
    with open_repomem(repo) as svc:
        ev = build_evidence_package(svc, session=_make_session(repo), focus=opts.focus)
        assert "pytest" in ev["verification"][0]["command"]
        assert "pytest" in ev["failed_attempts"][0]["attempt"]
        assert "secret123456" not in orjson.dumps(ev).decode()
        assert "secret123456" not in build_distill_prompt(ev, opts)


@pytest.mark.parametrize("native", [False, True])
def test_retry_distill_does_not_repeat_feedback_or_break_anchor_links(git_repo_factory, native) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=native) as svc:
        svc.add(id="m", title="example", kind="fact", body={"statement": "example"})
        bundle = {
            "items": [{"action": "PATCH_DELTA", "target_memory_id": "m", "base_version": 1,
                       "changes": {"title": "patched"}, "anchors": [{"path": "mod.py"}]}],
            "feedback": [{"memory_id": "m", "signal": "helpful"}],
        }
        for _ in range(2):
            result = apply_distill_bundle(svc, bundle, parse_distill_args(""))
            assert result["warnings"] == []
        assert svc.get("m")["version"] == 3
    with open_repomem(repo, native=False) as svc:
        assert svc.store.conn.execute("SELECT COUNT(*) FROM memory_feedback").fetchone() == (1,)


@pytest.mark.parametrize("payload", [
    {"schema_version": True}, {"schema_version": 1.5}, {"schema_version": None},
    {"items": [{"action": "PATCH_DELTA", "target_memory_id": "m",
                "base_version": True, "changes": {"title": "changed"}}]},
    {"items": [{"action": "PATCH_DELTA", "target_memory_id": "m", "base_version": 1,
                "changes": {"body": {"_replace": True, "statement": "replacement"}}}]},
])
def test_distill_rejects_invalid_versions_and_replacement(payload) -> None:
    with pytest.raises(ValidationError):
        parse_distill_bundle(orjson.dumps(payload).decode())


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


def test_preview_uses_existing_memories_without_saving_worktree(git_repo_factory) -> None:
    repo = git_repo_factory()
    with open_repomem(repo, native=False) as svc:
        svc.add(id="a", title="bootstrap", body={"statement": "example"}, kind="fact")
    (repo / "private.txt").write_bytes(b"private")
    with open_repomem(repo, preview=True) as svc:
        ev = build_evidence_package(svc, focus="bootstrap")
        assert ev["similar_memories"][0]["id"] == "a"
    with open_repomem(repo, native=False) as svc:
        assert svc.store.get_snapshot_row(ev["result_rev_id"]) is None


def test_distill_accepts_canonical_commit_base_and_staged_unborn(git_repo_factory) -> None:
    import subprocess

    repo = git_repo_factory(commit=False)
    subprocess.run(["git", "add", "mod.py"], cwd=repo, check=True)
    with open_repomem(repo, native=False) as svc:
        ev = build_evidence_package(svc)
        assert ev["changed_files"] == [{"path": "mod.py", "status": "A"}]
        assert ev["repo_id"] == svc.status()["repo_id"]
    subprocess.run(["git", "commit", "-qm", "first"], cwd=repo, check=True)
    (repo / "mod.py").write_bytes(b"# modified\n")
    with open_repomem(repo, native=False) as svc:
        ev = build_evidence_package(svc, base_rev="commit:" + svc.info.head_sha)
        assert "+# modified" in ev["diff_summary"]


def test_dry_run_does_not_persist_worktree_contents(git_repo_factory, monkeypatch) -> None:
    repo = git_repo_factory()
    (repo / "private.txt").write_bytes(b"private")
    monkeypatch.setattr(commands, "get_default_session", lambda: _make_session(repo))
    monkeypatch.setattr(commands, "_context_is_non_empty", lambda s: True)
    commands._cmd_distill(["/distill", "dry-run"], [])
    assert not (repo / ".git" / "repomem").exists()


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


def test_parse_distill_bundle_normalizes_llm_shape_drift() -> None:
    prompt = build_distill_prompt({"repo_id": "r"}, parse_distill_args(""))
    assert "constraints (string[]" in prompt and "'statement' (string" in prompt

    overlap_anchor = {"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "evidence_at"}
    extra_anchor = {"path": "mod.py", "start_line": 2, "end_line": 4, "rel": "evidence_at"}
    raw = {
        "schema_version": 1,
        "task_summary": {
            "title": "Plan only",
            "body": {
                "goal": "Analyze and write a plan",
                "constraints": "no code change; Chinese output",
                "code_evidence": [overlap_anchor, extra_anchor, "change_plan.md:1-5"],
            },
            "anchors": [overlap_anchor],
        },
        "items": [
            {
                "action": "ADD",
                "kind": "decision",
                "title": "Use albedo multipliers",
                "body": {
                    "when": "tuning fog color",
                    "rule": "Adjust lighting-side multipliers instead of albedo",
                    "why": "Albedo cannot brighten shadow side",
                    "alternatives_rejected": "adding a second emissive pin",
                },
            },
            {
                "action": "ADD",
                "kind": "lesson",
                "title": "Steps as string",
                "body": {"when": "w", "steps": "run verification script"},
            },
            {
                "action": "ADD",
                "kind": "fact",
                "statement": "Flat top-level statement",
                "title": "Flat fact",
            },
        ],
    }
    b = parse_distill_bundle(_fenced(raw))
    ts = b["task_summary"]
    assert ts["body"]["constraints"] == ["no code change; Chinese output"]
    assert ts["body"]["code_evidence"] == ["mod.py:1-3", "mod.py:2-4", "change_plan.md:1-5"]
    assert len(ts["anchors"]) == 2  # overlapping anchor deduped, extra anchor hoisted

    dec = b["items"][0]["body"]
    assert dec["statement"] == "Adjust lighting-side multipliers instead of albedo"
    assert dec["rationale"] == "Albedo cannot brighten shadow side"
    assert dec["alternatives_rejected"] == ["adding a second emissive pin"]
    assert b["items"][1]["body"]["steps"] == ["run verification script"]
    assert b["items"][2]["body"]["statement"] == "Flat top-level statement"

    # Non-list/non-string constraints and genuinely missing statement still fail.
    bad_ts = {"task_summary": {"title": "t", "body": {"goal": "g", "constraints": {"a": 1}}}}
    with pytest.raises(ValidationError):
        parse_distill_bundle(_fenced(bad_ts))
    bad_dec = {"items": [{"action": "ADD", "kind": "decision", "title": "d", "body": {"rule": ""}}]}
    with pytest.raises(ValidationError):
        parse_distill_bundle(_fenced(bad_dec))


def test_distill_llm_shape_drift_applies_end_to_end(git_repo_factory, monkeypatch, capsys) -> None:
    """Regression for D:/TestUE rejection: string constraints + anchor-dict code_evidence + rule-only decision."""
    repo = git_repo_factory()
    hist: list = [{"role": "user", "content": "analyze"}]
    sess = _make_session(repo, hist)
    bundle = {
        "schema_version": 1,
        "task_summary": {
            "title": "SVTFog analysis",
            "body": {
                "goal": "Analyze material issues",
                "constraints": "no code change / no asset change; Chinese",
                "failed_attempts": ["ls wrong Content path failed"],
                "verification": ["python path check exit 0"],
                "code_evidence": [
                    {"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "evidence_at"}
                ],
            },
            "anchors": [{"path": "mod.py", "start_line": 1, "end_line": 3, "rel": "evidence_at"}],
        },
        "items": [
            {
                "action": "ADD",
                "kind": "decision",
                "title": "Albedo cannot colour shadow side",
                "body": {
                    "when": "changing volume color",
                    "rule": "Add light/shadow color multipliers in ComputeInScattering",
                    "why": "Albedo multiplies incoming light",
                    "dont": "Do not wire color into Custom node",
                    "verify": "default values bitwise identical",
                    "not_applicable_when": "emissive material",
                },
            }
        ],
    }
    monkeypatch.setattr(commands, "get_default_session", lambda: sess)
    monkeypatch.setattr(commands, "_context_is_non_empty", lambda s: True)
    monkeypatch.setattr(
        commands, "prompt",
        lambda prompt_str, session=None, format_output=False, **kw: hist.append(
            {"role": "assistant", "content": _fenced(bundle)}
        ),
    )

    # Default open_repomem path (native engine when active) must accept the coerced bodies.
    assert commands._cmd_distill(["/distill"], []) == (None, False)
    out = capsys.readouterr()
    assert "/distill applied: created=2" in (out.out + out.err)
    assert _db_counts(repo)[0] == 2
    with open_repomem(repo, native=False) as svc:
        rows = svc.store.conn.execute("SELECT id, kind FROM memories ORDER BY kind").fetchall()
        by_kind = {r[1]: r[0] for r in rows}
        ts_mem = svc.get(by_kind["task_summary"])
        assert ts_mem["body"]["constraints"] == ["no code change / no asset change; Chinese"]
        assert ts_mem["body"]["code_evidence"] == ["mod.py:1-3"]
        assert len(ts_mem["anchors"]) == 1
        dec_mem = svc.get(by_kind["decision"])
        assert dec_mem["body"]["statement"].startswith("Add light/shadow")
        assert dec_mem["body"]["rationale"] == "Albedo multiplies incoming light"


def test_distill_relaxes_anchor_validation_for_binary_and_bad_spans(git_repo_factory) -> None:

    # Binary .uasset with NUL bytes has 0 text lines; previously start_line=96 rejected the bundle.
    repo = git_repo_factory(files={
        "bin.uasset": "placeholder",
        "mod.py": "def alpha():\n    x = 1\n    return x\n\ndef beta():\n    return 2\n",
    })
    (repo / "bin.uasset").write_bytes(b"\x89BIN\x00\x01\x02binary\x00payload")

    with open_repomem(repo) as svc:
        svc.add(kind="lesson", title="target", body={"when": "w", "rule": "r"}, lifecycle="active", id="rel_tgt")
        bundle = {
            "schema_version": 1,
            "task_summary": {
                "title": "Binary anchor summary",
                "body": {"goal": "Inspect uasset"},
                # Single dict anchor (not a list), out-of-range lines, unusual rel:
                "anchors": {"path": "bin.uasset", "start_line": 96, "end_line": 106, "rel": "bogus_rel"},
            },
            "items": [
                {
                    "action": "ADD",
                    "kind": "pitfall",
                    "title": "Anchors on binary and missing files",
                    "body": {"when": "w", "rule": "r"},
                    "importance": "not-a-number",
                    "keywords": "single-keyword",
                    "anchors": [
                        {"path": "bin.uasset", "start_line": 96, "end_line": 106, "rel": "applies_to"},
                        {"path": "mod.py", "start_line": 1, "end_line": 999, "rel": "tested_by"},
                        {"path": "src/does_not_exist.py", "start_line": "bad", "end_line": 3, "rel": "applies_to"},
                        {"path": str(repo / "mod.py"), "start_line": 2, "end_line": 2, "rel": "applies_to"},
                        {"path": "D:/outside_repo/engine.cpp", "start_line": 1, "end_line": 5, "rel": "applies_to"},
                        "/SingleVolume/Material.M_MountainFog",
                    ],
                },
                {
                    "action": "LINK_ONLY",
                    "target_memory_id": "rel_tgt",
                    "link": {"dst_id": "mem_missing", "rel": "not_a_link_rel"},
                    "anchors": [
                        {"path": "bin.uasset", "start_line": 50, "end_line": 80, "rel": "applies_to"},
                    ],
                },
            ],
        }
        out = apply_distill_bundle(svc, bundle, parse_distill_args(""), session_id="s-relax")
        assert out["counts"]["created"] == 2
        assert out["counts"]["linked"] == 1
        assert any("non-repository path" in w for w in out["warnings"])

        ts_mem = svc.get(out["task_summary_id"])
        assert len(ts_mem["anchors"]) == 1
        assert ts_mem["anchors"][0]["kind"] == "file"
        assert ts_mem["anchors"][0]["rel"] == "evidence_at"

        add_id = next(mid for mid in out["created"] if mid != out["task_summary_id"])
        add_mem = svc.get(add_id)
        assert add_mem["importance"] == 0.5
        # 5 anchors kept (4 repo paths + 1 missing repo file), only external paths dropped.
        assert len(add_mem["anchors"]) == 4
        range_spans = {(a["start_line"], a["end_line"]) for a in add_mem["anchors"] if a["kind"] == "range"}
        assert (1, 6) in range_spans and (2, 2) in range_spans

        tgt_mem = svc.get("rel_tgt")
        assert any(a["path"] == "bin.uasset" and a["kind"] == "file" for a in tgt_mem["anchors"])
