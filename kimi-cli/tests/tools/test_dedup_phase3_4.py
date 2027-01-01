"""Tests for Phase 3 (P2) and Phase 4 (P3) result-dedup integrations.

Covers:
- grep (Stage-1 post-execution output fingerprint + Stage-2 single-file
  short-circuit, force_reread, tiny outputs, history rollback, cache off)
- recall (artifact exact + covering ranges, prune_ref/turn_id protection
  invariant, BM25 query fingerprint dedup, force_reread, errors not cached)
- repomem_query / repomem_mutate (pure-DB vs code-coupled epochs, db_sig,
  mutation invalidation, force_reread, errors not cached)
- memory (search/list fingerprint dedup, save/delete invalidation, external
  DB change, force_reread)
- web_search (provider short-circuit, TTL expiry, force_reread, failure not
  cached, include_content separation, query normalization)
- todo_list (short-list anti-drift threshold, long-list fold, write
  invalidation, force_reread)

Deterministic, offline; web_search uses a fake provider.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest
from kosong.message import Message
from kosong.tooling import ToolOk

from kimi_cli.memory.store import MemoryStore
from kimi_cli.soul.artifact_store import get_artifact_store
from kimi_cli.soul.history_index import HistoryIndex
from kimi_cli.tools.file.grep_local import Params as GrepParams
from kimi_cli.tools.recall import (
    MemoryParams,
    MemoryTool,
    RecallParams,
    RecallTool,
)
from kimi_cli.tools.result_dedup_cache import (
    bump_session_epoch,
    get_result_dedup_cache,
    get_session_epoch,
)
from kimi_cli.tools.todo import Params as TodoParams
from kimi_cli.tools.todo import Todo, TodoList
from kimi_cli.tools.web.search import Params as WebParams
from kimi_cli.tools.web.search import SearchWeb
from kimi_cli.utils.tokens import count_tokens
from kimi_cli.wire.types import TextPart
from kimix.memory.tools import (
    RepomemMutateParams,
    RepomemMutateTool,
    RepomemQueryParams,
    RepomemQueryTool,
)


def _attach_context(
    runtime: Any, *, history_len: int = 4, turn_id: str = "turn-1"
) -> SimpleNamespace:
    context = SimpleNamespace(history=[object() for _ in range(history_len)])
    runtime.soul = SimpleNamespace(_current_turn_id=turn_id, _context=context)
    return context


# ── grep ────────────────────────────────────────────────────────────────────


async def test_grep_stage1_directory_fingerprint_change_force_and_recorder(
    runtime: Any, grep_tool: Any, temp_work_dir: Any, session: Any
) -> None:
    _attach_context(runtime, turn_id="turn-1")
    work = Path(str(temp_work_dir))
    search_dir = work / "gdir"
    search_dir.mkdir()
    target = search_dir / "a.txt"

    def write(version: str) -> None:
        target.write_text(
            "\n".join(
                f"needle {version} line {i} payload data value {i}" for i in range(70)
            )
            + "\n",
            encoding="utf-8",
        )

    write("alpha")
    params = GrepParams(pattern="needle", path=str(search_dir), output_mode="content", record=True)

    first = await grep_tool(params)
    assert not first.is_error, first.message
    assert "needle alpha line 0" in first.output
    recorded_at = session.custom_data.get("grep", {}).get("updated_at")
    assert recorded_at is not None

    second = await grep_tool(params)
    assert not second.is_error, second.message
    assert second.output.startswith("[grep: identical output since turn ")
    assert "already in context" in second.output
    assert "force_reread=true" in second.output
    assert "needle alpha line 0" not in second.output
    assert len(second.output) < len(first.output)
    # grep_recorder must not run again on a pointer hit.
    assert session.custom_data.get("grep", {}).get("updated_at") == recorded_at

    # A changed directory search changes the output fingerprint -> full output.
    write("beta")
    changed = await grep_tool(params)
    assert not changed.is_error, changed.message
    assert "needle beta line 0" in changed.output
    assert not changed.output.startswith("[grep:")

    # force_reread bypasses lookup and refreshes the stored turn.
    runtime.soul._current_turn_id = "turn-2"
    runtime.soul._context.history.append(object())
    forced = await grep_tool(
        GrepParams(
            pattern="needle",
            path=str(search_dir),
            output_mode="content",
            force_reread=True,
        )
    )
    assert not forced.is_error, forced.message
    assert "needle beta line 0" in forced.output
    assert not forced.output.startswith("[grep:")
    after_force = await grep_tool(params)
    assert after_force.output.startswith("[grep: identical output since turn 2 ")


async def test_grep_stage2_single_file_short_circuit_and_invalidation(
    runtime: Any, grep_tool: Any, temp_work_dir: Any
) -> None:
    _attach_context(runtime, turn_id="turn-1")
    target = Path(str(temp_work_dir)) / "single.py"

    def write(version: str) -> None:
        target.write_text(
            "\n".join(
                f"needle single {version} line {i} payload data value {i}"
                for i in range(80)
            )
            + "\n",
            encoding="utf-8",
        )

    write("v1")
    calls = {"n": 0}
    original = grep_tool._run_rg_subprocess

    async def counting_run(args: list[str], timeout: int):
        calls["n"] += 1
        return await original(args, timeout)

    grep_tool._run_rg_subprocess = counting_run
    params = GrepParams(pattern="needle", path=str(target), output_mode="content")

    first = await grep_tool(params)
    assert not first.is_error, first.message
    assert "needle single v1 line 0" in first.output
    assert calls["n"] == 1

    second = await grep_tool(params)
    assert not second.is_error, second.message
    assert second.output.startswith("[grep: identical output since turn ")
    assert "needle single v1 line 0" not in second.output
    # Stage 2 short-circuited before spawning ripgrep.
    assert calls["n"] == 1

    # Changing the single file invalidates the fingerprint -> rg runs again.
    write("v2")
    changed = await grep_tool(params)
    assert not changed.is_error, changed.message
    assert calls["n"] == 2
    assert "needle single v2 line 0" in changed.output
    assert not changed.output.startswith("[grep:")

    fourth = await grep_tool(params)
    assert fourth.output.startswith("[grep: identical output since turn ")
    assert calls["n"] == 2

    # force_reread re-runs rg and refreshes the Stage-2 entry for later hits.
    runtime.soul._current_turn_id = "turn-2"
    runtime.soul._context.history.append(object())
    forced = await grep_tool(
        GrepParams(
            pattern="needle",
            path=str(target),
            output_mode="content",
            force_reread=True,
        )
    )
    assert not forced.is_error, forced.message
    assert calls["n"] == 3
    assert "needle single v2 line 0" in forced.output
    after_force = await grep_tool(params)
    assert after_force.output.startswith("[grep: identical output since turn 2 ")
    assert calls["n"] == 3


async def test_grep_tiny_output_not_folded(
    runtime: Any, grep_tool: Any, temp_work_dir: Any
) -> None:
    _attach_context(runtime)
    target = Path(str(temp_work_dir)) / "tiny.txt"
    target.write_text("needle tiny\n", encoding="utf-8")
    params = GrepParams(pattern="needle", path=str(target), output_mode="content")
    first = await grep_tool(params)
    second = await grep_tool(params)
    assert not first.is_error and not second.is_error
    assert not second.output.startswith("[grep:")
    assert second.output == first.output


async def test_grep_history_rollback_and_read_cache_disabled(
    runtime: Any, grep_tool: Any, temp_work_dir: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _attach_context(runtime, history_len=5)
    work = Path(str(temp_work_dir))
    search_dir = work / "hdir"
    search_dir.mkdir()
    (search_dir / "a.txt").write_text(
        "\n".join(f"needle hist line {i} payload data value {i}" for i in range(70))
        + "\n",
        encoding="utf-8",
    )
    params = GrepParams(pattern="needle", path=str(search_dir), output_mode="content")

    first = await grep_tool(params)
    assert not first.is_error, first.message
    second = await grep_tool(params)
    assert second.output.startswith("[grep: identical output since turn ")

    # history_len rollback invalidates the cached pointer.
    context.history = [object(), object()]
    third = await grep_tool(params)
    assert not third.output.startswith("[grep:")
    assert "needle hist line 0" in third.output

    # Global cache switch off bypasses dedup completely.
    monkeypatch.setattr(runtime.config.loop_control, "read_cache_enabled", False)
    off_first = await grep_tool(params)
    off_second = await grep_tool(params)
    assert not off_second.output.startswith("[grep:")
    assert off_second.output == off_first.output


# ── recall ──────────────────────────────────────────────────────────────────


@pytest.fixture
def recall_env(runtime: Any, tmp_path: Path):
    _attach_context(runtime, history_len=4, turn_id="turn-recall")
    hist = HistoryIndex(jsonl_path=tmp_path / "history.jsonl")
    hist.load()
    hist.index_messages(
        [
            Message(
                role="user",
                content=[
                    TextPart(text="zirconium archived topic initial user question")
                ],
            )
        ]
    )
    hist.mark_compacted()
    hist.index_elided(
        [
            (
                "prune_7",
                "tool",
                "zirconium archived topic FULL RESTORED CONTENT "
                + "payload detail " * 30,
            )
        ]
    )
    hist.mark_compacted()
    runtime.history_index = hist
    store = get_artifact_store(runtime.session)
    assert store is not None
    lines = [f"artifact line {i:03d} payload data value {i}" for i in range(1, 221)]
    artifact_id = store.store_text(
        "\n".join(lines), kind="tool_output", tool_name="bash", command="cat big.log"
    )
    assert artifact_id is not None
    try:
        yield runtime, hist, artifact_id
    finally:
        hist.close()


async def test_recall_artifact_exact_covering_force_and_errors(
    recall_env: Any,
) -> None:
    runtime, _hist, artifact_id = recall_env
    restored: list[str] = []
    tool = RecallTool(runtime=runtime, on_restore_ref=restored.append)

    first = await tool(
        RecallParams(
            artifact_id=artifact_id,
            artifact_op="read_range",
            start_line=1,
            max_lines=50,
        )
    )
    assert not first.is_error, first.message
    assert "artifact line 001" in first.output

    exact = await tool(
        RecallParams(
            artifact_id=artifact_id,
            artifact_op="read_range",
            start_line=1,
            max_lines=50,
        )
    )
    assert exact.output.startswith("[recall: already recalled since turn ")
    assert "already in context" in exact.output
    assert "force_reread=true" in exact.output
    assert "artifact line 001" not in exact.output
    assert len(exact.output) < len(first.output)

    # Inside the earlier 1-50 range -> covering hit returns a pointer.
    covered = await tool(
        RecallParams(
            artifact_id=artifact_id,
            artifact_op="read_range",
            start_line=10,
            max_lines=10,
        )
    )
    assert covered.output.startswith("[recall: already recalled since turn ")
    assert "lines 1-50" in covered.output
    assert "artifact line 010" not in covered.output

    # Tail read reaching EOF: later bounded requests are covered too.
    tail = await tool(
        RecallParams(
            artifact_id=artifact_id,
            artifact_op="read_range",
            start_line=170,
            max_lines=100,
        )
    )
    assert not tail.is_error, tail.message
    assert "artifact line 170" in tail.output
    assert "artifact line 220" in tail.output
    eof_cover = await tool(
        RecallParams(
            artifact_id=artifact_id,
            artifact_op="read_range",
            start_line=200,
            max_lines=100,
        )
    )
    assert eof_cover.output.startswith("[recall: already recalled since turn ")
    assert "lines 170-220" in eof_cover.output

    # force_reread bypasses lookup and refreshes the stored turn.
    runtime.soul._current_turn_id = "turn-recall-2"
    runtime.soul._context.history.append(object())
    forced = await tool(
        RecallParams(
            artifact_id=artifact_id,
            artifact_op="read_range",
            start_line=1,
            max_lines=50,
            force_reread=True,
        )
    )
    assert not forced.is_error, forced.message
    assert "artifact line 001" in forced.output
    assert not forced.output.startswith("[recall:")
    after_force = await tool(
        RecallParams(
            artifact_id=artifact_id,
            artifact_op="read_range",
            start_line=1,
            max_lines=50,
        )
    )
    assert after_force.output.startswith("[recall: already recalled since turn 2 ")

    # Errors are never cached.
    missing1 = await tool(RecallParams(artifact_id="art_deadbeefdeadbeef"))
    missing2 = await tool(RecallParams(artifact_id="art_deadbeefdeadbeef"))
    assert missing1.is_error and missing2.is_error
    assert not missing2.output.startswith("[recall:")


async def test_recall_prune_ref_turn_id_query_notify_and_dedup(
    recall_env: Any,
) -> None:
    runtime, hist, _artifact_id = recall_env
    restored: list[str] = []
    tool = RecallTool(runtime=runtime, on_restore_ref=restored.append)

    # prune_ref exact restore + cache hit still protects the ref.
    restored.clear()
    p1 = await tool(RecallParams(prune_ref="prune_7"))
    assert not p1.is_error, p1.message
    assert "FULL RESTORED CONTENT" in p1.output
    assert restored == ["prune_7"]

    restored.clear()
    p2 = await tool(RecallParams(prune_ref="prune_7"))
    assert p2.output.startswith("[recall: already restored since turn ")
    assert "prune_7" in p2.output
    assert "FULL RESTORED CONTENT" not in p2.output
    assert restored == ["prune_7"], "cache hit must still notify restored ref"

    runtime.soul._current_turn_id = "turn-recall-2"
    runtime.soul._context.history.append(object())
    p3 = await tool(RecallParams(prune_ref="prune_7", force_reread=True))
    assert "FULL RESTORED CONTENT" in p3.output
    assert not p3.output.startswith("[recall:")
    p4 = await tool(RecallParams(prune_ref="prune_7"))
    assert p4.output.startswith("[recall: already restored since turn 2 ")

    # turn_id lookup: cached pointer still notifies the stored prune_ref.
    turn = hist.get_by_prune_ref("prune_7")
    assert turn is not None
    turn_id = turn["turn_id"]
    restored.clear()
    t1 = await tool(RecallParams(turn_id=turn_id))
    assert not t1.is_error, t1.message
    assert "FULL RESTORED CONTENT" in t1.output
    assert restored == ["prune_7"]

    restored.clear()
    t2 = await tool(RecallParams(turn_id=turn_id))
    assert t2.output.startswith("[recall: already retrieved since turn 2 ")
    assert "FULL RESTORED CONTENT" not in t2.output
    assert restored == ["prune_7"], "turn_id cache hit must still notify ref"

    t3 = await tool(RecallParams(turn_id=turn_id, force_reread=True))
    assert "FULL RESTORED CONTENT" in t3.output
    t4 = await tool(RecallParams(turn_id=turn_id))
    assert t4.output.startswith("[recall: already retrieved since turn 2 ")

    # BM25 query: post-execution fingerprint dedup keeps protection semantics.
    restored.clear()
    q1 = await tool(RecallParams(query="zirconium", compacted_only=True))
    assert not q1.is_error, q1.message
    assert "ref=prune_7" in q1.output
    assert "prune_7" in restored

    restored.clear()
    q2 = await tool(RecallParams(query="zirconium", compacted_only=True))
    assert q2.output.startswith("[recall: identical results since turn 2 ")
    assert "ref=prune_7" not in q2.output
    assert restored and set(restored) == {"prune_7"}, (
        "query cache hit must still notify stored prune_refs"
    )

    # New archived turn changes the result output -> full output again.
    hist.index_elided(
        [
            (
                "prune_8",
                "tool",
                "zirconium newly archived extra detailed content " * 3,
            )
        ]
    )
    hist.mark_compacted()
    q3 = await tool(RecallParams(query="zirconium", compacted_only=True))
    assert not q3.output.startswith("[recall:")
    assert "prune_8" in q3.output

    q4 = await tool(RecallParams(query="zirconium", compacted_only=True, force_reread=True))
    assert not q4.output.startswith("[recall:")
    q5 = await tool(RecallParams(query="zirconium", compacted_only=True))
    assert q5.output.startswith("[recall: identical results since turn 2 ")

    # Error paths are not cached.
    e1 = await tool(RecallParams(prune_ref="missing_ref"))
    e2 = await tool(RecallParams(prune_ref="missing_ref"))
    assert e1.is_error and e2.is_error
    assert not e2.output.startswith("[recall:")


# ── memory ──────────────────────────────────────────────────────────────────


async def test_memory_search_list_dedup_invalidate_and_external_change(
    runtime: Any, tmp_path: Path
) -> None:
    _attach_context(runtime, history_len=4, turn_id="turn-mem")
    store = MemoryStore(tmp_path / "memory.db")
    runtime.memory_store = store
    tool = MemoryTool(runtime=runtime, store=store)
    try:
        long_text = (
            "Always use orjson for fast JSON serialization in every module "
        ) * 3
        for i in range(3):
            saved = await tool(
                MemoryParams(
                    action="save",
                    content=f"{long_text} variant {i}",
                    kind="convention",
                )
            )
            assert not saved.is_error, saved.message

        search_params = MemoryParams(action="search", query="orjson serialization")
        s1 = await tool(search_params)
        assert not s1.is_error, s1.message
        assert "Matched" in s1.output
        s2 = await tool(search_params)
        assert s2.output.startswith("[memory: unchanged since turn ")
        assert "already in context" in s2.output
        assert "force_reread=true" in s2.output
        assert len(s2.output) < len(s1.output)

        list_params = MemoryParams(action="list", top_k=10)
        l1 = await tool(list_params)
        assert not l1.is_error, l1.message
        assert "Recent memories" in l1.output
        l2 = await tool(list_params)
        assert l2.output.startswith("[memory: unchanged since turn ")

        # force_reread bypasses lookup and refreshes the stored turn.
        runtime.soul._current_turn_id = "turn-mem-2"
        runtime.soul._context.history.append(object())
        forced = await tool(MemoryParams(action="list", top_k=10, force_reread=True))
        assert not forced.is_error, forced.message
        assert "Recent memories" in forced.output
        assert not forced.output.startswith("[memory:")
        l3 = await tool(list_params)
        assert l3.output.startswith("[memory: unchanged since turn 2 ")

        # External DB write (no memory epoch bump): output hash differs ->
        # full content is returned instead of a stale pointer.
        store.save(
            "External note about orjson serialization " + "extra detail " * 15,
            kind="fact",
            scope="global",
        )
        l4 = await tool(list_params)
        assert not l4.output.startswith("[memory:")
        assert "External note" in l4.output
        l5 = await tool(list_params)
        assert l5.output.startswith("[memory: unchanged since turn 2 ")

        # Tool save invalidates the cache and bumps the epoch.
        epoch_before = get_session_epoch(runtime.session, "memory")
        saved2 = await tool(
            MemoryParams(
                action="save",
                content="Save invalidates cached memory reads " * 5,
                kind="note",
            )
        )
        assert not saved2.is_error, saved2.message
        assert get_session_epoch(runtime.session, "memory") == epoch_before + 1
        l6 = await tool(list_params)
        assert not l6.output.startswith("[memory:")
        assert "Save invalidates" in l6.output

        # Tool delete invalidates the cache and bumps the epoch again.
        items = store.list_recent(limit=20)
        assert items
        target_id = items[0].id
        deleted = await tool(
            MemoryParams(action="delete", memory_id=target_id)
        )
        assert not deleted.is_error, deleted.message
        assert get_session_epoch(runtime.session, "memory") == epoch_before + 2
        l7 = await tool(list_params)
        assert not l7.output.startswith("[memory:")
        assert target_id not in l7.output

        # force_reread search returns full content again.
        s_forced = await tool(
            MemoryParams(
                action="search",
                query="orjson serialization",
                force_reread=True,
            )
        )
        assert not s_forced.output.startswith("[memory:")

        # Errors are not cached.
        err1 = await tool(MemoryParams(action="search", query=""))
        err2 = await tool(MemoryParams(action="search", query=""))
        assert err1.is_error and err2.is_error
        assert not err2.output.startswith("[memory:")
    finally:
        store.close()


# ── repomem ─────────────────────────────────────────────────────────────────


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        check=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _init_git_repo(root: Path) -> Path:
    repo = root / "repomem_repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "repomem-test@example.com")
    _git(repo, "config", "user.name", "RepoMem Test")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "branch", "-M", "main")
    (repo / "mod.py").write_text(
        "def alpha():\n    return 1\n\ndef beta():\n    return 2\n",
        encoding="utf-8",
        newline="\n",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "initial")
    return repo


async def test_repomem_query_dedup_epochs_mutation_force_and_errors(
    runtime: Any, tmp_path: Path
) -> None:
    _attach_context(runtime, history_len=4, turn_id="turn-repomem")
    repo = _init_git_repo(tmp_path)
    session_dir = tmp_path / "repomem_session"
    session_dir.mkdir()
    sess = SimpleNamespace(
        id="repomem-test-session", work_dir=repo, dir=session_dir
    )
    mutate = RepomemMutateTool(runtime=runtime, session=sess)
    query = RepomemQueryTool(runtime=runtime, session=sess)

    added = await mutate(
        RepomemMutateParams(
            action="add",
            kind="lesson",
            title="zirconium parser rule",
            body={
                "when": "parsing text",
                "rule": "zirconium parser always strips whitespace",
            },
            lifecycle="active",
            trust_level="test_verified",
            importance=0.9,
            anchors=[
                {
                    "path": "mod.py",
                    "start_line": 1,
                    "end_line": 2,
                    "rel": "applies_to",
                }
            ],
        )
    )
    assert isinstance(added, ToolOk), added.message
    mid = orjson.loads(added.output)["memory"]["id"]
    assert get_session_epoch(sess, "repomem") >= 1

    # Pure DB action: second identical query hits the cache.
    get_params = RepomemQueryParams(action="get", memory_id=mid)
    g1 = await query(get_params)
    assert isinstance(g1, ToolOk), g1.message
    assert mid in g1.output
    g2 = await query(get_params)
    assert isinstance(g2, ToolOk), g2.message
    assert g2.output.startswith("[repomem_query:get: unchanged since turn ")
    assert "already in context" in g2.output
    assert "force_reread=true" in g2.output
    assert mid not in g2.output
    assert len(g2.output) < len(g1.output)

    # Pure DB action survives a workspace epoch bump.
    bump_session_epoch(sess, "workspace")
    g3 = await query(get_params)
    assert g3.output.startswith("[repomem_query:get: unchanged since turn ")

    # force_reread bypasses lookup and refreshes the stored turn.
    runtime.soul._current_turn_id = "turn-repomem-2"
    runtime.soul._context.history.append(object())
    gf = await query(
        RepomemQueryParams(action="get", memory_id=mid, force_reread=True)
    )
    assert isinstance(gf, ToolOk), gf.message
    assert mid in gf.output and not gf.output.startswith("[repomem_query:")
    g4 = await query(get_params)
    assert g4.output.startswith("[repomem_query:get: unchanged since turn 2 ")

    # Code-coupled action: invalidated by workspace epoch.
    search_params = RepomemQueryParams(action="search", query="zirconium")
    s1 = await query(search_params)
    assert isinstance(s1, ToolOk), s1.message
    assert "zirconium" in s1.output
    s2 = await query(search_params)
    assert s2.output.startswith("[repomem_query:search: unchanged since turn 2 ")
    bump_session_epoch(sess, "workspace")
    s3 = await query(search_params)
    assert isinstance(s3, ToolOk), s3.message
    assert not s3.output.startswith("[repomem_query:")
    assert "zirconium" in s3.output

    # A successful mutation bumps the repomem epoch and invalidates query cache.
    epoch_before = get_session_epoch(sess, "repomem")
    patched = await mutate(
        RepomemMutateParams(
            action="patch",
            memory_id=mid,
            base_version=1,
            changes={"title": "updated zirconium rule"},
            reason="test",
        )
    )
    assert isinstance(patched, ToolOk), patched.message
    assert get_session_epoch(sess, "repomem") == epoch_before + 1
    g5 = await query(get_params)
    assert isinstance(g5, ToolOk), g5.message
    assert not g5.output.startswith("[repomem_query:")
    assert "updated zirconium rule" in g5.output

    # Failed mutation does not bump the epoch.
    epoch_after_patch = get_session_epoch(sess, "repomem")
    bad_mutate = await mutate(
        RepomemMutateParams(
            action="patch",
            memory_id=mid,
            changes={"title": "no base_version"},
        )
    )
    assert bad_mutate.is_error
    assert get_session_epoch(sess, "repomem") == epoch_after_patch

    # External DB mutation (bypassing the mutate tool) changes db_sig -> full
    # output instead of a stale pointer.
    s_ext_1 = await query(search_params)
    assert isinstance(s_ext_1, ToolOk), s_ext_1.message
    s_ext_2 = await query(search_params)
    assert s_ext_2.output.startswith("[repomem_query:search: unchanged ")
    from kimix.memory.service import open_repomem

    with open_repomem(repo, native=None) as svc:
        svc.add(
            kind="lesson",
            title="external addition zebra",
            body={"when": "external", "rule": "written outside the tool"},
            lifecycle="active",
            trust_level="test_verified",
            importance=0.5,
        )
    s_ext_3 = await query(search_params)
    assert isinstance(s_ext_3, ToolOk), s_ext_3.message
    assert not s_ext_3.output.startswith("[repomem_query:")

    # Errors are not cached.
    missing1 = await query(
        RepomemQueryParams(action="get", memory_id="mem_missing")
    )
    missing2 = await query(
        RepomemQueryParams(action="get", memory_id="mem_missing")
    )
    assert missing1.is_error and missing2.is_error
    assert not missing2.output.startswith("[repomem_query:")


# ── web_search ──────────────────────────────────────────────────────────────


class _FakeSearchProvider:
    def __init__(self) -> None:
        self.search_calls: list[tuple[Any, ...]] = []
        self.fail_query: str | None = None

    def search(self, query: str, limit: int = 5, **kwargs: Any) -> dict[str, Any]:
        self.search_calls.append((query, limit, kwargs))
        if self.fail_query is not None and query == self.fail_query:
            return {"success": False, "error": "Search backend exploded"}
        return {
            "success": True,
            "data": {
                "web": [
                    {
                        "title": "Example Title",
                        "url": "https://example.com/",
                        "description": "Example summary " + "detail " * 50,
                        "content": "Full page content " + "body " * 60,
                        "date": "2026-01-01",
                    }
                ]
            },
        }


@pytest.fixture
def web_env(config: Any, runtime: Any, monkeypatch: pytest.MonkeyPatch):
    from kimi_cli.tools.web import providers

    _attach_context(runtime, history_len=4, turn_id="turn-web")
    providers._reset_for_tests()
    providers.register_provider(providers.DDGSProvider())
    providers.register_provider(providers.LocalTrafilaturaProvider())
    try:
        tool = SearchWeb(config, runtime)
        fake = _FakeSearchProvider()
        monkeypatch.setattr(
            providers,
            "get_active_search_provider",
            lambda _config=None: fake,
        )
        yield tool, fake, runtime
    finally:
        providers._reset_for_tests()
        providers.register_provider(providers.DDGSProvider())
        providers.register_provider(providers.LocalTrafilaturaProvider())


async def test_web_search_dedup_provider_skip_ttl_force_and_keys(
    web_env: Any,
) -> None:
    tool, fake, runtime = web_env
    first = await tool(WebParams(query="Example Query", limit=5))
    assert not first.is_error, first.message
    assert "Title: Example Title" in first.output
    assert len(fake.search_calls) == 1

    # Query normalization lowercases and collapses whitespace.
    second = await tool(WebParams(query="  example   query ", limit=5))
    assert not second.is_error, second.message
    assert second.output.startswith("[web_search: already searched since turn ")
    assert "already in context" in second.output
    assert "force_reread=true" in second.output
    assert "s ago" in second.output
    assert "Title: Example Title" not in second.output
    assert len(fake.search_calls) == 1
    assert len(second.output) < len(first.output)

    # include_content separates cache keys.
    third = await tool(WebParams(query="Example Query", limit=5, include_content=True))
    assert not third.is_error, third.message
    assert "Title: Example Title" in third.output
    assert "Full page content" in third.output
    assert len(fake.search_calls) == 2
    assert fake.search_calls[-1][2].get("include_content") is True
    fourth = await tool(
        WebParams(query="Example Query", limit=5, include_content=True)
    )
    assert fourth.output.startswith("[web_search: already searched since turn ")
    assert len(fake.search_calls) == 2
    fifth = await tool(WebParams(query="Example Query", limit=5))
    assert fifth.output.startswith("[web_search: already searched since turn ")
    assert len(fake.search_calls) == 2

    # limit also separates cache keys.
    sixth = await tool(WebParams(query="Example Query", limit=3))
    assert not sixth.is_error, sixth.message
    assert "Title: Example Title" in sixth.output
    assert len(fake.search_calls) == 3

    # TTL expiry calls the provider again.
    cache = get_result_dedup_cache(runtime.session)
    assert cache is not None
    for entry in cache.iter_namespace("web_search"):
        entry.created_at = time.monotonic() - 10_000.0
    seventh = await tool(WebParams(query="example query", limit=5))
    assert not seventh.is_error, seventh.message
    assert "Title: Example Title" in seventh.output
    assert len(fake.search_calls) == 4

    # force_reread calls provider and refreshes the entry.
    eighth = await tool(
        WebParams(query="Example Query", limit=5, force_reread=True)
    )
    assert not eighth.is_error, eighth.message
    assert "Title: Example Title" in eighth.output
    assert len(fake.search_calls) == 5
    ninth = await tool(WebParams(query="Example Query", limit=5))
    assert ninth.output.startswith("[web_search: already searched since turn ")
    assert len(fake.search_calls) == 5

    # Failed searches are never cached.
    fake.fail_query = "failing query"
    fail1 = await tool(WebParams(query="failing query", limit=5))
    fail2 = await tool(WebParams(query="failing query", limit=5))
    assert fail1.is_error and fail2.is_error
    assert "exploded" in fail2.message
    assert not fail2.output.startswith("[web_search:")
    assert len(fake.search_calls) == 7


# ── todo_list ───────────────────────────────────────────────────────────────


async def test_todo_read_threshold_dedup_write_invalidation_and_force(
    runtime: Any, session: Any
) -> None:
    _attach_context(runtime, history_len=4, turn_id="turn-todo")
    tool = TodoList(runtime)

    # Short todo lists act as anti-drift anchors: never folded.
    short_write = await tool(
        TodoParams(todos=[Todo(title="Short task", status="pending")])
    )
    assert not short_write.is_error
    short1 = await tool(TodoParams())
    short2 = await tool(TodoParams())
    assert "Current todo list:" in short1.output
    assert count_tokens(short1.output) < 500
    assert short2.output == short1.output
    assert not short2.output.startswith("[todo_list:")

    # Long list (>= 500 tokens) folds on the repeat read.
    long_todos = [
        Todo(title=f"Long task {i} " + "design detail " * 5, status="pending")
        for i in range(40)
    ]
    epoch0 = get_session_epoch(session, "todo")
    long_write = await tool(TodoParams(todos=long_todos, mode="merge"))
    assert not long_write.is_error, long_write.message
    assert get_session_epoch(session, "todo") == epoch0 + 1

    l1 = await tool(TodoParams())
    assert "Current todo list:" in l1.output
    assert count_tokens(l1.output) >= 500
    l2 = await tool(TodoParams())
    assert l2.output.startswith("[todo_list: unchanged since turn ")
    assert "already in context" in l2.output
    assert "force_reread=true" in l2.output
    assert "Long task 0" not in l2.output
    assert len(l2.output) < len(l1.output)
    assert l2.display == []

    # force_reread bypasses lookup and refreshes the stored turn.
    runtime.soul._current_turn_id = "turn-todo-2"
    runtime.soul._context.history.append(object())
    forced = await tool(TodoParams(force_reread=True))
    assert not forced.is_error
    assert "Current todo list:" in forced.output
    assert not forced.output.startswith("[todo_list:")
    l3 = await tool(TodoParams())
    assert l3.output.startswith("[todo_list: unchanged since turn 2 ")

    # The hidden force_reread parameter is also accepted through the dict-call
    # path used by the toolset (model_validate strips it before validation).
    forced_call = await tool.call({"force_reread": True})
    assert not forced_call.is_error
    assert "Current todo list:" in forced_call.output
    assert not forced_call.output.startswith("[todo_list:")

    # merge write invalidates cached reads and advances the epoch.
    epoch1 = get_session_epoch(session, "todo")
    merged = await tool(
        TodoParams(
            todos=[Todo(title=long_todos[0].title, status="in_progress")],
            mode="merge",
        )
    )
    assert not merged.is_error, merged.message
    assert get_session_epoch(session, "todo") == epoch1 + 1
    l4 = await tool(TodoParams())
    assert not l4.output.startswith("[todo_list:")
    assert "in_progress" in l4.output
    l5 = await tool(TodoParams())
    assert l5.output.startswith("[todo_list: unchanged since turn 2 ")

    # replace write invalidates cached reads and advances the epoch.
    epoch2 = get_session_epoch(session, "todo")
    replacement = [
        Todo(title=f"Replacement task {i} " + "detail " * 15, status="pending")
        for i in range(35)
    ]
    replaced = await tool(
        TodoParams(todos=replacement, mode="replace", force=True)
    )
    assert not replaced.is_error, replaced.message
    assert get_session_epoch(session, "todo") == epoch2 + 1
    l6 = await tool(TodoParams())
    assert not l6.output.startswith("[todo_list:")
    assert "Replacement task 0" in l6.output
    l7 = await tool(TodoParams())
    assert l7.output.startswith("[todo_list: unchanged since turn 2 ")

    # clear write invalidates cached reads and advances the epoch.
    epoch3 = get_session_epoch(session, "todo")
    cleared = await tool(TodoParams(mode="clear", force=True))
    assert not cleared.is_error, cleared.message
    assert get_session_epoch(session, "todo") == epoch3 + 1
    empty1 = await tool(TodoParams())
    empty2 = await tool(TodoParams())
    assert "Todo list is empty." in empty1.output
    assert empty2.output == empty1.output
    assert not empty2.output.startswith("[todo_list:")

    # A failed write must not bump the epoch.
    epoch4 = get_session_epoch(session, "todo")
    bad_write = await tool(
        TodoParams(
            todos=[
                Todo(title="Duplicate", status="pending"),
                Todo(title="Duplicate", status="pending"),
            ],
            mode="merge",
        )
    )
    assert bad_write.is_error
    assert get_session_epoch(session, "todo") == epoch4
