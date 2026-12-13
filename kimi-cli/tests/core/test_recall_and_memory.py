"""Unit tests for Wave 2C: upgraded jsonl_search/HistoryIndex/ContextPruner, RecallTool & APSW MemoryStore."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from kosong.message import Message

from kimi_cli.memory.extractor import MemoryExtractor
from kimi_cli.memory.store import MemoryStore
from kimi_cli.soul.context_pruning import ContextPruner, ElidedRecord
from kimi_cli.soul.history_index import HistoryIndex
from kimi_cli.soul.jsonl_search import InvertedSearchIndex, is_cjk
from kimi_cli.tools.recall import (
    MemoryParams,
    MemoryTool,
    RecallParams,
    RecallTool,
)
from kimi_cli.wire.types import TextPart


def _msg(role: str, text: str, *, tool_call_id: str | None = None) -> Message:
    return Message(role=role, content=[TextPart(text=text)], tool_call_id=tool_call_id)


def test_jsonl_search_and_first_with_fractional_or_fallback_and_cjk() -> None:
    idx = InvertedSearchIndex()
    idx.add_turn(
        {
            "turn_id": 0,
            "role": "assistant",
            "text": "Configured loopback TCP bridge for Python PTC on Windows",
            "timestamp": 1.0,
            "is_compacted": True,
        }
    )
    idx.add_turn(
        {
            "turn_id": 1,
            "role": "assistant",
            "text": "Browser compact DOM snapshots reduce token usage",
            "timestamp": 2.0,
            "is_compacted": False,
        }
    )

    # Exact AND hits only turn 0
    and_hits = idx.search("loopback bridge", top_k=3)
    assert [h["turn_id"] for h in and_hits] == [0]

    # Query with 2 matching terms + 1 missing synonym falls back to fractional OR (>=50% match)
    or_hits = idx.search("loopback bridge nonexistentword", top_k=3)
    assert [h["turn_id"] for h in or_hits] == [0]

    # Disabling OR fallback preserves strict AND empty return
    assert idx.search("loopback bridge nonexistentword", top_k=3, allow_or_fallback=False) == []

    # Unified CJK coverage includes Hangul Jamo & Compatibility Ideographs
    assert is_cjk("\u1100")
    assert is_cjk("\uF900")
    assert is_cjk("\U0002B740")


def test_history_index_elided_dedup_and_prune_ref_reload(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    idx = HistoryIndex(jsonl_path=path)
    idx.load()
    idx.index_messages([_msg("user", "Initial question about database pooling")])
    idx.mark_compacted()

    rec1 = ElidedRecord(
        index=2,
        role="tool",
        kind="oversized_output",
        summary="oversized output",
        original_text="FULL TRACEBACK: KeyError('session_token') at line 42",
        ref="prune_0",
    )
    assert idx.index_elided([rec1]) == 1
    # Re-indexing same prune_ref is deduplicated
    assert idx.index_elided([rec1]) == 0
    idx.save()
    idx.close()

    # Reload from disk restores O(1) prune_ref lookup and compacted_only filter
    reopened = HistoryIndex(jsonl_path=path)
    reopened.load()
    hit = reopened.get_by_prune_ref("prune_0")
    assert hit is not None
    assert "KeyError('session_token')" in hit["text"]
    assert len(reopened.search("database pooling", compacted_only=True)) == 1
    assert reopened.search("session_token", compacted_only=True) == []
    reopened.close()


def test_context_pruner_protects_restored_refs_and_emits_recall_hint() -> None:
    pruner = ContextPruner(
        enabled=True,
        trigger_ratio=0.1,
        target_ratio=0.05,
        cooldown_steps=0,
        min_free_tokens=10,
        stable_prefix_messages=1,
        recent_messages_protected=1,
        ephemeral_enabled=False,
        substantive_enabled=True,
        tool_output_min_tokens=20,
        micro_compress_enabled=False,
        max_fraction_per_pass=0.95,
    )
    large_output_1 = "alpha detail line " * 120
    large_output_2 = "[recalled: prune_99]\nbeta restored output " * 120
    history = [
        _msg("user", "start"),
        _msg("tool", large_output_1, tool_call_id="tc_1"),
        _msg("tool", large_output_2, tool_call_id="tc_2"),
        _msg("assistant", "recent reply"),
    ]

    result = pruner.prune(
        history,
        current_step=1,
        context_usage=0.8,
        max_context_size=10_000,
        protected_refs={"prune_99"},
    )
    # Message 1 should be elided with recall(prune_ref=...) hint; message 2 must be protected!
    assert len(result.elided) == 1
    assert result.elided[0].index == 1
    stub_text = result.messages[1].content[0].text
    assert f"ref={result.elided[0].ref}" in stub_text
    assert f"recall(prune_ref='{result.elided[0].ref}')" in stub_text
    assert "beta restored output" in result.messages[2].content[0].text


def test_memory_store_apsw_crud_search_and_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    with MemoryStore(db_path) as store:
        m1 = store.save(
            "Always run uv run tools/syntax_check.py after editing Python files",
            kind="convention",
            scope="project",
            project_key="/repo/proj-a",
            tags=["python", "lint"],
            source_session_id="sess_1",
        )
        # Duplicate save updates existing record rather than duplicating
        m1_dup = store.save(
            "Always run uv run tools/syntax_check.py after editing Python files",
            kind="convention",
            scope="project",
            project_key="/repo/proj-a",
            tags=["python", "lint"],
        )
        assert m1_dup.id == m1.id

        m_global = store.save(
            "User prefers concise answers in English and 中文",
            kind="preference",
            scope="global",
            tags=["style"],
        )
        m_other = store.save(
            "Project B uses PostgreSQL 16",
            kind="fact",
            scope="project",
            project_key="/repo/proj-b",
        )

        # Search in proj-a sees proj-a + global, NOT proj-b
        hits_a = store.search("syntax_check", project_key="/repo/proj-a", top_k=5)
        assert [h.id for h in hits_a] == [m1.id]

        hits_cjk = store.search("中文", project_key="/repo/proj-a", top_k=5)
        assert [h.id for h in hits_cjk] == [m_global.id]

        hits_other = store.search("PostgreSQL", project_key="/repo/proj-a", top_k=5)
        assert hits_other == []

        hits_b = store.search("PostgreSQL", project_key="/repo/proj-b", top_k=5)
        assert [h.id for h in hits_b] == [m_other.id]

        assert store.delete(m1.id) is True
        assert store.delete(m1.id) is False
        assert store.search("syntax_check", project_key="/repo/proj-a", top_k=5) == []


@pytest.mark.asyncio
async def test_memory_extractor_and_recall_memory_tools(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    store = MemoryStore(db_path)
    hist = HistoryIndex(jsonl_path=tmp_path / "history.jsonl")
    hist.load()

    try:
        # Test extractor
        extractor = MemoryExtractor(store, project_key=str(tmp_path), session_id="s1")
        msgs = [
            _msg("user", "From now on, always use orjson instead of stdlib json for JSONL files."),
            _msg("assistant", "Decision: we will use APSW SQLite with WAL mode for memory persistence."),
            _msg("assistant", "Root cause: Windows file locks fail when connections stay open."),
        ]
        task = extractor.schedule_background_extraction(msgs)
        assert task is not None
        await extractor.flush()
        saved = store.list_recent(project_key=str(tmp_path), limit=10)
        assert len(saved) == 3

        # Test RecallTool
        hist.index_messages(msgs)
        hist.mark_compacted()
        hist.index_elided([("prune_5", "tool", "Very long build log: error CS0103 in Foo.cs")])
        restored_refs: list[str] = []
        recall_tool = RecallTool(history_index=hist, on_restore_ref=restored_refs.append)

        # 1) O(1) prune_ref recall
        r_ref = await recall_tool(RecallParams(prune_ref="prune_5"))
        assert not r_ref.is_error
        assert "error CS0103 in Foo.cs" in str(r_ref.output)
        assert restored_refs == ["prune_5"]

        # 2) BM25 search over compacted turns
        r_search = await recall_tool(RecallParams(query="APSW SQLite WAL", compacted_only=True))
        assert not r_search.is_error
        assert "apsw" in str(r_search.output).lower()

        # 3) Exact turn_id lookup
        r_tid = await recall_tool(RecallParams(turn_id=0))
        assert not r_tid.is_error
        assert "orjson" in str(r_tid.output)

        # Test MemoryTool
        fake_runtime = SimpleNamespace(
            session=SimpleNamespace(work_dir=str(tmp_path), id="s1"),
            memory_store=store,
        )
        mem_tool = MemoryTool(runtime=fake_runtime, store=store)  # type: ignore[arg-type]
        m_save = await mem_tool(
            MemoryParams(
                action="save",
                content="Convention: run pytest with -q on Windows CI",
                kind="convention",
                tags=["ci"],
            )
        )
        assert not m_save.is_error
        m_search = await mem_tool(MemoryParams(action="search", query="pytest Windows CI"))
        assert not m_search.is_error
        assert "pytest with -q" in str(m_search.output)
        m_list = await mem_tool(MemoryParams(action="list", top_k=10))
        assert not m_list.is_error
        assert "Recent memories" in str(m_list.output)
    finally:
        hist.close()
        store.close()
