"""Tests for the shared cross-turn result dedup cache (Phase 1) plus the
read-submode and skill-listing dedup slices (Phase 4).

Deterministic, offline; no real network or LLM dependencies.
"""

from __future__ import annotations

import os
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from kaos.path import KaosPath
from kimi_cli.repo.metrics import read_retrieval_metrics
from kimi_cli.tools.result_dedup_cache import (
    DEFAULT_FETCH_URL_TTL_SECONDS,
    DEFAULT_TODO_MIN_TOKENS,
    DEFAULT_WEB_SEARCH_TTL_SECONDS,
    DedupEntry,
    ResultDedupCache,
    bump_session_epoch,
    canonical_path_str,
    clear_result_dedup_cache,
    compute_bytes_xxh64,
    compute_file_fingerprint,
    compute_text_xxh64,
    dedup_enabled,
    format_dedup_pointer,
    get_active_context_info,
    get_dedup_ttl,
    get_result_dedup_cache,
    get_session_epoch,
    invalidate_result_dedup_path,
    make_runtime_scope,
    record_dedup_saved_tokens,
)
from kosong.tooling import ToolOk


def _entry(
    namespace: str = "ns",
    key: tuple[object, ...] = ("k",),
    **overrides: object,
) -> DedupEntry:
    base: dict[str, object] = {
        "key": key,
        "namespace": namespace,
        "runtime_scope": "rt",
        "content_xxh64": "0123456789abcdef" * 2,
        "turn": 1,
    }
    base.update(overrides)
    return DedupEntry(**base)  # type: ignore[arg-type]


# ── ResultDedupCache core ───────────────────────────────────────────────────


def test_default_constants():
    assert DEFAULT_FETCH_URL_TTL_SECONDS == 900.0
    assert DEFAULT_WEB_SEARCH_TTL_SECONDS == 300.0
    assert DEFAULT_TODO_MIN_TOKENS == 500


def test_cache_lookup_history_guard_and_ttl():
    cache = ResultDedupCache()
    cache.record(_entry(key=("stale",), history_len=10))
    assert cache.lookup("ns", ("stale",), current_history_len=5) is None
    # The stale entry was evicted, not merely skipped.
    assert cache._namespaces.get("ns", {}) == {}

    fresh = _entry(key=("fresh",), history_len=5)
    cache.record(fresh)
    assert cache.lookup("ns", ("fresh",), current_history_len=5) is fresh

    expired = _entry(key=("expired",), created_at=time.monotonic() - 100.0)
    cache.record(expired)
    assert cache.lookup("ns", ("expired",), ttl_seconds=10.0) is None

    live = _entry(key=("live",), created_at=time.monotonic())
    cache.record(live)
    assert cache.lookup("ns", ("live",), ttl_seconds=10.0) is live
    assert cache.lookup("missing", ("live",)) is None


def test_cache_clear_increments_epoch_but_keeps_mutation_epochs():
    cache = ResultDedupCache()
    assert cache.bump_epoch("workspace") == 1
    assert cache.get_epoch("workspace") == 1
    cache.record(_entry(namespace="read_submode"))
    assert cache.epoch == 0

    cache.clear()
    assert cache.epoch == 1
    assert cache.iter_namespace("read_submode") == []
    # Mutation epochs survive context clears and stay monotonic.
    assert cache.get_epoch("workspace") == 1
    assert cache.bump_epoch("workspace") == 2


def test_cache_invalidate_path_and_namespace(tmp_path: Path):
    cache = ResultDedupCache()
    target = tmp_path / "a.txt"
    target.write_text("x", encoding="utf-8")
    other = tmp_path / "other.txt"
    other.write_text("y", encoding="utf-8")
    cache.record(
        _entry(
            namespace="ns1",
            key=("a",),
            canonical_path=str(target),
        )
    )
    cache.record(
        _entry(
            namespace="ns2",
            key=("b",),
            canonical_path=str(target),
        )
    )
    cache.record(
        _entry(
            namespace="ns1",
            key=("c",),
            canonical_path=str(other),
        )
    )

    cache.invalidate_path(canonical_path_str(target), namespace="ns1")
    assert cache.lookup("ns1", ("a",)) is None
    assert cache.lookup("ns2", ("b",)) is not None
    assert cache.lookup("ns1", ("c",)) is not None

    cache.invalidate_namespace("ns2")
    assert cache.lookup("ns2", ("b",)) is None
    assert cache.invalidate_namespace("missing") is None


def test_cache_per_namespace_cap_drops_oldest():
    cache = ResultDedupCache()
    assert cache._per_ns_cap == 256
    for i in range(257):
        cache.record(_entry(namespace="cap", key=(i,)))
    entries = cache.iter_namespace("cap")
    # 257 > 256 triggers dropping the oldest 64 entries.
    assert len(entries) == 193
    assert all(entry.key[0] >= 64 for entry in entries)
    assert cache.lookup("cap", (0,)) is None
    assert cache.lookup("cap", (256,)) is not None


def test_cache_turn_number_stable_and_bounded():
    cache = ResultDedupCache()
    assert cache.turn_number("t1") == 1
    assert cache.turn_number("t1") == 1
    assert cache.turn_number("t2") == 2
    for i in range(600):
        cache.turn_number(f"turn-{i}")
    assert len(cache._turn_numbers) <= 512
    # Direct calls without a turn id still sequence.
    assert cache.turn_number(None) == 1
    assert cache.turn_number(None) == 2


# ── session attachment helpers ──────────────────────────────────────────────


def test_session_attachment_uses_attribute_and_fallback():
    session = SimpleNamespace(id="plain")
    cache = get_result_dedup_cache(session)
    assert cache is not None
    assert session.result_dedup_cache is cache
    assert get_result_dedup_cache(session) is cache

    @dataclass(slots=True)
    class _SlottedSession:
        id: str = "slotted"

    slotted = _SlottedSession()
    fallback = get_result_dedup_cache(slotted)
    assert fallback is not None
    assert get_result_dedup_cache(slotted) is fallback
    assert bump_session_epoch(slotted, "workspace") == 1
    fallback.record(_entry(namespace="ns"))
    clear_result_dedup_cache(slotted)
    assert get_result_dedup_cache(slotted) is fallback
    assert fallback.iter_namespace("ns") == []
    assert get_session_epoch(slotted, "workspace") == 1
    assert bump_session_epoch(slotted, "workspace") == 2

    assert get_result_dedup_cache(None) is None
    clear_result_dedup_cache(None)
    assert bump_session_epoch(None, "workspace") == 0
    assert get_session_epoch(None, "workspace") == 0


def test_invalidate_result_dedup_path(tmp_path: Path):
    session = SimpleNamespace(id="inv")
    cache = get_result_dedup_cache(session)
    assert cache is not None
    target = tmp_path / "x.dat"
    target.write_text("x", encoding="utf-8")
    cache.record(
        _entry(
            namespace="read_submode",
            key=("k",),
            canonical_path=str(target),
        )
    )
    invalidate_result_dedup_path(session, target)
    assert cache.lookup("read_submode", ("k",)) is None


# ── scope / context / config helpers ────────────────────────────────────────


def test_make_runtime_scope_and_context_info():
    assert make_runtime_scope(None) == "none:root"
    runtime = SimpleNamespace(role="")
    assert make_runtime_scope(runtime) == f"{id(runtime)}:root"
    runtime.role = "worker"
    assert make_runtime_scope(runtime) == f"{id(runtime)}:worker"
    runtime.subagent_id = "sub-1"
    assert make_runtime_scope(runtime) == f"{id(runtime)}:sub-1"
    runtime.subagent_id = ""
    assert make_runtime_scope(runtime) == f"{id(runtime)}:worker"

    history = [object(), object(), object()]
    context = SimpleNamespace(history=history)
    soul = SimpleNamespace(_context=context, _current_turn_id="turn-9")
    runtime.soul = soul  # type: ignore[attr-defined]
    ctx, turn_id, history_len = get_active_context_info(runtime)
    assert ctx is context
    assert turn_id == "turn-9"
    assert history_len == 3

    assert get_active_context_info(None) == (None, None, None)
    assert get_active_context_info(SimpleNamespace()) == (None, None, None)
    runtime.soul = SimpleNamespace(_current_turn_id=123, _context=None)
    assert get_active_context_info(runtime) == (None, None, None)


def test_dedup_enabled_and_ttl_overrides():
    assert dedup_enabled(None) is True
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            loop_control=SimpleNamespace(read_cache_enabled=False)
        )
    )
    assert dedup_enabled(runtime) is False
    runtime.config.loop_control.read_cache_enabled = True
    assert dedup_enabled(runtime) is True

    default = DEFAULT_FETCH_URL_TTL_SECONDS
    assert get_dedup_ttl(None, "fetch_url_dedup_ttl_seconds", default) == default
    runtime.config.loop_control.fetch_url_dedup_ttl_seconds = 42
    assert get_dedup_ttl(runtime, "fetch_url_dedup_ttl_seconds", default) == 42.0
    runtime.config.loop_control.fetch_url_dedup_ttl_seconds = 0
    assert get_dedup_ttl(runtime, "fetch_url_dedup_ttl_seconds", default) == default


# ── pointer text & saved-token metrics ──────────────────────────────────────


def test_format_dedup_pointer_and_record_saved_tokens(tmp_path: Path):
    entry = _entry(
        content_xxh64="0123456789abcdef" * 2,
        turn=3,
        lines=10,
        bytes_count=1234,
        tokens=500,
    )
    pointer = format_dedup_pointer("read", entry, extra=", pdf_page=2")
    assert pointer == (
        "[read: unchanged since turn 3 (xxh=0123456789abcdef, 10 lines, "
        "1234 bytes, pdf_page=2) — already in context; pass "
        "force_reread=true to re-emit]"
    )
    custom = format_dedup_pointer(
        "skill", entry, verb="listed", param_hint="force=true"
    )
    assert custom.startswith("[skill: listed since turn 3 ")
    assert "pass force=true to re-emit]" in custom

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    session = SimpleNamespace(id="metric", dir=session_dir)
    saved = record_dedup_saved_tokens(
        session,
        "read",
        original_tokens=500,
        pointer_text=pointer,
        files_retrieved=["a.py"],
    )
    assert saved > 0
    records = [
        r for r in read_retrieval_metrics(session) if r.get("type") == "retrieval_call"
    ]
    assert records
    assert records[-1]["duplicate_read_saved_tokens"] == saved
    assert records[-1]["tool"] == "read"
    assert records[-1]["files_retrieved"] == ["a.py"]

    # Failure-isolated: None session / empty originals never raise.
    assert record_dedup_saved_tokens(None, "read", original_tokens=10, pointer_text="x") >= 0
    assert record_dedup_saved_tokens(None, "read", original_tokens=0, pointer_text="") == 0


# ── hashing & fingerprints ──────────────────────────────────────────────────


def test_hash_helpers_and_file_fingerprint(tmp_path: Path):
    assert compute_bytes_xxh64(b"hello") == compute_text_xxh64("hello")
    assert len(compute_text_xxh64("hello")) == 16

    small = tmp_path / "small.bin"
    payload = b"small content"
    small.write_bytes(payload)
    fp = compute_file_fingerprint(small)
    assert fp is not None
    mtime_ns, size, digest = fp
    assert mtime_ns == os.stat(small).st_mtime_ns
    assert size == len(payload)
    assert digest == compute_bytes_xxh64(payload)

    # Large files use head/middle/tail sampling instead of full reads.
    big = tmp_path / "big.bin"
    big.write_bytes(b"A" * (256 * 1024))
    sampled = compute_file_fingerprint(big, max_full_hash_bytes=64 * 1024)
    assert sampled is not None
    assert sampled[1] == 256 * 1024
    assert len(sampled[2]) == 16

    data = bytearray(big.read_bytes())
    data[10] = ord("B")  # inside the sampled head window
    big.write_bytes(bytes(data))
    changed = compute_file_fingerprint(big, max_full_hash_bytes=64 * 1024)
    assert changed is not None
    assert changed[2] != sampled[2]

    assert compute_file_fingerprint(tmp_path / "missing.bin") is None


# ── read_cache: runtime scope isolation & tail covering ─────────────────────


def test_read_cache_runtime_scope_and_tail_covering(tmp_path: Path):
    from kimi_cli.tools.file.read_cache import ReadCache, ReadCacheEntry, make_cache_key

    target = tmp_path / "f.txt"
    target.write_text("x", encoding="utf-8")
    path = str(target)
    cache = ReadCache()

    key_a = make_cache_key(
        path,
        offset=1,
        limit=10,
        outline=False,
        symbol=None,
        mtime_ns=1,
        size=10,
        content_xxh64="h",
        runtime_scope="rtA",
    )
    key_b = make_cache_key(
        path,
        offset=1,
        limit=10,
        outline=False,
        symbol=None,
        mtime_ns=1,
        size=10,
        content_xxh64="h",
        runtime_scope="rtB",
    )
    assert key_a != key_b

    entry = ReadCacheEntry(
        key=key_a,
        canonical_path=path,
        offset=1,
        limit=10,
        outline=False,
        symbol=None,
        mtime_ns=1,
        size=10,
        content_xxh64="h",
        turn=1,
        lines=10,
        bytes_count=100,
        tokens=20,
        runtime_scope="rtA",
    )
    cache.record(entry)
    assert cache.lookup(key_a) is entry
    assert cache.lookup(key_b) is None
    # Covering lookup is isolated by runtime_scope too.
    assert (
        cache.lookup_covering(
            path, 5, 2, content_xxh64="h", mtime_ns=1, size=10, runtime_scope="rtA"
        )
        is entry
    )
    assert (
        cache.lookup_covering(
            path, 5, 2, content_xxh64="h", mtime_ns=1, size=10, runtime_scope="rtB"
        )
        is None
    )

    # Tail-mode covering: a cached tail of -100 lines covers a smaller tail -20.
    tail_key = make_cache_key(
        path,
        offset=-100,
        limit=2000,
        outline=False,
        symbol=None,
        mtime_ns=1,
        size=10,
        content_xxh64="h",
        runtime_scope="rtA",
    )
    tail_entry = ReadCacheEntry(
        key=tail_key,
        canonical_path=path,
        offset=-100,
        limit=2000,
        outline=False,
        symbol=None,
        mtime_ns=1,
        size=10,
        content_xxh64="h",
        turn=2,
        lines=100,
        bytes_count=1000,
        tokens=100,
        runtime_scope="rtA",
    )
    cache.record(tail_entry)
    assert (
        cache.lookup_covering(
            path, -20, 2000, content_xxh64="h", mtime_ns=1, size=10, runtime_scope="rtA"
        )
        is tail_entry
    )
    # A larger tail request is not covered by the smaller cached tail.
    assert (
        cache.lookup_covering(
            path, -200, 2000, content_xxh64="h", mtime_ns=1, size=10, runtime_scope="rtA"
        )
        is None
    )
    # Truncated tails or non-zero char offsets never cover.
    truncated_tail = ReadCacheEntry(
        key=("tail-trunc",),
        canonical_path=path,
        offset=-100,
        limit=2000,
        outline=False,
        symbol=None,
        mtime_ns=1,
        size=10,
        content_xxh64="h",
        turn=3,
        lines=100,
        bytes_count=1000,
        tokens=100,
        truncated=True,
        runtime_scope="rtA",
    )
    cache.record(truncated_tail)
    assert (
        cache.lookup_covering(
            path, -20, 2000, content_xxh64="h", mtime_ns=1, size=10, runtime_scope="rtA"
        )
        is tail_entry
    )
    assert (
        cache.lookup_covering(
            path,
            -20,
            2000,
            content_xxh64="h",
            mtime_ns=1,
            size=10,
            char_offset=5,
            runtime_scope="rtA",
        )
        is None
    )

    # A clipped tail whose rendered lines are fewer than min(span, limit)
    # means the file itself is shorter than the tail window -> covered.
    short_file_tail = ReadCacheEntry(
        key=("tail-short",),
        canonical_path=path,
        offset=-100,
        limit=50,
        outline=False,
        symbol=None,
        mtime_ns=2,
        size=10,
        content_xxh64="h2",
        turn=4,
        lines=30,
        bytes_count=300,
        tokens=30,
        runtime_scope="rtA",
    )
    cache.record(short_file_tail)
    assert (
        cache.lookup_covering(
            path, -10, 50, content_xxh64="h2", mtime_ns=2, size=10, runtime_scope="rtA"
        )
        is short_file_tail
    )


# ── read submodes: archive member, SQLite, PDF page ─────────────────────────


async def test_read_submode_archive_member_dedup(
    read_file_tool, runtime, temp_work_dir: KaosPath
) -> None:
    from kimi_cli.tools.file.read import Params as ReadParams

    runtime.soul = SimpleNamespace(
        _current_turn_id="turn-zip",
        _context=SimpleNamespace(history=[object()]),
    )
    archive = Path(str(temp_work_dir)) / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(
            "notes.txt",
            "\n".join(f"archive line {i}" for i in range(40)) + "\n",
        )

    first = await read_file_tool(
        ReadParams(path=str(archive), archive_member="notes.txt")
    )
    assert not first.is_error, first.message
    assert "archive line 0" in first.output

    second = await read_file_tool(
        ReadParams(path=str(archive), archive_member="notes.txt")
    )
    assert not second.is_error, second.message
    assert second.output.startswith("[read: unchanged since turn ")
    assert "archive_member=notes.txt" in second.output
    assert "already in context" in second.output
    assert "force_reread=true" in second.output
    assert len(second.output) < len(first.output)

    forced = await read_file_tool(
        ReadParams(path=str(archive), archive_member="notes.txt", force_reread=True)
    )
    assert not forced.is_error, forced.message
    assert forced.output == first.output

    # Rewriting the archive changes the fingerprint -> full content again.
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(
            "notes.txt",
            "\n".join(f"archive line {i} v2" for i in range(40)) + "\n",
        )
    changed = await read_file_tool(
        ReadParams(path=str(archive), archive_member="notes.txt")
    )
    assert not changed.is_error, changed.message
    assert not changed.output.startswith("[read: unchanged")
    assert "v2" in changed.output


def test_sqlite_wal_signature(tmp_path: Path) -> None:
    from kimi_cli.tools.file.read import _sqlite_wal_signature

    db = tmp_path / "w.sqlite"
    db.write_bytes(b"")
    assert _sqlite_wal_signature(str(db)) is None
    (tmp_path / "w.sqlite-wal").write_bytes(b"wal")
    sig = _sqlite_wal_signature(str(db))
    assert sig is not None
    assert sig[1] == 3


async def test_read_submode_sql_dedup_force_and_change(
    read_file_tool, runtime, temp_work_dir: KaosPath
) -> None:
    import apsw

    from kimi_cli.tools.file.read import Params as ReadParams

    runtime.soul = SimpleNamespace(
        _current_turn_id="turn-sql",
        _context=SimpleNamespace(history=[object()]),
    )
    db = Path(str(temp_work_dir)) / "sample.sqlite"
    conn = apsw.Connection(str(db))
    try:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO items (name) VALUES ('alpha'), ('beta')")
    finally:
        conn.close()

    table_params = dict(path=str(db), sql_table="items", sql_limit=10, sql_offset=0)
    first = await read_file_tool(ReadParams(**table_params))
    assert not first.is_error, first.message
    assert "alpha" in first.output

    second = await read_file_tool(ReadParams(**table_params))
    assert not second.is_error, second.message
    assert second.output.startswith("[read: unchanged since turn ")
    assert "sql_table=items" in second.output
    assert "already in context" in second.output
    assert "force_reread=true" in second.output
    assert "alpha" not in second.output

    forced = await read_file_tool(ReadParams(force_reread=True, **table_params))
    assert not forced.is_error, forced.message
    assert forced.output == first.output

    # Deterministic read-only SELECT dedups too.
    query_params = dict(path=str(db), sql_query="SELECT name FROM items ORDER BY id")
    q1 = await read_file_tool(ReadParams(**query_params))
    assert not q1.is_error, q1.message
    assert "alpha" in q1.output
    q2 = await read_file_tool(ReadParams(**query_params))
    assert not q2.is_error, q2.message
    assert q2.output.startswith("[read: unchanged since turn ")
    assert "sql_query" in q2.output

    # Non-SELECT queries are rejected and never cached.
    bad = await read_file_tool(ReadParams(path=str(db), sql_query="DELETE FROM items"))
    assert bad.is_error

    # Changing the database file invalidates the cached table entry.
    conn = apsw.Connection(str(db))
    try:
        conn.execute("INSERT INTO items (name) VALUES ('gamma')")
    finally:
        conn.close()
    changed = await read_file_tool(ReadParams(**table_params))
    assert not changed.is_error, changed.message
    assert not changed.output.startswith("[read: unchanged")
    assert "gamma" in changed.output


async def test_read_submode_pdf_page_dedup(
    read_file_tool, runtime, temp_work_dir: KaosPath
) -> None:
    import pymupdf

    from kimi_cli.tools.file.read import Params as ReadParams

    runtime.soul = SimpleNamespace(
        _current_turn_id="turn-pdf",
        _context=SimpleNamespace(history=[object()]),
    )
    pdf = Path(str(temp_work_dir)) / "page.pdf"
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        page.insert_text((72, 72), "PDF page one content")
        doc.save(str(pdf))
    finally:
        doc.close()

    first = await read_file_tool(ReadParams(path=str(pdf), pdf_page=1))
    assert not first.is_error, first.message
    assert "PDF page 1" in first.message or "pdf_page" in first.message.lower()

    second = await read_file_tool(ReadParams(path=str(pdf), pdf_page=1))
    assert not second.is_error, second.message
    assert isinstance(second.output, str)
    assert second.output.startswith("[read: unchanged since turn ")
    assert "pdf_page=1" in second.output
    assert "already in context" in second.output

    forced = await read_file_tool(ReadParams(path=str(pdf), pdf_page=1, force_reread=True))
    assert not forced.is_error, forced.message
    assert forced.message == first.message


# ── skill listing dedup & history rollback ──────────────────────────────────


async def test_skill_tool_listing_dedup_and_history_rollback(tmp_path: Path) -> None:
    from kimi_cli.skill import Skill, index_skills
    from kimi_cli.tools.skill import Params as SkillParams
    from kimi_cli.tools.skill import SkillTool

    skill_dir = tmp_path / "alpha"
    skill_dir.mkdir()
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("ALPHA_SKILL_BODY\nsecond line\n", encoding="utf-8")
    skill = Skill(
        name="alpha",
        description="Alpha description",
        dir=KaosPath.unsafe_from_local_path(skill_dir),
        skill_md_file=KaosPath.unsafe_from_local_path(skill_md),
        scope="project",
    )
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    session = SimpleNamespace(id="s-skill", dir=session_dir)
    context = SimpleNamespace(history=[object(), object(), object()])
    runtime = SimpleNamespace(
        skills=index_skills([skill]),
        skill_roots_loader=None,
        skill_usage_store=None,
        llm=SimpleNamespace(max_context_size=128_000),
        session=session,
        soul=SimpleNamespace(_current_turn_id="turn-1", _context=context),
        role="root",
    )
    tool = SkillTool(runtime)  # type: ignore[arg-type]

    # Listing dedup (post-render fingerprint) inside an active context.
    first_list = await tool(SkillParams(name=""))
    assert isinstance(first_list, ToolOk)
    assert "### Project" in first_list.output
    second_list = await tool(SkillParams(name=""))
    assert isinstance(second_list, ToolOk)
    assert second_list.output.startswith("[skill: listed since turn ")
    assert "force=true" in second_list.output
    forced_list = await tool(SkillParams(name="", force=True))
    assert isinstance(forced_list, ToolOk)
    assert "### Project" in forced_list.output

    # A changed catalog changes the rendered fingerprint -> full listing again.
    beta_dir = tmp_path / "beta"
    beta_dir.mkdir()
    (beta_dir / "SKILL.md").write_text("beta body", encoding="utf-8")
    beta = Skill(
        name="beta",
        description="Beta description",
        dir=KaosPath.unsafe_from_local_path(beta_dir),
        skill_md_file=KaosPath.unsafe_from_local_path(beta_dir / "SKILL.md"),
        scope="project",
    )
    runtime.skills["beta"] = beta
    updated_list = await tool(SkillParams(name=""))
    assert isinstance(updated_list, ToolOk)
    assert "beta" in updated_list.output
    assert not updated_list.output.startswith("[skill: listed")

    # Skill load dedup records metadata; context rollback drops the entry.
    loaded = await tool(SkillParams(name="alpha"))
    assert isinstance(loaded, ToolOk)
    assert "ALPHA_SKILL_BODY" in loaded.output
    cached = await tool(SkillParams(name="alpha"))
    assert isinstance(cached, ToolOk)
    assert len(cached.output) < 400
    assert "already loaded" in cached.output
    assert "ALPHA_SKILL_BODY" not in cached.output

    calls = [r for r in read_retrieval_metrics(session) if r.get("type") == "retrieval_call"]
    assert any(r["tool"] == "skill" and r["duplicate_read_saved_tokens"] > 0 for r in calls)

    context.history = [object()]  # rollback below recorded history_len
    after_rollback = await tool(SkillParams(name="alpha"))
    assert isinstance(after_rollback, ToolOk)
    assert "ALPHA_SKILL_BODY" in after_rollback.output


# ── workspace epoch hooks ───────────────────────────────────────────────────


async def test_fs_cache_write_invalidation_bumps_workspace_epoch(
    tmp_path: Path, session
) -> None:
    from kimi_cli.tools.file.fs_cache import invalidate_retrieval_caches_after_write

    cache = get_result_dedup_cache(session)
    assert cache is not None
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")
    cache.record(
        _entry(
            namespace="read_submode",
            key=("k",),
            canonical_path=str(target),
        )
    )
    assert get_session_epoch(session, "workspace") == 0
    await invalidate_retrieval_caches_after_write(None, session, str(target))
    assert get_session_epoch(session, "workspace") == 1
    assert cache.lookup("read_submode", ("k",)) is None


async def test_python_and_shell_tools_bump_workspace_epoch(session) -> None:
    from kimi_cli.tools.file.bash.bash_tool import Bash, BashParams
    from kimi_cli.tools.file.bash.pwsh_tool import Powershell, PowershellParams
    from kimi_cli.tools.py import Params as PyParams
    from kimi_cli.tools.py import python as PythonTool

    python_tool = PythonTool(session)
    py_result = await python_tool(PyParams(code="def broken(:"))
    assert py_result.is_error
    assert get_session_epoch(session, "workspace") == 1

    # A read-only runtime blocks mutating commands before any process spawns;
    # the epoch hook still fires in the tool wrapper's finally block.
    readonly_runtime = SimpleNamespace(
        read_only=True,
        subagent_type=None,
        config=SimpleNamespace(loop_control=SimpleNamespace(default_shell="bash")),
    )
    bash_tool = Bash(session, readonly_runtime)
    bash_result = await bash_tool(BashParams(cmd="touch should_not_exist.txt", mode="execute"))
    assert bash_result.is_error
    assert get_session_epoch(session, "workspace") == 2

    try:
        pwsh_tool = Powershell(session, readonly_runtime)
    except Exception as exc:
        # On POSIX hosts without pwsh installed, Powershell raises SkipThisTool.
        from kimi_cli.tools import SkipThisTool

        if isinstance(exc, SkipThisTool):
            return
        raise
    pwsh_result = await pwsh_tool(
        PowershellParams(command="New-Item should_not_exist.txt", mode="execute")
    )
    assert pwsh_result.is_error
    assert get_session_epoch(session, "workspace") == 3
