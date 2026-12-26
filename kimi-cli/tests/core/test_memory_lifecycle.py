"""Phase 5 Part B tests: memory schema migration, dependency/TTL invalidation,
evidence-linked extraction, SessionEnd finalization wiring, and automatic
turn-start memory retrieval without mutating the PrefixFreezeWindow hash."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import apsw
import pytest
from kosong.chat_provider import TokenUsage
from kosong.message import Message
from kosong.tooling import CallableTool2, ToolOk, ToolReturnValue
from pydantic import BaseModel

from kimi_cli.llm import LLM
from kimi_cli.memory.extractor import MemoryExtractor
from kimi_cli.memory.lifecycle import (
    finalize_session_memories,
    load_skill_candidates,
    promote_skill_candidate,
)
from kimi_cli.memory.store import (
    MemoryStore,
    compute_file_fingerprint,
    normalize_project_key,
)
from kimi_cli.soul import kimisoul as kimisoul_module
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.context import Context
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.prefix_freeze import (
    combine_prefix_hash,
    hash_system_prompt,
    hash_tool_schemas,
)
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.soul.working_state import WorkingStateStore
from kimi_cli.wire.types import TextPart


# ---------------------------------------------------------------------------
# B1: schema migration & invalidation (D9)
# ---------------------------------------------------------------------------


def test_legacy_memory_db_migrates_columns_without_data_loss(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_memory.db"
    proj_key = normalize_project_key(tmp_path)
    conn = apsw.Connection(str(db_path))
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE memories (
            id TEXT PRIMARY KEY,
            scope TEXT NOT NULL,
            project_key TEXT NOT NULL,
            kind TEXT NOT NULL,
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '[]',
            source_session_id TEXT NOT NULL DEFAULT '',
            importance REAL NOT NULL DEFAULT 1.0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            access_count INTEGER NOT NULL DEFAULT 0,
            last_accessed_at REAL NOT NULL DEFAULT 0.0,
            expired INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    cur.execute(
        """
        INSERT INTO memories(id, scope, project_key, kind, content, content_hash,
                             tags, source_session_id, importance, created_at, updated_at)
        VALUES ('mem_legacy', 'project', ?, 'fact', 'Legacy fact about foo parser',
                'legacyhash', '[]', 'sess-legacy', 1.0, 1.0, 1.0)
        """,
        (proj_key,),
    )
    cur.close()
    conn.close()

    with MemoryStore(db_path) as store:
        conn2 = store._require_conn()
        cur2 = conn2.cursor()
        try:
            columns = {str(row[1]) for row in cur2.execute("PRAGMA table_info(memories)")}
        finally:
            cur2.close()
        for expected in (
            "derived_from",
            "last_verified",
            "confidence",
            "ttl_seconds",
            "dep_fingerprints",
            "invalidation_reason",
        ):
            assert expected in columns

        item = store.get("mem_legacy")
        assert item is not None
        assert item.content == "Legacy fact about foo parser"
        assert item.derived_from == ()
        assert item.last_verified == 0.0
        assert item.confidence == pytest.approx(0.8)
        assert item.ttl_seconds is None
        assert item.dep_fingerprints == {}
        assert item.invalidation_reason == ""
        hits = store.search("Legacy fact foo", project_key=str(tmp_path), top_k=5)
        assert any(hit.id == "mem_legacy" for hit in hits)
    # Migration is idempotent on the next open.
    with MemoryStore(db_path) as reopened:
        assert reopened.get("mem_legacy") is not None


def test_dependency_fingerprint_invalidation_mark_verified_and_ttl(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    foo = work / "foo.py"
    foo.write_text("x = 1\n", encoding="utf-8")

    with MemoryStore(tmp_path / "memory.db") as store:
        item = store.save(
            "foo.py holds the parser entry point x = 1",
            kind="fact",
            project_key=str(work),
            derived_from=["foo.py"],
            work_dir=work,
            confidence=1.0,
            last_verified=time.time(),
        )
        assert "foo.py" in item.dep_fingerprints
        assert item.dep_fingerprints["foo.py"].startswith("xxh64:")
        assert item.confidence == pytest.approx(1.0)
        assert item.last_verified > 0
        assert item.derived_from == ("foo.py",)
        assert store.invalidate_stale(work) == 0
        assert store.search("parser entry point", project_key=str(work), top_k=5)

        foo.write_text("x = 2  # changed parser\n", encoding="utf-8")
        assert store.invalidate_stale(work) == 1
        expired = store.get(item.id)
        assert expired is not None
        assert expired.invalidation_reason.startswith("dependency_changed")
        assert "foo.py" in expired.invalidation_reason
        # Stale facts are no longer served by search/list.
        assert store.search("parser entry point", project_key=str(work), top_k=5) == []
        assert all(i.id != item.id for i in store.list_recent(project_key=str(work), limit=10))

        verified = store.mark_verified(item.id, work)
        assert verified is not None
        assert verified.last_verified > 0
        assert verified.invalidation_reason == ""
        assert verified.dep_fingerprints["foo.py"] == compute_file_fingerprint(foo)
        hits = store.search("parser entry point", project_key=str(work), top_k=5)
        assert any(hit.id == item.id for hit in hits)

        # TTL expiry (now > created_at + ttl_seconds).
        short = store.save(
            "Short lived convention about widgets",
            kind="convention",
            project_key=str(work),
            ttl_seconds=0.03,
        )
        time.sleep(0.06)
        assert store.invalidate_stale(work) == 1
        ttl_expired = store.get(short.id)
        assert ttl_expired is not None
        assert ttl_expired.invalidation_reason.startswith("ttl_expired")
        assert store.search("widgets", project_key=str(work), top_k=5) == []

        # Missing dependency also expires with its own reason.
        gone = store.save(
            "Uses a helper in gone.py",
            kind="fact",
            project_key=str(work),
            derived_from=["gone.py"],
            work_dir=work,
        )
        assert gone.dep_fingerprints.get("gone.py", "missing") == "missing"
        # A fingerprint recorded for an existing file then deleted:
        tmp_file = work / "temp.py"
        tmp_file.write_text("a = 1\n", encoding="utf-8")
        temp_mem = store.save(
            "Depends on temp.py",
            kind="fact",
            project_key=str(work),
            derived_from=["temp.py"],
            work_dir=work,
        )
        tmp_file.unlink()
        assert store.invalidate_stale(work) >= 1
        got_temp = store.get(temp_mem.id)
        assert got_temp is not None
        assert got_temp.invalidation_reason.startswith("dependency_missing")
        assert "temp.py" in got_temp.invalidation_reason


# ---------------------------------------------------------------------------
# B2: evidence-linked extraction & reusable solution patterns
# ---------------------------------------------------------------------------


def test_extract_verified_solution_facts_env_and_skill_candidates(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    pkg = work / "pkg"
    pkg.mkdir()
    parser = pkg / "parser.py"
    parser.write_text("def parse(text):\n    return text\n", encoding="utf-8")

    ws = WorkingStateStore(path=tmp_path / "ws.json", work_dir=work)
    ws.begin_turn("t1", goal="Fix parser crash on empty input")
    ws.record_edit(parser, reason="guard empty input", diff_artifact_id="art_0123456789abcdef")
    ws.record_edit("pkg/other.py", diff_artifact_id="art_1111111111111111")
    ws.record_check("pytest tests/test_other.py", 0, artifact_id="art_2222222222222222")
    ws.record_fact("Parser rejects empty input", "pkg/parser.py:1")
    ws.record_check(
        "uv run pytest tests/test_parser.py -q",
        0,
        passed=True,
        artifact_id="art_aaaaaaaaaaaaaaaa",
        tool="bash",
        covered_files=[parser],
        file_versions=ws.file_versions(),
    )
    env = {
        "test_commands": ["uv run pytest -q"],
        "format_commands": {".py": "uv run ruff format {file}"},
    }
    with MemoryStore(tmp_path / "memory.db") as store:
        extractor = MemoryExtractor(store, project_key=str(work), session_id="sess-1")
        saved = extractor.extract_from_working_state(ws, env_recon=env, work_dir=work)
        solutions = [i for i in saved if i.kind == "solution"]
        assert solutions
        sol = solutions[0]
        assert sol.confidence == 1.0
        assert sol.last_verified > 0
        assert "pkg/parser.py" in sol.derived_from
        assert "art_aaaaaaaaaaaaaaaa" in sol.derived_from
        assert "art_0123456789abcdef" in sol.derived_from
        assert "pkg/other.py" not in sol.derived_from
        assert "art_1111111111111111" not in sol.derived_from
        assert "art_2222222222222222" not in sol.derived_from
        assert "test_other.py" not in sol.content
        assert "pkg/parser.py" in sol.dep_fingerprints
        assert "uv run pytest tests/test_parser.py -q" in sol.content
        assert "Recipe:" in sol.content

        recent = store.list_recent(project_key=str(work), limit=20)
        assert any("Verified test command" in i.content for i in recent)
        assert any("ruff format" in i.content for i in recent)
        assert any(
            i.kind == "fact" and "Parser rejects empty input" in i.content for i in recent
        )

        # Reusable skill/recipe candidate captured (not written to disk yet).
        assert extractor.solution_candidates
        cand = extractor.solution_candidates[0]
        assert "uv run pytest tests/test_parser.py -q" in cand["commands"]
        assert "pkg/parser.py" in cand["files"]
        path = __import__(
            "kimi_cli.memory.lifecycle", fromlist=["save_skill_candidates"]
        ).save_skill_candidates(tmp_path / "session", extractor.solution_candidates)
        assert path is not None
        loaded = load_skill_candidates(tmp_path / "session")
        assert loaded and loaded[0]["candidate_id"] == cand["candidate_id"]
        # Skill file is NOT written until explicit promotion.
        assert not (work / ".agents" / "skills").exists()
        skill_path, message = promote_skill_candidate(
            tmp_path / "session", work, cand["candidate_id"]
        )
        assert skill_path is not None and skill_path.is_file()
        assert "Saved skill" in message
        assert "uv run pytest tests/test_parser.py -q" in skill_path.read_text(encoding="utf-8")

        # Subagent extraction: verified solutions only, scoped session id.
        sub_parser = pkg / "sub_fix.py"
        sub_parser.write_text("def sub():\n    return 1\n", encoding="utf-8")
        ws_sub = WorkingStateStore(path=tmp_path / "ws_sub.json", work_dir=work)
        ws_sub.begin_turn("sub-turn", goal="Fix sub helper")
        ws_sub.record_edit(sub_parser, reason="fix sub helper")
        ws_sub.record_fact("sub helper returns one", "pkg/sub_fix.py:1")
        ws_sub.record_check(
            "uv run pytest tests/test_sub_fix.py -q", 0, passed=True,
            covered_files=[sub_parser], file_versions=ws_sub.file_versions(),
        )
        sub_extractor = MemoryExtractor(
            store, project_key=str(work), session_id="subagent-7"
        )
        sub_saved = sub_extractor.extract_from_working_state(
            ws_sub,
            env_recon=env,
            work_dir=work,
            verified_only=True,
            source_session_id="subagent-7",
        )
        assert sub_saved
        assert all(i.kind == "solution" for i in sub_saved)
        ws_sub.record_edit(sub_parser)
        assert not sub_extractor.extract_from_working_state(ws_sub, verified_only=True)
        sub_items = store.list_recent(project_key=str(work), kind="solution", limit=20)
        assert any(i.source_session_id == "subagent-7" for i in sub_items)
        # facts/env were not re-extracted for the subagent (verified-only).
        assert all(
            i.source_session_id != "subagent-7" or i.kind == "solution"
            for i in store.list_recent(project_key=str(work), limit=50)
        )

        # Later modification of parser.py invalidates the derived solution via
        # its dependency fingerprints.
        parser.write_text("def parse(text):\n    return text or ''\n", encoding="utf-8")
        assert store.invalidate_stale(work) >= 1


# ---------------------------------------------------------------------------
# Helpers for real KimiSoul / SDK / server wiring tests
# ---------------------------------------------------------------------------


class _RecordingStream:
    def __init__(self, text: str) -> None:
        self._parts = [TextPart(text=text)]
        self._index = 0

    def __aiter__(self) -> "_RecordingStream":
        return self

    async def __anext__(self):
        if self._index >= len(self._parts):
            raise StopAsyncIteration
        part = self._parts[self._index]
        self._index += 1
        return part

    @property
    def id(self) -> str:
        return "resp-test"

    @property
    def usage(self) -> TokenUsage:
        return TokenUsage(input_other=100, output=10)


class _RecordingProvider:
    name = "recording"

    def __init__(self, replies: list[str] | None = None) -> None:
        self._replies = list(replies or ["Done."])
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return "mock-model"

    @property
    def thinking_effort(self) -> Any:
        return None

    async def generate(self, system_prompt: str, tools: list[Any], history: list[Message]):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "tool_names": [t.name for t in tools],
                "history": list(history),
            }
        )
        reply = self._replies.pop(0) if self._replies else "Done."
        return _RecordingStream(reply)

    def with_thinking(self, effort: Any) -> "_RecordingProvider":
        return self


class _EmptyParams(BaseModel):
    q: str = ""


class _FakeTool(CallableTool2[_EmptyParams]):
    params: type[_EmptyParams] = _EmptyParams

    def __init__(self, name: str, description: str) -> None:
        super().__init__(name=name, description=description)

    async def __call__(self, params: _EmptyParams) -> ToolReturnValue:
        return ToolOk(output="ok", brief="ok")


def _build_soul(
    runtime: Runtime,
    tmp_path: Path,
    provider: _RecordingProvider,
    *,
    toolset: KimiToolset | None = None,
) -> KimiSoul:
    runtime.llm = LLM(
        chat_provider=provider,  # type: ignore[arg-type]
        max_context_size=100_000,
        capabilities=set(),
    )
    agent = Agent(
        name="Memory Lifecycle Test Agent",
        system_prompt="Base system instructions for memory tests.",
        toolset=toolset or KimiToolset(),
        runtime=runtime,
    )
    ctx = Context(file_backend=tmp_path / "context.jsonl")
    return KimiSoul(agent, context=ctx)


def _all_history_text(history: list[Message]) -> str:
    parts: list[str] = []
    for msg in history:
        try:
            parts.append(msg.extract_text(" "))
        except Exception:
            pass
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# B3: SessionEnd finalize wiring (SDK close, server close, subagent, CLI)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sdk_session_close_runs_finalize_session_memories(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kimi_agent_sdk._session import Session as SdkSession

    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    store = MemoryStore(tmp_path / "memory.db")
    runtime.memory_store = store
    soul = _build_soul(runtime, tmp_path, _RecordingProvider())
    closed = False
    try:
        await soul.context.append_message(
            Message(
                role="user",
                content="From now on, always use orjson instead of stdlib json in this repo.",
            )
        )
        await soul.context.append_message(
            Message(
                role="assistant",
                content="Decision: we will use APSW SQLite with WAL mode for memory.",
            )
        )
        fake_cli = SimpleNamespace(soul=soul, session=runtime.session)
        sdk_session = SdkSession(fake_cli)  # type: ignore[arg-type]
        sdk_session._anonymous = False
        await sdk_session.close()
        closed = True
        stored = store.list_recent(
            project_key=str(runtime.session.work_dir), limit=10
        )
        assert len(stored) >= 2
        assert any("orjson" in item.content for item in stored)
        assert any("APSW SQLite" in item.content for item in stored)
    finally:
        if not closed:
            try:
                await soul.close()
            except Exception:
                pass
        store.close()


@pytest.mark.asyncio
async def test_server_session_close_runs_finalize_session_memories(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kimi_agent_sdk._session import Session as SdkSession
    from kimix.server.session_manager import ManagedSession, SessionInfo, SessionManager

    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    store = MemoryStore(tmp_path / "memory.db")
    runtime.memory_store = store
    soul = _build_soul(runtime, tmp_path, _RecordingProvider())
    closed = False
    try:
        await soul.context.append_message(
            Message(
                role="user",
                content="Remember that this project always runs uv run pytest -q before commit.",
            )
        )
        await soul.context.append_message(
            Message(
                role="assistant",
                content="Decision: we will use the uv run pytest -q verification command.",
            )
        )
        sdk_session = SdkSession(SimpleNamespace(soul=soul, session=runtime.session))  # type: ignore[arg-type]
        sdk_session._anonymous = False
        manager = SessionManager()
        entry = ManagedSession(
            info=SessionInfo(id="srv-mem-test", title="t"),
            sdk_session=sdk_session,
            work_dir=None,
        )
        manager._sessions["srv-mem-test"] = entry
        assert await manager.delete_session("srv-mem-test") is True
        closed = True
        stored = store.list_recent(
            project_key=str(runtime.session.work_dir), limit=10
        )
        assert len(stored) >= 2
        assert any("pytest" in item.content for item in stored)
    finally:
        if not closed:
            try:
                await soul.close()
            except Exception:
                pass
        store.close()


@pytest.mark.asyncio
async def test_subagent_completion_helper_stores_verified_solution_only(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kimi_cli.subagents.runner import _finalize_subagent_memories

    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    work = Path(str(runtime.session.work_dir))
    target = work / "pkg" / "fix.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("value = 1\n", encoding="utf-8")

    store = MemoryStore(tmp_path / "memory.db")
    runtime.memory_store = store
    soul = _build_soul(runtime, tmp_path, _RecordingProvider())
    try:
        ws = soul._working_state_store
        assert ws is not None
        ws.begin_turn("sub-turn", goal="Fix value bug")
        ws.record_edit(target, reason="set value to 1")
        ws.record_check(
            "uv run pytest tests/test_fix.py -q", 0, passed=True,
            covered_files=[target], file_versions=ws.file_versions(),
        )
        ws.record_fact("fix module defines value", "pkg/fix.py:1")
        # Prose preference that must NOT be extracted for verified-only subagents.
        await soul.context.append_message(
            Message(
                role="user",
                content="From now on, always use orjson instead of stdlib json.",
            )
        )
        await _finalize_subagent_memories(soul, "a1234abcd")
        saved = store.list_recent(project_key=str(work), limit=20)
        assert any(
            i.kind == "solution" and i.source_session_id == "a1234abcd" for i in saved
        )
        assert not any(
            i.kind == "preference" and i.source_session_id == "a1234abcd"
            for i in saved
        )
        # Calling again on unchanged state is a signature-guarded no-op.
        before = len(store.list_recent(project_key=str(work), limit=100))
        assert await finalize_session_memories(
            soul, timeout=2.0, verified_only=True, source_session_id="a1234abcd"
        ) == 0
        assert len(store.list_recent(project_key=str(work), limit=100)) == before
    finally:
        try:
            await soul.close()
        except Exception:
            pass
        store.close()


def test_cli_and_runner_wire_finalize_session_memories() -> None:
    """Static wiring guard: CLI exit + subagent runner call the shared helper."""
    import kimi_cli.cli as cli_module
    import kimi_cli.subagents.runner as runner_module

    cli_src = Path(cli_module.__file__).read_text(encoding="utf-8")
    assert "finalize_session_memories(instance.soul" in cli_src
    runner_src = Path(runner_module.__file__).read_text(encoding="utf-8")
    assert "finalize_session_memories(" in runner_src
    assert "_finalize_subagent_memories(soul, agent_id)" in runner_src


# ---------------------------------------------------------------------------
# B4: automatic retrieval at turn start without mutating frozen prefix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_auto_memory_retrieval_injects_reminder_without_mutating_prefix(
    enabled: bool,
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    store = MemoryStore(tmp_path / "memory.db")
    runtime.memory_store = store
    work_dir = str(runtime.session.work_dir)
    runtime.config.loop_control.auto_memory_retrieval_enabled = enabled
    memory = store.save(
        "Always run uv run tools/syntax_check.py after editing Python files in this project",
        kind="convention",
        project_key=work_dir,
        scope="project",
    )
    try:
        toolset = KimiToolset()
        toolset.add(_FakeTool("read", "Read a file"), source="builtin")
        provider = _RecordingProvider(["Done."])
        soul = _build_soul(runtime, tmp_path, provider, toolset=toolset)
        try:
            live_prompt = soul._build_live_system_prompt()
            tools = (
                list(soul._agent.toolset.sorted_tools)
                if isinstance(soul._agent.toolset, KimiToolset)
                else list(soul._agent.toolset.tools)
            )
            expected_prefix_hash = combine_prefix_hash(
                hash_system_prompt(live_prompt), hash_tool_schemas(tools)
            )
            await soul._turn(
                Message(role="user", content="syntax_check Python files workflow")
            )
            assert provider.calls, "the model step should have run"
            sent_history = provider.calls[0]["history"]
            sent_text = _all_history_text(sent_history)
            if not enabled:
                assert sent_text.strip() == "syntax_check Python files workflow"
                await soul._inject_post_compaction_memories()
                assert "[memory]" not in _all_history_text(soul.context.history)
                assert soul._last_memory_injection is None
                return
            assert "tools/syntax_check.py" in sent_text
            assert "<system-reminder>" in sent_text
            assert "[auto-memory]" in sent_text
            # The frozen system prompt is byte-identical and never carries memories.
            assert "syntax_check.py" not in provider.calls[0]["system_prompt"]
            assert soul.prefix_freeze.prefix_hash == expected_prefix_hash
            assert soul._last_memory_injection is not None
            assert soul._last_memory_injection["tokens"] <= 350
            assert soul._last_memory_injection["memory_hits"] >= 1

            # The reminder also reaches the persisted history AND survives
            # strip_system_reminders (it is a part of the user message, not a
            # standalone <system-reminder> message).
            from kimi_cli.soul.message import strip_system_reminders

            persisted = list(soul.context.history)
            strip_system_reminders(persisted)
            assert "tools/syntax_check.py" in _all_history_text(persisted)
        finally:
            await soul.close()
    finally:
        store.close()
