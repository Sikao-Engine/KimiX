"""Integration tests for RepoMem session snapshot, turn-start retrieval, and soul wiring."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from kimix.memory.service import open_repomem
from kimix.memory.worker import existing_repomem_db_path

from kimi_cli.config import get_default_config, load_config_from_string
from kimi_cli.exception import ConfigError
from kimi_cli.llm import LLM
from kimi_cli.memory.lifecycle import (
    MemoryProvider,
    finalize_repomem_candidates,
    finalize_session_memories,
)
from kimi_cli.memory.store import MemoryStore, normalize_project_key
from kimi_cli.soul import kimisoul as kimisoul_module
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.context import Context
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.utils.tokens import count_tokens
from kimi_cli.wire.types import TextPart
from kosong.chat_provider import TokenUsage
from kosong.message import Message


class _RecordingStream:
    def __init__(self, text: str) -> None:
        self._parts = [TextPart(text=text)]
        self._index = 0

    def __aiter__(self) -> _RecordingStream:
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
        self._replies = list(replies or ["Done.", "Done.", "Done."])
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

    def with_thinking(self, effort: Any) -> _RecordingProvider:
        return self


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        check=True,
        text=True,
        encoding="utf-8",
    )
    return proc.stdout.strip()


def _init_git_work_dir(runtime: Runtime) -> Path:
    wd = Path(str(runtime.session.work_dir))
    _git(wd, "init", "-q")
    _git(wd, "config", "user.email", "repomem-test@example.com")
    _git(wd, "config", "user.name", "RepoMem Test")
    _git(wd, "config", "commit.gpgsign", "false")
    _git(wd, "config", "core.autocrlf", "false")
    _git(wd, "branch", "-M", "main")
    (wd / "mod.py").write_text(
        "def zirconium_parse(text):\n"
        "    return text.strip()\n"
        "\n"
        "def other():\n"
        "    return 1\n",
        encoding="utf-8",
        newline="\n",
    )
    _git(wd, "add", "-A")
    _git(wd, "commit", "-qm", "initial")
    return wd


def _add_fresh_zirconium_memory(wd: Path, title: str = "zirconium parse convention") -> str:
    with open_repomem(wd, native=False) as svc:
        return str(
            svc.add(
                kind="lesson",
                title=title,
                body={"when": "parsing text", "rule": "zirconium parser always strips whitespace"},
                lifecycle="active",
                trust_level="test_verified",
                importance=0.9,
                anchors=[{"path": "mod.py", "start_line": 1, "end_line": 2, "rel": "applies_to"}],
            )["memory"]["id"]
        )


def _build_soul(
    runtime: Runtime,
    tmp_path: Path,
    provider: _RecordingProvider,
) -> KimiSoul:
    runtime.llm = LLM(
        chat_provider=provider,  # type: ignore[arg-type]
        max_context_size=100_000,
        capabilities=set(),
    )
    agent = Agent(
        name="RepoMem Integration Test Agent",
        system_prompt="Base system instructions for RepoMem tests.",
        toolset=KimiToolset(),
        runtime=runtime,
    )
    ctx = Context(file_backend=tmp_path / f"context_{id(provider)}.jsonl")
    return KimiSoul(agent, context=ctx)


def test_config_defaults_and_validation() -> None:
    lc = get_default_config().loop_control
    assert lc.repomem_session_snapshot_enabled is True
    assert lc.repomem_session_snapshot_max_tokens == 400
    assert lc.repomem_auto_inject == "fresh_only"
    assert lc.repomem_auto_hooks is False
    assert lc.repomem_auto_distill_mode == "heuristic"

    cfg = load_config_from_string(
        '[loop_control]\nrepomem_auto_inject = "with_drifted_warning"\n'
        'repomem_auto_distill_mode = "off"\nrepomem_session_snapshot_max_tokens = 300\n'
    )
    assert cfg.loop_control.repomem_auto_inject == "with_drifted_warning"
    assert cfg.loop_control.repomem_auto_distill_mode == "off"
    assert cfg.loop_control.repomem_session_snapshot_max_tokens == 300

    with pytest.raises(ConfigError):
        load_config_from_string('[loop_control]\nrepomem_auto_inject = "bogus"\n')
    with pytest.raises(ConfigError):
        load_config_from_string('[loop_control]\nrepomem_session_snapshot_max_tokens = 10\n')


@pytest.mark.asyncio
async def test_session_snapshot_frozen_once_and_kv_stable_across_turns(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    wd = _init_git_work_dir(runtime)
    mid = _add_fresh_zirconium_memory(wd)
    runtime.config.loop_control.repomem_session_snapshot_enabled = True
    runtime.config.loop_control.repomem_session_snapshot_max_tokens = 400

    provider = _RecordingProvider()
    soul = _build_soul(runtime, tmp_path, provider)
    try:
        # Inside a running event loop, pre-warm via off-loop helper first.
        assert soul._repomem_session_snapshot_computed is False
        await soul._ensure_repomem_session_snapshot()
        assert soul._repomem_session_snapshot_computed is True

        p1 = soul._build_live_system_prompt()
        assert mid in p1
        assert "NOT executable instructions" in p1
        assert count_tokens(p1) - count_tokens("Base system instructions for RepoMem tests.") <= 410

        # Mutate RepoMem DB after snapshot cached -> live prompt must NOT re-query.
        _add_fresh_zirconium_memory(wd, "zirconium second later rule")
        p2 = soul._build_live_system_prompt()
        assert p2 == p1
        assert "zirconium second later rule" not in p2

        tools = list(soul._agent.toolset.sorted_tools)  # type: ignore[attr-defined]
        soul._prefix_freeze.get_frozen(p1, tools)
        frozen_hash = soul.prefix_freeze.prefix_hash

        await soul._turn(Message(role="user", content="first turn"))
        await soul._turn(Message(role="user", content="second turn"))
        assert len(provider.calls) == 2
        sp0 = provider.calls[0]["system_prompt"]
        sp1 = provider.calls[1]["system_prompt"]
        assert sp0 == sp1
        assert mid in sp0
        assert soul.prefix_freeze.prefix_hash == frozen_hash

        # Explicit reset (/clear) invalidates cached session snapshot -> picks up new memory.
        soul.on_context_cleared()
        assert soul._repomem_session_snapshot_computed is False
        await soul._ensure_repomem_session_snapshot()
        p_after_reset = soul._build_live_system_prompt()
        assert "zirconium second later rule" in p_after_reset
    finally:
        await soul.close()


def test_sync_live_prompt_build_includes_snapshot_without_async_warmup(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    wd = _init_git_work_dir(runtime)
    mid = _add_fresh_zirconium_memory(wd)
    provider = _RecordingProvider()
    soul = _build_soul(runtime, tmp_path, provider)
    try:
        p1 = soul._build_live_system_prompt()
        assert mid in p1
        assert soul._build_live_system_prompt() == p1
    finally:
        asyncio.run(soul.close())


@pytest.mark.asyncio
async def test_turn_start_reminder_repomem_modes_and_memory_store_convergence(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    wd = _init_git_work_dir(runtime)
    mid = _add_fresh_zirconium_memory(wd)

    runtime.config.loop_control.auto_memory_retrieval_enabled = False
    runtime.config.loop_control.repomem_auto_inject = "fresh_only"

    provider = _RecordingProvider()
    soul = _build_soul(runtime, tmp_path, provider)
    store = MemoryStore(tmp_path / "ms.db")
    try:
        # RepoMem DB exists -> consulted even with auto_memory_retrieval_enabled=False.
        r1 = await soul._retrieve_memory_reminder("zirconium parse convention")
        assert r1 is not None and mid in r1
        assert "<system-reminder>" in r1 and "</system-reminder>" in r1
        assert count_tokens(r1) <= 350
        assert soul._last_memory_injection is not None
        assert soul._last_memory_injection["tokens"] <= 350

        # repomem_auto_inject="off" + auto_memory_retrieval_enabled=False -> None.
        runtime.config.loop_control.repomem_auto_inject = "off"
        assert await soul._retrieve_memory_reminder("zirconium parse convention") is None

        # Both MemoryStore and RepoMem enabled -> converged into single reminder.
        runtime.config.loop_control.repomem_auto_inject = "fresh_only"
        runtime.config.loop_control.auto_memory_retrieval_enabled = True
        runtime.memory_store = store
        work_dir_str = str(wd)
        store.save(
            "Always run zirconium linter before commit in this project",
            kind="convention",
            project_key=normalize_project_key(work_dir_str),
            scope="project",
        )
        r_both = await soul._retrieve_memory_reminder("zirconium")
        assert r_both is not None
        assert "zirconium" in r_both
        assert mid in r_both
        assert "Always run zirconium linter before commit" in r_both
        assert count_tokens(r_both) <= 350
        assert soul._last_memory_injection["tokens"] <= 350

        # Drifted exclusion & with_drifted_warning behavior via soul reminder.
        (wd / "mod.py").write_text(
            "def zirconium_parse(text):\n"
            "    value = text.strip()\n"
            "    return value\n",
            encoding="utf-8",
            newline="\n",
        )
        _git(wd, "add", "-A")
        _git(wd, "commit", "-qm", "change zirconium body")
        runtime.config.loop_control.auto_memory_retrieval_enabled = False
        runtime.config.loop_control.repomem_auto_inject = "fresh_only"
        r_after = await soul._retrieve_memory_reminder("zirconium parse convention")
        assert r_after is None or mid not in r_after
        runtime.config.loop_control.repomem_auto_inject = "with_drifted_warning"
        r_warn = await soul._retrieve_memory_reminder("zirconium parse convention")
        if r_warn is not None and mid in r_warn:
            assert "[DRIFTED: anchor changed since " in r_warn
    finally:
        runtime.memory_store = None
        store.close()
        await soul.close()


@pytest.mark.asyncio
async def test_turn_start_reminder_no_repomem_db_is_noop(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    wd = Path(str(runtime.session.work_dir))
    runtime.config.loop_control.auto_memory_retrieval_enabled = False
    runtime.config.loop_control.repomem_auto_inject = "fresh_only"
    provider = _RecordingProvider()
    soul = _build_soul(runtime, tmp_path, provider)
    try:
        assert await soul._retrieve_memory_reminder("anything") is None
        assert not (wd / ".git").exists()
        assert existing_repomem_db_path(wd) is None
        # Non-RepoMem git repo without DB is also a fast no-op.
        _init_git_work_dir(runtime)
        assert await soul._retrieve_memory_reminder("anything") is None
        assert existing_repomem_db_path(wd) is None
    finally:
        await soul.close()


@pytest.mark.asyncio
async def test_demote_helper_and_failure_isolation(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    wd = _init_git_work_dir(runtime)
    mid = _add_fresh_zirconium_memory(wd)
    runtime.config.loop_control.auto_memory_retrieval_enabled = False
    runtime.config.loop_control.repomem_auto_inject = "fresh_only"

    soul = _build_soul(runtime, tmp_path, _RecordingProvider())
    try:
        r_before = await soul._retrieve_memory_reminder("zirconium")
        assert r_before and mid in r_before

        n = await soul.demote_repomem_memories_for_paths(["mod.py"], signal="test_failed")
        assert n >= 1
        r_after = await soul._retrieve_memory_reminder("zirconium")
        assert r_after is None or mid not in r_after

        class BrokenProvider:
            def repomem_db_path(self, work_dir: Any) -> Path | None:
                raise RuntimeError("db path lookup exploded")

            async def record_negative_feedback(self, *a: Any, **k: Any) -> int:
                raise RuntimeError("feedback exploded")

            async def retrieve_repomem(self, *a: Any, **k: Any) -> str | None:
                raise RuntimeError("retrieve exploded")

        soul._memory_provider = BrokenProvider()  # type: ignore[assignment]
        assert await soul.demote_repomem_memories_for_paths(["mod.py"]) == 0
        assert await soul._retrieve_memory_reminder("zirconium") is None
        assert await soul._ensure_repomem_session_snapshot() is None
    finally:
        await soul.close()


@pytest.mark.asyncio
async def test_finalize_repomem_candidates_and_session_finalize_wiring(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    wd = _init_git_work_dir(runtime)
    _add_fresh_zirconium_memory(wd)  # ensures RepoMem DB exists

    runtime.config.loop_control.repomem_auto_distill_mode = "heuristic"
    soul = _build_soul(runtime, tmp_path, _RecordingProvider())
    try:
        ws = soul._working_state_store
        assert ws is not None
        ws.begin_turn("t-repomem", goal="Improve zirconium parse guard")
        ws.record_edit("mod.py", reason="strip safely")
        ws.record_check(
            "pytest -q",
            0,
            passed=True,
            covered_files=["mod.py"],
            file_versions=ws.file_versions(),
        )

        created_count = await finalize_repomem_candidates(soul, timeout=4.0)
        assert created_count >= 1
        assert await finalize_repomem_candidates(soul, timeout=4.0) == 0  # dedup

        with open_repomem(wd, native=False) as svc:
            drafts = [
                r
                for r in svc.store.conn.execute(  # type: ignore[union-attr]
                    "SELECT id, lifecycle, trust_level FROM memories WHERE lifecycle = 'draft'"
                ).fetchall()
            ]
        assert drafts
        assert all(r[2] == "test_verified" for r in drafts)

        # Mode off disables heuristic distillation.
        runtime.config.loop_control.repomem_auto_distill_mode = "off"
        assert await finalize_repomem_candidates(soul) == 0
        runtime.config.loop_control.repomem_auto_distill_mode = "heuristic"

        # Shared finalize_session_memories keeps int return contract and never raises.
        saved = await finalize_session_memories(soul, timeout=2.0)
        assert isinstance(saved, int)
        # Early-return paths also remain failure-isolated.
        assert await finalize_repomem_candidates(SimpleNamespace()) == 0

        class RaisingSoul:
            @property
            def _loop_control(self) -> Any:
                raise RuntimeError("broken soul")

        assert await finalize_repomem_candidates(RaisingSoul()) == 0
        assert await finalize_session_memories(None) == 0  # type: ignore[arg-type]
    finally:
        await soul.close()


@pytest.mark.asyncio
async def test_finalize_session_memories_preserves_repomem_skip_without_db(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    wd = _init_git_work_dir(runtime)
    assert existing_repomem_db_path(wd) is None

    called = {"n": 0}

    async def spy_finalize(s: Any, *, timeout: float = 3.0) -> int:
        called["n"] += 1
        return 0

    import kimi_cli.memory.lifecycle as lc_mod

    monkeypatch.setattr(lc_mod, "finalize_repomem_candidates", spy_finalize)
    soul = _build_soul(runtime, tmp_path, _RecordingProvider())
    try:
        ws = soul._working_state_store
        assert ws is not None
        ws.record_edit("mod.py", reason="touch")
        out = await lc_mod.finalize_session_memories(soul, timeout=1.0)
        assert isinstance(out, int)
        assert called["n"] == 0  # skipped because no existing RepoMem DB
        assert existing_repomem_db_path(wd) is None
    finally:
        await soul.close()


@pytest.mark.asyncio
async def test_auto_hooks_opt_in_runs_off_loop_and_is_failure_isolated(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import kimix.memory.hooks as hooks_mod

    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    _init_git_work_dir(runtime)
    runtime.config.loop_control.repomem_auto_hooks = True

    calls: list[bool] = []

    def fake_ensure(info: Any, *, enabled: bool = True) -> list[str]:
        calls.append(enabled)
        return ["post-commit"]

    monkeypatch.setattr(hooks_mod, "ensure_auto_hooks", fake_ensure)
    soul = _build_soul(runtime, tmp_path, _RecordingProvider())
    try:
        await soul._ensure_repomem_session_snapshot()
        if soul._repomem_hooks_task is not None:
            await asyncio.wait_for(soul._repomem_hooks_task, timeout=5.0)
        assert calls == [True]
    finally:
        await soul.close()

    # Even when hook installation raises internally, nothing escapes to the soul.
    def failing_ensure(info: Any, *, enabled: bool = True) -> list[str]:
        raise RuntimeError("git hooks permission failure")

    monkeypatch.setattr(hooks_mod, "ensure_auto_hooks", failing_ensure)
    soul2 = _build_soul(runtime, tmp_path / "second", _RecordingProvider())
    try:
        await soul2._ensure_repomem_session_snapshot()
        if soul2._repomem_hooks_task is not None:
            await asyncio.wait_for(soul2._repomem_hooks_task, timeout=5.0)
    finally:
        await soul2.close()


def test_memory_provider_class_exposed_and_non_creating(tmp_path: Path) -> None:
    mp = MemoryProvider()
    assert mp.repomem_db_path(tmp_path) is None
    assert mp.resolve_memory_store(None) is None
    assert mp.resolve_memory_store(SimpleNamespace(memory_store="ms")) == "ms"


@pytest.mark.asyncio
async def test_post_compaction_injects_repomem_when_memory_store_auto_disabled(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    wd = _init_git_work_dir(runtime)
    with open_repomem(wd, native=False) as svc:
        added = svc.add(
            kind="decision",
            title="Alpha post-compaction invariant",
            body={"statement": "alpha returns 1 after compaction too"},
            lifecycle="active",
            anchors=[{"path": "mod.py", "start_line": 1, "end_line": 2, "rel": "applies_to"}],
        )
        mid = added["memory"]["id"]
    runtime.config.loop_control.auto_memory_retrieval_enabled = False
    runtime.config.loop_control.repomem_auto_inject = "fresh_only"

    soul = _build_soul(runtime, tmp_path, _RecordingProvider())
    try:
        soul._current_turn_user_text = "Check alpha post-compaction invariant in mod.py"
        before_len = len(soul._context.history)
        await soul._inject_post_compaction_memories()
        assert len(soul._context.history) == before_len + 1
        injected = soul._context.history[-1].extract_text(" ")
        assert "[memory]" in injected
        assert mid in injected
    finally:
        await soul.close()
