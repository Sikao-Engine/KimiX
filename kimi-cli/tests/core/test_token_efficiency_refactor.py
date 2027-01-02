"""Unit tests for the token-efficiency refactor defects (D-01..D-15).

Deterministic, offline, no real network/Runtime dependencies.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from kaos.path import KaosPath
from kosong.chat_provider.simulated import SimulatedChatProvider, SimulatedReply
from kosong.message import Message, TextPart, ThinkPart, ToolCall
from kosong.tooling import Tool, ToolOk

from kimi_cli.config import LoopControl
from kimi_cli.llm import LLM
from kimi_cli.skill import Skill
from kimi_cli.skill.usage import SkillUsageStore
from kimi_cli.soul.agent import (
    BuiltinSystemPromptArgs,
    refresh_runtime_skill_catalog,
    render_skill_catalog_for_runtime,
)
from kimi_cli.soul.btw import _build_btw_context
from kimi_cli.soul.compaction import (
    SimpleCompaction,
    _build_chunk_message_parts,
    _flatten_message_parts,
)
from kimi_cli.soul.context_pruning import (
    ContextPruner,
    _build_elision_preview,
    _build_elision_stub,
    is_pruned_stub,
)
from kimi_cli.soul.message import system
from kimi_cli.soul.prefix_freeze import PrefixFreezeWindow
from kimi_cli.soul.token_ledger import TaskTokenLedger
from kimi_cli.tools.skill import Params as SkillParams, SkillTool
from kimi_cli.tools.skill_load_cache import clear_skill_load_cache
from kimi_cli.utils.tokens import count_message_tokens, count_tokens


def _user(text: str) -> Message:
    return Message(role="user", content=[TextPart(text=text)])


def _assistant(text: str) -> Message:
    return Message(role="assistant", content=[TextPart(text=text)])


def _tool(text: str) -> Message:
    return Message(role="tool", content=[TextPart(text=text)], tool_call_id="call_1")


def _llm(provider: SimulatedChatProvider, *, max_context_size: int = 100_000) -> LLM:
    return LLM(
        chat_provider=provider,
        max_context_size=max_context_size,
        capabilities=set(),
    )


def _text_with_tokens(unit: str, target_tokens: int) -> str:
    """Return ``unit * n`` with the largest n whose token count <= target."""
    if target_tokens <= 0:
        return ""
    lo, hi = 0, max(1, target_tokens * 8)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(unit * mid) <= target_tokens:
            lo = mid
        else:
            hi = mid - 1
    return unit * lo


# ---------------------------------------------------------------------------
# D-01 — restored prune defaults & bounded pass
# ---------------------------------------------------------------------------


def test_default_prune_ratios_noop_below_trigger_and_bounded_above():
    lc = LoopControl()
    assert lc.prune_trigger_ratio == 0.70
    assert lc.prune_target_ratio == 0.55

    pruner = ContextPruner(
        enabled=True,
        trigger_ratio=lc.prune_trigger_ratio,
        target_ratio=lc.prune_target_ratio,
        stable_prefix_messages=0,
        recent_messages_protected=0,
        min_free_tokens=1,
        cooldown_steps=4,
        soft_prune_token_threshold=0,
    )
    # ~75k tokens total (15 x 20k-char tool messages ~ 5k tokens each).
    history = [
        _tool(("".join(chr(65 + (i * 7 + j) % 26) for j in range(20_000))))
        for i in range(15)
    ]
    total = count_message_tokens(history)
    window = 100_000

    below = pruner.prune(
        history,
        current_step=10,
        context_usage=0.65,
        max_context_size=window,
        model="simulated-model",
    )
    assert below.earliest_removed_index is None
    assert below.freed_tokens == 0
    assert list(below.messages) == history

    above = pruner.prune(
        history,
        current_step=20,
        context_usage=0.75,
        max_context_size=window,
        model="simulated-model",
    )
    assert above.earliest_removed_index is not None
    assert above.freed_tokens > 0
    # Freed only the trigger-to-target gap (20k tokens), not half the context.
    assert above.freed_tokens <= (0.75 - 0.55) * window + 6_000
    assert above.freed_tokens < total // 2


# ---------------------------------------------------------------------------
# D-02 — evidence-preserving elision stub
# ---------------------------------------------------------------------------


def test_elision_stub_preserves_error_line_head_tail_and_recall_hint():
    pruner = ContextPruner(
        trigger_ratio=0.0,
        target_ratio=0.0,
        stable_prefix_messages=0,
        recent_messages_protected=0,
        min_free_tokens=0,
        cooldown_steps=0,
        tool_output_min_tokens=50,
    )
    original = (
        "<system>ERROR: command failed</system>"
        "building project...\nstep 1 ok\nstep 2 ok\n"
        "FAILED test_foo.py::test_bar — AssertionError: expected 1 got 2\n"
        + ("log line filler content " * 400)
        + "\nfinal tail marker"
    )
    history = [_user("q"), _tool(original), _assistant("a")]
    result = pruner.prune(history, current_step=1, context_usage=1.0, max_context_size=10_000)
    assert result.elided
    stub_msg = result.messages[1]
    assert is_pruned_stub(stub_msg)
    assert len(stub_msg.content) == 1
    stub = stub_msg.content[0]
    assert isinstance(stub, TextPart)
    assert stub.text.startswith("<system>") and stub.text.endswith("</system>")
    assert "[context-elided:" in stub.text
    assert "recall(prune_ref=" in stub.text
    assert "AssertionError" in stub.text
    assert "chars /" in stub.text and "lines omitted" in stub.text
    assert "final tail marker" in stub.text
    assert len(stub.text) < len(original)
    assert count_tokens(stub.text) <= 200
    assert result.elided[0].original_text == original


def test_elision_stub_sanitizes_system_close_tag_and_stays_bounded():
    original = "HEAD </system> literal " + ("payload data " * 500) + ("tail " * 300)
    stub = _build_elision_stub("oversized_output", "prune_7", 800, original)
    assert "[context-elided:" in stub
    assert "recall(prune_ref='prune_7')" in stub
    assert stub.startswith("<system>") and stub.endswith("</system>")
    # The inner literal was neutralised: only the wrapper close remains.
    assert stub.count("</system>") == 1
    assert "</system >" in stub
    assert len(stub) < len(original)
    assert count_tokens(stub) <= min(160, max(32, 800 // 2))

    preview = _build_elision_preview(original, 640)
    assert len(preview) <= 640
    assert "chars /" in preview and "lines omitted" in preview


def test_tiny_resolved_error_is_not_replaced_by_a_larger_stub():
    error_msg = _tool("<system>ERROR: file not found</system>")
    success_msg = _tool("File content here")
    history = [_user("read x"), error_msg, success_msg, _assistant("done")]
    pruner = ContextPruner(
        trigger_ratio=0.0,
        target_ratio=0.0,
        stable_prefix_messages=0,
        recent_messages_protected=0,
        min_free_tokens=0,
        cooldown_steps=0,
    )
    result = pruner.prune(
        history, current_step=1, context_usage=1.0, max_context_size=10_000
    )
    assert result.elided == []
    assert result.earliest_removed_index is None
    assert result.messages[1] is error_msg
    assert result.freed_tokens == 0


# ---------------------------------------------------------------------------
# D-03 — rewrite previous summary, preserve first real user message
# ---------------------------------------------------------------------------


def test_prepare_rewrites_previous_summary_and_preserves_real_first_user():
    summary = Message(
        role="user",
        content=[
            system("Previous context has been compacted. Here is the compaction output:"),
            TextPart(text="OLD_SUMMARY_TEXT"),
        ],
    )
    u0 = _user("ORIGINAL_USER_REQUEST")
    a1 = _assistant("answer one")
    u2 = _user("question two")
    a3 = _assistant("answer three")
    u4 = _user("question four")
    a5 = _assistant("answer five")
    history = [summary, u0, a1, u2, a3, u4, a5]

    result = SimpleCompaction(max_preserved_messages=2).prepare(history)
    assert result.compact_message is not None
    assert result.to_preserve[0] is u0
    assert all(m is not summary for m in result.to_preserve)
    compact_text = result.compact_message.extract_text(" ")
    assert "OLD_SUMMARY_TEXT" in compact_text
    assert "answer one" in compact_text
    assert "question two" in compact_text
    assert "ORIGINAL_USER_REQUEST" not in compact_text


# ---------------------------------------------------------------------------
# D-04 — constraints > summary > todo priority
# ---------------------------------------------------------------------------


def _d04_messages(region_tokens: int) -> list[Message]:
    region_text = _text_with_tokens("REGIONDATA ", region_tokens)
    return [
        _user("first user message"),
        _assistant(region_text),
        _user("latest user"),
        _assistant("latest answer"),
    ]


def _find_summary_text(target_tokens: int) -> str:
    text = _text_with_tokens("SUMMARYBODY ", target_tokens)
    return text or "summary"


def _constraints_block(target_tokens: int) -> str:
    return "CONSTRAINT_KEEP_ME " + _text_with_tokens("RULE ", target_tokens)


async def test_compaction_keeps_constraints_and_trims_summary_and_drops_todo():
    messages = _d04_messages(region_tokens=1200)
    prepared = SimpleCompaction(max_preserved_messages=2).prepare(messages)
    assert prepared.compact_message is not None
    to_compact = [
        messages[i] for i in prepared.to_compact_indices
    ]
    shadowed = count_message_tokens(to_compact, model="simulated-model")
    assert shadowed > 0

    constraints = _constraints_block(120)
    constraint_tokens = count_tokens("\n\n" + constraints, model="simulated-model")
    # Summary + header + constraints reaches/exceeds the region, but summary
    # itself stays smaller, forcing summary truncation while keeping constraints.
    summary_text = _find_summary_text(max(32, shadowed - constraint_tokens - 5))
    provider = SimulatedChatProvider(
        [SimulatedReply.text_reply(summary_text)],
        model_name="simulated-model",
    )
    llm = _llm(provider)
    huge_todos = lambda: [  # type: ignore[assignment]
        SimpleNamespace(title="TODO-" + "T" * 200, status="pending") for _ in range(20)
    ]
    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages,
        llm,
        constraints_loader=lambda: constraints,
        todos_loader=huge_todos,
    )
    assert result.compaction_id, "compaction should commit with constraints kept"
    final_text = result.messages[0].extract_text(" ")
    assert "CONSTRAINT_KEEP_ME" in final_text
    assert "Summary truncated" in final_text
    assert "[Your active task list was preserved" not in final_text
    provider.assert_consumed()


async def test_compaction_discards_when_constraints_cannot_fit():
    messages = _d04_messages(region_tokens=1200)
    huge_constraints = _text_with_tokens("HUGE_CONSTRAINT ", 4000)
    provider = SimulatedChatProvider(
        [SimulatedReply.text_reply("short summary")],
        model_name="simulated-model",
    )
    llm = _llm(provider)
    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages,
        llm,
        constraints_loader=lambda: huge_constraints,
    )
    assert result.compaction_id == ""
    assert list(result.messages) == messages
    assert result.shadowed_tokens == 0
    provider.assert_consumed()


# ---------------------------------------------------------------------------
# D-05 — flatten serializer clipping + reasoning omission
# ---------------------------------------------------------------------------


def test_flatten_clips_tool_output_and_chunked_omits_reasoning():
    big = "HEAD_MARK " + ("tool output data " * 1500) + " TAIL_MARK"
    tool_msg = _tool(big)
    parts = _flatten_message_parts(
        tool_msg, 0, include_extras=False, max_tool_text_chars=2000
    )
    text = "".join(p.text for p in parts if isinstance(p, TextPart))
    assert "HEAD_MARK" in text and "TAIL_MARK" in text
    assert "chars /" in text and "lines omitted" in text
    tool_texts = [p.text for p in parts if isinstance(p, TextPart) and "HEAD_MARK" in p.text]
    assert tool_texts and len(tool_texts[0]) <= 2400

    call = ToolCall(id="c1", function=ToolCall.FunctionBody(name="bash", arguments="{}"))
    assistant = Message(
        role="assistant",
        content=[ThinkPart(think="SECRET_REASONING_TOKEN")],
        tool_calls=[call],
    )
    chunks = _build_chunk_message_parts(
        [assistant, tool_msg], max_content_tokens=100_000, model="simulated-model"
    )
    joined = "\n".join(
        p.text for chunk in chunks for p in chunk if isinstance(p, TextPart)
    )
    assert "SECRET_REASONING_TOKEN" not in joined
    assert "[Reasoning]" not in joined
    assert "[Tool call] bash" in joined
    assert "HEAD_MARK" in joined and "TAIL_MARK" in joined
    assert "chars /" in joined and "lines omitted" in joined


# ---------------------------------------------------------------------------
# D-08 — window notices stay visible without draining
# ---------------------------------------------------------------------------


def test_render_window_notices_is_non_draining_until_reset():
    window = PrefixFreezeWindow(enabled=True)
    window.get_frozen("prompt", [])
    window.record_skill_change("added: beta")
    first = window.render_window_notices()
    second = window.render_window_notices()
    assert first == second
    assert first is not None and "beta" in first
    assert "active until the next cache-window reset" in first
    assert window.has_pending_notices()
    drained = window.format_pending_notices()
    assert drained == first
    assert window.render_window_notices() is None
    window.record_skill_change("removed: alpha")
    assert window.render_window_notices() is not None
    window.reset(reason="test")
    assert window.render_window_notices() is None


# ---------------------------------------------------------------------------
# D-09 — runtime skill catalog refresh
# ---------------------------------------------------------------------------


def _skill(name: str, tmp_path: Path, body: str = "BODY") -> Skill:
    skill_dir = tmp_path / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(body, encoding="utf-8")
    return Skill(
        name=name,
        description=f"{name} description",
        dir=KaosPath.unsafe_from_local_path(skill_dir),
        skill_md_file=KaosPath.unsafe_from_local_path(skill_md),
        scope="project",
    )


def test_refresh_runtime_skill_catalog_updates_builtin_args(tmp_path):
    alpha = _skill("alpha", tmp_path)
    runtime = SimpleNamespace(
        config=SimpleNamespace(
            loop_control=SimpleNamespace(
                skill_catalog_max_tokens=1200,
                skill_catalog_max_ratio=0.02,
                skill_description_max_chars=120,
            )
        ),
        llm=SimpleNamespace(max_context_size=100_000),
        skills={"alpha": alpha},
        skill_usage_store=None,
        builtin_args=BuiltinSystemPromptArgs(
            KIMI_WORK_DIR=KaosPath.unsafe_from_local_path(tmp_path),
            KIMI_SKILLS="",
            KIMI_OS="Linux",
        ),
    )
    refresh_runtime_skill_catalog(runtime)
    assert "alpha" in runtime.builtin_args.KIMI_SKILLS
    assert "beta" not in runtime.builtin_args.KIMI_SKILLS

    beta = _skill("beta", tmp_path)
    runtime.skills["beta"] = beta
    refresh_runtime_skill_catalog(runtime)
    assert "beta" in runtime.builtin_args.KIMI_SKILLS
    catalog = render_skill_catalog_for_runtime(runtime)
    assert count_tokens(catalog) <= 1200 + 50


# ---------------------------------------------------------------------------
# D-10 — skill load dedup cache
# ---------------------------------------------------------------------------


async def test_skill_load_cache_dedups_repeat_and_force_and_clear(tmp_path):
    body = "ALPHA_BODY " * 50
    skill = _skill("alpha", tmp_path, body)
    usage_store = SkillUsageStore(tmp_path / "usage.json")
    session = SimpleNamespace(id="s1")
    runtime = SimpleNamespace(
        skills={"alpha": skill},
        skill_roots_loader=None,
        skill_usage_store=usage_store,
        llm=SimpleNamespace(max_context_size=128_000),
        session=session,
    )
    tool = SkillTool(runtime)  # type: ignore[arg-type]

    first = await tool(SkillParams(name="alpha"))
    assert isinstance(first, ToolOk)
    assert "ALPHA_BODY" in first.output

    second = await tool(SkillParams(name="alpha"))
    assert isinstance(second, ToolOk)
    assert len(second.output) < 400
    assert "already loaded" in second.output
    assert "ALPHA_BODY" not in second.output
    assert usage_store.score("alpha") > 0

    forced = await tool(SkillParams(name="alpha", force=True))
    assert isinstance(forced, ToolOk)
    assert "ALPHA_BODY" in forced.output

    # Modify the file (size + content change) -> cache key changes -> full body.
    new_body = "BETA_VERSION_BODY " * 40
    await skill.skill_md_file.write_text(new_body, encoding="utf-8")
    modified = await tool(SkillParams(name="alpha"))
    assert isinstance(modified, ToolOk)
    assert "BETA_VERSION_BODY" in modified.output

    # Cache clear (compaction/reset hook) -> full body again even unchanged.
    clear_skill_load_cache(session)
    after_clear = await tool(SkillParams(name="alpha"))
    assert isinstance(after_clear, ToolOk)
    assert "BETA_VERSION_BODY" in after_clear.output

    # A distinct runtime sharing the same Session (e.g. a subagent) has its
    # own context and must not inherit the parent's "already loaded" hit.
    other_runtime = SimpleNamespace(
        skills={"alpha": skill},
        skill_roots_loader=None,
        skill_usage_store=usage_store,
        llm=SimpleNamespace(max_context_size=128_000),
        session=session,
    )
    other_tool = SkillTool(other_runtime)  # type: ignore[arg-type]
    other_result = await other_tool(SkillParams(name="alpha"))
    assert isinstance(other_result, ToolOk)
    assert "BETA_VERSION_BODY" in other_result.output


def test_skill_load_cache_and_read_cache_use_persistent_fallback_for_slotted_session():
    from dataclasses import dataclass

    from kimi_cli.tools.file.read_cache import (
        ReadCacheEntry,
        clear_read_cache,
        get_read_cache,
    )
    from kimi_cli.tools.skill_load_cache import get_skill_load_cache

    @dataclass(slots=True)
    class _SlottedSession:
        id: str

    session = _SlottedSession("slotted")
    clear_skill_load_cache(session)
    clear_read_cache(session)
    skill_cache = get_skill_load_cache(session)
    assert skill_cache is not None
    assert get_skill_load_cache(session) is skill_cache
    skill_cache[(0, "root", "alpha", 1, 2)] = True
    assert (0, "root", "alpha", 1, 2) in get_skill_load_cache(session)
    clear_skill_load_cache(session)
    assert get_skill_load_cache(session) is skill_cache
    assert skill_cache == {}

    read_cache = get_read_cache(session)
    assert read_cache is not None
    assert get_read_cache(session) is read_cache
    read_cache.record(
        ReadCacheEntry(
            key=("k",),
            canonical_path="x",
            offset=0,
            limit=0,
            outline=False,
            symbol=None,
            mtime_ns=0,
            size=0,
            content_xxh64="0",
            turn=1,
            lines=1,
            bytes_count=1,
            tokens=1,
        )
    )
    assert get_read_cache(session) is read_cache
    clear_read_cache(session)
    assert get_read_cache(session) is read_cache
    assert read_cache.entries == {}


# ---------------------------------------------------------------------------
# D-12 — subagent semaphore covers prepare + execute
# ---------------------------------------------------------------------------


async def test_subagent_semaphore_bounds_actual_runs():
    from kimi_cli.tools.subagent import Agent as SubagentTool
    from kimi_cli.tools.subagent import SubAgentParams

    class _FakeSession:
        def __init__(self) -> None:
            self.id = "parent"
            self.work_dir = KaosPath(".")
            self.custom_config: dict = {}
            self.custom_data: dict = {}

    tool = SubagentTool(_FakeSession())
    active = 0
    peak = 0
    gate = asyncio.Event()
    eight_started = asyncio.Event()

    async def fake_prepare(params):
        return object()

    async def fake_execute(prepared):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active >= 8:
            eight_started.set()
        try:
            await gate.wait()
        finally:
            active -= 1
        return ToolOk(output="done", brief="done")

    tool._prepare_run = fake_prepare  # type: ignore[method-assign]
    tool._execute = fake_execute  # type: ignore[method-assign]

    async def one(i: int):
        return await tool(SubAgentParams(name=f"a{i}", prompt="x"))

    tasks = [asyncio.create_task(one(i)) for i in range(10)]
    try:
        # Deterministic barrier: 8 executions must be active before the gate
        # opens; no wall-clock sleep is used for correctness.
        await asyncio.wait_for(eight_started.wait(), timeout=5)
        for _ in range(10):
            await asyncio.sleep(0)
        assert peak == 8
        assert active == 8
        gate.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
        assert all(isinstance(r, ToolOk) for r in results)
        assert peak <= 8
    finally:
        gate.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


# ---------------------------------------------------------------------------
# D-13 — /btw uses frozen prefix + window notices
# ---------------------------------------------------------------------------


def test_btw_context_uses_frozen_prefix_and_window_notices():
    frozen_tool = Tool(name="frozen_tool", description="frozen", parameters={})
    live_tool = Tool(name="live_tool", description="live", parameters={})

    class _Freeze:
        enabled = True

        def get_frozen(self, live_prompt, live_tools):
            assert live_prompt == "LIVE_PROMPT"
            return "FROZEN_PROMPT", [frozen_tool]

        def render_window_notices(self):
            return "NOTICE_TEXT"

    class _Agent:
        def __init__(self):
            self.toolset = SimpleNamespace(sorted_tools=[live_tool])

        def get_system_prompt(self):
            return "LIVE_PROMPT"

    class _Soul:
        def __init__(self):
            self.context = SimpleNamespace(history=[_user("hi"), _assistant("hello")])
            self._agent = _Agent()
            self._prefix_freeze = _Freeze()

        def _build_live_system_prompt(self):
            return "LIVE_PROMPT"

    system_prompt, history, toolset = _build_btw_context(_Soul(), "why?")
    assert system_prompt == "FROZEN_PROMPT"
    assert [t.name for t in toolset.tools] == ["frozen_tool"]
    texts = [m.extract_text(" ") for m in history]
    assert any("NOTICE_TEXT" in t for t in texts)
    assert history[-1].extract_text(" ").endswith("why?")

    soul = _Soul()
    soul._loop_control = SimpleNamespace(prefix_change_notices_enabled=False)
    _, history, _ = _build_btw_context(soul, "why?")
    assert not any("NOTICE_TEXT" in m.extract_text(" ") for m in history)


# ---------------------------------------------------------------------------
# D-15 — weighted-token metric
# ---------------------------------------------------------------------------


def test_ledger_weighted_tokens_formula_and_by_kind():
    ledger = TaskTokenLedger(None, root_session_id="root")
    ledger.record_usage(
        SimpleNamespace(
            input_other=1000,
            input_cache_read=2000,
            input_cache_creation=500,
            output=100,
        ),
        call_kind="main",
    )
    ledger.record_usage(
        SimpleNamespace(
            input_other=10,
            input_cache_read=0,
            input_cache_creation=0,
            output=5,
        ),
        call_kind="btw",
    )
    totals = ledger.totals()
    assert totals.weighted_tokens == 2300.0 + (10.0 + 4.0 * 5.0)
    assert totals.weighted_tokens_by_kind["main"] == 2300.0
    assert totals.weighted_tokens_by_kind["btw"] == 30.0
    assert sum(totals.weighted_tokens_by_kind.values()) == totals.weighted_tokens
    data = totals.to_dict()
    assert "weighted_tokens" in data
    assert data["weighted_tokens_by_kind"]["main"] == 2300.0
    # Raw fields unchanged.
    assert totals.input_other == 1010
    assert totals.input_cache_read == 2000
    assert totals.output == 105
