"""End-to-end verification with the deterministic SimulatedChatProvider.

Every test is offline, asserts the exact request count (shortest path) and calls
``provider.assert_consumed()`` so extra hidden LLM calls / extra read turns fail
loudly.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from kaos.path import KaosPath
from kosong.chat_provider import APIConnectionError, TokenUsage
from kosong.chat_provider.simulated import (
    SimulatedBackendError,
    SimulatedChatProvider,
    SimulatedReply,
)
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import CallableTool2, Tool, ToolOk, ToolReturnValue
from pydantic import BaseModel

from kimi_cli.llm import LLM
from kimi_cli.skill import (
    ScopedSkillsRoot,
    discover_skills_from_roots,
    normalize_skill_name,
)
from kimi_cli.skill.usage import SkillUsageStore
from kimi_cli.soul import kimisoul as kimisoul_module
from kimi_cli.soul.agent import Agent, Runtime, refresh_runtime_skill_catalog
from kimi_cli.soul.btw import execute_side_question
from kimi_cli.soul.compaction import SimpleCompaction
from kimi_cli.soul.context import Context
from kimi_cli.soul.context_pruning import ContextPruner
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.message import is_compaction_summary_message
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools.skill import SkillTool
from kimi_cli.tools.subagent import Agent as SubagentTool


# ---------------------------------------------------------------------------
# Simulated provider API
# ---------------------------------------------------------------------------


async def _collect_stream(stream: Any) -> list[Any]:
    return [part async for part in stream]


async def test_simulated_provider_records_validates_and_shares_state():
    echo = Tool(name="Echo", description="echo", parameters={})
    provider = SimulatedChatProvider(
        [
            SimulatedReply.tool_call("Echo", {"x": 1}, call_id="call-fixed"),
            SimulatedReply.text_reply("done"),
        ],
        model_name="sim-model",
    )
    history = [Message(role="user", content=[TextPart(text="hi")])]
    stream = await provider.generate("SYS", [echo], history)
    parts = await _collect_stream(stream)
    assert any(getattr(p, "type", "") == "function" for p in parts)
    assert stream.id == "sim-0"
    req = provider.requests[0]
    assert req.index == 0
    assert req.system_prompt == "SYS"
    assert req.tool_names == ("Echo",)
    assert req.last_user_text() == "hi"
    assert len(req.system_prompt_hash) > 0 and len(req.tools_hash) > 0
    assert req.input_tokens_estimate >= 0
    assert provider.remaining == 1
    with pytest.raises(SimulatedBackendError, match="not fully consumed"):
        provider.assert_consumed()
    second = await provider.generate("SYS", [echo], history)
    assert await _collect_stream(second)
    provider.assert_consumed()

    # Exhaustion fails loudly with request context, never StopIteration.
    with pytest.raises(SimulatedBackendError, match="unexpected request #2"):
        await provider.generate("SYS", [echo], history)

    # Unknown tool name is rejected before any tool executes.
    bad_tool_provider = SimulatedChatProvider([SimulatedReply.tool_call("Nope")])
    with pytest.raises(SimulatedBackendError, match="unexpected tool call"):
        await bad_tool_provider.generate("SYS", [echo], history)

    # Invalid JSON-string arguments are rejected.
    bad_args_provider = SimulatedChatProvider(
        [SimulatedReply.tool_call("Echo", "{not json")]
    )
    with pytest.raises(SimulatedBackendError, match="not valid JSON"):
        await bad_args_provider.generate("SYS", [echo], history)

    # Empty replies are an explicit error.
    empty_provider = SimulatedChatProvider([SimulatedReply()])
    with pytest.raises(SimulatedBackendError, match="at least"):
        await empty_provider.generate("SYS", [echo], history)

    # Error reply records the request then raises.
    err_provider = SimulatedChatProvider(
        [SimulatedReply.error_reply(APIConnectionError("blip"))]
    )
    with pytest.raises(APIConnectionError):
        await err_provider.generate("SYS", [echo], history)
    assert len(err_provider.requests) == 1


async def test_simulated_provider_clones_share_script_state():
    echo = Tool(name="Echo", description="echo", parameters={})
    history = [Message(role="user", content=[TextPart(text="hi")])]
    provider = SimulatedChatProvider(
        [
            SimulatedReply.error_reply(APIConnectionError("retry me")),
            SimulatedReply.text_reply("ok"),
        ]
    )
    clone = provider.with_generation_kwargs(max_tokens=5).with_thinking("high")
    assert clone.model_name == provider.model_name
    assert clone.thinking_effort == "high"
    with pytest.raises(APIConnectionError):
        await provider.generate("SYS", [echo], history)
    stream = await clone.generate("SYS", [echo], history)
    assert await _collect_stream(stream)
    assert len(provider.requests) == 2
    assert len(clone.requests) == 2  # shared recording state
    provider.assert_consumed()


# ---------------------------------------------------------------------------
# Helpers for KimiSoul scenarios
# ---------------------------------------------------------------------------


class _EmptyParams(BaseModel):
    pass


class _NamedTool(CallableTool2[_EmptyParams]):
    description: str = "No-op test tool"
    params: type[_EmptyParams] = _EmptyParams

    def __init__(self, name: str) -> None:
        super().__init__(name=name)

    async def __call__(self, params: _EmptyParams) -> ToolReturnValue:
        return ToolOk(output="ok", brief="ok")


def _build_soul(
    runtime: Runtime,
    tmp_path: Path,
    provider: SimulatedChatProvider,
    toolset: KimiToolset | None = None,
    *,
    max_context_size: int = 100_000,
    system_prompt: Any = "Base system instructions.",
) -> KimiSoul:
    llm = LLM(
        chat_provider=provider,
        max_context_size=max_context_size,
        capabilities=set(),
    )
    runtime.llm = llm
    if toolset is None:
        toolset = KimiToolset(runtime=runtime)
    else:
        toolset._runtime = runtime  # ensure budget reads the test LLM
    agent = Agent(
        name="Simulated Eff Test Agent",
        system_prompt=system_prompt,
        toolset=toolset,
        runtime=runtime,
    )
    ctx = Context(file_backend=tmp_path / "context.jsonl")
    return KimiSoul(agent, context=ctx)


# ---------------------------------------------------------------------------
# T-3 — oversized tool output preview, shortest path (no extra read)
# ---------------------------------------------------------------------------


class _EchoValueParams(BaseModel):
    value: str = ""


class _BigEchoTool(CallableTool2[_EchoValueParams]):
    name: str = "EchoBig"
    description: str = "Returns a large deterministic payload"
    params: type[_EchoValueParams] = _EchoValueParams

    async def __call__(self, params: _EchoValueParams) -> ToolReturnValue:
        payload = (
            "HEADMARK "
            + "".join(f"segment-{i:05d} " for i in range(5000))
            + " TAILMARK"
        )
        return ToolOk(output=payload, brief="echoed")


@pytest.mark.asyncio
async def test_t3_oversized_tool_output_preview_shortest_path(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    toolset = KimiToolset(runtime=runtime)
    toolset.add(_BigEchoTool())

    def _reply2(req):
        tool_text = "\n".join(req.tool_message_texts())
        assert "HEADMARK" in tool_text, tool_text[:500]
        assert "TAILMARK" in tool_text
        assert "chars /" in tool_text and "lines omitted" in tool_text
        assert "<system>ERROR:" not in tool_text
        return SimulatedReply.text_reply("done")

    provider = SimulatedChatProvider(
        [
            SimulatedReply.tool_call("EchoBig", {"value": "x"}),
            _reply2,
        ]
    )
    soul = _build_soul(
        runtime, tmp_path, provider, toolset, max_context_size=20_000
    )
    try:
        await soul._turn(Message(role="user", content="run the echo"))
        assert len(provider.requests) == 2
        provider.assert_consumed()
        # The second request's tool message is a single clean TextPart carrying
        # the head+tail preview plus the clean read/grep cut note.
        tool_texts = provider.requests[1].tool_message_texts()
        assert len(tool_texts) == 1
        assert "[Output truncated; full output saved to" in tool_texts[0]
        assert "Read that path with read (offset/limit)" in tool_texts[0]
        assert "<system>" not in tool_texts[0]
        assert "EchoBig" in str(tool_texts[0])
    finally:
        await soul.close()


# ---------------------------------------------------------------------------
# T-4 — sequential compaction rewrites the previous summary (one summary only)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t4_sequential_compactions_rewrite_summary_and_keep_first_user():
    def fill(tag: str) -> str:
        return f"{tag} " + ("filler text " * 400)

    u0_text = "ORIGINAL_USER_REQUEST"
    history = [
        Message(role="user", content=[TextPart(text=u0_text)]),
        Message(role="assistant", content=[TextPart(text=fill("A1"))]),
        Message(role="user", content=[TextPart(text=fill("U2"))]),
        Message(role="assistant", content=[TextPart(text=fill("A3"))]),
        Message(role="user", content=[TextPart(text=fill("U4"))]),
        Message(role="assistant", content=[TextPart(text=fill("A5"))]),
    ]
    provider = SimulatedChatProvider(
        [
            SimulatedReply.text_reply("S1 FIRST SUMMARY"),
            SimulatedReply.text_reply("S2 SECOND SUMMARY"),
            SimulatedReply.text_reply("S3 THIRD SUMMARY"),
        ],
        model_name="simulated-model",
    )
    llm = LLM(chat_provider=provider, max_context_size=100_000, capabilities=set())
    compactor = SimpleCompaction(max_preserved_messages=2)

    result = await compactor.compact(history, llm)
    assert result.compaction_id
    assert len(provider.requests) == 1
    assert any(is_compaction_summary_message(m) for m in result.messages)
    assert sum(is_compaction_summary_message(m) for m in result.messages) == 1
    assert u0_text in result.messages[1].extract_text(" ")

    # Append new turns then compact again: previous summary must be rewritten
    # (included in the compaction request), never stacked.
    history2 = [
        *result.messages,
        Message(role="user", content=[TextPart(text=fill("U6"))]),
        Message(role="assistant", content=[TextPart(text=fill("A7"))]),
    ]
    result2 = await compactor.compact(history2, llm)
    assert result2.compaction_id
    assert len(provider.requests) == 2
    assert "S1 FIRST SUMMARY" in provider.requests[1].last_user_text("\n")
    assert sum(is_compaction_summary_message(m) for m in result2.messages) == 1
    assert any(u0_text in m.extract_text(" ") for m in result2.messages)
    assert not any("S1 FIRST SUMMARY" in m.extract_text(" ") for m in result2.messages)

    history3 = [
        *result2.messages,
        Message(role="user", content=[TextPart(text=fill("U8"))]),
        Message(role="assistant", content=[TextPart(text=fill("A9"))]),
    ]
    result3 = await compactor.compact(history3, llm)
    assert result3.compaction_id
    assert len(provider.requests) == 3
    assert "S2 SECOND SUMMARY" in provider.requests[2].last_user_text("\n")
    assert sum(is_compaction_summary_message(m) for m in result3.messages) == 1
    assert any(u0_text in m.extract_text(" ") for m in result3.messages)
    provider.assert_consumed()


# ---------------------------------------------------------------------------
# T-6 — prefix-window notice survives retry / stays visible until reset
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t6_prefix_notice_survives_retry_and_clears_only_at_reset(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    monkeypatch.setattr(kimisoul_module, "_RETRY_WAIT", lambda _state: 0)
    toolset = KimiToolset(runtime=runtime)
    toolset.add(_NamedTool("InitialTool"))
    provider = SimulatedChatProvider(
        [
            SimulatedReply.text_reply("turn 1 ok"),
            SimulatedReply.error_reply(APIConnectionError("transient")),
            SimulatedReply.text_reply("turn 2 ok"),
            SimulatedReply.text_reply("turn 3 ok"),
            SimulatedReply.text_reply("turn 4 ok"),
        ]
    )
    soul = _build_soul(runtime, tmp_path, provider, toolset)
    try:
        await soul._turn(Message(role="user", content="turn 1"))
        assert len(provider.requests) == 1
        req0 = provider.requests[0]
        assert "InitialTool" in req0.tool_names
        assert "LateTool" not in req0.tool_names

        # Mid-window mutation: queues a trailing notice while the prefix freezes.
        toolset.add(_NamedTool("LateTool"))

        await soul._turn(Message(role="user", content="turn 2"))
        # Failed attempt + retry = requests #1 and #2.
        assert len(provider.requests) == 3
        for idx in (1, 2):
            req = provider.requests[idx]
            assert req.system_prompt_hash == req0.system_prompt_hash
            assert req.tools_hash == req0.tools_hash
            joined = "\n".join(m.extract_text(" ") for m in req.history)
            assert "LateTool" in joined
            assert "active until the next cache-window reset" in joined

        # A later turn still sees the window-scoped notice.
        await soul._turn(Message(role="user", content="turn 3"))
        assert len(provider.requests) == 4
        req3 = provider.requests[3]
        assert req3.system_prompt_hash == req0.system_prompt_hash
        assert "LateTool" in "\n".join(m.extract_text(" ") for m in req3.history)

        # Reset boundary: notice disappears and the new tool enters the prefix.
        soul.prefix_freeze.reset(reason="test")
        await soul._turn(Message(role="user", content="turn 4"))
        assert len(provider.requests) == 5
        req4 = provider.requests[4]
        assert "LateTool" in req4.tool_names
        assert req4.tools_hash != req0.tools_hash
        joined4 = "\n".join(m.extract_text(" ") for m in req4.history)
        assert "[Prefix-Window Update Notices" not in joined4
        provider.assert_consumed()
    finally:
        await soul.close()


# ---------------------------------------------------------------------------
# T-8 — subagent short report is inlined (no extra parent read)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t8_subagent_short_report_inline_shortest_path(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    utils = importlib.import_module("kimix.utils")
    MessageType = importlib.import_module("kimix.ui.printing").MessageType

    child = MagicMock()
    child.id = "child-sim"
    child._closed = False
    child.custom_config = {}
    child.custom_data = {}
    child.get_custom_config.return_value = {}
    child.close = AsyncMock()

    async def fake_create_session(**kwargs):
        return child

    async def fake_prompt_async(prompt_str, session, output_function=None, **kwargs):
        if output_function is not None:
            output_function("child says: all tests pass", MessageType.Text)

    async def fake_close_session(session):
        return None

    monkeypatch.setattr(utils, "_create_session_async", fake_create_session)
    monkeypatch.setattr(utils, "prompt_async", fake_prompt_async)
    monkeypatch.setattr(utils, "close_session_async", fake_close_session)

    toolset = KimiToolset(runtime=runtime)
    toolset.add(SubagentTool(runtime.session, runtime.config, runtime))

    def _reply2(req):
        joined = "\n".join(req.tool_message_texts())
        assert "child says: all tests pass" in joined, joined[:500]
        assert "Session ID: child-sim" in joined
        return SimulatedReply.text_reply("parent done")

    provider = SimulatedChatProvider(
        [
            SimulatedReply.tool_call(
                "subagent", {"name": "child-sim", "prompt": "run the checks"}
            ),
            _reply2,
        ]
    )
    soul = _build_soul(runtime, tmp_path, provider, toolset)
    try:
        await soul._turn(Message(role="user", content="delegate"))
        assert len(provider.requests) == 2
        provider.assert_consumed()
    finally:
        await soul.close()


# ---------------------------------------------------------------------------
# T-9 — /btw uses frozen prefix + records ledger usage (success + failure)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t9_btw_frozen_prefix_and_ledger_accounting(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    toolset = KimiToolset(runtime=runtime)
    toolset.add(_NamedTool("BeforeBtwTool"))
    provider = SimulatedChatProvider(
        [
            SimulatedReply.text_reply("main answer"),
            SimulatedReply.text_reply(
                "because",
                usage=TokenUsage(input_other=120, output=7),
            ),
            SimulatedReply.error_reply(APIConnectionError("btw down")),
        ]
    )
    soul = _build_soul(runtime, tmp_path, provider, toolset)
    try:
        await soul._turn(Message(role="user", content="hello"))
        assert len(provider.requests) == 1
        req0 = provider.requests[0]

        # Live toolset diverges mid-window; /btw must still replay the frozen prefix.
        toolset.add(_NamedTool("MidWindowTool"))

        answer, error = await execute_side_question(soul, "why?")
        assert error is None and answer == "because"
        assert len(provider.requests) == 2
        btw_req = provider.requests[1]
        assert btw_req.system_prompt == req0.system_prompt
        assert btw_req.tool_names == req0.tool_names
        btw_entries = soul._token_ledger.entries(call_kinds={"btw"})
        assert len(btw_entries) == 1
        assert btw_entries[0].input_other == 120
        assert btw_entries[0].output == 7
        assert btw_entries[0].success is True

        # Provider failure records a failed btw entry and returns the error.
        answer2, error2 = await execute_side_question(soul, "again?")
        assert answer2 is None and error2
        assert len(provider.requests) == 3
        btw_entries = soul._token_ledger.entries(call_kinds={"btw"})
        assert len(btw_entries) == 2
        assert btw_entries[-1].success is False
        assert btw_entries[-1].status == "failed"
        provider.assert_consumed()
    finally:
        await soul.close()


# ---------------------------------------------------------------------------
# T-1 — default pruning trigger leaves sub-70% tool evidence untouched
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t1_default_pruning_keeps_tool_evidence_below_trigger(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    payload = (
        "EVIDENCE_START "
        + ("unique evidence line for the test " * 200)
        + "EVIDENCE_END"
    )

    def _reply(req):
        tool_texts = req.tool_message_texts()
        assert len(tool_texts) == 1
        assert tool_texts[0] == payload
        return SimulatedReply.text_reply("done")

    provider = SimulatedChatProvider([_reply], model_name="simulated-model")
    toolset = KimiToolset(runtime=runtime)
    soul = _build_soul(
        runtime, tmp_path, provider, toolset, max_context_size=20_000
    )
    await soul.context.append_message(
        Message(role="user", content=[TextPart(text="old question")])
    )
    await soul.context.append_message(
        Message(
            role="assistant",
            content=[],
            tool_calls=[
                ToolCall(
                    id="call_evidence",
                    function=ToolCall.FunctionBody(name="Bash", arguments="{}"),
                )
            ],
        )
    )
    await soul.context.append_message(
        Message(
            role="tool",
            content=[TextPart(text=payload)],
            tool_call_id="call_evidence",
        )
    )
    await soul.context.append_message(
        Message(role="assistant", content=[TextPart(text="old answer")])
    )
    await soul.context.update_token_count(12_000)  # 60% < default 70% trigger
    try:
        await soul._turn(Message(role="user", content=[TextPart(text="continue")]))
        assert len(provider.requests) == 1
        provider.assert_consumed()
    finally:
        await soul.close()


# ---------------------------------------------------------------------------
# T-2 — elided failure stub preserves evidence in the next model request
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t2_elided_failure_stub_visible_without_recall_shortest_path(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    original = (
        "<system>ERROR: command failed</system>\n"
        "FAILED test_foo.py::test_bar — AssertionError: expected 1 got 2\n"
        + ("log line filler content " * 500)
        + "\ntail marker"
    )

    def _reply(req):
        tool_texts = req.tool_message_texts()
        assert len(tool_texts) == 1
        stub = tool_texts[0]
        assert "[context-elided:" in stub
        assert "recall(prune_ref=" in stub
        assert "AssertionError" in stub
        assert "tail marker" in stub
        assert "chars /" in stub and "lines omitted" in stub
        assert len(stub) < len(original)
        return SimulatedReply.text_reply("done")

    provider = SimulatedChatProvider([_reply], model_name="simulated-model")
    toolset = KimiToolset(runtime=runtime)
    soul = _build_soul(runtime, tmp_path, provider, toolset)
    soul._pruner = ContextPruner(
        trigger_ratio=0.0,
        target_ratio=0.0,
        stable_prefix_messages=0,
        recent_messages_protected=0,
        min_free_tokens=0,
        cooldown_steps=0,
        tool_output_min_tokens=50,
        max_fraction_per_pass=1.0,
    )
    await soul.context.append_message(
        Message(role="user", content=[TextPart(text="old question")])
    )
    await soul.context.append_message(
        Message(
            role="assistant",
            content=[],
            tool_calls=[
                ToolCall(
                    id="call_old",
                    function=ToolCall.FunctionBody(name="Bash", arguments="{}"),
                )
            ],
        )
    )
    await soul.context.append_message(
        Message(
            role="tool",
            content=[TextPart(text=original)],
            tool_call_id="call_old",
        )
    )
    await soul.context.append_message(
        Message(role="assistant", content=[TextPart(text="old answer")])
    )
    try:
        await soul._turn(Message(role="user", content=[TextPart(text="what failed?")]))
        assert len(provider.requests) == 1
        provider.assert_consumed()
    finally:
        await soul.close()


# ---------------------------------------------------------------------------
# T-7 — skill catalog refresh at reset + repeated load dedup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_t7_skill_catalog_refresh_and_repeat_load_dedup(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    root = tmp_path / "skills"
    alpha_dir = root / "alpha"
    alpha_dir.mkdir(parents=True)
    (alpha_dir / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: Alpha skill\n---\nALPHA_BODY "
        + ("body content " * 20),
        encoding="utf-8",
    )
    kaos_root = KaosPath.unsafe_from_local_path(root)

    async def loader():
        return [ScopedSkillsRoot(root=kaos_root, scope="project")]

    runtime.skill_roots_loader = loader
    usage_store = SkillUsageStore(tmp_path / "skill_usage.json")
    runtime.skill_usage_store = usage_store
    discovered = await discover_skills_from_roots(await loader())
    runtime.skills.clear()
    runtime.skills.update(
        {normalize_skill_name(s.name): s for s in discovered}
    )

    def _prompt(rt: Runtime, is_compacting: bool = False) -> str:
        return "Base system instructions.\n" + rt.builtin_args.KIMI_SKILLS

    toolset = KimiToolset(runtime=runtime)
    skill_tool = SkillTool(runtime)
    toolset.add(skill_tool)
    provider = SimulatedChatProvider(
        [
            SimulatedReply.tool_call("skill", {"name": "alpha"}),
            SimulatedReply.tool_call("skill", {"name": "alpha"}),
            SimulatedReply.text_reply("done"),
            SimulatedReply.text_reply("turn 2"),
            SimulatedReply.text_reply("turn 3"),
            SimulatedReply.text_reply("turn 4"),
        ],
        model_name="simulated-model",
    )
    soul = _build_soul(
        runtime,
        tmp_path,
        provider,
        toolset,
        system_prompt=_prompt,
    )
    refresh_runtime_skill_catalog(runtime)
    soul._agent.system_prompt_cached = None
    try:
        await soul._turn(Message(role="user", content=[TextPart(text="load alpha")]))
        assert len(provider.requests) == 3
        req0 = provider.requests[0]
        assert "alpha" in req0.system_prompt
        first_results = provider.requests[1].tool_message_texts()
        assert "ALPHA_BODY" in first_results[-1]
        both_results = provider.requests[2].tool_message_texts()
        assert len(both_results) == 2
        assert "ALPHA_BODY" in both_results[0]
        assert len(both_results[1]) < 400
        assert "already loaded" in both_results[1]
        assert "ALPHA_BODY" not in both_results[1]
        assert usage_store._records["alpha"].total_uses == 2

        # Add a new skill mid-window: catalog refresh is dirty + notice queued,
        # while the frozen prompt stays byte-identical for the rest of the window.
        beta_dir = root / "beta"
        beta_dir.mkdir()
        (beta_dir / "SKILL.md").write_text(
            "---\nname: beta\ndescription: Beta skill\n---\nBETA_BODY",
            encoding="utf-8",
        )
        await skill_tool._refresh_skills()
        assert soul._skill_catalog_dirty is True

        await soul._turn(Message(role="user", content=[TextPart(text="turn 2")]))
        assert len(provider.requests) == 4
        req3 = provider.requests[3]
        assert req3.system_prompt_hash == req0.system_prompt_hash
        assert "beta" not in req3.system_prompt
        assert "beta" in "\n".join(m.extract_text(" ") for m in req3.history)

        # Window reset picks up the refreshed catalog once, then stays stable.
        soul.prefix_freeze.reset(reason="test")
        await soul._turn(Message(role="user", content=[TextPart(text="turn 3")]))
        assert len(provider.requests) == 5
        req4 = provider.requests[4]
        assert "beta" in req4.system_prompt
        assert req4.system_prompt_hash != req0.system_prompt_hash
        await soul._turn(Message(role="user", content=[TextPart(text="turn 4")]))
        assert len(provider.requests) == 6
        assert provider.requests[5].system_prompt_hash == req4.system_prompt_hash
        provider.assert_consumed()
    finally:
        await soul.close()
