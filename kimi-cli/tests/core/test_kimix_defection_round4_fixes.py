"""Regression tests for Round-4 KimiX benchmark defection fixes.

Covers the four root causes observed in ``bench_results/real3_kimix``:

1. ``shrink_messages_to_budget`` must elide large unencrypted ``ThinkPart``
   blocks before dropping ``history[0]`` (the original user task prompt or
   compaction summary) — preventing the T34/T39/T49 failure mode where a
   50K-token reasoning block forced post-compaction shrink to delete the task
   prompt and leave ``history[0].role == "assistant"``.
2. ``KimiSoul._compact_context_impl`` must apply sticky Layer-1 elisions before
   calling ``compaction.compact(...)`` so compaction aligns with the cached
   LLM prefix instead of replaying 294K unpruned tokens (T30 Req #118).
3. Worker soft pruning decouples thinking elision (``prune_soft_token_threshold=8_000``,
   ``prune_think_recent_protected=1``, ``prune_think_min_chars=1_200``) from
   destructive Pass-2 ``oversized_output`` elision
   (``prune_soft_oversized_token_threshold=64_000``,
   ``prune_tool_output_min_tokens=4_096``), preventing unique 2KB–15KB file
   reads from being wiped and re-read in loops (T30 120-request spiral).
4. Worker ``compaction_soft_token_threshold=120_000`` avoids premature
   compactions at 50K tokens on single-turn coding tasks while still bounding
   1M-context runs far below the 800K ratio ceiling.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from kosong.message import Message, ToolCall

from kimi_cli.config import LoopControl
from kimi_cli.llm import LLM
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.compaction import CompactionResult
from kimi_cli.soul.context import Context
from kimi_cli.soul.context_pruning import (
    _THINK_ELISION_MARKER,
    ContextPruner,
)
from kimi_cli.soul.context_shrink import shrink_messages_to_budget
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.utils.tokens import count_message_tokens
from kimi_cli.wire.types import TextPart, ThinkPart
from kimix.utils.config import (
    _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD,
    _WORKER_PRUNE_SOFT_OVERSIZED_TOKEN_THRESHOLD,
    _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD,
    _WORKER_PRUNE_THINK_MIN_CHARS,
    _WORKER_PRUNE_THINK_RECENT_PROTECTED,
    _WORKER_PRUNE_TOOL_OUTPUT_MIN_TOKENS,
    _apply_worker_cost_defaults,
)


def _user(text: str) -> Message:
    return Message(role="user", content=[TextPart(text=text)])


def _assistant_tool(think: str, call_id: str, name: str = "read", args: str = "{}") -> Message:
    parts = [ThinkPart(think=think)] if think else []
    return Message(
        role="assistant",
        content=parts,
        tool_calls=[
            ToolCall(
                id=call_id,
                function=ToolCall.FunctionBody(name=name, arguments=args),
            )
        ],
    )


def _tool(text: str, call_id: str) -> Message:
    return Message(role="tool", content=[TextPart(text=text)], tool_call_id=call_id)


def test_shrink_messages_to_budget_elides_huge_thinking_before_dropping_user_prompt() -> None:
    """Reproduces T34/T39/T49: a 55K-token ThinkPart must not cause history[0] drop."""
    user_prompt = _user("Original task specification: implement pipeline/domain.py and store.py.")
    huge_think = "Analyzing every edge case carefully. " * 6_000  # ~55K tokens
    asst = _assistant_tool(huge_think, "call_write_1", name="write", args='{"file_path": "a.py"}')
    tool_res = _tool("Created file successfully: a.py", "call_write_1")
    history = [user_prompt, asst, tool_res]

    assert count_message_tokens(history) > 40_000
    shrunk = shrink_messages_to_budget(history, token_budget=20_000)

    assert shrunk, "shrunk history must not be empty"
    assert shrunk[0].role == "user", "original user prompt must be preserved"
    assert "Original task specification" in shrunk[0].extract_text()
    assert len(shrunk) == 3, "assistant + tool pair should survive once ThinkPart is elided"
    assert count_message_tokens(shrunk) <= 20_000
    think_parts = [p for p in shrunk[1].content if isinstance(p, ThinkPart)]
    assert len(think_parts) == 1
    assert think_parts[0].think == "[thinking-elided: shrink]"


def test_worker_soft_prune_elides_old_thinking_early_but_keeps_unique_reads_under_64k() -> None:
    """Reproduces T30: unique 4KB source reads must stay intact while old ThinkParts elide."""
    lc = LoopControl(non_interactive=True)
    _apply_worker_cost_defaults(lc, {})

    assert lc.prune_soft_token_threshold == _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD == 8_000
    assert (
        lc.prune_soft_oversized_token_threshold
        == _WORKER_PRUNE_SOFT_OVERSIZED_TOKEN_THRESHOLD
        == 64_000
    )
    assert lc.prune_think_recent_protected == _WORKER_PRUNE_THINK_RECENT_PROTECTED == 1
    assert lc.prune_think_min_chars == _WORKER_PRUNE_THINK_MIN_CHARS == 1_200
    assert lc.prune_tool_output_min_tokens == _WORKER_PRUNE_TOOL_OUTPUT_MIN_TOKENS == 4_096
    assert lc.compaction_soft_token_threshold == _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD == 120_000

    pruner = ContextPruner(
        enabled=True,
        trigger_ratio=lc.prune_trigger_ratio,
        target_ratio=lc.prune_target_ratio,
        soft_prune_token_threshold=lc.prune_soft_token_threshold,
        soft_oversized_token_threshold=lc.prune_soft_oversized_token_threshold,
        stable_prefix_messages=lc.prune_stable_prefix_messages,
        recent_messages_protected=lc.prune_recent_messages_protected,
        think_recent_protected=lc.prune_think_recent_protected,
        think_min_chars=lc.prune_think_min_chars,
        tool_output_min_tokens=lc.prune_tool_output_min_tokens,
        cooldown_steps=lc.prune_cooldown_steps,
        elide_thinking=True,
    )

    # Build a 6-step single-turn session (~22K tokens total):
    # - Turn 1 has a big 16K-char ThinkPart + a unique 6K-char file read (~1.5K tokens).
    # - Turns 2..5 have small 500-char ThinkParts (< 1_200 min_chars) + unique reads.
    # - Turn 6 (latest) has a 12K-char ThinkPart that must stay verbatim (keep=1).
    history: list[Message] = [_user("Fix SCSS map formatting in src/language-css/printer-postcss.js.")]
    for step in range(1, 7):
        if step == 1:
            think = f"Deep initial analysis step {step}: " + ("reasoning detail " * 950)
        elif step == 6:
            think = f"Latest turn reasoning step {step}: " + ("active thought " * 800)
        else:
            think = f"Short thought step {step}: " + ("ok " * 120)  # < 1200 chars
        call_id = f"call_{step}"
        # Make each file genuinely distinct so near-duplicate dedup doesn't fire.
        file_content = (
            f"Read file src/module_{step}_impl.js, lines 1-120\n"
            + "\n".join(
                f"{ln}: export function handle_{step}_{ln}(arg_{step}) {{ return {step * 1000 + ln}; }}"
                for ln in range(1, 121)
            )
        )
        history.append(_assistant_tool(think, call_id, name="read", args=f'{{"file_path": "src/module_{step}_impl.js"}}'))
        history.append(_tool(file_content, call_id))

    total_tokens = count_message_tokens(history)
    assert 12_000 < total_tokens < 64_000

    res = pruner.prune(
        history,
        current_step=6,
        context_usage=total_tokens / 1_000_000,
        max_context_size=1_000_000,
        current_turn_index=0,
        min_cache_prefix_depth=1,
    )

    assert res.earliest_removed_index is not None
    assert res.freed_tokens >= 2_000
    # Step 1's bulky ThinkPart was elided.
    step1_think = next(p for p in res.messages[1].content if isinstance(p, ThinkPart))
    assert step1_think.think.startswith(_THINK_ELISION_MARKER)
    # Step 6's (latest) ThinkPart stays verbatim (think_recent_protected=1).
    step6_think = next(p for p in res.messages[-2].content if isinstance(p, ThinkPart))
    assert not step6_think.think.startswith(_THINK_ELISION_MARKER)
    # Steps 2..5's short ThinkParts (< 1200 chars) were NOT touched (avoiding cache churn).
    for msg_idx in (3, 5, 7, 9):
        tp = next(p for p in res.messages[msg_idx].content if isinstance(p, ThinkPart))
        assert not tp.think.startswith(_THINK_ELISION_MARKER)
    # Crucial: NONE of the unique 6KB file reads were elided as oversized_output!
    for msg in res.messages:
        if msg.role == "tool":
            assert "[context-elided: oversized_output" not in msg.extract_text()


def test_worker_soft_prune_still_elides_huge_outputs_above_64k_threshold() -> None:
    """When history still exceeds 64K tokens, >=4K-token stale dumps ARE elided."""
    pruner = ContextPruner(
        enabled=True,
        trigger_ratio=0.70,
        target_ratio=0.50,
        soft_prune_token_threshold=8_000,
        soft_oversized_token_threshold=64_000,
        stable_prefix_messages=1,
        recent_messages_protected=2,
        think_recent_protected=1,
        think_min_chars=1_200,
        tool_output_min_tokens=4_096,
        cooldown_steps=1,
        elide_thinking=True,
    )

    vocabs = [
        "alpha bravo charlie delta echo foxtrot golf hotel",
        "quartz basalt granite marble obsidian pumice slate",
        "mercury venus earth mars jupiter saturn uranus neptune",
        "violin cello trumpet oboe clarinet bassoon harp flute",
        "falcon eagle osprey kestrel heron pelican puffin wren",
    ]
    history: list[Message] = [_user("Analyze huge log dumps.")]
    for step in range(1, 6):
        call_id = f"dump_{step}"
        # Distinct commands + distinct vocabulary (~16K tokens each) so Pass 2 oversized_output triggers.
        words = vocabs[step - 1]
        huge_dump = "\n".join(
            f"rec{step}_{ln}: {words} #{step * 10000 + ln}"
            for ln in range(1, 1_100)
        )
        history.append(
            _assistant_tool(
                "check dump",
                call_id,
                name="read",
                args=f'{{"file_path": "logs/dump_{step}.log"}}',
            )
        )
        history.append(_tool(huge_dump, call_id))

    total_tokens = count_message_tokens(history)
    assert total_tokens > 64_000

    res = pruner.prune(
        history,
        current_step=5,
        context_usage=total_tokens / 1_000_000,
        max_context_size=1_000_000,
        current_turn_index=0,
        min_cache_prefix_depth=1,
    )
    assert res.earliest_removed_index is not None
    assert any(r.kind == "oversized_output" for r in res.elided)


@pytest.mark.asyncio
async def test_compaction_receives_sticky_pruned_history(
    runtime: Runtime, tmp_path: Path
) -> None:
    """Reproduces T30 Req #118: compaction must see sticky-pruned history, not raw bloat."""
    lc = runtime.config.loop_control
    lc.non_interactive = True
    _apply_worker_cost_defaults(lc, {})
    runtime.llm = LLM(
        chat_provider=runtime.llm.chat_provider,
        max_context_size=1_000_000,
        capabilities=set(),
    )
    agent = Agent(
        name="Sticky Compaction Test Agent",
        system_prompt="Test system prompt.",
        toolset=KimiToolset(),
        runtime=runtime,
    )
    context = Context(file_backend=tmp_path / "compact_sticky.jsonl")
    soul = KimiSoul(agent, context=context)

    await context.append_message(_user("Investigate formatting bug."))
    big_think = "Long old reasoning " * 1_500
    await context.append_message(
        [
            _assistant_tool(big_think, "c1", name="read", args='{"file_path": "a.js"}'),
            _tool("file a content " * 400, "c1"),
            _assistant_tool("Recent thought", "c2", name="pwsh", args='{"command": "echo ok"}'),
            _tool("ok", "c2"),
        ]
    )

    # First run Layer-1 pruning so sticky stub is recorded for big_think.
    prune_res = soul._pruner.prune(
        list(context.history),
        current_step=2,
        context_usage=0.02,
        max_context_size=1_000_000,
        current_turn_index=0,
        min_cache_prefix_depth=1,
    )
    assert prune_res.elided, "expected initial soft prune to record sticky thinking stub"

    seen_histories: list[list[Message]] = []

    class _CapturingCompaction:
        async def compact(
            self,
            messages: Any,
            llm: Any,
            *args: Any,
            **kwargs: Any,
        ) -> CompactionResult:
            seen_histories.append(list(messages))
            return CompactionResult(
                messages=[_user("Compacted summary.")],
                usage=None,
            )

    soul._compaction = _CapturingCompaction()  # type: ignore[assignment]
    from kimi_cli.soul import _current_wire
    from kimi_cli.wire import Wire

    wire = Wire()
    token = _current_wire.set(wire)
    try:
        await soul.compact_context()
    finally:
        _current_wire.reset(token)
        wire.shutdown()

    assert len(seen_histories) == 1
    compaction_input = seen_histories[0]
    first_asst_think = next(
        p for p in compaction_input[1].content if isinstance(p, ThinkPart)
    )
    assert first_asst_think.think.startswith(_THINK_ELISION_MARKER), (
        "compaction received unpruned raw ThinkPart instead of sticky-elided stub"
    )
