"""Regression tests for ContextPruner thinking elision, near-dup dedupe,
soft-token ceiling on 1M windows, and large-window cooldown (D-1, D-2, D-4).
"""

from __future__ import annotations

from typing import Any

import orjson
import pytest
from kosong.chat_provider.kimi import _convert_message as _kimi_convert_message
from kosong.contrib.chat_provider.openai_legacy import OpenAILegacy
from kosong.message import Message, ToolCall

from kimi_cli.soul.context_pruning import (
    _MIN_NEAR_DUP_CHARS,
    _MIN_THINK_ELISION_CHARS,
    _NEAR_DUP_RATIO_THRESHOLD,
    _THINK_ELISION_MARKER,
    ContextPruner,
    _is_near_duplicate_blob,
    _tier_b_candidates,
    is_pruned_stub,
)
from kimi_cli.utils.tokens import count_message_tokens
from kimi_cli.wire.types import TextPart, ThinkPart


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _user(text: str) -> Message:
    return Message(role="user", content=[TextPart(text=text)])


def _assistant_think(
    think: str,
    text: str = "",
    *,
    encrypted: str | None = None,
    tool_calls: list[ToolCall] | None = None,
) -> Message:
    parts: list[Any] = [ThinkPart(think=think, encrypted=encrypted)]
    if text:
        parts.append(TextPart(text=text))
    return Message(role="assistant", content=parts, tool_calls=tool_calls)


def _tool_call(name: str, args: dict[str, Any], call_id: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        function=ToolCall.FunctionBody(
            name=name, arguments=orjson.dumps(args).decode("utf-8")
        ),
    )


def _assistant_tool(name: str, args: dict[str, Any], call_id: str) -> Message:
    return Message(
        role="assistant",
        content=[],
        tool_calls=[_tool_call(name, args, call_id)],
    )


def _tool(text: str, tool_call_id: str) -> Message:
    return Message(role="tool", content=[TextPart(text=text)], tool_call_id=tool_call_id)


def _soft_pruner(**kw: Any) -> ContextPruner:
    defaults: dict[str, Any] = dict(
        trigger_ratio=0.70,
        target_ratio=0.55,
        stable_prefix_messages=2,
        recent_messages_protected=4,
        min_free_tokens=500,
        cooldown_steps=4,
        min_usage_growth=0.05,
        soft_prune_token_threshold=24_000,
    )
    defaults.update(kw)
    return ContextPruner(**defaults)


def _long_think(tag: str, chars: int = 4_000) -> str:
    unit = f"Reasoning block {tag}: analyze constraint propagation and verify invariants step by step. "
    reps = (chars // len(unit)) + 1
    return (unit * reps)[:chars]


# ---------------------------------------------------------------------------
# 1. Old ThinkPart elision (soft prune + full prune + wire serialization)
# ---------------------------------------------------------------------------


class TestThinkElision:
    def _build_soft_history(self) -> tuple[list[Message], dict[str, Any]]:
        long_old_1 = _long_think("old-1", 4_200)
        long_old_2 = _long_think("old-2", 4_000)
        encrypted_think = _long_think("encrypted", 4_500)
        short_think = "short chain of thought"
        pre_elided = f"{_THINK_ELISION_MARKER} prune_77, ~900 tokens]"
        recent_think = _long_think("recent", 3_800)

        tool_calls = [_tool_call("read", {"file_path": "src/a.py"}, "tc-old-1")]
        history: list[Message] = [
            _user("initial task"),  # 0: protected (stable prefix)
            _assistant_think("system prefix thought", "boot"),  # 1: protected
            _assistant_think(long_old_1, "Visible answer one", tool_calls=tool_calls),  # 2
            _tool("file body " * 30, "tc-old-1"),  # 3
            _assistant_think(encrypted_think, "Encrypted reply", encrypted="sig-abc"),  # 4
            _assistant_think(short_think, "Short think reply"),  # 5
            _assistant_think(pre_elided, "Already elided reply"),  # 6
            _user("another user turn with think"),  # 7
            Message(  # 8: non-assistant role with ThinkPart must never be touched
                role="user", content=[ThinkPart(think=_long_think("user-role", 3_000))]
            ),
        ]
        # Pad with enough old unprotected thinking tokens to exceed the 24k soft ceiling.
        extra_thinks: list[str] = []
        for k in range(20):
            t = _long_think(f"pad-{k}", 4_500)
            extra_thinks.append(t)
            history.append(_assistant_think(t, f"padding answer {k}"))
            history.append(_user(f"follow-up question {k}"))

        # Recent turns (last 4 user/assistant turns are protected).
        history.extend(
            [
                _user("recent user 1"),
                _assistant_think(recent_think, "recent answer 1"),
                _user("recent user 2"),
                _assistant_think(_long_think("recent-2", 3_000), "recent answer 2"),
            ]
        )
        meta = {
            "long_old_1": long_old_1,
            "long_old_2": long_old_2,
            "encrypted_think": encrypted_think,
            "short_think": short_think,
            "pre_elided": pre_elided,
            "recent_think": recent_think,
            "extra_thinks": extra_thinks,
            "user_role_think": history[8].content[0].think,  # type: ignore[union-attr]
            "first_assistant_think": history[1].content[0].think,  # type: ignore[union-attr]
        }
        return history, meta

    def test_soft_prune_elides_old_thinking_preserves_recent_encrypted_text_and_calls(self):
        history, meta = self._build_soft_history()
        pruner = _soft_pruner(min_cache_prefix_depth=0)

        soft_tokens = count_message_tokens(history)
        assert soft_tokens > 24_000, f"fixture must exceed soft ceiling, got {soft_tokens}"

        result = pruner.prune(
            history,
            current_step=0,
            context_usage=0.05,
            max_context_size=1_000_000,
        )

        assert result.earliest_removed_index is not None
        assert result.freed_tokens > 0
        assert len(result.messages) == len(history)

        # Old unprotected ThinkParts are replaced by short non-empty ThinkPart stubs.
        msg2 = result.messages[2]
        think_stubs = [p for p in msg2.content if isinstance(p, ThinkPart)]
        assert len(think_stubs) == 1
        assert think_stubs[0].think.startswith(_THINK_ELISION_MARKER)
        assert think_stubs[0].think != meta["long_old_1"]
        assert 0 < len(think_stubs[0].think) < _MIN_THINK_ELISION_CHARS
        # TextPart, tool_calls and other non-think parts stay verbatim.
        assert isinstance(msg2.content[1], TextPart)
        assert msg2.content[1].text == "Visible answer one"
        assert msg2.tool_calls == history[2].tool_calls
        assert [type(p) for p in msg2.content] == [type(p) for p in history[2].content]

        # Encrypted / signed ThinkPart is completely verbatim (object identity preserved).
        assert result.messages[4] is history[4]
        enc_part = result.messages[4].content[0]
        assert isinstance(enc_part, ThinkPart)
        assert enc_part.think == meta["encrypted_think"]
        assert enc_part.encrypted == "sig-abc"

        # Short ThinkPart (< 256 chars) stays verbatim.
        assert result.messages[5].content[0].think == meta["short_think"]  # type: ignore[union-attr]

        # Pre-elided ThinkPart is not re-elided and produces no new record for index 6.
        assert result.messages[6].content[0].think == meta["pre_elided"]  # type: ignore[union-attr]
        assert not any(r.index == 6 for r in result.elided)

        # Non-assistant role and protected head thinking stay verbatim.
        assert result.messages[8].content[0].think == meta["user_role_think"]  # type: ignore[union-attr]
        assert result.messages[1].content[0].think == meta["first_assistant_think"]  # type: ignore[union-attr]

        # Recent turns' thinking stays verbatim.
        assert result.messages[-3].content[0].think == meta["recent_think"]  # type: ignore[union-attr]
        assert result.messages[-1].content[0].think == _long_think("recent-2", 3_000)

        # Records carry original thinking text, role and refs.
        think_recs = [r for r in result.elided if r.kind == "elided_thinking"]
        assert think_recs
        assert all(r.role == "assistant" for r in think_recs)
        assert any(r.original_text == meta["long_old_1"] and r.index == 2 for r in think_recs)
        assert all(r.ref.startswith("prune_") for r in think_recs)
        assert not any(r.index == 4 for r in think_recs)

        # Caller's original history is never mutated.
        assert history[2].content[0].think == meta["long_old_1"]  # type: ignore[union-attr]

    def test_think_elision_never_touches_encrypted_sig_abc(self):
        encrypted = _long_think("signed", 4_000)
        history = [
            _assistant_think(encrypted, "signed reply", encrypted="sig-abc"),
            *[_user(f"u{k}") for k in range(10)],
        ]
        pruner = _soft_pruner(
            stable_prefix_messages=0,
            recent_messages_protected=0,
            soft_prune_token_threshold=500,
            min_free_tokens=1,
        )
        work, records, _freed, changes = pruner._elide_thinking_in_history(history, set())
        assert work[0] is history[0]
        assert work[0].content[0] == history[0].content[0]
        assert work[0].content[0].encrypted == "sig-abc"  # type: ignore[union-attr]
        assert records == []
        assert changes == set()

        # Even via full prune(), encrypted thinking survives untouched.
        result = pruner.prune(
            history, context_usage=0.05, max_context_size=1_000_000
        )
        assert result.messages[0].content[0].think == encrypted  # type: ignore[union-attr]
        assert result.messages[0].content[0].encrypted == "sig-abc"  # type: ignore[union-attr]

    def test_think_elision_idempotent_across_passes(self):
        history, _meta = self._build_soft_history()
        pruner = _soft_pruner(min_cache_prefix_depth=0)
        first = pruner.prune(history, current_step=0, context_usage=0.05, max_context_size=1_000_000)
        assert any(r.kind == "elided_thinking" for r in first.elided)

        # Direct helper re-run leaving only the previously-elided positions
        # unprotected is a pure no-op (stubs are never re-elided).
        already_elided_idx = {r.index for r in first.elided if r.kind == "elided_thinking"}
        unprotected_stubs = set(range(len(first.messages))) - already_elided_idx
        work, records, freed, changes = pruner._elide_thinking_in_history(
            first.messages, unprotected_stubs
        )
        assert records == [] and freed == 0 and changes == set()
        assert work == list(first.messages)

        # Full second soft pass (with a protected window covering all original
        # turns so only the already-elided stubs are candidates) is also a no-op.
        new_user_text = "Additional user context about constraints and requirements. " * 2_000
        second_input = list(first.messages) + [
            _user(new_user_text + str(k)) for k in range(3)
        ]
        assert count_message_tokens(second_input) > 24_000
        pruner.reset_cooldown()
        pruner._recent_messages_protected = 200
        second = pruner.prune(
            second_input, current_step=10, context_usage=0.03, max_context_size=1_000_000
        )
        assert not any(r.kind == "elided_thinking" for r in second.elided)
        assert second.earliest_removed_index is None
        for before, after in zip(second_input, second.messages):
            assert before == after

    def test_elide_thinking_false_leaves_all_thinking_untouched(self):
        history, meta = self._build_soft_history()
        pruner = _soft_pruner(elide_thinking=False, dedupe_near_duplicates=False, min_cache_prefix_depth=0)
        result = pruner.prune(history, current_step=0, context_usage=0.05, max_context_size=1_000_000)
        assert not any(r.kind == "elided_thinking" for r in result.elided)
        for m_orig, m_new in zip(history, result.messages):
            for p_orig, p_new in zip(m_orig.content, m_new.content):
                if isinstance(p_orig, ThinkPart):
                    assert isinstance(p_new, ThinkPart) and p_new.think == p_orig.think

    @pytest.mark.asyncio
    async def test_wire_serialization_reasoning_content_present_and_non_empty(self):
        long_old = _long_think("wire", 4_000)
        history = [
            _assistant_think(long_old, "visible text", tool_calls=None),
            *[_user(f"turn {k}") for k in range(12)],
        ]
        pruner = _soft_pruner(
            stable_prefix_messages=0,
            recent_messages_protected=2,
            soft_prune_token_threshold=1_000,
            min_free_tokens=10,
            min_cache_prefix_depth=0,
        )
        # Ensure soft_tokens exceeds threshold by making a couple more old think messages.
        history = [
            _assistant_think(_long_think(f"w{i}", 6_000), f"answer {i}") for i in range(6)
        ] + history[1:]
        result = pruner.prune(history, current_step=0, context_usage=0.05, max_context_size=1_000_000)
        elided_assistant = result.messages[0]
        assert any(
            isinstance(p, ThinkPart) and p.think.startswith(_THINK_ELISION_MARKER)
            for p in elided_assistant.content
        )

        # Moonshot / Kimi wire converter keeps non-empty reasoning_content.
        kimi_wire = _kimi_convert_message(elided_assistant)
        assert "reasoning_content" in kimi_wire
        reasoning = kimi_wire["reasoning_content"]
        assert isinstance(reasoning, str) and reasoning.strip()
        assert reasoning.startswith(_THINK_ELISION_MARKER)
        # Visible content survives on wire as well.
        assert "answer 0" in str(kimi_wire.get("content", ""))

        # OpenAI legacy wire converter (DeepSeek/Kimi reasoning_key style).
        provider = OpenAILegacy(
            model="deepseek-chat",
            api_key="sk-test",
            base_url="http://localhost",
            reasoning_key="reasoning_content",
        )
        try:
            oai_wire = provider._convert_message(elided_assistant)
        finally:
            await provider.aclose()
        assert "reasoning_content" in oai_wire
        oai_reasoning = oai_wire["reasoning_content"]
        assert isinstance(oai_reasoning, str) and oai_reasoning.strip()
        assert oai_reasoning.startswith(_THINK_ELISION_MARKER)

    def test_full_prune_elides_thinking_before_substantive_tool_outputs(self):
        think_a = _long_think("full-a", 30_000)
        think_b = _long_think("full-b", 30_000)
        big_tool = "important tool payload details " * 2_000  # ~62KB, ~15k tokens
        history = [
            _user("start"),
            _assistant_think(think_a, "a1"),
            _assistant_tool("pwsh", {"command": "job-x"}, "tc-full"),
            _tool(big_tool, "tc-full"),
            _assistant_think(think_b, "a2"),
            *[_user(f"tail user {k}") for k in range(8)],
        ]
        pruner = ContextPruner(
            trigger_ratio=0.45,
            target_ratio=0.40,
            stable_prefix_messages=0,
            recent_messages_protected=4,
            min_free_tokens=100,
            cooldown_steps=0,
            min_usage_growth=0.0,
            soft_prune_token_threshold=24_000,  # non-zero, but context_usage >= trigger_ratio
            ephemeral_enabled=False,
            tool_output_min_tokens=512,
        )
        current_tokens = count_message_tokens(history)
        # window chosen so context_usage=0.5 exceeds trigger=0.45 and target=0.40*window
        # leaves a budget (~20% of current tokens) smaller than thinking savings.
        window = int(current_tokens / 0.5)
        result = pruner.prune(history, current_step=0, context_usage=0.5, max_context_size=window)
        assert any(r.kind == "elided_thinking" for r in result.elided)
        assert result.messages[1].content[0].think.startswith(_THINK_ELISION_MARKER)  # type: ignore[union-attr]
        # Thinking elision alone satisfied the budget: substantive tool output untouched.
        assert result.messages[3].content[0].text == big_tool  # type: ignore[union-attr]
        assert not any(r.kind == "oversized_output" for r in result.elided)

    def test_estimate_after_prune_preserves_token_hysteresis_and_writes_no_dump(self, tmp_path):
        history, _ = self._build_soft_history()
        pruner = _soft_pruner(min_cache_prefix_depth=0, elision_dump_dir=tmp_path)
        est = pruner.estimate_after_prune(
            history, current_step=3, context_usage=0.05, max_context_size=1_000_000
        )
        assert est < count_message_tokens(history)
        assert pruner._last_prune_step == -1
        assert pruner._last_prune_tokens == 0
        assert pruner._ref_counter == 0
        assert list(tmp_path.iterdir()) == []  # dry run wrote no dump files

        result = pruner.prune(history, current_step=3, context_usage=0.05, max_context_size=1_000_000)
        assert count_message_tokens(result.messages) == est
        assert pruner._last_prune_tokens == count_message_tokens(history)
        assert len(list(tmp_path.glob("elided_*.txt"))) >= 1


# ---------------------------------------------------------------------------
# 2. Near-duplicate large tool blob detection
# ---------------------------------------------------------------------------


def _similar_logs(seed_shift: int = 0) -> str:
    lines = [
        f"INFO worker-{(k + seed_shift) % 8} stage={k % 5} processed batch {k:04d} status=ok items={k * 13 % 97}"
        for k in range(120)
    ]
    return "\n".join(lines)


def _near_dup_history(text_a: str, text_b: str) -> list[Message]:
    # Use pwsh with different commands so neither superseded-read nor
    # superseded-test-output fires; isolates near-duplicate detection.
    # Indices 3 and 5 are the tool outputs; with stable_prefix=2 and
    # recent_messages_protected=4 both are outside the protected set.
    return [
        _user("run jobs preamble 1"),  # 0
        _user("run jobs preamble 2"),  # 1
        _assistant_tool("pwsh", {"command": "run_job_alpha"}, "tc-a"),  # 2
        _tool(text_a, "tc-a"),  # 3
        _assistant_tool("pwsh", {"command": "run_job_beta"}, "tc-b"),  # 4
        _tool(text_b, "tc-b"),  # 5
        _user("tail question 1"),  # 6
        _user("tail question 2"),  # 7
        _user("tail question 3"),  # 8
        _user("tail question 4"),  # 9
    ]


class TestNearDuplicateBlobs:
    def test_near_duplicate_elided_when_enabled_and_kept_when_disabled(self):
        text_a = _similar_logs(0)
        # Modify a handful of lines in the middle -> ~97% similar.
        lines = text_a.splitlines()
        for k in range(20, 25):
            lines[k] = f"WARN worker-9 stage=2 processed batch {k:04d} status=retry items=0"
        text_b = "\n".join(lines)
        assert len(text_a) >= _MIN_NEAR_DUP_CHARS

        history = _near_dup_history(text_a, text_b)
        assert _is_near_duplicate_blob(history, 3)[0] is True
        assert _is_near_duplicate_blob(history, 3)[1] == "near_duplicate"
        assert count_message_tokens(history) > 1_500

        pruner_on = _soft_pruner(
            soft_prune_token_threshold=1_500,
            min_free_tokens=50,
            min_cache_prefix_depth=0,
            tool_output_min_tokens=100_000,  # keep oversized pass out of the way
        )
        result_on = pruner_on.prune(history, current_step=0, context_usage=0.05, max_context_size=1_000_000)
        dup_recs = [r for r in result_on.elided if r.kind == "near_duplicate"]
        assert len(dup_recs) == 1 and dup_recs[0].index == 3
        assert is_pruned_stub(result_on.messages[3])
        assert result_on.messages[5].content[0].text == text_b  # later copy kept verbatim

        # Direct _tier_b_candidates honors the flag.
        cands_on = _tier_b_candidates(history, set(), dedupe_near_duplicates=True)
        cands_off = _tier_b_candidates(history, set(), dedupe_near_duplicates=False)
        assert any(k == "near_duplicate" and i == 3 for i, _, k in cands_on)
        assert not any(k == "near_duplicate" for _i, _s, k in cands_off)

        pruner_off = _soft_pruner(
            dedupe_near_duplicates=False,
            soft_prune_token_threshold=1_500,
            min_free_tokens=50,
            min_cache_prefix_depth=0,
            tool_output_min_tokens=100_000,
        )
        result_off = pruner_off.prune(history, current_step=0, context_usage=0.05, max_context_size=1_000_000)
        assert not any(r.kind == "near_duplicate" for r in result_off.elided)
        assert result_off.messages[3].content[0].text == text_a
        assert result_off.messages[5].content[0].text == text_b

    def test_distinct_files_same_header_different_tail_not_falsely_elided(self):
        shared_header = "# Shared license header and generated boilerplate imports line\n" * 85
        assert len(shared_header) > 4096
        body_a = "".join(f"def alpha_unique_func_{i}(): return 'alpha-payload-{i*37}'\n" for i in range(80))
        body_b = "".join(f"class BetaCompletelyOtherThing{i}: VALUE = {i*i + 991}\n" for i in range(80))
        text_a = shared_header + body_a
        text_b = shared_header + body_b
        # Pad shorter so length prefilter passes (0.7..1.43) while tails differ.
        if len(text_b) < len(text_a):
            text_b += "Z" * (len(text_a) - len(text_b))
        else:
            text_a += "Z" * (len(text_b) - len(text_a))

        from rapidfuzz import fuzz

        assert fuzz.ratio(text_a[:4096], text_b[:4096]) >= _NEAR_DUP_RATIO_THRESHOLD
        assert fuzz.ratio(text_a[-1024:], text_b[-1024:]) < 80.0

        history = _near_dup_history(text_a, text_b)
        assert _is_near_duplicate_blob(history, 3) == (False, "", 0)
        assert count_message_tokens(history) > 1_500

        pruner = _soft_pruner(
            soft_prune_token_threshold=1_500,
            min_free_tokens=50,
            min_cache_prefix_depth=0,
            tool_output_min_tokens=100_000,
        )
        result = pruner.prune(history, current_step=0, context_usage=0.05, max_context_size=1_000_000)
        assert not any(r.kind == "near_duplicate" for r in result.elided)
        assert result.messages[3].content[0].text == text_a

    def test_error_tool_output_does_not_supersede_valid_output(self):
        valid = _similar_logs(3)
        # Error text containing nearly the same body would otherwise have >85 ratio.
        error_text = f"<system>ERROR: command failed with exit code 1</system>\n{valid[:4500]}"
        history = _near_dup_history(valid, error_text)

        assert _is_near_duplicate_blob(history, 3) == (False, "", 0)
        assert count_message_tokens(history) > 1_500

        pruner = _soft_pruner(
            soft_prune_token_threshold=1_500,
            min_free_tokens=50,
            min_cache_prefix_depth=0,
            tool_output_min_tokens=100_000,
        )
        result = pruner.prune(history, current_step=0, context_usage=0.05, max_context_size=1_000_000)
        assert not any(r.kind == "near_duplicate" for r in result.elided)
        assert result.messages[3].content[0].text == valid

    def test_small_and_already_pruned_blobs_skipped(self):
        small_a = "x" * (_MIN_NEAR_DUP_CHARS - 1)
        small_b = "x" * (_MIN_NEAR_DUP_CHARS - 1)
        history = [_tool(small_a, "c1"), _tool(small_b, "c2")]
        assert _is_near_duplicate_blob(history, 0) == (False, "", 0)
        assert _is_near_duplicate_blob([_user(small_a * 2)], 0) == (False, "", 0)


# ---------------------------------------------------------------------------
# 3. Soft-prune oversized tool outputs + Tier C integration
# ---------------------------------------------------------------------------


class TestSoftCeilingOversizedAndTierC:
    def test_oversized_stale_tool_elided_in_soft_mode(self):
        big = "Detailed batch processing telemetry output with latency metrics and spans. " * 500
        history = [
            _user("start"),
            _assistant_tool("pwsh", {"command": "big_job_one"}, "tc-big"),
            _tool(big, "tc-big"),
            _assistant_tool("pwsh", {"command": "other_job"}, "tc-other"),
            _tool("ok done", "tc-other"),
            _user("tail 1"),
            _user("tail 2"),
            _user("tail 3"),
            _user("tail 4"),
        ]
        pruner = _soft_pruner(
            soft_prune_token_threshold=3_000,
            stable_prefix_messages=1,
            recent_messages_protected=4,
            min_free_tokens=100,
            min_cache_prefix_depth=0,
            tool_output_min_tokens=512,
        )
        assert count_message_tokens(history) > 3_000
        result = pruner.prune(history, current_step=0, context_usage=0.04, max_context_size=1_000_000)
        assert result.earliest_removed_index == 2
        assert any(r.kind == "oversized_output" and r.index == 2 for r in result.elided)
        assert is_pruned_stub(result.messages[2])
        # Small non-oversized tool output untouched.
        assert result.messages[4].content[0].text == "ok done"
        # Protected tail untouched.
        assert result.messages[-1].content[0].text == "tail 4"

    def test_soft_prune_integrates_tier_c_micro_compress(self):
        prefix = "D:\\kimi-agent\\src\\kimix\\tools\\file\\"
        grep_text = "\n".join(f"{prefix}mod{i}.py:10:match line {i}" for i in range(40))
        big = "Oversized stale diagnostic dump line with tokens and details. " * 600
        history = [
            _user("start"),
            _assistant_tool("pwsh", {"command": "dump_job"}, "tc-dump"),
            _tool(big, "tc-dump"),  # index 2: oversized -> Tier B stub
            _assistant_tool("pwsh", {"command": "grep_job"}, "tc-grep"),
            _tool(grep_text, "tc-grep"),  # index 4: small enough to keep, compressible by Tier C
            _user("tail 1"),
            _user("tail 2"),
            _user("tail 3"),
            _user("tail 4"),
        ]
        pruner = _soft_pruner(
            soft_prune_token_threshold=4_000,
            stable_prefix_messages=1,
            recent_messages_protected=4,
            min_free_tokens=100,
            min_cache_prefix_depth=0,
            tool_output_min_tokens=1_000,  # grep_text is < 1000 tokens, big is > 1000 tokens
            micro_compress_enabled=True,
            elide_thinking=False,
            dedupe_near_duplicates=False,
        )
        assert len(grep_text) // 4 < 1_000
        assert count_message_tokens(history) > 4_000

        result = pruner.prune(history, current_step=0, context_usage=0.02, max_context_size=1_000_000)
        assert result.earliest_removed_index == 2
        assert any(r.kind == "oversized_output" and r.index == 2 for r in result.elided)
        assert is_pruned_stub(result.messages[2])
        assert result.messages[2].tool_call_id == "tc-dump"

        # Tier C compressed the grep output in place and emitted a micro_compress record.
        new_grep = result.messages[4].content[0]
        assert isinstance(new_grep, TextPart)
        assert "[prefix:" in new_grep.text
        assert len(new_grep.text) < len(grep_text)
        assert result.messages[4].tool_call_id == "tc-grep"
        assert any(r.kind == "micro_compress" and r.index == 4 for r in result.elided)

        # Protected tail untouched and caller's list unmutated.
        assert result.messages[-1].content[0].text == "tail 4"
        assert history[4].content[0].text == grep_text  # type: ignore[union-attr]

    def test_soft_pass_respects_min_free_tokens_and_does_not_poison_cooldown(self):
        history, _ = TestThinkElision()._build_soft_history()
        pruner = _soft_pruner(min_free_tokens=10_000_000, min_cache_prefix_depth=0)
        result = pruner.prune(history, current_step=0, context_usage=0.05, max_context_size=1_000_000)
        assert result.elided == []
        assert result.earliest_removed_index is None
        assert result.messages == list(history)
        assert pruner._last_prune_step == -1
        assert pruner._last_prune_tokens == 0


# ---------------------------------------------------------------------------
# 4. Large-window cooldown fix
# ---------------------------------------------------------------------------


class TestLargeWindowCooldown:
    def _base_history(self) -> list[Message]:
        history: list[Message] = [_user("start task")]
        # 14 assistant turns with long thinking (~30K+ tokens total thinking).
        for k in range(14):
            history.append(_assistant_think(_long_think(f"cd-{k}", 8_000), f"step {k} output"))
            history.append(_user(f"next instruction {k}"))
        return history

    def test_step4_with_3k_new_tokens_prunes_again_on_1m_window(self):
        h0 = self._base_history()
        base_tokens = count_message_tokens(h0)
        assert base_tokens > 24_000

        pruner = _soft_pruner(
            stable_prefix_messages=1,
            recent_messages_protected=4,
            min_free_tokens=500,
            cooldown_steps=4,
            min_usage_growth=0.05,
            min_cache_prefix_depth=0,
        )

        first = pruner.prune(h0, current_step=0, context_usage=0.03, max_context_size=1_000_000)
        assert first.earliest_removed_index is not None and first.elided
        assert pruner._last_prune_step == 0
        assert pruner._last_prune_tokens == base_tokens

        # Step cooldown itself still blocks steps 1..3 even with +3,000 tokens.
        extra = [
            _user("extra context " + ("new context detail " * 700)),
        ]
        assert count_message_tokens(extra) >= 2_800
        blocked_step = pruner.prune(
            h0 + extra, current_step=2, context_usage=0.033, max_context_size=1_000_000
        )
        assert not blocked_step.elided

        # At step 4 the step cooldown elapsed, but same-token history is still
        # blocked because token growth (0) < min_token_growth (>= min_free_tokens).
        same_at_4 = pruner.prune(h0, current_step=4, context_usage=0.03, max_context_size=1_000_000)
        assert not same_at_4.elided

        # A tiny token bump below min_token_growth (max(min_free_tokens=500, 1200)=1200)
        # is also still blocked at step 4.
        tiny_tokens = 800
        assert pruner._in_cooldown(4, 0.031, current_tokens=base_tokens + tiny_tokens) is True

        # At step 4 with +3,000 new tokens, percentage growth is only 0.003 (<< 0.05),
        # yet token growth exceeds min_token_growth -> pruning IS allowed again!
        h4 = h0 + extra
        grown_tokens = count_message_tokens(h4)
        assert grown_tokens - base_tokens >= 2_800
        assert not pruner._in_cooldown(4, 0.033, current_tokens=grown_tokens)

        second = pruner.prune(h4, current_step=4, context_usage=0.033, max_context_size=1_000_000)
        assert second.earliest_removed_index is not None
        assert second.elided
        assert pruner._last_prune_step == 4
        assert pruner._last_prune_tokens == grown_tokens

    def test_cooldown_backward_compatible_two_positional_args_and_reset(self):
        pruner = ContextPruner(
            trigger_ratio=0.7,
            cooldown_steps=2,
            min_usage_growth=0.05,
            soft_prune_token_threshold=24_000,
        )
        pruner._last_prune_step = 10
        pruner._last_prune_usage = 0.80
        pruner._last_prune_tokens = 50_000

        # Two positional args (no current_tokens) use the legacy percentage path.
        assert pruner._in_cooldown(11, 0.99) is True  # within step cooldown
        assert pruner._in_cooldown(12, 0.82) is True  # growth 0.02 < 0.05
        assert pruner._in_cooldown(12, 0.86) is False  # growth 0.06 >= 0.05

        pruner.reset_cooldown()
        assert pruner._last_prune_step == -1
        assert pruner._last_prune_usage == 0.0
        assert pruner._last_prune_tokens == 0
        assert pruner._in_cooldown(12, 0.80) is False

    def test_full_prune_path_keeps_percentage_growth_cooldown(self):
        pruner = ContextPruner(
            trigger_ratio=0.7,
            target_ratio=0.5,
            cooldown_steps=1,
            min_usage_growth=0.05,
            min_free_tokens=10,
        )
        pruner._last_prune_step = 10
        pruner._last_prune_usage = 0.80
        pruner._last_prune_tokens = 800_000
        # context_usage >= trigger_ratio -> percentage path even with soft threshold > 0.
        assert pruner._in_cooldown(12, 0.82, current_tokens=820_000) is True
        assert pruner._in_cooldown(12, 0.90, current_tokens=900_000) is False


# ---------------------------------------------------------------------------
# 5. prune_with_policy remove_reasoning wiring
# ---------------------------------------------------------------------------


class TestPruneWithPolicyReasoning:
    def _history(self) -> tuple[list[Message], str, str]:
        old_think = _long_think("policy-old", 5_000)
        recent_think = _long_think("policy-recent", 3_000)
        history = [
            _assistant_think(old_think, "old visible answer"),
            *[_user(f"user turn {k}") for k in range(8)],
            _assistant_think(recent_think, "recent answer"),
        ]
        return history, old_think, recent_think

    def test_remove_reasoning_false_preserves_true_elides(self):
        history, old_think, recent_think = self._history()
        pruner = ContextPruner(
            trigger_ratio=0.7,
            target_ratio=0.5,
            stable_prefix_messages=0,
            min_free_tokens=2_000,
            cooldown_steps=4,
            tool_output_min_tokens=50,
        )

        kept = pruner.prune_with_policy(
            history,
            remove_reasoning=False,
            remove_tool_results=False,
            keep_recent_turns=1,
            max_context_size=128_000,
        )
        assert kept.messages[0].content[0].think == old_think  # type: ignore[union-attr]
        assert not any(isinstance(p, ThinkPart) and p.think.startswith(_THINK_ELISION_MARKER) for p in kept.messages[0].content)
        assert kept.messages[-1].content[0].think == recent_think  # type: ignore[union-attr]
        assert not any(r.kind == "elided_thinking" for r in kept.elided)

        removed = pruner.prune_with_policy(
            history,
            remove_reasoning=True,
            remove_tool_results=False,
            keep_recent_turns=1,
            max_context_size=128_000,
        )
        first_part = removed.messages[0].content[0]
        assert isinstance(first_part, ThinkPart)
        assert first_part.think.startswith(_THINK_ELISION_MARKER)
        assert first_part.think != old_think
        # TextPart on the same assistant message is preserved.
        assert isinstance(removed.messages[0].content[1], TextPart)
        assert removed.messages[0].content[1].text == "old visible answer"
        assert any(r.kind == "elided_thinking" for r in removed.elided)
        # Recent thinking inside keep_recent_turns is preserved.
        assert removed.messages[-1].content[0].think == recent_think  # type: ignore[union-attr]

    def test_remove_reasoning_false_keeps_thinking_while_eliding_tools(self):
        old_think = _long_think("mixed", 4_000)
        big_tool = "tool result payload with details " * 200
        history = [
            _assistant_think(old_think, "answer"),
            _tool(big_tool, "tc-policy-tool"),
            _user("recent user"),
        ]
        pruner = ContextPruner(
            trigger_ratio=0.7,
            target_ratio=0.0,
            stable_prefix_messages=0,
            min_free_tokens=0,
            cooldown_steps=0,
            ephemeral_enabled=False,
            tool_output_min_tokens=50,
            max_fraction_per_pass=1.0,
        )
        result = pruner.prune_with_policy(
            history,
            remove_reasoning=False,
            remove_tool_results=True,
            keep_recent_turns=1,
            target_token_count=1,
        )
        assert result.messages[0].content[0].think == old_think  # type: ignore[union-attr]
        assert is_pruned_stub(result.messages[1])

    def test_pruner_level_elide_thinking_false_overrides_remove_reasoning_true(self):
        history, old_think, _ = self._history()
        pruner = ContextPruner(
            trigger_ratio=0.7,
            target_ratio=0.5,
            stable_prefix_messages=0,
            elide_thinking=False,
        )
        result = pruner.prune_with_policy(
            history, remove_reasoning=True, keep_recent_turns=0
        )
        assert result.messages[0].content[0].think == old_think  # type: ignore[union-attr]

    def test_near_dup_dedupe_propagates_through_prune_with_policy(self):
        text_a = _similar_logs(0)
        text_b = text_a  # identical blob via different command
        history = _near_dup_history(text_a, text_b)
        pruner = ContextPruner(
            trigger_ratio=0.7,
            target_ratio=0.0,
            stable_prefix_messages=0,
            min_free_tokens=0,
            tool_output_min_tokens=100_000,
            max_fraction_per_pass=1.0,
        )
        result = pruner.prune_with_policy(
            history, keep_recent_turns=1, target_token_count=1
        )
        assert any(r.kind == "near_duplicate" for r in result.elided)
