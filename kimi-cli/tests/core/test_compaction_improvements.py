"""Unit tests for Compaction Workflow improvements (improve_plan Section 3.3).

Covers:
1. Persistent cascade generation tracking + COMPACT_CASCADE on the 4th compaction.
2. ``## Working State Anchor`` protection from secondary budget trimming.
3. Two-phase Reduce (merge + dedup) for chunked compaction with clean fallbacks.
4. Deduplicated ``compact.md`` / ``compact_cascade.md`` XML schema & hard evidence rules.
5. ``tool_pairing`` ``verify_ids`` modes and ``SurfaceFingerprint`` tool-call digest.
6. Preserved-first-user note on the KV-cache-aligned compaction path.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest
import regex as re

import kimi_cli.prompts as prompts
from kimi_cli.session_state import TODO_INJECTION_HEADER, TodoItemState
from kimi_cli.soul.compaction import (
    _MODE_GUIDANCE,
    CompactionOptions,
    CompactMode,
    SimpleCompaction,
    SurfaceChangedError,
    SurfaceFingerprint,
    _detect_cascade_depth,
    _surface_fingerprint,
)
from kimi_cli.soul.compaction_ledger import (
    CompactionLedger,
    CompactionRecord,
    _record_from_dict,
    _record_to_dict,
)
from kimi_cli.soul.context_budget import safety_margin_for_window
from kimi_cli.soul.message import COMPACTION_SUMMARY_MARKER, is_compaction_summary_message
from kimi_cli.soul.tool_pairing import (
    balanced_cut_indices,
    nearest_balanced_cut_before,
    validate_tool_call_pairing,
)
from kimi_cli.soul.working_state import (
    WORKING_STATE_ANCHOR_HEADING,
    WorkingStateStore,
    validate_compaction_summary_detailed,
)
from kimi_cli.utils.tokens import count_message_tokens, count_tokens
from kimi_cli.wire.types import TextPart, ThinkPart
from kosong.chat_provider import TokenUsage
from kosong.message import Message, ToolCall, ToolCallPart
from kosong.tooling import Tool

# ---------------------------------------------------------------------------
# Shared fakes
# ---------------------------------------------------------------------------


class _Stream:
    """Minimal async stream compatible with kosong.generate / kosong.step."""

    def __init__(self, parts: Sequence[Any], usage: TokenUsage | None = None) -> None:
        self._parts = list(parts)
        self._usage = usage

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._parts:
            raise StopAsyncIteration
        return self._parts.pop(0)

    @property
    def id(self) -> str:
        return "compaction-improve-stream"

    @property
    def usage(self) -> TokenUsage | None:
        return self._usage


def _as_parts(response: Any) -> list[Any]:
    if isinstance(response, str):
        return [TextPart(text=response)]
    if isinstance(response, Sequence):
        return list(response)
    raise TypeError(f"Unsupported fake response: {response!r}")


class _StaticProvider:
    name = "compaction-improve-fake"
    model_name = "compaction-improve-fake"
    thinking_effort = None

    def __init__(
        self,
        response: Any = "concise summary of prior context",
        *,
        usage: TokenUsage | None = None,
        on_generate: Any = None,
    ) -> None:
        self._response = response
        self._usage = usage
        self._on_generate = on_generate
        self.calls: list[dict[str, Any]] = []
        self._generation_kwargs = {"max_tokens": 100_000}

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> _Stream:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "tools": list(tools),
                "history": list(history),
            }
        )
        if self._on_generate is not None:
            out = self._on_generate(self, system_prompt, tools, history)
            if hasattr(out, "__await__"):
                out = await out
            if out is not None:
                return _Stream(_as_parts(out), self._usage)
        return _Stream(_as_parts(self._response), self._usage)


def _fake_llm(provider: Any, window: int = 200_000) -> SimpleNamespace:
    return SimpleNamespace(
        chat_provider=provider,
        max_context_size=window,
        model_name=getattr(provider, "model_name", "compaction-improve-fake"),
        model_config=None,
        capabilities=set(),
    )


def _turn(text: str, role: str = "user") -> Message:
    return Message(role=role, content=[TextPart(text=text)])  # type: ignore[arg-type]


def _tool(name: str = "bash") -> Tool:
    return Tool(
        name=name,
        description="Run a command",
        parameters={"type": "object", "properties": {}},
    )


# ---------------------------------------------------------------------------
# 1. Persistent cascade depth / generation tracking
# ---------------------------------------------------------------------------


class TestCascadeGeneration:
    def test_detect_cascade_depth_legacy_counts_preserved(self):
        assert _detect_cascade_depth([_turn("hello"), _turn("world", "assistant")]) == 0
        one_legacy = [
            _turn("Previous context has been compacted. Here is the compaction output: A")
        ]
        assert _detect_cascade_depth(one_legacy) == 1
        three_legacy = [
            _turn(f"Previous context has been compacted. Legacy {i}") for i in range(3)
        ]
        assert _detect_cascade_depth(three_legacy) == 3

    def test_detect_cascade_depth_generation_metadata_and_formats(self):
        tagged_html = _turn(
            "<system>Previous context has been compacted. Here is the compaction output:</system>\n"
            "<!-- compaction_generation: 4 -->"
        )
        # One summary message carrying generation 4 -> depth 4, not 1.
        assert is_compaction_summary_message(tagged_html)
        assert COMPACTION_SUMMARY_MARKER in tagged_html.extract_text(" ")
        assert _detect_cascade_depth([tagged_html]) == 4

        # Alternate bracket format is also understood.
        tagged_bracket = _turn(
            "Previous context has been compacted. [compaction #3]"
        )
        assert _detect_cascade_depth([tagged_bracket]) == 3

        # Mixed legacy summaries + tagged generation: max(count, max_generation).
        mixed = [
            tagged_html,
            _turn("Previous context has been compacted. legacy A"),
            _turn("Previous context has been compacted. legacy B"),
        ]
        assert _detect_cascade_depth(mixed) == 4  # max(3, 4)
        mixed2 = [
            _turn("Previous context has been compacted. <!-- compaction_generation: 2 -->"),
            _turn("Previous context has been compacted. legacy A"),
            _turn("Previous context has been compacted. legacy B"),
            _turn("Previous context has been compacted. legacy C"),
        ]
        assert _detect_cascade_depth(mixed2) == 4  # max(4, 2)

    def test_ledger_generation_field_round_trip_and_legacy_rows(self, tmp_path: Path):
        path = tmp_path / "ledger.jsonl"
        ledger = CompactionLedger(path)
        base = CompactionRecord(
            compaction_id="1" * 32,
            trigger="auto",
            started_at=1.0,
            shadowed_range=(0, 2),
            shadowed_tokens=100,
            summary_tokens=30,
            preserved_tokens=50,
            shrank=True,
        )
        assert base.generation is None  # backward-compatible default

        # Legacy JSON without generation field still deserializes cleanly.
        legacy_dict = _record_to_dict(base)
        legacy_dict.pop("generation", None)
        assert _record_from_dict(legacy_dict).generation is None

        ledger.record_start(base)
        assert ledger.max_generation() == 0
        assert ledger.completed_count() == 1

        for gen in (2, 3):
            cid = str(gen) * 32
            rec = CompactionRecord(
                compaction_id=cid,
                trigger="auto",
                started_at=float(gen),
                shadowed_range=(0, 2),
                shadowed_tokens=100,
                summary_tokens=30,
                preserved_tokens=50,
                shrank=True,
                generation=gen,
            )
            ledger.record_start(rec)
            ledger.record_end(cid, summary_tokens=25, shrank=True)
        raw_last = orjson.loads(path.read_bytes().splitlines()[-1])
        assert raw_last["generation"] == 3
        latest = ledger.latest()
        assert latest is not None and latest.generation == 3
        assert ledger.max_generation() == 3
        assert ledger.completed_count() == 3

        # Failed transactions do not raise max_generation.
        failed = CompactionRecord(
            compaction_id="9" * 32,
            trigger="auto",
            started_at=9.0,
            shadowed_range=(0, 2),
            shadowed_tokens=100,
            summary_tokens=0,
            preserved_tokens=50,
            shrank=False,
            error="boom",
            generation=9,
        )
        ledger.record_start(failed)
        ledger.record_end("9" * 32, error="boom")
        assert ledger.max_generation() == 3
        assert ledger.completed_count() == 3

        # Non-integer / boolean generation values are sanitized to None.
        bad = _record_from_dict({**_record_to_dict(base), "generation": "5"})
        assert bad.generation is None
        bad_bool = _record_from_dict({**_record_to_dict(base), "generation": True})
        assert bad_bool.generation is None

    def test_ledger_helpers_never_raise_on_errors(self, tmp_path: Path, monkeypatch):
        disabled = CompactionLedger(None)
        assert disabled.max_generation() == 0
        assert disabled.completed_count() == 0

        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        broken = CompactionLedger(blocker / "ledger.jsonl")
        assert broken.max_generation() == 0
        assert broken.completed_count() == 0

        real_path = tmp_path / "real.jsonl"
        ledger = CompactionLedger(real_path)
        monkeypatch.setattr(
            ledger,
            "_read_records",
            lambda: (_ for _ in ()).throw(RuntimeError("corrupt read")),
        )
        assert ledger.max_generation() == 0
        assert ledger.completed_count() == 0

    async def test_three_compactions_increment_and_fourth_uses_cascade(self, tmp_path: Path):
        provider = _StaticProvider("Summary of compacted context preserving facts.")
        llm = _fake_llm(provider)
        comp = SimpleCompaction(max_preserved_messages=2)
        ledger = CompactionLedger(tmp_path / "ledger.jsonl")

        history = [
            _turn("Initial goal constraint: always use PostgreSQL " + "g " * 30)
        ]
        for turn in range(6):
            role = "assistant" if turn % 2 == 0 else "user"
            history.append(_turn(f"turn {turn} " + "body " * 60, role))

        expected_depths = [0, 1, 2, 3]
        expected_gens = [1, 2, 3, 4]
        for rnd in range(4):
            prep = comp.prepare(history)
            assert prep.compact_message is not None
            assert prep.cascade_depth == expected_depths[rnd]
            calls_before = len(provider.calls)
            result = await comp.compact(history, llm, ledger=ledger)
            assert result.compaction_id, f"compaction round {rnd + 1} was discarded"
            summary_msg = result.messages[0]
            assert is_compaction_summary_message(summary_msg)
            summary_text = summary_msg.extract_text(" ")
            assert f"compaction_generation: {expected_gens[rnd]}" in summary_text
            assert _detect_cascade_depth([summary_msg]) == expected_gens[rnd]

            sent_prompt_text = provider.calls[calls_before]["history"][0].extract_text(" ")
            if rnd < 3:
                assert prompts.COMPACT in sent_prompt_text
                assert prompts.COMPACT_CASCADE not in sent_prompt_text
            else:
                # 4th compaction (seeing cascade_depth == 3) MUST use COMPACT_CASCADE.
                assert prompts.COMPACT_CASCADE in sent_prompt_text

            ledger_rec = ledger.latest()
            assert ledger_rec is not None
            assert ledger_rec.generation == expected_gens[rnd]
            assert ledger.max_generation() == expected_gens[rnd]

            history = [
                *result.messages,
                _turn(f"new user {rnd} " + "u " * 60),
                _turn(f"new assistant {rnd} " + "a " * 60, "assistant"),
            ]

    async def test_ledger_generation_fallback_when_summaries_missing(
        self, tmp_path: Path
    ):
        # Ledger carries generation 5 from earlier compactions, while live messages
        # contain no summary markers (e.g. summary pruned / rebuilt externally).
        ledger = CompactionLedger(tmp_path / "ledger.jsonl")
        for i in range(5):
            cid = f"{i + 1:032x}"
            ledger.record_start(
                CompactionRecord(
                    compaction_id=cid,
                    trigger="auto",
                    started_at=float(i),
                    shadowed_range=(0, 3),
                    shadowed_tokens=100,
                    summary_tokens=20,
                    preserved_tokens=40,
                    shrank=True,
                    generation=i + 1,
                )
            )
            ledger.record_end(cid, summary_tokens=20, shrank=True)
        assert ledger.max_generation() == 5

        history = [
            _turn("First user goal"),
            _turn("a1 " + "x " * 60, "assistant"),
            _turn("u2 " + "x " * 60),
            _turn("a2 " + "x " * 60, "assistant"),
            _turn("latest user"),
            _turn("latest assistant", "assistant"),
        ]
        provider = _StaticProvider("Fresh summary after external history rebuild.")
        result = await SimpleCompaction(max_preserved_messages=2).compact(
            history, _fake_llm(provider), ledger=ledger
        )
        assert result.compaction_id
        text = result.messages[0].extract_text(" ")
        # previous_depth = max(msg_depth=0, ledger_max=5, completed=5) = 5 -> gen 6.
        assert "compaction_generation: 6" in text
        assert _detect_cascade_depth([result.messages[0]]) == 6

        # And a subsequent compaction on that summary sees depth 6 -> cascade prompt.
        next_history = [
            *result.messages,
            _turn("follow-up user"),
            _turn("follow-up assistant", "assistant"),
        ]
        prep2 = SimpleCompaction(max_preserved_messages=2).prepare(next_history)
        assert prep2.compact_message is not None
        assert prep2.cascade_depth >= 6
        assert prompts.COMPACT_CASCADE in prep2.compact_message.extract_text(" ")

    async def test_broken_ledger_generation_lookup_never_breaks_compaction(self):
        class _ExplodingLedger:
            def max_generation(self) -> int:
                raise RuntimeError("ledger read failed")

            def completed_count(self) -> int:
                raise RuntimeError("ledger count failed")

            def record_start(self, record: Any) -> None:
                return None

            def record_end(self, cid: str, **kwargs: Any) -> None:
                return None

        history = [
            _turn("goal"),
            _turn("old a " + "x " * 50, "assistant"),
            _turn("latest user"),
            _turn("latest assistant", "assistant"),
        ]
        result = await SimpleCompaction(max_preserved_messages=1).compact(
            history,
            _fake_llm(_StaticProvider("small summary")),
            ledger=_ExplodingLedger(),  # type: ignore[arg-type]
        )
        assert result.compaction_id
        assert "compaction_generation: 1" in result.messages[0].extract_text(" ")


# ---------------------------------------------------------------------------
# 2. Working State Anchor protection under tight budget
# ---------------------------------------------------------------------------


class TestWorkingStateAnchorBudget:
    @staticmethod
    def _make_ws() -> WorkingStateStore:
        ws = WorkingStateStore(path=None)
        ws.begin_turn("turn-anchor", goal="Fix parser CRLF handling")
        ws.record_edit("pkg/parser.py", reason="fix CRLF")
        ws.record_check(
            "uv run pytest tests/test_parser.py -q",
            1,
            passed=False,
            artifact_id="art_0123456789abcdef",
        )
        return ws

    async def test_anchor_survives_tight_budget_when_summary_trimmed_and_todos_dropped(self):
        ws = self._make_ws()
        llm_summary = "HEAD_SENTINEL parser notes " + ("intermediate detail " * 150)
        validation = validate_compaction_summary_detailed(llm_summary, ws)
        assert validation.appended_anchor
        anchor_pos = validation.summary.rfind(WORKING_STATE_ANCHOR_HEADING)
        expected_anchor_block = validation.summary[anchor_pos:]

        constraints_block = "CONSTRAINT_BLOCK keep public API stable"
        todos = [
            TodoItemState(
                title=f"TODO_UNIQUE_{i} verify module {i} behavior thoroughly",
                status="pending",
            )
            for i in range(8)
        ]

        # Find a history whose shadowed token count forces:
        # - todos to be dropped (total > shadowed), and
        # - summary_parts to be trimmed (still > shadowed after todo drop),
        # while leaving positive room for trimmed summary alongside header +
        # constraints + anchor.
        comp = SimpleCompaction(max_preserved_messages=2)
        chosen: tuple[int, list[Message]] | None = None
        summary_tokens = count_message_tokens(
            [Message(role="assistant", content=[TextPart(text=llm_summary)])]
        )
        anchor_tokens = count_tokens("\n\n" + expected_anchor_block)
        constraint_tokens = count_tokens("\n\n" + constraints_block)
        low = max(summary_tokens + 10, anchor_tokens + constraint_tokens + 120)
        high = summary_tokens + anchor_tokens + constraint_tokens - 30

        for n in range(20, 1000):
            msgs = [
                _turn("sys", "system"),
                _turn(f"old q {n} " + "word " * n),
                _turn("old a " + "word " * n, "assistant"),
                _turn("latest q"),
                _turn("latest a", "assistant"),
            ]
            prep = comp.prepare(msgs)
            if prep.compact_message is None:
                continue
            to_compact = [msgs[i] for i in prep.to_compact_indices]
            shadowed = count_message_tokens(to_compact)
            if low <= shadowed <= high:
                chosen = (shadowed, msgs)
                break

        assert chosen is not None, "could not construct target shadowed budget"
        shadowed_target, messages = chosen
        assert shadowed_target >= 64

        provider = _StaticProvider(llm_summary)
        result = await comp.compact(
            messages,
            _fake_llm(provider),
            constraints_loader=lambda: constraints_block,
            todos_loader=lambda: todos,
            working_state=ws,
        )
        assert result.compaction_id, "summary was discarded instead of trimmed"
        final_msg = result.messages[0]
        text = final_msg.extract_text(" ")

        # Anchor survived 100% intact and verbatim.
        assert WORKING_STATE_ANCHOR_HEADING in text
        assert expected_anchor_block in text
        assert "pkg/parser.py" in text
        assert "uv run pytest tests/test_parser.py -q" in text
        # Constraints kept intact too.
        assert constraints_block in text
        # Todos dropped first.
        assert TODO_INJECTION_HEADER not in text
        assert "TODO_UNIQUE" not in text
        # LLM summary head survived, tail trimmed, anchor not used as summary body.
        assert "HEAD_SENTINEL parser notes" in text
        assert "[Summary truncated to stay within compaction token budget]" in text
        # Placement: [header, summary..., anchor, constraints, todo].
        assert text.index("HEAD_SENTINEL") < text.index(WORKING_STATE_ANCHOR_HEADING)
        assert text.index(WORKING_STATE_ANCHOR_HEADING) < text.index(constraints_block)
        # Final compacted message really is smaller than the region it replaced.
        assert count_message_tokens([final_msg]) < shadowed_target
        assert final_msg.extract_text(" ").count(WORKING_STATE_ANCHOR_HEADING) == 1

    async def test_anchor_kept_when_todos_alone_do_not_fit_without_anchor_trimming(self):
        ws = self._make_ws()
        # Compact summary + anchor fit easily in shadowed region; only todo list pushes
        # total over budget -> dropping todos alone suffices and anchor stays verbatim.
        # Omit changed file evidence so validator appends Working State Anchor.
        ws_summary = "## Decisions & Conclusions\nDecided an incremental parser fix.\n## Verification Status\nCheck still failing."
        todos = [TodoItemState(title="todo " + "long item " * 40, status="pending")] * 1 + [
            TodoItemState(title=f"other todo {i} " + "padding " * 30, status="pending")
            for i in range(12)
        ]
        messages = [
            _turn("system note", "system"),
            _turn("old user " + "question detail " * 80),
            _turn("old assistant " + "answer detail " * 80, "assistant"),
            _turn("latest question"),
            _turn("latest answer", "assistant"),
        ]
        result = await SimpleCompaction(max_preserved_messages=1).compact(
            messages,
            _fake_llm(_StaticProvider(ws_summary)),
            todos_loader=lambda: todos,
            working_state=ws,
        )
        assert result.compaction_id
        text = result.messages[0].extract_text(" ")
        assert WORKING_STATE_ANCHOR_HEADING in text
        assert TODO_INJECTION_HEADER not in text


# ---------------------------------------------------------------------------
# 3. Two-phase Reduce for chunked compaction
# ---------------------------------------------------------------------------


class _ReduceTestProvider:
    name = "reduce-test-fake"
    model_name = "reduce-test-fake"
    thinking_effort = None

    def __init__(
        self,
        *,
        chunk_responses: Sequence[Any],
        reduce_response: Any = None,
        usage: TokenUsage | None = None,
    ) -> None:
        self.chunk_responses = list(chunk_responses)
        self.reduce_response = reduce_response
        self.usage = usage
        self.calls: list[dict[str, Any]] = []
        self.chunk_calls: list[str] = []
        self.reduce_calls: list[str] = []
        self._generation_kwargs = {"max_tokens": 100_000}

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> _Stream:
        self.calls.append(
            {"system_prompt": system_prompt, "tools": list(tools), "history": list(history)}
        )
        prompt_text = history[-1].extract_text(" ")
        is_reduce = "Two-Phase Reduce (Merge + Deduplicate Partial Summaries)" in prompt_text
        if is_reduce:
            self.reduce_calls.append(prompt_text)
            response = self.reduce_response
            if callable(response):
                response = response(prompt_text)
            if isinstance(response, Exception):
                raise response
            return _Stream(_as_parts(response), self.usage)

        idx = len(self.chunk_calls)
        self.chunk_calls.append(prompt_text)
        response = self.chunk_responses[min(idx, len(self.chunk_responses) - 1)]
        if isinstance(response, Exception):
            raise response
        return _Stream(_as_parts(response), self.usage)


def _chunked_history() -> list[Message]:
    # 3 large messages (~8.4k tokens each) -> 3 chunks at window=24k, cap=10k.
    return [
        _turn("initial goal message"),
        _turn("chunk body A " + "lorem ipsum dolor sit amet " * 1250, "assistant"),
        _turn("chunk body B " + "lorem ipsum dolor sit amet " * 1250, "user"),
        _turn("chunk body C " + "lorem ipsum dolor sit amet " * 1250, "assistant"),
        _turn("latest question"),
        _turn("latest answer", "assistant"),
    ]


class _FakeRecorder:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def record(
        self,
        chat_provider: Any,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
        *,
        kind: str = "loop",
        **kwargs: Any,
    ) -> None:
        self.records.append(
            {
                "system_prompt": system_prompt,
                "history": list(history),
                "kind": kind,
                **kwargs,
            }
        )


class TestChunkedReduce:
    WINDOW = 24_000
    SUMMARY_CAP = 10_000

    def _options(self, **kwargs: Any) -> CompactionOptions:
        return CompactionOptions(
            max_summary_tokens=self.SUMMARY_CAP,
            **kwargs,
        )

    async def test_reduce_runs_merges_dedups_accumulates_usage_and_records(self):
        usage = TokenUsage(input_other=100, output=20, input_cache_read=10)
        provider = _ReduceTestProvider(
            chunk_responses=[
                "Chunk one: Build failed E42 at src/a.py:10; plan retry.",
                "Chunk two: Also mentions E42 build failure and environment Python 3.14.",
                "Chunk three: Fixed E42 in src/a.py:10; uv run pytest -> exit 0.",
            ],
            reduce_response=(
                "Merged deduplicated summary: E42 fixed at src/a.py:10; "
                "uv run pytest -> exit 0; Python 3.14."
            ),
            usage=usage,
        )
        recorder = _FakeRecorder()
        messages = _chunked_history()
        result = await SimpleCompaction(max_preserved_messages=2).compact(
            messages,
            _fake_llm(provider, self.WINDOW),
            options=self._options(mode=CompactMode.TECHNICAL),
            custom_instruction="Focus on exact error resolution",
            recorder=recorder,  # type: ignore[arg-type]
        )
        assert result.compaction_id
        assert len(provider.chunk_calls) >= 2
        assert len(provider.reduce_calls) == 1

        # Reduce input contains COMPACT_CASCADE rules, mode guidance, custom
        # instruction, and all chunk summaries to merge/deduplicate.
        reduce_text = provider.reduce_calls[0]
        assert prompts.COMPACT_CASCADE in reduce_text
        assert _MODE_GUIDANCE[CompactMode.TECHNICAL] in reduce_text
        assert "Focus on exact error resolution" in reduce_text
        # All 3 short chunk summaries are included in Reduce input for merging.
        assert "Chunk one: Build failed E42 at src/a.py:10; plan retry." in reduce_text
        assert "Chunk two: Also mentions E42 build failure" in reduce_text
        assert "Chunk three: Fixed E42 in src/a.py:10; uv run pytest -> exit 0." in reduce_text

        final_text = result.messages[0].extract_text(" ")
        assert "Merged deduplicated summary: E42 fixed at src/a.py:10" in final_text
        assert "## Summary part" not in final_text

        # Usage accumulated across chunk calls + Reduce call.
        n_calls = len(provider.chunk_calls) + 1
        assert result.usage is not None
        assert result.usage.output == 20 * n_calls
        assert result.usage.input_other == 100 * n_calls
        assert result.usage.input_cache_read == 10 * n_calls

        # Recorder saw every chunk call plus the Reduce call, all kind=compaction.
        assert len(recorder.records) == n_calls
        assert all(r["kind"] == "compaction" for r in recorder.records)

    async def test_reduce_exception_falls_back_to_ordered_concatenation(self):
        provider = _ReduceTestProvider(
            chunk_responses=[
                "UNIQUE_CHUNK_ALPHA summary text.",
                "UNIQUE_CHUNK_BETA summary text.",
                "UNIQUE_CHUNK_GAMMA summary text.",
            ],
            reduce_response=RuntimeError("reduce LLM blew up"),
        )
        messages = _chunked_history()
        result = await SimpleCompaction(max_preserved_messages=2).compact(
            messages,
            _fake_llm(provider, self.WINDOW),
            options=self._options(),
        )
        assert result.compaction_id
        assert len(provider.chunk_calls) >= 2
        assert len(provider.reduce_calls) == 1  # Reduce attempted and failed
        text = result.messages[0].extract_text(" ")
        assert "UNIQUE_CHUNK_ALPHA summary text." in text
        assert "UNIQUE_CHUNK_BETA summary text." in text
        assert text.index("UNIQUE_CHUNK_ALPHA") < text.index("UNIQUE_CHUNK_BETA")
        assert "## Summary part" in text

    async def test_reduce_empty_visible_text_falls_back_to_concatenation(self):
        # Returns only whitespace text + reasoning (no visible text survives).
        provider = _ReduceTestProvider(
            chunk_responses=[
                "UNIQUE_CHUNK_ONE summary.",
                "UNIQUE_CHUNK_TWO summary.",
                "UNIQUE_CHUNK_THREE summary.",
            ],
            reduce_response=[ThinkPart(think="only reasoning"), TextPart(text="   ")],
        )
        messages = _chunked_history()
        result = await SimpleCompaction(max_preserved_messages=2).compact(
            messages,
            _fake_llm(provider, self.WINDOW),
            options=self._options(),
        )
        assert result.compaction_id
        assert len(provider.reduce_calls) == 1
        text = result.messages[0].extract_text(" ")
        assert "UNIQUE_CHUNK_ONE summary." in text
        assert "UNIQUE_CHUNK_TWO summary." in text
        assert text.index("UNIQUE_CHUNK_ONE") < text.index("UNIQUE_CHUNK_TWO")

    async def test_reduce_skipped_when_it_does_not_fit_window(self):
        # Large per-chunk summaries fill summary_cap so reduce_input + margin +
        # summary_cap >= window, even though individual chunk requests fit.
        provider = _ReduceTestProvider(
            chunk_responses=[f"chunk {i} filler " + "word " * 3400 for i in range(4)],
            reduce_response="SHOULD_NEVER_APPEAR",
        )
        # Sanity-check the fit inequality on the same parameters.
        window = self.WINDOW
        margin = safety_margin_for_window(window)
        assert window > 0 and margin > 0

        messages = _chunked_history()
        result = await SimpleCompaction(max_preserved_messages=2).compact(
            messages,
            _fake_llm(provider, window),
            options=self._options(),
        )
        assert result.compaction_id
        assert len(provider.chunk_calls) >= 2
        assert provider.reduce_calls == [], "Reduce should have been skipped as too large"
        text = result.messages[0].extract_text(" ")
        assert "SHOULD_NEVER_APPEAR" not in text
        assert "chunk 0 filler" in text
        assert "## Summary part" in text

    async def test_empty_chunk_fallback_excerpt_preserved_without_reduce_overwrite(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        calls: list[list[Message]] = []

        async def fake_step(
            *, chat_provider: Any, system_prompt: str, toolset: Any, history: Sequence[Message]
        ) -> Any:
            calls.append(list(history))
            text = history[-1].extract_text(" ")
            if "Two-Phase Reduce" in text:
                content: list[Any] = [TextPart(text="REDUCE_SHOULD_NOT_REPLACE_FALLBACK")]
            elif len(calls) == 1:
                # Model exhausted output budget on reasoning -> empty visible text.
                content = [ThinkPart(think="only reasoning")]
            else:
                content = [TextPart(text="chunk two normal summary")]
            return SimpleNamespace(
                message=Message(role="assistant", content=content),
                usage=None,
            )

        monkeypatch.setattr("kimi_cli.soul.compaction.kosong.step", fake_step)
        messages = _chunked_history()
        result = await SimpleCompaction(max_preserved_messages=2).compact(
            messages,
            _fake_llm(_StaticProvider(), self.WINDOW),
            options=self._options(),
        )
        assert result.compaction_id
        assert len(calls) >= 2
        text = result.messages[0].extract_text(" ")
        assert "fallback excerpt" in text
        assert "chunk two normal summary" in text
        assert "REDUCE_SHOULD_NOT_REPLACE_FALLBACK" not in text


# ---------------------------------------------------------------------------
# 4. Prompt XML schema deduplication & hard requirements
# ---------------------------------------------------------------------------


class TestCompactionPromptsSchema:
    @pytest.mark.parametrize("prompt_text", [prompts.COMPACT, prompts.COMPACT_CASCADE])
    def test_xml_schema_deduplicated_and_wellformed(self, prompt_text: str):
        match = re.search(r"```xml\n(.*?)\n```", prompt_text, re.S)
        assert match is not None, "XML output template block missing"
        root = ET.fromstring("<root>\n" + match.group(1) + "\n</root>")
        top_tags = [child.tag for child in root]
        assert len(top_tags) == len(set(top_tags)), f"Duplicate XML sections: {top_tags}"

        # Deduplicated tags.
        assert "<key_decisions>" in prompt_text and "</key_decisions>" in prompt_text
        assert "<decisions>" not in prompt_text and "</decisions>" not in prompt_text
        assert "<current_focus>" not in prompt_text
        assert top_tags.count("current_state") == 1

        # <technical_notes> no longer owns env setup; <environment> does.
        tech_match = re.search(
            r"<technical_notes>\n(.*?)\n</technical_notes>", prompt_text, re.S
        )
        assert tech_match is not None
        assert "env setup" not in tech_match.group(1).lower()

        env_match = re.search(r"<environment>\n(.*?)\n</environment>", prompt_text, re.S)
        assert env_match is not None
        assert "Env setup" in env_match.group(1)

        # <current_state> covers focus, branch, works, verified checks, next steps.
        cs_match = re.search(r"<current_state>\n(.*?)\n</current_state>", prompt_text, re.S)
        assert cs_match is not None
        cs_body = cs_match.group(1)
        for field in ("Current focus", "Active branch", "What works", "Verified checks", "Next steps"):
            assert field in cs_body

    @pytest.mark.parametrize("prompt_text", [prompts.COMPACT, prompts.COMPACT_CASCADE])
    def test_hard_precision_requirements_in_instructions_and_template(self, prompt_text: str):
        assert "Exact file paths" in prompt_text
        assert "line numbers" in prompt_text
        assert "path/to/file.py:42" in prompt_text
        assert "Exact verified commands & exit statuses" in prompt_text
        assert "exact command -> exit N" in prompt_text
        assert "VERBATIM" in prompt_text
        assert "unresolved error message" in prompt_text.lower()
        # XML template itself encodes these structural slots.
        assert "path:line" in prompt_text
        assert "exact command -> exit N" in prompt_text
        assert "VERBATIM unresolved error message" in prompt_text

    def test_cascade_prompt_covers_superseded_state_resolution(self):
        assert "superseded" in prompts.COMPACT_CASCADE.lower()
        assert "rejected alternatives" in prompts.COMPACT_CASCADE
        assert "rejected alternatives" in prompts.COMPACT


# ---------------------------------------------------------------------------
# 5. tool_pairing verify_ids & SurfaceFingerprint tool-call digest
# ---------------------------------------------------------------------------


def _tc(call_id: str, name: str = "bash", arguments: str = "{}") -> ToolCall:
    return ToolCall(id=call_id, function=ToolCall.FunctionBody(name=name, arguments=arguments))


class TestToolPairingVerifyIds:
    def test_normal_parallel_calls_and_results(self):
        msgs = [
            _turn("start"),
            Message(role="assistant", content=[], tool_calls=[_tc("c1"), _tc("c2")]),
            Message(role="tool", content=[TextPart(text="r2")], tool_call_id="c2"),
        ]
        # Normal order (c1 then c2) is fully valid.
        ordered = [
            msgs[0],
            msgs[1],
            Message(role="tool", content=[TextPart(text="r1")], tool_call_id="c1"),
            Message(role="tool", content=[TextPart(text="r2")], tool_call_id="c2"),
            _turn("next"),
        ]
        cuts = balanced_cut_indices(ordered, verify_ids=True)
        assert cuts == {0, 1, 4, 5}
        assert nearest_balanced_cut_before(ordered, 3, verify_ids=True) == 1
        assert nearest_balanced_cut_before(ordered, 4, verify_ids=True) == 4
        assert validate_tool_call_pairing(ordered) is True
        assert validate_tool_call_pairing(ordered, strict=False) is True

    def test_orphan_tool_call_id_strict_and_lenient(self):
        msgs = [
            _turn("q"),
            Message(role="assistant", content=[], tool_calls=[_tc("c1")]),
            Message(role="tool", content=[TextPart(text="r")], tool_call_id="c_unknown"),
            Message(role="tool", content=[TextPart(text="r1")], tool_call_id="c1"),
        ]
        with pytest.raises(ValueError, match=r"tool_call_id.*c_unknown|c_unknown"):
            balanced_cut_indices(msgs, verify_ids=True, strict=True)
        with pytest.raises(ValueError):
            nearest_balanced_cut_before(msgs, 2, verify_ids=True, strict=True)
        with pytest.raises(ValueError):
            validate_tool_call_pairing(msgs, strict=True)

        # Lenient: never raises, orphan ignored without resolving c1.
        cuts = balanced_cut_indices(msgs, verify_ids=True, strict=False)
        assert 3 not in cuts  # c1 still pending after unmatched orphan result
        assert 4 in cuts  # c1 resolved at index 3 -> cut 4 balanced
        assert cuts == {0, 1, 4}
        assert nearest_balanced_cut_before(msgs, 3, verify_ids=True, strict=False) == 1
        assert validate_tool_call_pairing(msgs, strict=False) is False

        # Leading orphan tool result alone (strict lenient balance).
        orphan_only = [Message(role="tool", content=[TextPart(text="x")], tool_call_id="nope")]
        assert balanced_cut_indices(orphan_only, verify_ids=True, strict=False) == {0, 1}

    def test_duplicate_call_id_strict_and_lenient(self):
        dup_pending = [
            Message(role="assistant", content=[], tool_calls=[_tc("c1")]),
            Message(role="assistant", content=[], tool_calls=[_tc("c1")]),
            _turn("interleaved user"),
        ]
        with pytest.raises(ValueError, match="duplicate tool_call_id"):
            balanced_cut_indices(dup_pending, verify_ids=True, strict=True)
        cuts = balanced_cut_indices(dup_pending, verify_ids=True, strict=False)
        assert 1 not in cuts and 2 not in cuts  # c1 still pending at interior cuts
        assert cuts == {0, 3}
        assert validate_tool_call_pairing(dup_pending, strict=False) is False

        # Reusing a previously resolved call id is also a duplicate call id.
        dup_after_resolved = [
            Message(role="assistant", content=[], tool_calls=[_tc("c1")]),
            Message(role="tool", content=[TextPart(text="r1")], tool_call_id="c1"),
            Message(role="assistant", content=[], tool_calls=[_tc("c1")]),
        ]
        with pytest.raises(ValueError, match="duplicate"):
            balanced_cut_indices(dup_after_resolved, verify_ids=True)

    def test_duplicate_result_for_resolved_id(self):
        msgs = [
            Message(role="assistant", content=[], tool_calls=[_tc("c1")]),
            Message(role="tool", content=[TextPart(text="r1")], tool_call_id="c1"),
            Message(role="tool", content=[TextPart(text="r1 again")], tool_call_id="c1"),
        ]
        with pytest.raises(ValueError, match="duplicate tool result"):
            balanced_cut_indices(msgs, verify_ids=True, strict=True)
        cuts = balanced_cut_indices(msgs, verify_ids=True, strict=False)
        # Duplicate result ignored in lenient mode; c1 was already resolved at cut 2.
        assert cuts == {0, 2, 3}
        assert validate_tool_call_pairing(msgs, strict=False) is False

    def test_out_of_order_ids_strict_and_lenient(self):
        msgs = [
            _turn("q"),
            Message(role="assistant", content=[], tool_calls=[_tc("c1"), _tc("c2")]),
            Message(role="tool", content=[TextPart(text="r2 first")], tool_call_id="c2"),
            Message(role="tool", content=[TextPart(text="r1 second")], tool_call_id="c1"),
            _turn("done"),
        ]
        with pytest.raises(ValueError, match="out-of-order"):
            balanced_cut_indices(msgs, verify_ids=True, strict=True)
        with pytest.raises(ValueError, match="out-of-order"):
            validate_tool_call_pairing(msgs, strict=True)

        # Lenient: c1 still pending after out-of-order c2 result, so only cut 4 (and 0,1,len) balanced.
        cuts = balanced_cut_indices(msgs, verify_ids=True, strict=False)
        assert cuts == {0, 1, 4, 5}
        assert nearest_balanced_cut_before(msgs, 3, verify_ids=True, strict=False) == 1
        assert nearest_balanced_cut_before(msgs, 4, verify_ids=True, strict=False) == 4
        assert validate_tool_call_pairing(msgs, strict=False) is False

    def test_mismatched_id_and_default_mode_backward_compatible(self):
        mismatched = [
            Message(role="assistant", content=[], tool_calls=[_tc("c1")]),
            Message(role="tool", content=[TextPart(text="wrong")], tool_call_id="c2"),
        ]
        with pytest.raises(ValueError):
            balanced_cut_indices(mismatched, verify_ids=True, strict=True)
        assert balanced_cut_indices(mismatched, verify_ids=True, strict=False) == {0, 2}

        # Default mode (verify_ids=False) keeps exact legacy behavior (ignores mismatched ids
        # as long as count never goes negative, raises on negative count with legacy text).
        assert balanced_cut_indices(mismatched) == {0, 2}
        assert balanced_cut_indices(mismatched, verify_ids=False, strict=False) == {0, 2}
        with pytest.raises(ValueError, match="unbalanced tool history"):
            balanced_cut_indices(mismatched + [Message(role="tool", content=[], tool_call_id="c3")])


class TestSurfaceFingerprintToolCalls:
    def test_fingerprint_includes_tool_calls_and_parts_digest(self):
        part = ToolCallPart(arguments_part='{"x":2}')
        msg = Message.model_construct(
            role="assistant",
            content=[TextPart(text="calling"), part],
            tool_calls=[_tc("c1", "bash", '{"cmd":"ls"}')],
        )
        fp = _surface_fingerprint([_turn("q"), msg])
        assert fp.last_message_tool_calls == (
            ("c1", "bash", '{"cmd":"ls"}'),
            ("", "", '{"x":2}'),
        )
        # ToolCallPart content edits also change the digest even when text is identical.
        msg2 = Message.model_construct(
            role="assistant",
            content=[TextPart(text="calling"), ToolCallPart(arguments_part='{"x":3}')],
            tool_calls=[_tc("c1", "bash", '{"cmd":"ls"}')],
        )
        assert _surface_fingerprint([_turn("q"), msg2]).last_message_tool_calls != fp.last_message_tool_calls
        assert _surface_fingerprint([]).last_message_tool_calls == ()
        assert SurfaceFingerprint(1, 2, "hi").last_message_tool_calls == ()

    async def test_compact_raises_surface_changed_when_tool_arguments_mutate(self):
        tc = _tc("call_1", "bash", '{"cmd":"echo A"}')
        messages = [
            _turn("initial goal"),
            _turn("old assistant reply", "assistant"),
            _turn("latest question"),
            Message(role="assistant", content=[TextPart(text="unchanged text")], tool_calls=[tc]),
        ]

        def mutate_tool_call(_provider: Any, _sp: str, _tools: Any, _history: Any) -> None:
            # Same message count, same visible text — only tool_call arguments change.
            new_tc = _tc("call_1", "bash", '{"cmd":"echo B"}')
            assert len('{"cmd":"echo A"}') == len('{"cmd":"echo B"}')
            messages[-1] = Message(
                role="assistant",
                content=[TextPart(text="unchanged text")],
                tool_calls=[new_tc],
            )

        provider = _StaticProvider("short summary", on_generate=mutate_tool_call)
        with pytest.raises(SurfaceChangedError, match="conversation changed"):
            await SimpleCompaction(
                max_preserved_messages=1, balanced_cuts=False
            ).compact(messages, _fake_llm(provider))

    async def test_compact_succeeds_when_tool_calls_unchanged(self):
        messages = [
            _turn("initial goal"),
            _turn("old assistant reply", "assistant"),
            _turn("latest question"),
            Message(
                role="assistant",
                content=[TextPart(text="answer text")],
                tool_calls=[_tc("call_1", "bash", "{}")],
            ),
        ]
        result = await SimpleCompaction(
            max_preserved_messages=1, balanced_cuts=False
        ).compact(messages, _fake_llm(_StaticProvider("tiny summary")))
        assert result.compaction_id


# ---------------------------------------------------------------------------
# 6. Preserved-first-user note on KV-cache-aligned path
# ---------------------------------------------------------------------------


_FIRST_USER_NOTE = (
    "Note: The initial user goal message is preserved verbatim separately; "
    "reference its constraints briefly without restating it verbatim."
)


class TestPreservedFirstUserAlignedNote:
    def test_prepare_sets_preserved_first_user_flag_and_keeps_instruction_clean(self):
        messages = [
            _turn("INITIAL USER GOAL: build the billing service with strict audit logs"),
            _turn("old assistant 1 " + "a " * 40, "assistant"),
            _turn("old user 2 " + "u " * 40),
            _turn("latest assistant", "assistant"),
            _turn("latest user", "user"),
            _turn("final answer", "assistant"),
        ]
        comp = SimpleCompaction(max_preserved_messages=2)
        prep = comp.prepare(
            messages, aligned_system_prompt="SYS", aligned_tools=[_tool()]
        )
        assert prep.compact_message is not None
        assert prep.summarization_input is not None
        assert prep.preserved_first_user is True
        # Default on manual construction is False for backward compat.
        assert (
            SimpleCompaction.PrepareResult(
                compact_message=None, to_preserve=messages
            ).preserved_first_user
            is False
        )
        # prepare() instruction stays byte-identical to legacy compact_message tail
        # and does NOT embed the dynamic runtime note.
        assert prep.summarization_input.instruction.content == [
            prep.compact_message.content[-1]
        ]
        assert _FIRST_USER_NOTE not in prep.summarization_input.instruction.extract_text(" ")

    async def test_compact_kv_aligned_appends_note_and_preserves_goal_message(self):
        messages = [
            _turn("INITIAL USER GOAL: build the billing service with strict audit logs"),
            _turn("old assistant 1 " + "a " * 40, "assistant"),
            _turn("old user 2 " + "u " * 40),
            _turn("latest question"),
            _turn("latest answer", "assistant"),
        ]
        comp = SimpleCompaction(max_preserved_messages=2)
        base_prep = comp.prepare(
            messages, aligned_system_prompt="SYS", aligned_tools=[_tool()]
        )
        assert base_prep.preserved_first_user is True
        assert base_prep.summarization_input is not None
        base_instruction_before = base_prep.summarization_input.instruction.extract_text(" ")

        for tools in ([_tool()], []):
            provider = _StaticProvider("short aligned summary")
            result = await comp.compact(
                messages,
                _fake_llm(provider),
                aligned_system_prompt="SYS",
                aligned_tools=tools,
            )
            assert result.compaction_id
            assert len(provider.calls) == 1
            sent_history = provider.calls[0]["history"]
            instruction_msg = sent_history[-1]
            instr_text = instruction_msg.extract_text(" ")
            assert _FIRST_USER_NOTE in instr_text
            assert instr_text.startswith(base_instruction_before)
            if tools:
                assert "Do NOT call any tools" in instr_text
            # Original summarization_input.instruction was not mutated.
            assert (
                base_prep.summarization_input.instruction.extract_text(" ")
                == base_instruction_before
            )
            # Initial user goal still preserved verbatim in compacted output.
            assert result.messages[1] is messages[0]
            assert result.messages[1].extract_text(" ") == messages[0].extract_text(" ")

    async def test_no_note_when_first_user_not_preserved_separately(self):
        # System message at index 0 is preserved by the same slot but is NOT a user goal.
        messages = [
            _turn("system instructions", "system"),
            _turn("old user " + "u " * 40),
            _turn("old assistant", "assistant"),
            _turn("latest question"),
            _turn("latest answer", "assistant"),
        ]
        comp = SimpleCompaction(max_preserved_messages=2)
        prep = comp.prepare(messages, aligned_system_prompt="SYS", aligned_tools=[])
        assert prep.compact_message is not None
        assert prep.preserved_first_user is False

        provider = _StaticProvider("small summary")
        result = await comp.compact(
            messages,
            _fake_llm(provider),
            aligned_system_prompt="SYS",
            aligned_tools=[],
        )
        assert result.compaction_id
        instr_text = provider.calls[0]["history"][-1].extract_text(" ")
        assert _FIRST_USER_NOTE not in instr_text

    async def test_ledger_depth_triggers_cascade_prompt_without_summary_tags(
        self, tmp_path: Path
    ):
        ledger = CompactionLedger.for_session(tmp_path, enabled=True)
        for gen in (1, 2, 3):
            ledger.record_start(
                CompactionRecord(
                    compaction_id=f"c{gen}",
                    trigger="auto",
                    started_at=100.0 + gen,
                    shadowed_range=(0, 2),
                    shadowed_tokens=200,
                    summary_tokens=40,
                    preserved_tokens=20,
                    shrank=True,
                    generation=gen,
                )
            )
        # Messages contain NO compaction summary marker/tag at all; ledger alone
        # records 3 prior compactions.
        messages = [
            _turn("initial goal"),
            _turn("old detail " + "x " * 80),
            _turn("old reply " + "y " * 80, "assistant"),
            _turn("recent question"),
            _turn("recent answer", "assistant"),
        ]
        provider = _StaticProvider("cascade merged summary")
        comp = SimpleCompaction(max_preserved_messages=2)
        result = await comp.compact(messages, _fake_llm(provider), ledger=ledger)
        assert result.compaction_id
        sent_text = provider.calls[0]["history"][0].extract_text(" ")
        assert prompts.COMPACT_CASCADE in sent_text
        assert "<!-- compaction_generation: 4 -->" in result.messages[0].extract_text(" ")
