"""Unit tests for Wave 2A: bounded compaction summary, AsyncCompactionManager & ConstraintLedger."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from kosong.chat_provider import TokenUsage
from kosong.message import Message

from kimi_cli.soul.async_compaction import (
    AsyncCompactionManager,
    fingerprint_history_prefix,
)
from kimi_cli.soul.compaction import (
    CompactionOptions,
    CompactionResult,
    SimpleCompaction,
    _truncate_summary_parts,
    compute_summary_token_cap,
)
from kimi_cli.soul.constraint_ledger import (
    CONSTRAINT_BLOCK_HEADER,
    ConstraintLedger,
)
from kimi_cli.utils.tokens import count_tokens
from kimi_cli.wire.types import TextPart


class _FakeLLM:
    def __init__(self, max_context_size: int = 100_000) -> None:
        self.max_context_size = max_context_size
        self.chat_provider = object()


def _msg(role: str, text: str) -> Message:
    return Message(role=role, content=[TextPart(text=text)])


def test_compute_summary_token_cap_respects_soft_ratio_and_hard_cap() -> None:
    # 0.6 * 100_000 = 60_000; 0.2 * 60_000 = 12_000 (< 25_000)
    assert compute_summary_token_cap(100_000) == 12_000
    # 0.6 * 500_000 = 300_000; 0.2 * 300_000 = 60_000 -> capped at 25_000
    assert compute_summary_token_cap(500_000) == 25_000
    # Very small window still has a safe floor (512)
    assert compute_summary_token_cap(1_000) == 512


def test_truncate_summary_parts_enforces_token_budget() -> None:
    long_text = "word " * 3000
    parts = [TextPart(text=long_text)]
    bounded = _truncate_summary_parts(parts, max_tokens=200)
    joined = "".join(p.text for p in bounded if isinstance(p, TextPart))
    assert count_tokens(joined) <= 200
    assert "truncated" in joined.lower()


def test_constraint_ledger_lifecycle_persistence_and_budget(tmp_path: Path) -> None:
    ledger = ConstraintLedger.for_session(tmp_path)
    c1 = ledger.add("Always run syntax_check.py after editing Python files", kind="constraint")
    c2 = ledger.add("Correction: use orjson instead of stdlib json", kind="correction")
    q1 = ledger.add("Open question: should we support IPv6?", kind="open_question", expiry_condition="phase2_done")

    # Deduplication of identical active constraint
    c1_dup = ledger.add("Always run syntax_check.py after editing Python files", kind="constraint")
    assert c1_dup.id == c1.id

    # Supersession links old -> new
    c2_new = ledger.supersede(c2.id, "Correction: use msgspec for binary indices and orjson for JSON")
    assert c2_new is not None
    assert ledger.get(c2.id).status == "superseded"
    assert ledger.get(c2.id).superseded_by_id == c2_new.id
    assert c2_new.supersedes_id == c2.id

    # Closing & expiry
    assert ledger.expire_matching("phase2_done", reason="phase 2 shipped") == 1
    assert ledger.get(q1.id).status == "expired"
    assert ledger.get(q1.id).closing_reason == "phase 2 shipped"

    # Reload from disk preserves exact state
    reloaded = ConstraintLedger.for_session(tmp_path)
    active_ids = [e.id for e in reloaded.active_entries()]
    assert active_ids == [c1.id, c2_new.id]

    # Prompt rendering never uses <system-reminder> and stays strictly under budget
    rendered = reloaded.render_for_prompt(max_tokens=500)
    assert CONSTRAINT_BLOCK_HEADER in rendered
    assert "<system-reminder>" not in rendered
    assert count_tokens(rendered) <= 500
    assert "syntax_check.py" in rendered
    assert "msgspec" in rendered


def test_constraint_ledger_strict_500_token_cap() -> None:
    ledger = ConstraintLedger(None)
    for idx in range(40):
        ledger.add(
            f"Never break invariant number {idx} in module alpha_beta_gamma_{idx} when refactoring",
            kind="constraint",
        )
    rendered = ledger.render_for_prompt(max_tokens=500)
    assert count_tokens(rendered) <= 500
    assert CONSTRAINT_BLOCK_HEADER in rendered
    assert "<system-reminder>" not in rendered


def test_constraint_ledger_extract_from_user_message() -> None:
    ledger = ConstraintLedger(None)
    user_text = (
        "Actually, use loopback TCP instead of Unix sockets.\n"
        "Always close SQLite handles cleanly on Windows.\n"
        "```python\n"
        "# Never do this inside a code block\n"
        "```\n"
        "What time is it?"
    )
    entries = ledger.extract_from_user_message(user_text, source_turn=4)
    texts = [e.text for e in entries]
    assert any("loopback TCP" in t for t in texts)
    assert any("SQLite handles" in t for t in texts)
    assert not any("code block" in t for t in texts)
    assert not any("What time" in t for t in texts)


@pytest.mark.asyncio
async def test_async_compaction_nonblocking_swap_preserves_tail() -> None:
    gate = asyncio.Event()

    class _FakeCompaction:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def compact(
            self,
            messages: list[Message],
            llm: Any,
            *,
            custom_instruction: str = "",
            options: CompactionOptions | None = None,
            **kwargs: Any,
        ) -> CompactionResult:
            self.calls.append({"len": len(messages), "options": options, "kwargs": kwargs})
            await gate.wait()
            summary = _msg("user", "Compacted summary of turns 0..3")
            preserved_tail = list(messages[-1:])
            return CompactionResult(
                messages=[summary, *preserved_tail],
                usage=TokenUsage(input_other=5000, output=100),
                compaction_id="cid_async_1",
                shadowed_tokens=4500,
            )

    fake_comp = _FakeCompaction()
    mgr = AsyncCompactionManager(fake_comp, enabled=True, soft_trigger_ratio=0.6)
    llm = _FakeLLM(max_context_size=100_000)
    history = [
        _msg("user", "turn 0"),
        _msg("assistant", "reply 0"),
        _msg("user", "turn 1"),
        _msg("assistant", "reply 1"),
    ]

    # Below soft threshold -> does not start
    assert not mgr.maybe_start(history=history, token_count=50_000, llm=llm)
    assert mgr.state == "idle"

    # Crosses soft threshold -> starts in background without blocking
    assert mgr.maybe_start(history=history, token_count=65_000, llm=llm)
    assert mgr.state == "running"

    # Duplicate trigger while running is ignored
    assert not mgr.maybe_start(history=history, token_count=70_000, llm=llm)

    # New turns arrive while background compaction is running
    history.append(_msg("user", "turn 2 while compacting"))
    history.append(_msg("assistant", "reply 2 while compacting"))

    # Finish background compaction
    gate.set()
    pending = await mgr.await_ready(timeout=2.0)
    assert pending is not None
    assert mgr.state == "ready"
    assert fake_comp.calls[0]["options"].max_summary_tokens == 12_000

    # Swap at turn boundary preserves appended tail verbatim
    swapped = mgr.consume_if_compatible(history)
    assert swapped is not None
    merged, info = swapped
    assert info.compaction_id == "cid_async_1"
    texts = [m.content[0].text for m in merged]
    assert texts[0] == "Compacted summary of turns 0..3"
    assert texts[1] == "reply 1"
    assert texts[2] == "turn 2 while compacting"
    assert texts[3] == "reply 2 while compacting"
    assert mgr.state == "idle"


@pytest.mark.asyncio
async def test_async_compaction_discards_stale_summary_if_prefix_mutated() -> None:
    class _InstantCompaction:
        async def compact(self, messages: list[Message], llm: Any, **kwargs: Any) -> CompactionResult:
            return CompactionResult(
                messages=[_msg("user", "summary")],
                usage=TokenUsage(input_other=1000, output=50),
                compaction_id="cid_stale",
                shadowed_tokens=900,
            )

    mgr = AsyncCompactionManager(_InstantCompaction(), soft_trigger_ratio=0.6)
    llm = _FakeLLM(max_context_size=10_000)
    history = [_msg("user", "a"), _msg("assistant", "b"), _msg("user", "c")]
    assert mgr.maybe_start(history=history, token_count=7_000, llm=llm)
    assert await mgr.await_ready(timeout=2.0) is not None

    # Mutate prefix (simulating manual /compact or /clear)
    mutated = [_msg("user", "DIFFERENT"), _msg("assistant", "b"), _msg("user", "c")]
    assert fingerprint_history_prefix(history) != fingerprint_history_prefix(mutated)
    assert mgr.consume_if_compatible(mutated) is None


@pytest.mark.asyncio
async def test_simple_compaction_injects_constraints_as_plain_text(monkeypatch: pytest.MonkeyPatch) -> None:
    import kosong

    async def _fake_step(**kwargs: Any) -> Any:
        class _Res:
            message = _msg("assistant", "Short summary of prior work.")
            usage = TokenUsage(input_other=2000, output=20)

        return _Res()

    monkeypatch.setattr(kosong, "step", _fake_step)

    ledger = ConstraintLedger(None)
    ledger.add("Always run pytest before finishing", kind="constraint")
    comp = SimpleCompaction(max_preserved_messages=1)
    history = [
        _msg("user", "A " * 400),
        _msg("assistant", "B " * 400),
        _msg("user", "C " * 400),
        _msg("assistant", "D " * 400),
    ]
    res = await comp.compact(
        history,
        _FakeLLM(max_context_size=100_000),  # type: ignore[arg-type]
        constraints_loader=lambda: ledger.render_for_prompt(max_tokens=500),
    )
    summary_msg = res.messages[0]
    joined = "\n".join(p.text for p in summary_msg.content if isinstance(p, TextPart))
    assert CONSTRAINT_BLOCK_HEADER in joined
    assert "Always run pytest before finishing" in joined
    assert "<system-reminder>" not in joined
