"""Foreground/background LLM request isolation (MiniMax Code §3.5 regression).

These tests pin the behaviour that made the CLI appear hung after ``Start...``:

* background (async) compaction is **never** dispatched in a step prologue, so
  its full-history request can never be sent microseconds before the request
  that renders the user's turn;
* a foreground request always wins the provider slot — an in-flight background
  request is cancelled the moment a turn begins;
* the background request is time-boxed, the task handle is always released, and
  a preemption / timeout / session restart puts the feature on a cooldown
  instead of re-issuing the same bulk request every turn;
* a dedicated ``compaction`` sub-provider is used when declared.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from kosong.chat_provider import TokenUsage
from kosong.message import Message

from kimi_cli.llm import LLM
from kimi_cli.soul import compaction_llm
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.async_compaction import AsyncCompactionManager
from kimi_cli.soul.compaction import CompactionOptions, CompactionResult
from kimi_cli.soul.context import Context
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.request_gate import LLMRequestGate
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.wire.types import TextPart

_COMPACTION_MARKER = "Compact the above agent conversation context"


# ── fakes ────────────────────────────────────────────────────────────────────
class _Stream:
    def __init__(self, text: str, *, reported_input_tokens: int = 100) -> None:
        self._reported_input_tokens = reported_input_tokens
        self._parts = [TextPart(text=text)]
        self._idx = 0

    def __aiter__(self) -> _Stream:
        return self

    async def __anext__(self) -> TextPart:
        if self._idx >= len(self._parts):
            raise StopAsyncIteration
        part = self._parts[self._idx]
        self._idx += 1
        return part

    @property
    def id(self) -> str:
        return "resp_1"

    @property
    def usage(self) -> TokenUsage:
        return TokenUsage(input_other=self._reported_input_tokens, output=10)


def _history_text(history: list[Message]) -> str:
    chunks: list[str] = []
    for msg in history:
        for part in msg.content:
            text = getattr(part, "text", None)
            if isinstance(text, str):
                chunks.append(text)
    return "\n".join(chunks)


def _is_compaction_call(history: list[Message]) -> bool:
    return _COMPACTION_MARKER in _history_text(history)


class _RecordingProvider:
    """Chat provider double that records call order and can block compaction."""

    name = "recording"
    model_name = "mock-model"
    thinking_effort = None

    def __init__(
        self,
        *,
        reply: str = "Done.",
        block_compaction: bool = False,
        reported_input_tokens: int = 100,
    ) -> None:
        self.reply = reply
        self.calls: list[str] = []
        self.compaction_calls = 0
        self.reported_input_tokens = reported_input_tokens
        self.block_compaction = block_compaction
        self.compaction_entered = asyncio.Event()
        self.release_compaction: asyncio.Event | None = None

    async def generate(
        self,
        system_prompt: str,
        tools: list[Any],
        history: list[Message],
    ) -> _Stream:
        if _is_compaction_call(history):
            self.calls.append("compaction")
            self.compaction_calls += 1
            if self.block_compaction:
                self.compaction_entered.set()
                if self.release_compaction is None:
                    self.release_compaction = asyncio.Event()
                await self.release_compaction.wait()
        else:
            self.calls.append("loop")
        return _Stream(self.reply, reported_input_tokens=self.reported_input_tokens)

    def with_thinking(self, effort: Any) -> _RecordingProvider:
        return self


class _SlowCompaction:
    """Compaction protocol double: sleeps, then reports a shrunken result."""

    def __init__(self, delay_s: float = 30.0, *, raise_exc: Exception | None = None) -> None:
        self.delay_s = delay_s
        self.raise_exc = raise_exc
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def compact(
        self,
        messages: list[Message],
        llm: Any,
        *,
        custom_instruction: str = "",
        options: CompactionOptions | None = None,
        **_: Any,
    ) -> CompactionResult:
        self.started.set()
        try:
            await asyncio.sleep(self.delay_s)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        if self.raise_exc is not None:
            raise self.raise_exc
        return CompactionResult(
            messages=[Message(role="user", content=[TextPart(text="summary")])],
            usage=TokenUsage(input_other=1000, output=50),
            compaction_id="cid",
            shadowed_tokens=9000,
        )


class _QuickCompaction:
    def __init__(self) -> None:
        self.calls = 0

    async def compact(
        self,
        messages: list[Message],
        llm: Any,
        *,
        custom_instruction: str = "",
        options: CompactionOptions | None = None,
        **_: Any,
    ) -> CompactionResult:
        self.calls += 1
        return CompactionResult(
            messages=[Message(role="user", content=[TextPart(text="summary")])],
            usage=TokenUsage(input_other=1000, output=50),
            compaction_id="cid",
            shadowed_tokens=9000,
        )


def _msgs(count: int = 6) -> list[Message]:
    return [Message(role="user", content=[TextPart(text=f"m{i}")]) for i in range(count)]


# ── gate ─────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_background_waits_until_foreground_finishes() -> None:
    gate = LLMRequestGate(poll_interval_s=0.005)
    order: list[str] = []

    async def background_worker() -> None:
        async with gate.background():
            order.append("background")

    async with gate.foreground():
        task = asyncio.create_task(background_worker())
        await asyncio.sleep(0.05)
        assert order == []  # still parked behind the foreground request
        order.append("foreground")
    await asyncio.wait_for(task, timeout=1.0)
    assert order == ["foreground", "background"]
    assert gate.stats.background_runs == 1


@pytest.mark.asyncio
async def test_foreground_preempts_inflight_background_request() -> None:
    gate = LLMRequestGate(poll_interval_s=0.005)
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def background_worker() -> None:
        async with gate.background():
            entered.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise

    task = asyncio.create_task(background_worker())
    await asyncio.wait_for(entered.wait(), timeout=1.0)

    async with gate.foreground():
        await asyncio.sleep(0)
        assert cancelled.is_set() or task.done()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert gate.stats.preemptions == 1
    assert not gate.background_active


@pytest.mark.asyncio
async def test_only_one_background_request_at_a_time() -> None:
    gate = LLMRequestGate(poll_interval_s=0.005)
    order: list[int] = []

    async def worker(idx: int) -> None:
        async with gate.background():
            order.append(idx)
            await asyncio.sleep(0.02)

    await asyncio.gather(worker(1), worker(2))
    assert order == [1, 2]


# ── manager ──────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_preemption_cancels_background_and_applies_cooldown() -> None:
    gate = LLMRequestGate(poll_interval_s=0.005)
    compaction = _SlowCompaction(delay_s=30.0)
    manager = AsyncCompactionManager(
        compaction,  # type: ignore[arg-type]
        gate=gate,
        preempt_cooldown_s=60.0,
    )
    llm = LLM(chat_provider=_RecordingProvider(), max_context_size=10_000, capabilities=set())

    assert manager.maybe_start(history=_msgs(), token_count=9_000, llm=llm) is True
    await asyncio.wait_for(compaction.started.wait(), timeout=1.0)
    assert manager.is_running

    # An interactive request begins -> the background request is cancelled.
    async with gate.foreground():
        await asyncio.sleep(0.05)
    assert compaction.cancelled.is_set()
    assert manager.is_running is False  # task handle released by the done callback
    assert manager.preempted is True
    assert "preempted" in (manager.last_error or "")
    assert manager.blocked_reason is not None
    # Cooldown suppresses an immediate re-start on the very next turn.
    assert manager.should_start(9_500, 10_000, len(_msgs()) + 1) is False


@pytest.mark.asyncio
async def test_background_request_is_time_boxed() -> None:
    manager = AsyncCompactionManager(
        _SlowCompaction(delay_s=30.0),  # type: ignore[arg-type]
        request_timeout_s=0.05,
        preempt_cooldown_s=30.0,
    )
    llm = LLM(chat_provider=_RecordingProvider(), max_context_size=10_000, capabilities=set())
    assert manager.maybe_start(history=_msgs(), token_count=9_000, llm=llm) is True
    for _ in range(200):
        if not manager.is_running:
            break
        await asyncio.sleep(0.01)
    assert manager.is_running is False
    assert "timeout" in (manager.last_error or "")
    assert manager.has_ready is False
    assert manager.blocked_reason is not None


@pytest.mark.asyncio
async def test_task_handle_released_after_success() -> None:
    compaction = _QuickCompaction()
    manager = AsyncCompactionManager(compaction)  # type: ignore[arg-type]
    llm = LLM(chat_provider=_RecordingProvider(), max_context_size=10_000, capabilities=set())
    assert manager.maybe_start(history=_msgs(), token_count=9_000, llm=llm) is True
    for _ in range(200):
        if manager.has_ready:
            break
        await asyncio.sleep(0.01)
    assert manager.has_ready is True
    assert manager.is_running is False
    assert compaction.calls == 1


@pytest.mark.asyncio
async def test_explicit_cancel_does_not_arm_a_cooldown() -> None:
    """``/clear`` / manual ``/compact`` / shutdown must not suppress the feature."""
    compaction = _SlowCompaction(delay_s=30.0)
    manager = AsyncCompactionManager(
        compaction,  # type: ignore[arg-type]
        preempt_cooldown_s=60.0,
    )
    llm = LLM(chat_provider=_RecordingProvider(), max_context_size=10_000, capabilities=set())
    assert manager.maybe_start(history=_msgs(), token_count=9_000, llm=llm) is True
    await asyncio.wait_for(compaction.started.wait(), timeout=1.0)

    await manager.cancel()
    assert compaction.cancelled.is_set()
    assert manager.is_running is False
    assert manager.preempted is False
    assert manager.blocked_reason is None
    # An explicit reset also lifts a previously armed cooldown.
    manager.pause_for(60, reason="preempted")
    assert manager.blocked_reason == "preempted"
    manager.reset_watermark()
    assert manager.blocked_reason is None


@pytest.mark.asyncio
async def test_pause_and_clear_pause() -> None:
    manager = AsyncCompactionManager(_QuickCompaction())  # type: ignore[arg-type]
    llm = LLM(chat_provider=_RecordingProvider(), max_context_size=10_000, capabilities=set())
    manager.pause_for(60, reason="session restart")
    assert manager.blocked_reason == "session restart"
    assert manager.should_start(9_000, 10_000, 6) is False
    assert manager.maybe_start(history=_msgs(), token_count=9_000, llm=llm) is False
    manager.clear_pause()
    assert manager.should_start(9_000, 10_000, 6) is True


@pytest.mark.asyncio
async def test_trigger_uses_interactive_window_not_dedicated_provider_window() -> None:
    """A dedicated compaction provider must not move the L_soft trigger."""
    manager = AsyncCompactionManager(_QuickCompaction())  # type: ignore[arg-type]
    dedicated = LLM(
        chat_provider=_RecordingProvider(), max_context_size=1_000, capabilities=set()
    )
    # 6_500 tokens is 65% of the interactive 10k window -> trigger.
    assert manager.maybe_start(
        history=_msgs(), token_count=6_500, llm=dedicated, max_context_size=10_000
    ) is True
    # Without an explicit window the *dedicated* 1k window governs (soft = 600).
    manager2 = AsyncCompactionManager(_QuickCompaction())  # type: ignore[arg-type]
    assert manager2.maybe_start(history=_msgs(), token_count=500, llm=dedicated) is False
    manager3 = AsyncCompactionManager(_QuickCompaction())  # type: ignore[arg-type]
    assert manager3.maybe_start(history=_msgs(), token_count=650, llm=dedicated) is True


# ── dedicated provider resolution ────────────────────────────────────────────
def test_compaction_llm_resolver_uses_registered_factory() -> None:
    sentinel = object()
    calls: list[str] = []

    def factory(role: str) -> Any:
        calls.append(role)
        return sentinel if role == "compaction" else None

    compaction_llm.set_compaction_llm_factory(factory)
    try:
        assert compaction_llm.resolve_compaction_llm("compaction") is sentinel
        # Cached: one factory call per role, even across many turns.
        assert compaction_llm.resolve_compaction_llm("compaction") is sentinel
        assert calls == ["compaction"]
        # Explicit opt-outs never touch the factory.
        for role in (None, "", "off", "none", "interactive"):
            assert compaction_llm.resolve_compaction_llm(role) is None
        assert calls == ["compaction"]
    finally:
        compaction_llm.clear_compaction_llm_factory()
    assert compaction_llm.resolve_compaction_llm("compaction") is None


def test_compaction_llm_resolver_is_failure_isolated() -> None:
    def broken(role: str) -> Any:
        raise RuntimeError("bad provider json")

    compaction_llm.set_compaction_llm_factory(broken)
    try:
        assert compaction_llm.resolve_compaction_llm("compaction") is None
        assert "bad provider json" in (compaction_llm.resolution_failure("compaction") or "")
    finally:
        compaction_llm.clear_compaction_llm_factory()


# ── soul integration ─────────────────────────────────────────────────────────
def _build_soul(
    runtime: Runtime,
    tmp_path: Path,
    provider: _RecordingProvider,
    *,
    max_context_size: int = 10_000,
    loop_control_updates: dict[str, Any] | None = None,
) -> KimiSoul:
    if loop_control_updates:
        runtime.config.loop_control = runtime.config.loop_control.model_copy(
            update=loop_control_updates
        )
    runtime.llm = LLM(
        chat_provider=provider,  # type: ignore[arg-type]
        max_context_size=max_context_size,
        capabilities=set(),
    )
    agent = Agent(
        name="Isolation Test Agent",
        system_prompt="Base system instructions.",
        toolset=KimiToolset(),
        runtime=runtime,
    )
    ctx = Context(file_backend=tmp_path / "context.jsonl")
    return KimiSoul(agent, context=ctx)


@pytest.mark.asyncio
async def test_step_prologue_never_dispatches_background_compaction(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The turn's own request must be the first thing the provider sees."""
    from kimi_cli.soul import kimisoul as kimisoul_module

    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    provider = _RecordingProvider(reply="Hello!", reported_input_tokens=70_000)
    soul = _build_soul(
        runtime,
        tmp_path,
        provider,
        max_context_size=100_000,
        loop_control_updates={
            "async_compaction_enabled": True,
            "async_compaction_soft_ratio": 0.6,
            "compaction_trigger_ratio": 0.95,
            "reserved_context_size": 100,
            "context_pruning_enabled": False,
            "todo_compact_injection_enabled": False,
        },
    )
    # Pre-load the context above L_soft (60% of 100k) but below the hard limit
    # (95% ratio capped by the 15% output reserve + margin -> ~81k).
    await soul._context.append_message(
        Message(role="user", content=[TextPart(text="history " * 400)])
    )
    await soul._context.update_token_count(70_000)
    await soul._turn(Message(role="user", content="Hello"))
    assert provider.calls, "the turn never reached the provider"
    assert provider.calls[0] == "loop", (
        "background compaction must not be dispatched before the turn's own request"
    )
    # ...but it IS dispatched once the turn resolves, so the feature still works.
    assert soul.async_compaction.is_running or soul.async_compaction.has_ready
    for _ in range(200):
        if provider.compaction_calls:
            break
        await asyncio.sleep(0.01)
    assert provider.compaction_calls >= 1
    await soul.async_compaction.cancel()


@pytest.mark.asyncio
async def test_new_turn_preempts_running_background_compaction(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A user turn that starts while compaction is running must not queue behind it."""
    from kimi_cli.soul import kimisoul as kimisoul_module

    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    provider = _RecordingProvider(
        reply="Hello!", block_compaction=True, reported_input_tokens=70_000
    )
    soul = _build_soul(
        runtime,
        tmp_path,
        provider,
        max_context_size=100_000,
        loop_control_updates={
            "async_compaction_enabled": True,
            "async_compaction_soft_ratio": 0.6,
            "compaction_trigger_ratio": 0.95,
            "reserved_context_size": 100,
            "context_pruning_enabled": False,
            "todo_compact_injection_enabled": False,
        },
    )
    await soul._context.append_message(
        Message(role="user", content=[TextPart(text="history " * 400)])
    )
    await soul._context.update_token_count(70_000)
    await soul._turn(Message(role="user", content="Hello"))
    await asyncio.wait_for(provider.compaction_entered.wait(), timeout=2.0)
    assert soul.async_compaction.is_running
    calls_before = len(provider.calls)
    # Second turn: must complete promptly even though the bulk request is blocked.
    await asyncio.wait_for(
        soul._turn(Message(role="user", content="Second")), timeout=5.0
    )
    assert provider.calls[calls_before] == "loop"
    assert soul._request_gate.stats.preemptions >= 1
    await soul.async_compaction.cancel()


# ── hard-threshold anchoring (1M context must not compact at 60%) ─────────────
def test_soft_threshold_anchors_to_the_hard_boundary() -> None:
    mgr = AsyncCompactionManager(_QuickCompaction(), soft_trigger_ratio=0.9)
    # ds_flash preset: 1M window, hard boundary 800K -> background pre-compaction
    # starts one 20K safety margin before, not at the old 60% (600K).
    assert mgr.soft_threshold(1_000_000, hard_threshold=800_000) == 780_000
    assert mgr.should_start(600_000, 1_000_000, 6, hard_threshold=800_000) is False
    assert mgr.should_start(780_000, 1_000_000, 6, hard_threshold=800_000) is True


def test_soft_trigger_never_fires_at_or_above_the_hard_boundary() -> None:
    mgr = AsyncCompactionManager(_QuickCompaction(), soft_trigger_ratio=0.9)
    assert mgr.should_start(800_000, 1_000_000, 6, hard_threshold=800_000) is False
    assert mgr.should_start(850_000, 1_000_000, 6, hard_threshold=800_000) is False


def test_explicit_low_soft_ratio_still_arms_earlier() -> None:
    mgr = AsyncCompactionManager(_QuickCompaction(), soft_trigger_ratio=0.3)
    # e2e config: 40K window, hard boundary 31_808 -> min(12K, 31_808-4_096) = 12K.
    assert mgr.soft_threshold(40_000, hard_threshold=31_808) == 12_000


def test_maybe_start_accepts_hard_threshold() -> None:
    mgr = AsyncCompactionManager(_QuickCompaction(), soft_trigger_ratio=0.9)
    llm = LLM(chat_provider=_RecordingProvider(), max_context_size=1_000_000, capabilities=set())
    assert (
        mgr.maybe_start(
            history=_msgs(),
            token_count=600_000,
            llm=llm,
            max_context_size=1_000_000,
            hard_threshold=800_000,
        )
        is False
    )


def test_default_config_soft_ratio_does_not_compact_at_60_percent() -> None:
    from kimi_cli.config import LoopControl

    loop = LoopControl()
    assert loop.async_compaction_soft_ratio == 0.9
