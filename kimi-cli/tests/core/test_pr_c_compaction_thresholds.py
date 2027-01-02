"""Phase 3 (PR-C / Item 1): window-ratio compaction defaults and hardening.

Covers:
1. ``_create_config`` worker defaults apply bounded soft token thresholds
   (50K compaction / 24K prune) while preserving explicit ``loop_control``
   overrides (including explicit 0) and rejecting ``None`` / ``-1``.
2. Ratio/reserve threshold math (0.75 / 0.80 / 0.85), ``soft_token_threshold``
   ``None`` degradation, and ``_compaction_threshold`` invalid-window guard.
3. Post-compaction hysteresis against bounce-back near the threshold, and the
   provider-overflow force-compact-and-retry loop (with ledger + failure
   isolation) when ``compaction_soft_token_threshold == 0``.
4. Balanced tool-pairing cut integrity and non-empty tool contents under both
   the ratio-only (explicit ``soft_token_threshold=0``) and worker soft-ceiling
   compaction paths.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import kimix.base as base
import orjson
import pytest
from kimix.utils.config import (
    _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD,
    _WORKER_COST_DEFAULTS,
    _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD,
    _apply_worker_cost_defaults,
    _create_config,
)
from pydantic import ValidationError

from kimi_cli.config import LoopControl
from kimi_cli.llm import LLM
from kimi_cli.soul import run_soul
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.compaction import (
    CompactionOptions,
    CompactMode,
    SimpleCompaction,
    should_auto_compact,
)
from kimi_cli.soul.compaction_ledger import CompactionLedger
from kimi_cli.soul.context import Context
from kimi_cli.soul.context_budget import compaction_threshold, context_reserve
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.tool_pairing import balanced_cut_indices, validate_tool_call_pairing
from kimi_cli.utils.aioqueue import QueueShutDown
from kimi_cli.utils.tokens import count_message_tokens
from kimi_cli.wire import Wire
from kosong.chat_provider import APIStatusError, StreamedMessagePart, ThinkingEffort, TokenUsage
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import Tool
from kosong.tooling.simple import SimpleToolset


@pytest.fixture(autouse=True)
def _isolate_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(base, "_default_non_interactive", None, raising=False)
    monkeypatch.setattr(base, "_default_thinking_effort", None, raising=False)
    monkeypatch.setattr(base, "_default_adaptive_reasoning", None, raising=False)
    monkeypatch.setattr(base, "_default_token_budget", None, raising=False)
    monkeypatch.delenv("KIMIX_NON_INTERACTIVE", raising=False)
    monkeypatch.delenv("KIMIX_THINKING_EFFORT", raising=False)
    monkeypatch.delenv("KIMIX_ADAPTIVE_REASONING", raising=False)


# ---------------------------------------------------------------------------
# 1. _create_config integration and _apply_worker_cost_defaults hardening
# ---------------------------------------------------------------------------


def _provider_dict(loop_control: dict[str, Any] | None = None) -> dict[str, Any]:
    provider: dict[str, Any] = {
        "type": "openai_legacy",
        "url": "http://127.0.0.1:1/v1",
        "model": "pr-c-test-model",
        "api_key": "sk-test",
        "max_context_size": 1_000_000,
    }
    if loop_control is not None:
        provider["loop_control"] = loop_control
    return provider


def test_create_config_worker_defaults_apply_bounded_soft_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD == 8_000
    assert _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD == 120_000

    # ``non_interactive=True`` from CLI/env default with NO ``loop_control`` block.
    monkeypatch.setattr(base, "_default_non_interactive", True)
    provider = _provider_dict()
    assert "loop_control" not in provider
    cfg, _ = _create_config(provider)
    lc = cfg.loop_control
    assert lc.non_interactive is True
    assert lc.compaction_soft_token_threshold == 120_000
    assert lc.prune_soft_token_threshold == 8_000
    assert lc.async_compaction_enabled is False
    assert lc.task_token_budget is None
    assert lc.tool_output_max_bytes == 32_768
    assert lc.deferred_catalog_extensions_only is True
    assert lc.skill_catalog_include_builtin is False
    assert lc.convergence_gate_enabled is True
    # Percentage ratios remain as backstops, bounded by the soft ceilings.
    assert lc.prune_trigger_ratio == 0.70
    assert lc.compaction_trigger_ratio == 0.80
    assert (
        compaction_threshold(
            1_000_000,
            trigger_ratio=lc.compaction_trigger_ratio,
            reserved_context_size=lc.reserved_context_size,
            soft_token_threshold=lc.compaction_soft_token_threshold,
        )
        == 120_000
    )

    # Also when ``non_interactive`` is pinned inside ``loop_control``.
    cfg2, _ = _create_config(_provider_dict({"non_interactive": True}))
    lc2 = cfg2.loop_control
    assert lc2.non_interactive is True
    assert lc2.compaction_soft_token_threshold == 120_000
    assert lc2.prune_soft_token_threshold == 8_000
    assert lc2.async_compaction_enabled is False
    assert lc2.task_token_budget is None
    assert lc2.tool_output_max_bytes == 32_768

    # Explicit 0 soft thresholds still override worker defaults to ratio-only.
    cfg_zero, _ = _create_config(
        _provider_dict(
            {
                "non_interactive": True,
                "compaction_soft_token_threshold": 0,
                "prune_soft_token_threshold": 0,
            }
        )
    )
    assert cfg_zero.loop_control.compaction_soft_token_threshold == 0
    assert cfg_zero.loop_control.prune_soft_token_threshold == 0

    # Interactive runs keep interactive defaults (no worker cost overrides).
    monkeypatch.setattr(base, "_default_non_interactive", False)
    cfg_i, _ = _create_config(_provider_dict())
    assert cfg_i.loop_control.non_interactive is False
    assert cfg_i.loop_control.compaction_soft_token_threshold == 0
    assert cfg_i.loop_control.prune_soft_token_threshold == 48_000
    assert cfg_i.loop_control.tool_output_max_bytes == 0
    assert cfg_i.loop_control.convergence_gate_enabled is False
    assert cfg_i.loop_control.deferred_catalog_extensions_only is False
    assert cfg_i.loop_control.skill_catalog_include_builtin is True


def test_create_config_explicit_loop_control_overrides_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(base, "_default_non_interactive", True)
    cfg, _ = _create_config(
        _provider_dict(
            {
                "compaction_soft_token_threshold": 50_000,
                "prune_soft_token_threshold": 24_000,
                "async_compaction_enabled": True,
                "compaction_trigger_ratio": 0.75,
            }
        )
    )
    lc = cfg.loop_control
    assert lc.non_interactive is True
    assert lc.compaction_soft_token_threshold == 50_000
    assert lc.prune_soft_token_threshold == 24_000
    assert lc.async_compaction_enabled is True
    assert lc.compaction_trigger_ratio == 0.75

    # Explicit 0 is also a key-present override (never treated as missing).
    cfg_zero, _ = _create_config(
        _provider_dict(
            {
                "non_interactive": True,
                "compaction_soft_token_threshold": 0,
                "prune_soft_token_threshold": 0,
            }
        )
    )
    assert cfg_zero.loop_control.compaction_soft_token_threshold == 0
    assert cfg_zero.loop_control.prune_soft_token_threshold == 0


@pytest.mark.parametrize(
    "field",
    ["compaction_soft_token_threshold", "prune_soft_token_threshold"],
)
@pytest.mark.parametrize("bad_value", [None, -1])
def test_create_config_invalid_soft_thresholds_raise_validation_error(
    field: str, bad_value: object
) -> None:
    with pytest.raises(ValidationError):
        _create_config(
            _provider_dict({"non_interactive": True, field: bad_value})
        )


def test_apply_worker_cost_defaults_skips_none_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(_WORKER_COST_DEFAULTS, "compaction_soft_token_threshold", None)
    lc = LoopControl(non_interactive=True, compaction_soft_token_threshold=12_345)
    _apply_worker_cost_defaults(lc, {})
    assert lc.compaction_soft_token_threshold == 12_345
    assert lc.prune_soft_token_threshold == 8_000

    # Explicit config entries always win over defaults.
    lc2 = LoopControl(non_interactive=True, tool_output_max_bytes=65_536)
    _apply_worker_cost_defaults(lc2, {"tool_output_max_bytes": 65_536})
    assert lc2.tool_output_max_bytes == 65_536


@pytest.mark.parametrize("error_type", [TypeError, ValueError])
def test_apply_worker_cost_defaults_does_not_swallow_assignment_errors(
    error_type: type[Exception],
) -> None:
    class _StrictLoopControl:
        non_interactive = True

        def __setattr__(
            self, name: str, value: object, _exc: type[Exception] = error_type
        ) -> None:
            raise _exc(f"invalid assignment {name}={value}")

    with pytest.raises(error_type, match="invalid assignment"):
        _apply_worker_cost_defaults(_StrictLoopControl(), {})


# ---------------------------------------------------------------------------
# 2. Threshold math, None soft threshold, invalid-window guard
# ---------------------------------------------------------------------------


def _soul_with_llm(
    *,
    window: Any = 200_000,
    max_tokens: int | None = 64_000,
    reserved: int = 75_000,
    ratio: float = 0.8,
    soft_threshold: int = 0,
    llm_none: bool = False,
) -> KimiSoul:
    soul = object.__new__(KimiSoul)
    soul._loop_control = LoopControl(
        reserved_context_size=reserved,
        compaction_trigger_ratio=ratio,
        compaction_soft_token_threshold=soft_threshold,
    )
    provider = SimpleNamespace(
        name="fake",
        model_name="fake-model",
        _generation_kwargs={"max_tokens": max_tokens} if max_tokens is not None else {},
    )
    llm = None if llm_none else SimpleNamespace(
        chat_provider=provider,
        max_context_size=window,
    )
    soul._runtime = SimpleNamespace(
        llm=llm,
        config=SimpleNamespace(max_tokens=max_tokens),
    )
    return soul


# Literal expected values (not re-derived from context_reserve in the assertion)
# so a change to the reserve policy cannot silently pass both sides.
# Reserve derivation for reserved_context_size=75_000:
#   * 128K window: policy floor = min(75K, 25%*128K=32K) = 32K > output cap
#     (15%*128K=19,200) + 4,096 margin (23,296), so W - reserve = 96,000.
#   * 1M window: margin = 20,000.
#     - max_tokens=8K: 8K + 20K = 28K < 75K policy floor -> W - reserve = 925K.
#     - max_tokens=64K: 64K + 20K = 84K > 75K -> W - reserve = 916K.
#     - max_tokens=250K: output reserve capped at 15% (150K) + 20K margin = 170K
#       -> W - reserve = 830K, clamping 0.85 * 1M = 850K down to 830K.
_LITERAL_THRESHOLDS: dict[tuple[int, int], dict[float, int]] = {
    (128_000, 8_000): {0.75: 96_000, 0.80: 96_000, 0.85: 96_000},
    (128_000, 64_000): {0.75: 96_000, 0.80: 96_000, 0.85: 96_000},
    (128_000, 250_000): {0.75: 96_000, 0.80: 96_000, 0.85: 96_000},
    (1_000_000, 8_000): {0.75: 750_000, 0.80: 800_000, 0.85: 850_000},
    (1_000_000, 64_000): {0.75: 750_000, 0.80: 800_000, 0.85: 850_000},
    (1_000_000, 250_000): {0.75: 750_000, 0.80: 800_000, 0.85: 830_000},
}


@pytest.mark.parametrize("window,max_tokens", list(_LITERAL_THRESHOLDS))
@pytest.mark.parametrize("ratio", [0.75, 0.80, 0.85])
def test_threshold_math_window_and_max_tokens(
    window: int, max_tokens: int, ratio: float
) -> None:
    expected = _LITERAL_THRESHOLDS[(window, max_tokens)][ratio]
    kwargs = {
        "trigger_ratio": ratio,
        "reserved_context_size": 75_000,
        "max_tokens": max_tokens,
    }

    assert compaction_threshold(window, soft_token_threshold=0, **kwargs) == expected
    assert compaction_threshold(window, soft_token_threshold=None, **kwargs) == expected

    # should_auto_compact also tolerates soft_token_threshold=None and 0.
    assert should_auto_compact(expected, window, soft_token_threshold=0, **kwargs) is True
    assert should_auto_compact(expected, window, soft_token_threshold=None, **kwargs) is True
    assert should_auto_compact(expected - 1, window, soft_token_threshold=0, **kwargs) is False
    assert should_auto_compact(expected - 1, window, soft_token_threshold=None, **kwargs) is False

    soul = _soul_with_llm(
        window=window, max_tokens=max_tokens, reserved=75_000, ratio=ratio, soft_threshold=0
    )
    assert soul._compaction_threshold() == expected
    # Even if None bypasses Pydantic validation on LoopControl, soul degrades to 0.
    soul._loop_control.compaction_soft_token_threshold = None  # type: ignore[assignment]
    assert soul._compaction_threshold() == expected


def test_one_million_window_085_ratio_clamped_to_830k_by_reserve() -> None:
    reserve = context_reserve(
        1_000_000, reserved_context_size=75_000, max_tokens=250_000
    )
    assert reserve == 170_000
    assert min(850_000, 1_000_000 - reserve) == 830_000
    assert (
        compaction_threshold(
            1_000_000,
            trigger_ratio=0.85,
            reserved_context_size=75_000,
            max_tokens=250_000,
            soft_token_threshold=0,
        )
        == 830_000
    )


def test_zero_soft_threshold_disables_fixed_ceiling_but_positive_still_caps() -> None:
    common = {
        "trigger_ratio": 0.80,
        "reserved_context_size": 75_000,
        "max_tokens": 8_000,
    }
    # At 60K tokens on a 1M window, fixed 50K used to compact; 0 or None does not.
    assert not should_auto_compact(60_000, 1_000_000, soft_token_threshold=0, **common)
    assert not should_auto_compact(60_000, 1_000_000, soft_token_threshold=None, **common)
    assert should_auto_compact(60_000, 1_000_000, soft_token_threshold=50_000, **common)
    assert compaction_threshold(1_000_000, soft_token_threshold=50_000, **common) == 50_000


@pytest.mark.parametrize(
    "window",
    [0, -1, -128_000, True, False, None, 128_000.0, "128000"],
)
def test_soul_compaction_threshold_invalid_window_never_triggers(window: Any) -> None:
    soul = _soul_with_llm(window=window)
    threshold = soul._compaction_threshold()
    assert threshold == sys.maxsize
    assert threshold > 10_000_000_000


def test_soul_compaction_threshold_without_llm_is_maxsize() -> None:
    soul = _soul_with_llm(llm_none=True)
    assert soul._compaction_threshold() == sys.maxsize


# ---------------------------------------------------------------------------
# 3. Hysteresis bounce-back and overflow force-compact-and-retry
# ---------------------------------------------------------------------------


def test_bounce_back_compaction_does_not_reset_no_progress() -> None:
    soul = _soul_with_llm(window=200_000, max_tokens=64_000, reserved=75_000, ratio=0.8)
    soul._loop_control.compaction_cooldown_steps = 3
    soul._loop_control.compaction_max_attempts_without_progress = 2
    soul._compaction_no_progress = 0
    soul._last_auto_compaction_step = -1
    soul._compaction_suppressed_logged = False
    threshold = soul._compaction_threshold()
    assert threshold == 150_000
    assert 0.85 * threshold == 127_500

    # Bounce-back: after is between 0.85*threshold and threshold (140K in
    # [127.5K, 150K)) and reduction is < 10% (152K -> 140K is ~7.9%).
    soul._record_auto_compaction(
        step_no=10, before=152_000, after=140_000, threshold=threshold
    )
    assert soul._compaction_no_progress == 1
    assert soul._last_auto_compaction_step == 10
    # Next steps inside cooldown are gated; cooldown expiry allows one escalated retry.
    assert soul._auto_compaction_allowed(step_no=11) is False
    assert soul._auto_compaction_allowed(step_no=12) is False
    assert soul._auto_compaction_allowed(step_no=13) is True
    options = soul._auto_compaction_options()
    assert options.avoid_cascade is True
    assert options.mode is CompactMode.AGGRESSIVE
    assert options.preserve_depth_override == 1

    # Second bounce-back reaches the no-progress attempt budget and suppresses
    # auto-compaction even after the cooldown expires.
    soul._record_auto_compaction(
        step_no=13, before=149_000, after=138_000, threshold=threshold
    )
    assert soul._compaction_no_progress == 2
    assert soul._auto_compaction_allowed(step_no=16) is False
    assert soul._auto_compaction_allowed(step_no=999) is False


def test_hysteresis_reset_only_when_relieved_or_reduced() -> None:
    soul = _soul_with_llm()
    soul._compaction_no_progress = 0
    soul._last_auto_compaction_step = -1
    soul._compaction_suppressed_logged = False
    threshold = 150_000

    # Exactly at 0.85 * threshold is NOT strictly below -> not relieved.
    soul._compaction_no_progress = 1
    soul._record_auto_compaction(
        step_no=5, before=130_000, after=int(threshold * 0.85), threshold=threshold
    )
    assert soul._compaction_no_progress == 2

    # Strictly below 0.85 * threshold -> relieved, resets streak.
    soul._compaction_no_progress = 1
    soul._record_auto_compaction(
        step_no=9, before=130_000, after=int(threshold * 0.85) - 1, threshold=threshold
    )
    assert soul._compaction_no_progress == 0

    # Still in bounce-back band, but >= 10% real reduction -> progress, resets.
    soul._compaction_no_progress = 1
    soul._record_auto_compaction(
        step_no=12, before=160_000, after=140_000, threshold=threshold
    )
    assert soul._compaction_no_progress == 0


MAIN_LOOP_SYSTEM_PROMPT = "PR-C main loop prompt."
OVERFLOW_MESSAGE = "prompt is too long: context length exceeds the model context window"


class _StaticStreamedMessage:
    def __init__(self, parts: Sequence[StreamedMessagePart]) -> None:
        self._parts = parts

    def __aiter__(self) -> Any:
        self._iter = self._to_stream()
        return self

    async def __anext__(self) -> StreamedMessagePart:
        return await self._iter.__anext__()

    async def _to_stream(self) -> Any:
        for part in self._parts:
            yield part

    @property
    def id(self) -> str:
        return "pr-c-overflow-test"

    @property
    def usage(self) -> TokenUsage | None:
        return None


class _OverflowOnceThenSuccessProvider:
    name = "pr-c-overflow-then-success"

    def __init__(self) -> None:
        self.generate_attempts = 0
        self.compaction_calls = 0

    @property
    def model_name(self) -> str:
        return self.name

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> _StaticStreamedMessage:
        if system_prompt == MAIN_LOOP_SYSTEM_PROMPT:
            self.generate_attempts += 1
            if self.generate_attempts == 1:
                raise APIStatusError(400, OVERFLOW_MESSAGE)
        else:
            self.compaction_calls += 1
        return _StaticStreamedMessage([TextPart(text="recovered after overflow")])

    def with_thinking(self, effort: ThinkingEffort) -> Any:
        return self


class _BrokenLedger:
    """Ledger stub that raises on every operation (failure isolation check)."""

    def max_generation(self) -> int:
        raise RuntimeError("ledger read failed")

    def completed_count(self) -> int:
        raise RuntimeError("ledger read failed")

    def record_start(self, record: object) -> None:
        raise RuntimeError("ledger record_start failed")

    def record_end(self, *args: object, **kwargs: object) -> None:
        raise RuntimeError("ledger record_end failed")

    def latest(self) -> object:
        raise RuntimeError("ledger latest failed")


def _runtime_with_llm(runtime: Runtime, llm: LLM) -> Runtime:
    return Runtime(
        config=runtime.config,
        llm=llm,
        session=runtime.session,
        builtin_args=runtime.builtin_args,
        denwa_renji=runtime.denwa_renji,
        approval=runtime.approval,
        labor_market=runtime.labor_market,
        environment=runtime.environment,
        notifications=runtime.notifications,
        background_tasks=runtime.background_tasks,
        skills=runtime.skills,
        oauth=runtime.oauth,
        additional_dirs=runtime.additional_dirs,
        skills_dirs=runtime.skills_dirs,
        role=runtime.role,
    )


def _make_soul(runtime: Runtime, llm: LLM, tmp_path: Path) -> tuple[KimiSoul, Context]:
    agent = Agent(
        name="PR-C Overflow Agent",
        system_prompt=MAIN_LOOP_SYSTEM_PROMPT,
        toolset=SimpleToolset(),
        runtime=_runtime_with_llm(runtime, llm),
    )
    context = Context(file_backend=tmp_path / "history.jsonl")
    return KimiSoul(agent, context=context), context


async def _drain_ui_messages(wire: Wire) -> None:
    wire_ui = wire.ui_side(merge=True)
    while True:
        try:
            await wire_ui.receive()
        except QueueShutDown:
            return


def _seed_messages(rounds: int = 10) -> list[Message]:
    messages: list[Message] = []
    for i in range(rounds):
        messages.append(
            Message(
                role="user",
                content=[TextPart(text=f"Step {i}: inspect component {i}. " + "detail " * 60)],
            )
        )
        messages.append(
            Message(
                role="assistant",
                content=[TextPart(text=f"Observed component {i}. " + "finding " * 60)],
            )
        )
    return messages


async def _run_overflow_with_compaction(
    runtime: Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    broken_ledger: bool,
) -> tuple[
    _OverflowOnceThenSuccessProvider,
    KimiSoul,
    Context,
    list[dict[str, Any]],
    list[str],
]:
    runtime.config.loop_control.context_overflow_retries = 1
    runtime.config.loop_control.context_overflow_preserve_depth = 2
    runtime.config.loop_control.non_interactive = True
    # This test specifically exercises provider-confirmed overflow recovery when
    # soft ceilings are disabled (explicit 0 overrides worker soft defaults).
    explicit_zero = {"compaction_soft_token_threshold": 0, "prune_soft_token_threshold": 0}
    runtime.config.loop_control.compaction_soft_token_threshold = 0
    runtime.config.loop_control.prune_soft_token_threshold = 0
    _apply_worker_cost_defaults(runtime.config.loop_control, explicit_zero)
    lc = runtime.config.loop_control
    assert lc.compaction_soft_token_threshold == 0
    assert lc.prune_soft_token_threshold == 0
    assert lc.async_compaction_enabled is False
    assert lc.compaction_ledger_enabled is True

    provider = _OverflowOnceThenSuccessProvider()
    # 1M window: ratio threshold is far above the seeded context size, so only
    # the overflow path (never should_auto_compact) can trigger compaction.
    llm = LLM(chat_provider=provider, max_context_size=1_000_000, capabilities=set())
    soul, context = _make_soul(runtime, llm, tmp_path)
    if broken_ledger:
        soul._compaction_ledger = _BrokenLedger()  # type: ignore[assignment]

    seed = _seed_messages()
    await context.append_message(seed)
    await context.update_token_count(count_message_tokens(seed))
    assert context.token_count < soul._compaction_threshold()

    compact_calls: list[dict[str, Any]] = []
    original_compact = soul.compact_context

    async def spy_compact_context(*args: Any, **kwargs: Any) -> None:
        compact_calls.append(kwargs)
        await original_compact(*args, **kwargs)

    monkeypatch.setattr(soul, "compact_context", spy_compact_context)

    shrink_reasons: list[str] = []
    original_shrink = soul._force_shrink_context

    async def spy_shrink(*args: Any, **kwargs: Any) -> bool:
        shrink_reasons.append(str(kwargs.get("reason", "")))
        return await original_shrink(*args, **kwargs)

    monkeypatch.setattr(soul, "_force_shrink_context", spy_shrink)

    await run_soul(soul, "trigger overflow recovery", _drain_ui_messages, asyncio.Event())
    return provider, soul, context, compact_calls, shrink_reasons


@pytest.mark.asyncio
async def test_overflow_force_compacts_and_retries_with_soft_threshold_zero_and_ledger(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, soul, context, compact_calls, _shrink_reasons = await _run_overflow_with_compaction(
        runtime, tmp_path, monkeypatch, broken_ledger=False
    )

    assert provider.generate_attempts == 2  # 1 overflow + 1 retried success
    assert provider.compaction_calls == 1
    assert len(compact_calls) == 1
    call = compact_calls[0]
    assert call["manual"] is False
    assert call["mode"] is CompactMode.AGGRESSIVE
    assert call["trigger_override"] == "overflow"
    assert isinstance(call["options"], CompactionOptions)
    assert call["options"].preserve_depth_override == 2

    assert context.history[-1].role == "assistant"
    assert context.history[-1].extract_text(" ").strip() == "recovered after overflow"

    # Durable ledger recorded the overflow transaction and finalized it cleanly.
    latest = soul._compaction_ledger.latest()  # type: ignore[union-attr]
    assert latest is not None
    assert latest.trigger == "overflow"
    assert latest.error is None
    assert latest.shrank is True

    ledger_path = (
        runtime.session.dir / ".kimix_cache" / "compaction_ledger.jsonl"
    )
    rows = [
        orjson.loads(line)
        for line in ledger_path.read_bytes().splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["trigger"] == "overflow"
    assert rows[0].get("error") is None
    assert rows[0]["shrank"] is True


@pytest.mark.asyncio
async def test_overflow_force_compaction_isolated_from_broken_ledger(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AGENTS.md:8: a failing ledger must never break overflow compaction."""
    provider, _soul, context, compact_calls, shrink_reasons = await _run_overflow_with_compaction(
        runtime, tmp_path, monkeypatch, broken_ledger=True
    )

    assert provider.generate_attempts == 2
    assert provider.compaction_calls == 1
    assert len(compact_calls) == 1
    assert compact_calls[0]["trigger_override"] == "overflow"
    assert "overflow-recovery-compaction-failed" not in shrink_reasons
    assert context.history[-1].extract_text(" ").strip() == "recovered after overflow"


# ---------------------------------------------------------------------------
# 4. Balanced tool-pairing cuts and non-empty tool contents under new threshold
# ---------------------------------------------------------------------------


def _long_tool_history(rounds: int = 80, tool_chars: int = 2_200) -> list[Message]:
    messages: list[Message] = [
        Message(
            role="user",
            content=[TextPart(text="Investigate the repository and keep a complete record.")],
        )
    ]
    for i in range(rounds):
        call_a = f"call_{i}_a"
        call_b = f"call_{i}_b"
        messages.append(
            Message(
                role="assistant",
                content=[TextPart(text=f"Inspecting files for round {i}.")],
                tool_calls=[
                    ToolCall(
                        id=call_a,
                        function=ToolCall.FunctionBody(
                            name="read", arguments=f'{{"file_path": "src/mod_{i}.py"}}'
                        ),
                    ),
                    ToolCall(
                        id=call_b,
                        function=ToolCall.FunctionBody(
                            name="grep", arguments=f'{{"pattern": "symbol_{i}"}}'
                        ),
                    ),
                ],
            )
        )
        body = (
            f"Result {i} abcdefghijklmnopqrstuvwxyz012345 " * (tool_chars // 38 + 1)
        )[:tool_chars]
        # Emit results in the exact tool_call order (FIFO pairing).
        messages.append(
            Message(
                role="tool",
                content=[TextPart(text=body + " [end A]")],
                tool_call_id=call_a,
            )
        )
        messages.append(
            Message(
                role="tool",
                content=[TextPart(text=body + " [end B]")],
                tool_call_id=call_b,
            )
        )
        messages.append(
            Message(
                role="assistant",
                content=[TextPart(text=f"Round {i} conclusion recorded.")],
            )
        )
    return messages


def _assert_fully_paired_nonempty_tools(messages: Sequence[Message]) -> None:
    # Raises on any orphan, duplicate, missing, or out-of-order tool_call_id.
    assert validate_tool_call_pairing(messages, strict=True) is True
    balanced_cut_indices(messages, verify_ids=True, strict=True)

    call_ids = [
        tc.id
        for m in messages
        if m.role == "assistant"
        for tc in (m.tool_calls or ())
    ]
    result_ids = [
        m.tool_call_id
        for m in messages
        if m.role == "tool"
    ]
    assert len(call_ids) == len(set(call_ids)), "duplicate tool_call ids in retained history"
    assert len(result_ids) == len(set(result_ids)), "duplicate tool results in retained history"
    assert set(call_ids) == set(result_ids), "orphan tool_call_id or unanswered tool call"

    for m in messages:
        if m.role == "tool":
            assert m.tool_call_id
            assert len(m.content) > 0, "empty content=[] tool message produced"
            assert m.extract_text(" ").strip(), "tool message content was emptied"


class _SummaryOnlyProvider:
    name = "pr-c-summary-only"

    def __init__(self) -> None:
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self.name

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> _StaticStreamedMessage:
        self.calls += 1
        return _StaticStreamedMessage(
            [
                TextPart(
                    text=(
                        "Compact summary of prior repository inspection.\n"
                        "- Inspected modules and grepped symbols.\n"
                        "- Conclusions recorded; continue from preserved tail."
                    )
                )
            ]
        )

    def with_thinking(self, effort: ThinkingEffort) -> Any:
        return self


def test_long_history_prepare_boundaries_stay_balanced_under_new_threshold() -> None:
    window = 96_000
    lc = LoopControl(
        non_interactive=True,
        compaction_trigger_ratio=0.80,
        reserved_context_size=16_000,
        compaction_soft_token_threshold=0,
        prune_soft_token_threshold=0,
    )
    explicit_zero = {"compaction_soft_token_threshold": 0, "prune_soft_token_threshold": 0}
    _apply_worker_cost_defaults(lc, explicit_zero)
    assert lc.compaction_soft_token_threshold == 0
    assert lc.prune_soft_token_threshold == 0

    ratio_threshold = compaction_threshold(
        window,
        trigger_ratio=lc.compaction_trigger_ratio,
        reserved_context_size=lc.reserved_context_size,
        max_tokens=8_000,
        soft_token_threshold=lc.compaction_soft_token_threshold,
    )
    assert ratio_threshold == 76_800

    # With default worker soft ceilings (no explicit override), on a 96K window
    # the 80% ratio threshold (76,800) stays tighter than the 120K large-window
    # soft cap, while on a 1M window the 120K soft cap binds below 800K.
    lc_worker = LoopControl(
        non_interactive=True,
        compaction_trigger_ratio=0.80,
        reserved_context_size=16_000,
    )
    _apply_worker_cost_defaults(lc_worker, {})
    assert lc_worker.compaction_soft_token_threshold == 120_000
    assert lc_worker.prune_soft_token_threshold == 8_000
    worker_threshold = compaction_threshold(
        window,
        trigger_ratio=lc_worker.compaction_trigger_ratio,
        reserved_context_size=lc_worker.reserved_context_size,
        max_tokens=8_000,
        soft_token_threshold=lc_worker.compaction_soft_token_threshold,
    )
    assert worker_threshold == 76_800
    assert (
        compaction_threshold(
            1_000_000,
            trigger_ratio=lc_worker.compaction_trigger_ratio,
            reserved_context_size=lc_worker.reserved_context_size,
            max_tokens=8_000,
            soft_token_threshold=lc_worker.compaction_soft_token_threshold,
        )
        == 120_000
    )

    history = _long_tool_history()
    total_tokens = count_message_tokens(history)
    assert total_tokens > ratio_threshold
    assert should_auto_compact(
        total_tokens,
        window,
        trigger_ratio=lc.compaction_trigger_ratio,
        reserved_context_size=lc.reserved_context_size,
        max_tokens=8_000,
        soft_token_threshold=lc.compaction_soft_token_threshold,
    )
    assert total_tokens > worker_threshold
    assert should_auto_compact(
        total_tokens,
        window,
        trigger_ratio=lc_worker.compaction_trigger_ratio,
        reserved_context_size=lc_worker.reserved_context_size,
        max_tokens=8_000,
        soft_token_threshold=lc_worker.compaction_soft_token_threshold,
    )

    balanced = balanced_cut_indices(history, verify_ids=True, strict=True)
    _assert_fully_paired_nonempty_tools(history)

    comp = SimpleCompaction(max_preserved_messages=4, balanced_cuts=True)
    for depth in (1, 2, 4, 7, 16):
        prep = comp.prepare(
            history,
            options=CompactionOptions(preserve_depth_override=depth),
        )
        assert prep.compact_message is not None
        assert prep.to_compact_indices
        preserved_offset = 1 if prep.preserved_first_user else 0
        preserve_start = len(history) - (len(prep.to_preserve) - preserved_offset)
        # The cut separating compacted from preserved raw history is balanced.
        assert preserve_start in balanced
        assert list(prep.to_preserve[preserved_offset:]) == list(history[preserve_start:])
        # Preserved tail (including re-inserted first user message) has no orphans.
        _assert_fully_paired_nonempty_tools(prep.to_preserve)


@pytest.mark.asyncio
async def test_ratio_compaction_preserves_pairing_and_tool_content(tmp_path: Path) -> None:
    window = 96_000
    max_tokens = 8_000
    reserved = 16_000
    lc = LoopControl(
        non_interactive=True,
        compaction_trigger_ratio=0.80,
        reserved_context_size=reserved,
        compaction_soft_token_threshold=0,
        prune_soft_token_threshold=0,
    )
    explicit_zero = {"compaction_soft_token_threshold": 0, "prune_soft_token_threshold": 0}
    _apply_worker_cost_defaults(lc, explicit_zero)
    assert lc.compaction_soft_token_threshold == 0
    assert lc.prune_soft_token_threshold == 0

    history = _long_tool_history()
    before_tokens = count_message_tokens(history)
    threshold = compaction_threshold(
        window,
        trigger_ratio=lc.compaction_trigger_ratio,
        reserved_context_size=reserved,
        max_tokens=max_tokens,
        soft_token_threshold=lc.compaction_soft_token_threshold,
    )
    assert threshold == 76_800
    assert before_tokens > threshold
    assert should_auto_compact(
        before_tokens,
        window,
        trigger_ratio=lc.compaction_trigger_ratio,
        reserved_context_size=reserved,
        max_tokens=max_tokens,
        soft_token_threshold=lc.compaction_soft_token_threshold,
    )
    # Default worker soft ceiling (50_000) also triggers cleanly below ratio.
    assert (
        compaction_threshold(
            window,
            trigger_ratio=lc.compaction_trigger_ratio,
            reserved_context_size=reserved,
            max_tokens=max_tokens,
            soft_token_threshold=50_000,
        )
        == 50_000
    )
    assert should_auto_compact(
        before_tokens,
        window,
        trigger_ratio=lc.compaction_trigger_ratio,
        reserved_context_size=reserved,
        max_tokens=max_tokens,
        soft_token_threshold=50_000,
    )

    provider = _SummaryOnlyProvider()
    llm = LLM(chat_provider=provider, max_context_size=window, capabilities=set())
    ledger = CompactionLedger(tmp_path / "ledger.jsonl")
    comp = SimpleCompaction(max_preserved_messages=4, balanced_cuts=True)

    result = await comp.compact(
        history,
        llm,
        options=CompactionOptions(preserve_depth_override=4, max_summary_tokens=2_000),
        ledger=ledger,
        trigger="auto",
    )

    assert result.compaction_id
    assert result.shadowed_tokens > 0
    assert len(result.messages) < len(history)
    assert result.estimated_token_count < before_tokens
    # Normal single-request compaction path (not chunked/emergency shrink).
    assert provider.calls == 1

    _assert_fully_paired_nonempty_tools(result.messages)

    record = ledger.latest()
    assert record is not None
    assert record.error is None
    assert record.shrank is True
