"""Phase 1 tests: task token ledger, budgets, budget guard, forecast.

Covers:
  - TaskTokenLedger JSONL append for main/retry/compaction/subagent (+ restore)
  - Runtime.token_ledger creation/sharing via copy_for_subagent
  - KimiSoul step instrumentation (main, retry, subagent, compaction)
  - BudgetGuard one-shot soft warning at 80% and hard stop at 100%
  - hard stop checkpoint persisted + context checkpoint without corrupting
    tool-call / tool-result pairing
  - BudgetForecast heuristic + historical tiers
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Sequence

import orjson
import pytest
from kosong.chat_provider import (
    APIStatusError,
    StreamedMessagePart,
    ThinkingEffort,
    TokenUsage,
)
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import CallableTool2, Tool, ToolOk, ToolReturnValue
from pydantic import BaseModel

import kimi_cli.soul.kimisoul as kimisoul_module
from kimi_cli.llm import LLM
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.budget_forecast import (
    RepoStats,
    classify_task_complexity,
    collect_repo_stats,
    forecast_task_budget,
)
from kimi_cli.soul.budget_guard import (
    BUDGET_WARNING_MARKER,
    BudgetExceededError,
    BudgetGuard,
    checkpoint_path_for_session,
    format_budget_report,
)
from kimi_cli.soul.compaction import CompactionResult
from kimi_cli.soul.context import Context
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.token_ledger import LedgerTotals, TaskTokenLedger
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.wire.types import (
    BudgetExhausted,
    StatusUpdate,
    TextPart as WireTextPart,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _Stream:
    def __init__(
        self,
        parts: Sequence[StreamedMessagePart],
        *,
        usage: TokenUsage | None = None,
        stream_id: str = "resp-1",
    ) -> None:
        self._parts = list(parts)
        self._idx = 0
        self._usage = usage
        self._id = stream_id

    def __aiter__(self) -> _Stream:
        self._idx = 0
        return self

    async def __anext__(self) -> StreamedMessagePart:
        if self._idx >= len(self._parts):
            raise StopAsyncIteration
        part = self._parts[self._idx]
        self._idx += 1
        return part

    @property
    def id(self) -> str:
        return self._id

    @property
    def usage(self) -> TokenUsage | None:
        return self._usage


class _EchoParams(BaseModel):
    value: str = ""


class _EchoTool(CallableTool2[_EchoParams]):
    name: str = "Echo"
    description: str = "Echo a value back."
    params: type[_EchoParams] = _EchoParams

    async def __call__(self, params: _EchoParams) -> ToolReturnValue:
        return ToolOk(output=f"echo:{params.value}")


class _ScriptedProvider:
    name = "scripted"

    def __init__(
        self, replies: list[Any], *, model: str = "kimi-k2-0905-preview"
    ) -> None:
        self._replies = list(replies)
        self._model = model
        self.calls: list[list[Message]] = []

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> _Stream:
        self.calls.append(list(history))
        reply = self._replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def with_thinking(self, effort: ThinkingEffort) -> _ScriptedProvider:
        return self


def _tool_reply(tc_id: str, value: str, usage: TokenUsage | None = None) -> _Stream:
    return _Stream(
        [
            ToolCall(
                id=tc_id,
                function=ToolCall.FunctionBody(
                    name="Echo", arguments=orjson.dumps({"value": value}).decode()
                ),
            )
        ],
        usage=usage,
        stream_id=f"resp-{tc_id}",
    )


def _text_reply(text: str, usage: TokenUsage | None = None, stream_id: str = "resp-text") -> _Stream:
    return _Stream([TextPart(text=text)], usage=usage, stream_id=stream_id)


def _build_soul(
    runtime: Runtime,
    tmp_path: Path,
    provider: _ScriptedProvider,
    toolset: Any | None = None,
    *,
    context_name: str = "history.jsonl",
) -> tuple[KimiSoul, Context]:
    llm = LLM(
        chat_provider=provider,  # type: ignore[arg-type]
        max_context_size=100_000,
        capabilities=set(),
    )
    runtime.llm = llm
    agent = Agent(
        name="Budget Test Agent",
        system_prompt="Test system prompt.",
        toolset=toolset if toolset is not None else KimiToolset(),
        runtime=runtime,
    )
    context = Context(file_backend=tmp_path / context_name)
    return KimiSoul(agent, context=context), context


# ---------------------------------------------------------------------------
# TaskTokenLedger
# ---------------------------------------------------------------------------


def _tokens(input_other: int, output: int, cache_read: int = 0) -> TokenUsage:
    return TokenUsage(
        input_other=input_other,
        output=output,
        input_cache_read=cache_read,
        input_cache_creation=0,
    )


def test_reasoning_coverage_survives_restore_without_assuming_legacy_zero(tmp_path: Path) -> None:
    path = tmp_path / "token_ledger.jsonl"
    # Older writers stored 0 both for missing details and explicit zeroes.
    path.write_bytes(b'{"output":8,"reasoning":0}\n{"output":8,"reasoning":3}\n')
    ledger = TaskTokenLedger.restore(path)
    for count in (None, 0, 7):
        usage = TokenUsage(input_other=40, output=10, reasoning_tokens=count)
        ledger.record_usage(usage, call_kind="main")
    restored = TaskTokenLedger.restore(path)
    assert [entry.reasoning for entry in restored.entries()] == [None, 3, None, 0, 7]
    totals = restored.totals()
    assert totals.reasoning == 10
    assert totals.to_dict()["reasoning_calls"] == 3
    assert totals.total_tokens == 166
    assert totals.weighted_tokens == 120 + 4 * 46
    assert "reasoning=10 (3/5 calls)" in format_budget_report(totals, None)


def test_chunked_compaction_keeps_reasoning_subtotal() -> None:
    from kimi_cli.soul.compaction import _sum_token_usage

    first = TokenUsage(input_other=10, output=10, reasoning_tokens=7)
    second = TokenUsage(input_other=15, output=4, reasoning_tokens=2)
    total = _sum_token_usage(first, second)
    assert total is not None and total.reasoning_tokens == 9 and total.total == 39
    unknown = _sum_token_usage(first, _tokens(15, 4))
    assert unknown is not None and unknown.reasoning_tokens is None


def test_token_ledger_records_all_call_kinds_and_survives_restore(tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    ledger = TaskTokenLedger.for_session(session_dir, root_session_id="root-1")
    ledger.record_usage(
        _tokens(100, 20), call_kind="main", model="kimi-k2", turn_id="t1", step_no=1
    )
    ledger.record_usage(
        None,
        call_kind="retry",
        model="kimi-k2",
        turn_id="t1",
        attempt=2,
        status="failed",
        error_type="APIStatusError",
        success=False,
    )
    ledger.record_usage(
        _tokens(200, 50), call_kind="compaction", model="kimi-k2", turn_id="t1"
    )
    ledger.record_usage(
        _tokens(300, 40),
        call_kind="subagent",
        model="kimi-k2",
        turn_id="t1",
        agent_id="a1",
    )
    ledger.record_task_outcome(
        turn_id="t1", verified_success=True, criteria_summary={"done": 1}
    )

    path = session_dir / "token_ledger.jsonl"
    assert ledger.path == path
    assert path.exists()
    lines = [orjson.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    assert len(lines) == 5  # 4 llm calls + 1 outcome record

    totals = ledger.totals()
    assert totals.total_tokens == (100 + 20) + 0 + (200 + 50) + (300 + 40)
    assert totals.calls == 4
    assert totals.calls_by_kind == {
        "main": 1,
        "retry": 1,
        "compaction": 1,
        "subagent": 1,
    }
    assert totals.retries == 1
    assert totals.failed_calls == 1

    # Filters
    no_sub = ledger.totals(include_subagents=False)
    assert no_sub.calls == 3
    assert no_sub.total_tokens == 120 + 0 + 250
    assert ledger.totals(agent_id="a1").total_tokens == 340

    # Restore replays everything from disk (resumed-session behaviour)
    restored = TaskTokenLedger.restore(path, root_session_id="root-1")
    rt = restored.totals()
    assert rt.total_tokens == totals.total_tokens
    assert rt.calls_by_kind == totals.calls_by_kind
    assert len(restored.outcomes()) == 1
    assert restored.outcomes()[0]["verified_success"] is True


def test_runtime_token_ledger_shared_with_subagent_copy(
    runtime: Runtime, tmp_path: Path
) -> None:
    ledger = TaskTokenLedger.restore(tmp_path / "token_ledger.jsonl", root_session_id="root")
    runtime.token_ledger = ledger
    child = runtime.copy_for_subagent(agent_id="a1", subagent_type="coder")
    assert child.token_ledger is ledger
    assert child.token_ledger_agent_id == "a1"
    assert child.token_ledger_call_kind == "subagent"
    assert child.role == "subagent"
    assert child.subagent_id == "a1"


# ---------------------------------------------------------------------------
# BudgetGuard unit behaviour
# ---------------------------------------------------------------------------


def _loop_control(
    *,
    token_budget: int | None = None,
    soft_ratio: float = 0.8,
    hard_stop: bool = True,
) -> Any:
    return type(
        "LC",
        (),
        {
            "task_token_budget": token_budget,
            "budget_soft_warning_ratio": soft_ratio,
            "budget_hard_stop_enabled": hard_stop,
        },
    )()


def test_budget_guard_soft_warning_fires_once_at_80_percent(tmp_path: Path) -> None:
    ledger = TaskTokenLedger.restore(tmp_path / "token_ledger.jsonl", root_session_id="r")
    guard = BudgetGuard(ledger, _loop_control(token_budget=1000))
    guard.begin_turn("t1")
    ledger.record_usage(_tokens(800, 0), call_kind="main", model="kimi-k2", turn_id="t1")

    first = guard.check("t1")
    assert first.kind == "soft"
    assert BUDGET_WARNING_MARKER in first.message
    assert "800" in first.message and "1,000" in first.message
    assert first.status.tokens_used == 800
    assert first.status.token_ratio == pytest.approx(0.8)
    assert first.status.binding == "tokens"

    # One-shot: same turn does not warn again.
    assert guard.check("t1").kind == "ok"

    # A new turn re-baselines and starts with a clean warning slate.
    guard.begin_turn("t2")
    ledger.record_usage(_tokens(800, 0), call_kind="main", model="kimi-k2", turn_id="t2")
    second = guard.check("t2")
    assert second.kind == "soft"
    assert second.status.tokens_used == 800


def test_budget_guard_hard_threshold(tmp_path: Path) -> None:
    ledger = TaskTokenLedger.restore(tmp_path / "token_ledger.jsonl", root_session_id="r")
    guard = BudgetGuard(ledger, _loop_control(token_budget=1000, soft_ratio=0.8))
    guard.begin_turn("t1")
    ledger.record_usage(
        _tokens(800, 0), call_kind="main", model="kimi-k2", turn_id="t1"
    )
    decision = guard.check("t1")
    assert decision.kind == "soft"
    assert decision.status.binding == "tokens"
    # Push clearly over the token budget.
    ledger.record_usage(
        _tokens(300, 0), call_kind="main", model="kimi-k2", turn_id="t1"
    )
    hard = guard.check("t1")
    assert hard.kind == "hard"
    assert "token budget exhausted" in hard.message

    # Hard stop disabled: never returns hard.
    ledger2 = TaskTokenLedger.restore(tmp_path / "l2.jsonl", root_session_id="r")
    guard2 = BudgetGuard(ledger2, _loop_control(token_budget=100, hard_stop=False))
    guard2.begin_turn("t")
    ledger2.record_usage(_tokens(1000, 0), call_kind="main", model="kimi-k2", turn_id="t")
    assert guard2.check("t").kind in ("soft", "ok")


# ---------------------------------------------------------------------------
# KimiSoul step instrumentation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_kimisoul_records_main_step_ledger_and_budget_status_update(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = TaskTokenLedger.restore(
        tmp_path / "token_ledger.jsonl", root_session_id=runtime.session.id
    )
    runtime.token_ledger = ledger
    runtime.config.loop_control.task_token_budget = 2000
    provider = _ScriptedProvider(
        [_text_reply("hello", usage=_tokens(100, 20, cache_read=5), stream_id="m1")]
    )
    soul, _context = _build_soul(runtime, tmp_path, provider)
    wire: list[Any] = []
    monkeypatch.setattr(kimisoul_module, "wire_send", wire.append)

    outcome = await soul._turn(Message(role="user", content=[TextPart(text="say hi")]))

    assert outcome.stop_reason == "no_tool_calls"
    entries = ledger.entries()
    assert len(entries) == 1
    entry = entries[0]
    assert entry.call_kind == "main"
    assert entry.model == "kimi-k2-0905-preview"
    assert entry.input_other == 100
    assert entry.output == 20
    assert entry.input_cache_read == 5
    assert entry.turn_id == soul._current_turn_id

    status_updates = [m for m in wire if isinstance(m, StatusUpdate)]
    assert status_updates
    su = status_updates[0]
    assert su.token_usage is not None
    assert su.budget_tokens_used == 125
    assert su.budget_tokens_limit == 2000


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_step_without_usage_counts_once_with_unknown_reasoning(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    runtime.token_ledger = ledger = TaskTokenLedger(None)
    provider = _ScriptedProvider([asyncio.CancelledError() if cancel else _text_reply("ok")])
    soul, _context = _build_soul(runtime, tmp_path, provider)
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    turn = soul._turn(Message(role="user", content=[TextPart(text="hi")]))
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await turn
    else:
        await turn
    (entry,) = ledger.entries()
    assert entry.status == ("cancelled" if cancel else "ok")
    assert entry.reasoning is None and ledger.totals().reasoning_calls == 0
    assert "reasoning=unknown (0/1 calls)" in format_budget_report(ledger.totals(), None)


@pytest.mark.asyncio
async def test_cancellation_after_usage_keeps_one_reported_snapshot(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class CancelledStream(_Stream):
        async def __anext__(self) -> StreamedMessagePart:
            if self._idx:
                raise asyncio.CancelledError
            return await super().__anext__()

    runtime.token_ledger = ledger = TaskTokenLedger(None)
    stream = CancelledStream(
        [TextPart(text="partial")],
        usage=TokenUsage(input_other=40, output=10, reasoning_tokens=7),
    )
    soul, _context = _build_soul(runtime, tmp_path, _ScriptedProvider([stream]))
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    with pytest.raises(asyncio.CancelledError):
        await soul._turn(Message(role="user", content=[TextPart(text="hi")]))
    (entry,) = ledger.entries()
    assert not entry.success and entry.status == "cancelled"
    assert (entry.total_tokens, entry.reasoning) == (50, 7)


@pytest.mark.asyncio
async def test_kimisoul_records_retry_attempts(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime.config.loop_control.max_retries_per_step = 2
    ledger = TaskTokenLedger.restore(
        tmp_path / "token_ledger.jsonl", root_session_id=runtime.session.id
    )
    runtime.token_ledger = ledger
    provider = _ScriptedProvider(
        [
            APIStatusError(503, "temporary overload"),
            _text_reply("recovered", usage=_tokens(40, 10)),
        ]
    )
    soul, _context = _build_soul(runtime, tmp_path, provider)
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)

    outcome = await soul._turn(Message(role="user", content=[TextPart(text="go")]))

    assert outcome.stop_reason == "no_tool_calls"
    entries = ledger.entries()
    assert [e.call_kind for e in entries] == ["main", "retry"]
    assert entries[0].success is False
    assert entries[0].status == "failed"
    assert entries[0].error_type == "APIStatusError"
    assert entries[0].total_tokens == 0
    assert entries[1].success is True
    assert entries[1].attempt == 2
    assert entries[1].total_tokens == 50
    totals = ledger.totals()
    assert totals.calls == 2
    assert totals.failed_calls == 1
    assert totals.retries == 1


@pytest.mark.asyncio
async def test_kimisoul_records_subagent_calls_in_root_ledger(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = TaskTokenLedger.restore(
        tmp_path / "token_ledger.jsonl", root_session_id=runtime.session.id
    )
    runtime.token_ledger = ledger
    child_runtime = runtime.copy_for_subagent(agent_id="a1", subagent_type="coder")
    provider = _ScriptedProvider([_text_reply("child done", usage=_tokens(300, 40))])
    soul, _context = _build_soul(child_runtime, tmp_path, provider, context_name="child.jsonl")
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)

    outcome = await soul._turn(Message(role="user", content=[TextPart(text="child work")]))

    assert outcome.stop_reason == "no_tool_calls"
    entries = ledger.entries()
    assert len(entries) == 1
    entry = entries[0]
    assert entry.call_kind == "subagent"
    assert entry.agent_id == "a1"
    assert entry.total_tokens == 340
    assert ledger.totals(include_subagents=False).calls == 0
    assert ledger.totals().calls == 1


@pytest.mark.asyncio
async def test_kimisoul_records_compaction_usage(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = TaskTokenLedger.restore(
        tmp_path / "token_ledger.jsonl", root_session_id=runtime.session.id
    )
    runtime.token_ledger = ledger
    provider = _ScriptedProvider([_text_reply("unused")])
    soul, context = _build_soul(runtime, tmp_path, provider)
    for msg in (
        Message(role="user", content=[TextPart(text="first")]),
        Message(role="assistant", content=[TextPart(text="second")]),
        Message(role="user", content=[TextPart(text="third")]),
    ):
        await context.append_message(msg)

    class _FakeCompaction:
        async def compact(self, *args: Any, **kwargs: Any) -> CompactionResult:
            return CompactionResult(
                messages=[Message(role="user", content=[TextPart(text="summary")])],
                usage=_tokens(250, 40, cache_read=10),
                compaction_id="c" * 32,
                shadowed_tokens=500,
            )

    soul._compaction = _FakeCompaction()  # type: ignore[assignment]
    wire: list[Any] = []
    monkeypatch.setattr(kimisoul_module, "wire_send", wire.append)

    async def _fake_export(*args: Any, **kwargs: Any) -> tuple[Path, int]:
        return tmp_path / "context_compacted.md", 0

    monkeypatch.setattr(kimisoul_module, "perform_export", _fake_export)

    await soul.compact_context(manual=True)

    entries = ledger.entries(call_kinds={"compaction"})
    assert len(entries) == 1
    entry = entries[0]
    assert entry.model == "kimi-k2-0905-preview"
    assert entry.total_tokens == 250 + 40 + 10
    assert entry.message_id == "c" * 32


# ---------------------------------------------------------------------------
# Budget guard wiring in KimiSoul
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_kimisoul_soft_warning_injected_once(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = TaskTokenLedger.restore(
        tmp_path / "token_ledger.jsonl", root_session_id=runtime.session.id
    )
    runtime.token_ledger = ledger
    runtime.config.loop_control.task_token_budget = 2000
    runtime.config.loop_control.budget_soft_warning_ratio = 0.8
    toolset = KimiToolset()
    toolset.add(_EchoTool())
    provider = _ScriptedProvider(
        [
            _tool_reply("tc-1", "a", usage=_tokens(1000, 0)),
            _tool_reply("tc-2", "b", usage=_tokens(700, 0)),
            _text_reply("finished", usage=_tokens(100, 0)),
        ]
    )
    soul, context = _build_soul(runtime, tmp_path, provider, toolset)
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)

    outcome = await soul._turn(Message(role="user", content=[TextPart(text="work")]))

    assert outcome.stop_reason == "no_tool_calls"
    assert len(provider.calls) == 3
    history = list(context.history)
    warnings = [
        m
        for m in history
        if m.role == "user" and BUDGET_WARNING_MARKER in m.extract_text(" ")
    ]
    assert len(warnings) == 1
    warning_text = warnings[0].extract_text(" ")
    assert "1,700" in warning_text and "2,000" in warning_text
    # The third provider request saw the warning in its history.
    assert any(BUDGET_WARNING_MARKER in m.extract_text(" ") for m in provider.calls[2])
    # Ledger accumulated every main call.
    entries = ledger.entries()
    assert len(entries) == 3
    assert all(e.call_kind == "main" for e in entries)
    assert ledger.totals().total_tokens == 1800


@pytest.mark.asyncio
async def test_kimisoul_hard_stop_checkpoints_without_corrupting_tool_pairing(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = TaskTokenLedger.restore(
        tmp_path / "token_ledger.jsonl", root_session_id=runtime.session.id
    )
    runtime.token_ledger = ledger
    runtime.config.loop_control.task_token_budget = 1000
    runtime.config.loop_control.budget_soft_warning_ratio = 0.8
    toolset = KimiToolset()
    toolset.add(_EchoTool())
    provider = _ScriptedProvider(
        [
            _tool_reply("tc-1", "a", usage=_tokens(600, 200)),
            _tool_reply("tc-2", "b", usage=_tokens(400, 200)),
            _text_reply("must not be reached", usage=_tokens(10, 10)),
        ]
    )
    soul, context = _build_soul(runtime, tmp_path, provider, toolset)
    wire: list[Any] = []
    monkeypatch.setattr(kimisoul_module, "wire_send", wire.append)

    with pytest.raises(BudgetExceededError) as excinfo:
        await soul._turn(Message(role="user", content=[TextPart(text="do it")]))

    error = excinfo.value
    # The third LLM call never happened: hard stop at the step boundary.
    assert len(provider.calls) == 2
    assert error.status is not None
    assert error.status.tokens_used == 1400
    assert error.status.token_budget == 1000

    # Structured checkpoint file persisted.
    checkpoint_path = checkpoint_path_for_session(runtime.session.dir)
    assert checkpoint_path.exists()
    assert error.checkpoint_path == checkpoint_path
    payload = orjson.loads(checkpoint_path.read_bytes())
    assert payload["reason"] == "budget_exhausted"
    assert payload["trigger"]["kind"] == "tokens"
    assert payload["usage"]["tokens_used"] == 1400
    assert payload["budget"]["token_budget"] == 1000
    assert payload["resume_instructions"]
    assert "active_todos" in payload and "changed_files" in payload
    assert payload["context"]["checkpoint_id"] is not None

    # Conversation checkpoint recorded without adding a dangling user message.
    assert context.n_checkpoints == 1

    history = list(context.history)
    # user, assistant(tc1), tool(tc1), user warning, assistant(tc2), tool(tc2)
    assert len(history) == 6
    warnings = [
        m
        for m in history
        if m.role == "user" and BUDGET_WARNING_MARKER in m.extract_text(" ")
    ]
    assert len(warnings) == 1
    assert "800" in warnings[0].extract_text(" ")

    # Balanced tool pairing: every assistant tool call is immediately followed
    # by its tool result, and no orphan tool result exists.
    for index, message in enumerate(history):
        if message.role == "assistant" and message.tool_calls:
            assert index + 1 < len(history)
            follow = history[index + 1]
            assert follow.role == "tool"
            assert follow.tool_call_id in {tc.id for tc in message.tool_calls}
        if message.role == "tool":
            previous = history[index - 1]
            assert previous.role == "assistant"
            assert message.tool_call_id in {tc.id for tc in previous.tool_calls}

    # BudgetExhausted wire event emitted with the checkpoint path.
    budget_events = [m for m in wire if isinstance(m, BudgetExhausted)]
    assert len(budget_events) == 1
    event = budget_events[0]
    assert event.kind == "tokens"
    assert event.tokens_used == 1400
    assert event.limit == 1000
    assert event.checkpoint_path == str(checkpoint_path)

    # Every call recorded in the ledger and survives restore().
    entries = ledger.entries()
    assert [e.call_kind for e in entries] == ["main", "main"]
    assert ledger.totals().total_tokens == 1400
    restored = TaskTokenLedger.restore(
        ledger.path, root_session_id=runtime.session.id  # type: ignore[arg-type]
    )
    assert restored.totals().total_tokens == 1400


# ---------------------------------------------------------------------------
# Budget forecast
# ---------------------------------------------------------------------------


def test_classify_task_complexity() -> None:
    assert classify_task_complexity("fix typo in README") == "trivial"
    assert (
        classify_task_complexity(
            "Refactor and migrate all files across the repo to the new client API"
        )
        == "multi_file_refactor"
    )
    assert (
        classify_task_complexity(
            "Implement the new architecture " + ("details " * 80)
        )
        == "complex"
    )
    assert (
        classify_task_complexity(
            "Review the module under lib/parser and adjust the helper function so it "
            "records the elapsed time for each request and reports it in the debug log"
        )
        == "standard"
    )


def test_budget_forecast_heuristic_tiers() -> None:
    small = forecast_task_budget(
        "fix typo in README",
        RepoStats(file_count=5, total_bytes=1000),
        history_ledgers=[],
    )
    assert small.tier == "trivial"
    assert small.basis == "heuristic"
    assert 0 < small.estimated_tokens_p50 <= small.estimated_tokens_p90
    assert small.recommended_soft_budget % 1000 == 0
    assert small.recommended_hard_budget >= small.recommended_soft_budget

    big = forecast_task_budget(
        "fix typo in README",
        RepoStats(file_count=3000, total_bytes=10_000_000),
        history_ledgers=[],
    )
    assert big.recommended_hard_budget > small.recommended_hard_budget


def test_budget_forecast_uses_historical_ledgers(tmp_path: Path) -> None:
    ledger_path = tmp_path / ".kimix_cache" / "sess-1" / "token_ledger.jsonl"
    ledger = TaskTokenLedger.restore(ledger_path, root_session_id="sess-1")
    for index, tokens in enumerate([10_000, 20_000, 30_000]):
        totals = LedgerTotals(total_tokens=tokens, calls=2)
        ledger.record_task_outcome(
            turn_id=f"t{index}",
            verified_success=True,
            task_tier="standard",
            totals=totals,
        )
    # Outcomes written to disk survive a fresh reader.
    assert len(TaskTokenLedger.restore(ledger_path).outcomes()) == 3

    forecast = forecast_task_budget(
        "Review the module under lib/parser and adjust the helper function so it "
        "records the elapsed time for each request and reports it in the debug log",
        RepoStats(file_count=10),
        work_dir=tmp_path,
    )
    assert forecast.tier == "standard"
    assert forecast.basis == "historical"
    assert forecast.sample_count == 3
    assert forecast.estimated_tokens_p50 == 20_000
    assert forecast.estimated_tokens_p90 == 30_000
    assert forecast.recommended_soft_budget == 20_000
    assert forecast.recommended_hard_budget == 30_000


def test_collect_repo_stats_counts_files(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("hello\nworld\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "ignored.js").write_text("x" * 100, encoding="utf-8")
    stats = collect_repo_stats(tmp_path)
    assert stats.file_count == 2
    assert stats.total_bytes > 0
    assert stats.total_lines >= 3


def test_create_config_applies_cli_budget_defaults() -> None:
    import kimix.base as base
    from kimix.utils.config import _create_config

    provider = {
        "model": "kimi-k2",
        "max_context_size": 100000,
        "url": "https://api.example.com/v1",
        "type": "openai_legacy",
        "api_key": "sk-test",
    }
    base.set_default_budget_limits(token_budget=123456)
    try:
        cfg, _ = _create_config(provider)
    finally:
        base.set_default_budget_limits(None)
    assert cfg.loop_control.task_token_budget == 123456


@pytest.mark.asyncio
async def test_budget_slash_command_sets_and_reports(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kimi_cli.soul import slash as slash_mod

    ledger = TaskTokenLedger.restore(
        tmp_path / "token_ledger.jsonl", root_session_id=runtime.session.id
    )
    runtime.token_ledger = ledger
    provider = _ScriptedProvider([_text_reply("unused")])
    soul, _context = _build_soul(runtime, tmp_path, provider)
    soul._current_turn_user_text = "fix a small bug in the parser helper"
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)

    sent: list[str] = []
    monkeypatch.setattr(slash_mod, "wire_send", lambda msg: sent.append(msg.text))

    await slash_mod.cmd_budget(soul, "500000")
    assert runtime.config.loop_control.task_token_budget == 500000
    assert any("500,000" in text for text in sent)

    ledger.record_usage(
        _tokens(600, 100), call_kind="main", model="kimi-k2"
    )
    ledger.record_task_outcome(
        turn_id="untested", verified_success=False, verification_status="not_run",
        criteria_summary={"stop_reason": "no_tool_calls"},
    )
    sent.clear()
    await slash_mod.cmd_budget(soul, "")
    report = "\n".join(sent)
    assert "tokens:" in report and "700" in report
    assert "natural_stops=1 self_checks_passed=0" in report
    assert "Forecast:" in report

    sent.clear()
    await slash_mod.cmd_budget(soul, "forecast fix typo in README")
    assert "Forecast:" in "\n".join(sent)

    await slash_mod.cmd_budget(soul, "off")
    assert runtime.config.loop_control.task_token_budget is None


@pytest.mark.asyncio
async def test_budget_dispatch_block_reason_respects_hard_limit(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = TaskTokenLedger.restore(
        tmp_path / "token_ledger.jsonl", root_session_id=runtime.session.id
    )
    runtime.token_ledger = ledger
    runtime.config.loop_control.task_token_budget = 100
    provider = _ScriptedProvider([_text_reply("unused")])
    soul, _context = _build_soul(runtime, tmp_path, provider)
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    assert soul.budget_dispatch_block_reason() is None
    ledger.record_usage(_tokens(150, 0), call_kind="main", model="kimi-k2")
    reason = soul.budget_dispatch_block_reason()
    assert isinstance(reason, str) and "budget exhausted" in reason


def test_parse_token_budget_suffixes() -> None:
    from kimi_cli.soul.budget_guard import parse_token_budget

    assert parse_token_budget("250000") == 250_000
    assert parse_token_budget("250k") == 250_000
    assert parse_token_budget("2m") == 2_000_000
    assert parse_token_budget("1.5b") == 1_500_000_000
    assert parse_token_budget(" 1,000 ") == 1000
    assert parse_token_budget("0") == 0
    assert parse_token_budget("") is None
    assert parse_token_budget("abc") is None


def test_ledger_totals_dict_and_failure_isolation(tmp_path: Path) -> None:
    from kimi_cli.soul.token_ledger import ledger_totals_dict

    class _Boom:
        def totals(self) -> Any:
            raise RuntimeError("boom")

    assert ledger_totals_dict(None) is None
    assert ledger_totals_dict(_Boom()) is None

    ledger = TaskTokenLedger.restore(tmp_path / "token_ledger.jsonl", root_session_id="r")
    ledger.record_usage(_tokens(10, 5), call_kind="main", model="kimi-k2")
    data = ledger_totals_dict(ledger)
    assert data is not None and data["total_tokens"] == 15
