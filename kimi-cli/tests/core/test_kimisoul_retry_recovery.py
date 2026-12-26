from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Self
from unittest.mock import AsyncMock

import pytest
from kosong.chat_provider import (
    APIConnectionError,
    APIEmptyResponseError,
    APIStatusError,
    ChatProviderError,
    StreamedMessagePart,
    ThinkingEffort,
    TokenUsage,
)
from kosong.message import Message, TextPart, ThinkPart
from kosong.tooling import Tool
from kosong.tooling.simple import SimpleToolset
from pydantic import SecretStr

from kimi_cli.config import LLMModel, LLMProvider, OAuthRef
from kimi_cli.llm import LLM
from kimi_cli.soul import SessionRestartRequired, run_soul
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.context import Context
from kimi_cli.soul.kimisoul import (
    KimiSoul,
    _RETRY_WAIT,
    classify_api_error,
    is_rate_limit_error,
)
from kimi_cli.utils.aioqueue import QueueShutDown
from kimi_cli.wire import Wire
from kimi_cli.wire.types import ReasoningBegin, StepBegin, StepRetry

import kimi_cli.soul.kimisoul as kimisoul_module


class StaticStreamedMessage:
    def __init__(self, parts: Sequence[StreamedMessagePart]) -> None:
        self._iter = self._to_stream(parts)

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> StreamedMessagePart:
        return await self._iter.__anext__()

    async def _to_stream(
        self, parts: Sequence[StreamedMessagePart]
    ) -> AsyncIterator[StreamedMessagePart]:
        for part in parts:
            yield part

    @property
    def id(self) -> str | None:
        return "recovering"

    @property
    def usage(self) -> TokenUsage | None:
        return None


class RecoveringSequenceProvider:
    name = "recovering-sequence"

    def __init__(self) -> None:
        self.generate_attempts = 0
        self.recovery_calls = 0

    @property
    def model_name(self) -> str:
        return "recovering-sequence"

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> StaticStreamedMessage | PartialThenErrorStreamedMessage:
        self.generate_attempts += 1
        if self.generate_attempts == 1:
            raise APIConnectionError("Connection error.")
        return StaticStreamedMessage([TextPart(text="recovered")])

    def on_retryable_error(self, error: BaseException) -> bool:
        self.recovery_calls += 1
        return True

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self


class AlwaysConnectionErrorProvider:
    name = "always-connection-error"

    def __init__(self) -> None:
        self.generate_attempts = 0
        self.recovery_calls = 0

    @property
    def model_name(self) -> str:
        return "always-connection-error"

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> StaticStreamedMessage:
        self.generate_attempts += 1
        raise APIConnectionError("Connection error.")

    def on_retryable_error(self, error: BaseException) -> bool:
        self.recovery_calls += 1
        return True

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self


class StatusErrorThenSuccessProvider:
    name = "status-error-then-success"

    def __init__(self, status_code: int = 503) -> None:
        self.generate_attempts = 0
        self.recovery_calls = 0
        self._status_code = status_code

    @property
    def model_name(self) -> str:
        return "status-error-then-success"

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> StaticStreamedMessage:
        self.generate_attempts += 1
        if self.generate_attempts < 3:
            raise APIStatusError(self._status_code, f"Status {self._status_code}")
        return StaticStreamedMessage([TextPart(text="status recovered")])

    def on_retryable_error(self, error: BaseException) -> bool:
        self.recovery_calls += 1
        return True

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self


class PartialStreamThenStatusErrorProvider:
    name = "partial-stream-then-status-error"

    def __init__(self, status_code: int = 429) -> None:
        self.generate_attempts = 0
        self._status_code = status_code

    @property
    def model_name(self) -> str:
        return "partial-stream-then-status-error"

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> StaticStreamedMessage | PartialThenErrorStreamedMessage:
        self.generate_attempts += 1
        if self.generate_attempts == 1:
            return PartialThenErrorStreamedMessage(
                [ThinkPart(think="old attempt")],
                APIStatusError(self._status_code, f"Status {self._status_code}"),
            )
        return StaticStreamedMessage([ThinkPart(think="new attempt"), TextPart(text="done")])

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self


class PartialThenErrorStreamedMessage:
    def __init__(self, parts: Sequence[StreamedMessagePart], error: BaseException) -> None:
        self._iter = self._to_stream(parts, error)

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> StreamedMessagePart:
        return await self._iter.__anext__()

    async def _to_stream(
        self, parts: Sequence[StreamedMessagePart], error: BaseException
    ) -> AsyncIterator[StreamedMessagePart]:
        for part in parts:
            yield part
        raise error

    @property
    def id(self) -> str | None:
        return "partial-error"

    @property
    def usage(self) -> TokenUsage | None:
        return None


class NonRetryableConnectionProvider:
    name = "non-retryable-connection"

    def __init__(self) -> None:
        self.generate_attempts = 0

    @property
    def model_name(self) -> str:
        return "non-retryable-connection"

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> StaticStreamedMessage:
        self.generate_attempts += 1
        if self.generate_attempts == 1:
            raise APIConnectionError("Connection error.")
        return StaticStreamedMessage([TextPart(text="non-retryable recovered")])

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self


class ConnectionThen401ThenSuccessProvider:
    name = "connection-then-401-then-success"

    def __init__(self) -> None:
        self.generate_attempts = 0
        self.recovery_calls = 0

    @property
    def model_name(self) -> str:
        return "connection-then-401-then-success"

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> StaticStreamedMessage:
        self.generate_attempts += 1
        if self.generate_attempts == 1:
            raise APIConnectionError("Connection error.")
        if self.generate_attempts == 2:
            raise APIStatusError(401, "expired token")
        return StaticStreamedMessage([TextPart(text="auth recovered")])

    def on_retryable_error(self, error: BaseException) -> bool:
        self.recovery_calls += 1
        return True

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self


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
        name="Retry Test Agent",
        system_prompt="Retry test prompt.",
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


async def _collect_ui_messages(wire: Wire, seen: list[object]) -> None:
    wire_ui = wire.ui_side(merge=True)
    while True:
        try:
            seen.append(await wire_ui.receive())
        except QueueShutDown:
            return


@pytest.mark.asyncio
async def test_step_retry_recovers_retryable_provider(runtime: Runtime, tmp_path: Path) -> None:
    runtime.config.loop_control.max_retries_per_step = 2
    provider = RecoveringSequenceProvider()
    llm = LLM(
        chat_provider=provider,
        max_context_size=100_000,
        capabilities=set(),
    )
    soul, context = _make_soul(runtime, llm, tmp_path)

    await run_soul(soul, "trigger recovery", _drain_ui_messages, asyncio.Event())

    assert provider.generate_attempts == 2
    assert provider.recovery_calls == 1
    assert context.history[-1].extract_text(" ").strip() == "recovered"


@pytest.mark.asyncio
async def test_step_connection_error_recovery_only_retries_once(
    runtime: Runtime, tmp_path: Path
) -> None:
    runtime.config.loop_control.max_retries_per_step = 5
    provider = AlwaysConnectionErrorProvider()
    llm = LLM(
        chat_provider=provider,
        max_context_size=100_000,
        capabilities=set(),
    )
    soul, _ = _make_soul(runtime, llm, tmp_path)

    with pytest.raises(SessionRestartRequired):
        await run_soul(soul, "trigger connection failure", _drain_ui_messages, asyncio.Event())

    assert provider.generate_attempts == 2
    assert provider.recovery_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [503, 504], ids=["503", "504"])
async def test_step_status_error_still_uses_tenacity_retries(
    runtime: Runtime, tmp_path: Path, status_code: int
) -> None:
    runtime.config.loop_control.max_retries_per_step = 3
    provider = StatusErrorThenSuccessProvider(status_code=status_code)
    llm = LLM(
        chat_provider=provider,
        max_context_size=100_000,
        capabilities=set(),
    )
    soul, context = _make_soul(runtime, llm, tmp_path)

    await run_soul(soul, "trigger status retry", _drain_ui_messages, asyncio.Event())

    assert provider.generate_attempts == 3
    assert provider.recovery_calls == 0
    assert context.history[-1].extract_text(" ").strip() == "status recovered"


@pytest.mark.asyncio
async def test_step_retry_event_after_partial_stream(runtime: Runtime, tmp_path: Path) -> None:
    runtime.config.loop_control.max_retries_per_step = 2
    provider = PartialStreamThenStatusErrorProvider(status_code=429)
    llm = LLM(
        chat_provider=provider,
        max_context_size=100_000,
        capabilities=set(),
    )
    soul, context = _make_soul(runtime, llm, tmp_path)
    seen: list[object] = []

    await run_soul(
        soul,
        "trigger streamed status retry",
        lambda wire: _collect_ui_messages(wire, seen),
        asyncio.Event(),
    )

    assert provider.generate_attempts == 2
    assert [type(msg) for msg in seen if isinstance(msg, StepBegin)] == [StepBegin]
    retry = next(msg for msg in seen if isinstance(msg, StepRetry))
    assert retry.n == 1
    assert retry.next_attempt == 2
    assert retry.max_attempts == 2
    assert retry.error_type == "APIStatusError"
    assert retry.status_code == 429
    parts = [msg for msg in seen if isinstance(msg, ThinkPart | TextPart)]
    assert parts == [
        ThinkPart(think="old attempt"),
        ThinkPart(think="new attempt"),
        TextPart(text="done"),
    ]
    # Each retry attempt announces its own reasoning start on the merged wire.
    assert [msg for msg in seen if isinstance(msg, ReasoningBegin)] == [
        ReasoningBegin(),
        ReasoningBegin(),
    ]
    assert context.history[-1].extract_text(" ").strip() == "done"


@pytest.mark.asyncio
async def test_step_non_retryable_provider_keeps_tenacity_connection_retries(
    runtime: Runtime, tmp_path: Path
) -> None:
    runtime.config.loop_control.max_retries_per_step = 2
    provider = NonRetryableConnectionProvider()
    llm = LLM(
        chat_provider=provider,
        max_context_size=100_000,
        capabilities=set(),
    )
    soul, context = _make_soul(runtime, llm, tmp_path)

    await run_soul(
        soul, "trigger non-retryable connection retry", _drain_ui_messages, asyncio.Event()
    )

    assert provider.generate_attempts == 2
    assert context.history[-1].extract_text(" ").strip() == "non-retryable recovered"


@pytest.mark.asyncio
async def test_step_connection_recovery_then_401_triggers_oauth_refresh(
    runtime: Runtime, tmp_path: Path
) -> None:
    oauth_provider = LLMProvider(
        type="kimi",
        base_url="https://api.test/v1",
        api_key=SecretStr(""),
        oauth=OAuthRef(storage="file", key="oauth/kimi-code"),
    )
    oauth_model = LLMModel(
        model="kimi-for-coding",
        max_context_size=100_000,
    )
    runtime.config.provider = oauth_provider
    runtime.config.model = oauth_model

    provider = ConnectionThen401ThenSuccessProvider()
    llm = LLM(
        chat_provider=provider,
        max_context_size=100_000,
        capabilities=set(),
        model_config=oauth_model,
        provider_config=oauth_provider,
    )
    soul, context = _make_soul(runtime, llm, tmp_path)

    refresh_mock = AsyncMock()
    runtime.oauth.ensure_fresh = refresh_mock

    await run_soul(soul, "trigger mixed recovery", _drain_ui_messages, asyncio.Event())

    assert provider.generate_attempts == 3
    assert provider.recovery_calls == 1
    assert context.history[-1].extract_text(" ").strip() == "auth recovered"
    assert len(refresh_mock.await_args_list) == 2
    assert any(call.kwargs.get("force") is True for call in refresh_mock.await_args_list)


# ---------------------------------------------------------------------------
# Rate-limit-aware retry wait strategy
# ---------------------------------------------------------------------------


class _FakeRetryState:
    """Minimal stand-in for tenacity.RetryCallState for wait-strategy tests."""

    def __init__(self, attempt_number: int, exception: BaseException | None) -> None:
        self.attempt_number = attempt_number
        self.outcome = self._Outcome(exception)

    class _Outcome:
        def __init__(self, exception: BaseException | None) -> None:
            self._exception = exception

        def exception(self) -> BaseException | None:
            return self._exception


def test_rate_limit_wait_uses_retry_after_header() -> None:
    err = APIStatusError(
        429,
        "rate limited",
        headers={"retry-after": "5", "x-request-id": "req-1"},
    )
    state = _FakeRetryState(attempt_number=1, exception=err)
    assert _RETRY_WAIT(state) == 5.0


def test_rate_limit_wait_caps_retry_after() -> None:
    err = APIStatusError(
        429,
        "rate limited",
        headers={"retry-after": "120"},
    )
    state = _FakeRetryState(attempt_number=1, exception=err)
    assert _RETRY_WAIT(state) == 60.0


def test_rate_limit_wait_falls_back_to_exponential_backoff() -> None:
    err = APIStatusError(429, "rate limited")
    state = _FakeRetryState(attempt_number=1, exception=err)
    wait = _RETRY_WAIT(state)
    assert 1.0 <= wait <= 2.0


def test_non_rate_limit_status_uses_default_backoff() -> None:
    err = APIStatusError(503, "service unavailable")
    state = _FakeRetryState(attempt_number=1, exception=err)
    wait = _RETRY_WAIT(state)
    assert 0.3 <= wait <= 0.8


def test_non_api_error_uses_default_backoff() -> None:
    err = APIConnectionError("connection reset")
    state = _FakeRetryState(attempt_number=1, exception=err)
    wait = _RETRY_WAIT(state)
    assert 0.3 <= wait <= 0.8


# ---------------------------------------------------------------------------
# Provider-agnostic throttling handling ("Too many requests")
# ---------------------------------------------------------------------------

_THROTTLING_PAYLOAD = (
    "{'request_id': 'fo365898-0o4d-432c-b74a-3f6e19f229c3', "
    "'code': 'Throttling', 'message': 'An error occurred in model serving, "
    "error message is: [Too many requests.]'}"
)
"""The payload reported by the gateway that originally killed the turn.

It carries no HTTP status code and is surfaced by kosong as a plain
``ChatProviderError`` (an in-stream SSE error event converted by
``convert_error``), so the step retry loop never saw a 429.
"""


class ThrottlingChatProviderErrorProvider:
    """Raises a status-less throttling ``ChatProviderError`` for N attempts."""

    name = "throttling-chat-provider-error"

    def __init__(self, *, failures: int = 1) -> None:
        self.generate_attempts = 0
        self.failures = failures

    @property
    def model_name(self) -> str:
        return "throttling-chat-provider-error"

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> StaticStreamedMessage:
        self.generate_attempts += 1
        if self.generate_attempts <= self.failures:
            raise ChatProviderError(_THROTTLING_PAYLOAD)
        return StaticStreamedMessage([TextPart(text="throttle recovered")])

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self


class NonThrottlingChatProviderErrorProvider:
    """Raises a deterministic ``ChatProviderError`` (must never be retried)."""

    name = "non-throttling-chat-provider-error"

    def __init__(self) -> None:
        self.generate_attempts = 0

    @property
    def model_name(self) -> str:
        return "non-throttling-chat-provider-error"

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> StaticStreamedMessage:
        self.generate_attempts += 1
        raise ChatProviderError("Invalid request: messages[0].role is missing")

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self


def _zero_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the (multi-second) rate-limit backoff so tests stay fast."""
    from tenacity import wait_none

    monkeypatch.setattr(kimisoul_module, "_RETRY_WAIT", wait_none())


@pytest.mark.parametrize(
    "error",
    [
        # Status-less throttling payload (in-stream SSE error event).
        ChatProviderError(_THROTTLING_PAYLOAD),
        # Gateway that reports throttling with a non-429 status.
        APIStatusError(400, _THROTTLING_PAYLOAD),
        # Canonical 429.
        APIStatusError(429, "Too many requests"),
    ],
    ids=["statusless-payload", "400-throttling", "429"],
)
def test_is_rate_limit_error_recognizes_throttling(error: BaseException) -> None:
    assert is_rate_limit_error(error) is True


def test_is_rate_limit_error_sees_through_the_cause_chain() -> None:
    wrapper = ChatProviderError("Error: upstream failure")
    wrapper.__cause__ = APIStatusError(429, "Too many requests")
    assert is_rate_limit_error(wrapper) is True


def test_is_rate_limit_error_rejects_non_throttling_errors() -> None:
    assert is_rate_limit_error(APIStatusError(400, "invalid request: bad tool schema")) is False
    assert is_rate_limit_error(ChatProviderError("Invalid API key")) is False
    assert is_rate_limit_error(APIConnectionError("connection reset")) is False
    assert is_rate_limit_error(None) is False


def test_is_retryable_error_covers_statusless_throttling() -> None:
    assert KimiSoul._is_retryable_error(ChatProviderError(_THROTTLING_PAYLOAD)) is True
    assert KimiSoul._is_retryable_error(APIStatusError(400, _THROTTLING_PAYLOAD)) is True
    # Deterministic errors stay non-retryable.
    assert KimiSoul._is_retryable_error(ChatProviderError("Invalid API key")) is False
    assert KimiSoul._is_retryable_error(APIStatusError(400, "invalid request")) is False
    # The pre-existing set keeps working.
    assert KimiSoul._is_retryable_error(APIStatusError(503, "unavailable")) is True
    assert KimiSoul._is_retryable_error(APIEmptyResponseError("think only")) is True


def test_classify_api_error_labels_throttling_payloads_as_rate_limit() -> None:
    assert classify_api_error(APIStatusError(400, _THROTTLING_PAYLOAD)) == ("rate_limit", 400)
    assert classify_api_error(ChatProviderError(_THROTTLING_PAYLOAD)) == ("rate_limit", None)


@pytest.mark.asyncio
async def test_step_retries_throttling_chat_provider_error(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A "Too many requests" payload must be retried instead of failing the turn."""
    _zero_wait(monkeypatch)
    runtime.config.loop_control.max_retries_per_step = 3
    provider = ThrottlingChatProviderErrorProvider(failures=2)
    llm = LLM(chat_provider=provider, max_context_size=100_000, capabilities=set())
    soul, context = _make_soul(runtime, llm, tmp_path)
    seen: list[object] = []

    await run_soul(
        soul,
        "trigger throttling retry",
        lambda wire: _collect_ui_messages(wire, seen),
        asyncio.Event(),
    )

    assert provider.generate_attempts == 3
    assert context.history[-1].extract_text(" ").strip() == "throttle recovered"
    retries = [msg for msg in seen if isinstance(msg, StepRetry)]
    assert [retry.next_attempt for retry in retries] == [2, 3]
    assert all(retry.status_code is None for retry in retries)


@pytest.mark.asyncio
async def test_step_throttling_exhaustion_requests_session_restart(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once the retry budget is spent the turn restarts instead of dying outright."""
    _zero_wait(monkeypatch)
    runtime.config.loop_control.max_retries_per_step = 2
    provider = ThrottlingChatProviderErrorProvider(failures=99)
    llm = LLM(chat_provider=provider, max_context_size=100_000, capabilities=set())
    soul, _ = _make_soul(runtime, llm, tmp_path)

    with pytest.raises(SessionRestartRequired) as exc_info:
        await run_soul(soul, "trigger throttling exhaustion", _drain_ui_messages, asyncio.Event())

    assert provider.generate_attempts == 2
    assert "[rate limited]" in str(exc_info.value)


@pytest.mark.asyncio
async def test_step_non_rate_limit_chat_provider_error_is_not_retried(
    runtime: Runtime, tmp_path: Path
) -> None:
    runtime.config.loop_control.max_retries_per_step = 5
    provider = NonThrottlingChatProviderErrorProvider()
    llm = LLM(chat_provider=provider, max_context_size=100_000, capabilities=set())
    soul, _ = _make_soul(runtime, llm, tmp_path)

    with pytest.raises(ChatProviderError):
        await run_soul(soul, "trigger fatal provider error", _drain_ui_messages, asyncio.Event())

    assert provider.generate_attempts == 1


def test_rate_limit_wait_uses_rate_limit_budget_for_statusless_throttling() -> None:
    state = _FakeRetryState(attempt_number=1, exception=ChatProviderError(_THROTTLING_PAYLOAD))
    wait = _RETRY_WAIT(state)
    # Rate-limit budget (initial 1.0s + up to 1.0s jitter), not the 0.3-0.8s
    # default budget used for ordinary transient errors.
    assert 1.0 <= wait <= 2.0


def test_rate_limit_wait_honors_retry_after_down_the_cause_chain() -> None:
    cause = APIStatusError(429, "rate limited", headers={"retry-after": "7"})
    wrapper = ChatProviderError("Error: rate limited")
    wrapper.__cause__ = cause
    state = _FakeRetryState(attempt_number=1, exception=wrapper)
    assert _RETRY_WAIT(state) == 7.0


class _LoopThenRecoverProvider:
    """Loops on the first ``loop_times`` calls, then answers cleanly."""

    name = "loop-then-recover"

    def __init__(self, loop_times: int = 1) -> None:
        self.generate_attempts = 0
        self.loop_times = loop_times
        self.histories: list[list[Message]] = []

    @property
    def model_name(self) -> str:
        return "loop-then-recover"

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> StaticStreamedMessage:
        self.generate_attempts += 1
        self.histories.append(list(history))
        if self.generate_attempts <= self.loop_times:
            return StaticStreamedMessage(
                [ThinkPart(think="Wait, let me check the same thing again. ")] * 1500
            )
        return StaticStreamedMessage([TextPart(text="Recovered cleanly.")])

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self


@pytest.mark.asyncio
@pytest.mark.parametrize("goal", [False, True])
async def test_step_reasoning_loop_recovers_in_turn_and_continues(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, goal: bool
) -> None:
    """A >1000x reasoning loop aborts the bad stream, discards the garbage, and
    nudges the model so the same session turn completes normally."""
    from kimi_cli.llm import _wrap_generate_with_loop_detection

    monkeypatch.delenv("KIMIX_LOOP_DETECTION_ENABLED", raising=False)
    runtime.config.loop_control.max_retries_per_step = 5
    provider = _LoopThenRecoverProvider(loop_times=1)
    _wrap_generate_with_loop_detection(provider)  # type: ignore[arg-type]
    llm = LLM(
        chat_provider=provider,  # type: ignore[arg-type]
        max_context_size=100_000,
        capabilities=set(),
    )
    soul, context = _make_soul(runtime, llm, tmp_path)
    seen: list[object] = []

    from kimi_cli.config import cli_goal_mode

    with cli_goal_mode.set(goal):
        await run_soul(
            soul,
            "trigger reasoning loop",
            lambda wire: _collect_ui_messages(wire, seen),
            asyncio.Event(),
        )

    assert provider.generate_attempts == 2
    assert context.history[-1].role == "assistant"
    assert context.history[-1].extract_text(" ").strip() == "Recovered cleanly."
    # The 1500x repeated reasoning never entered the persisted context.
    assert "Wait, let me check the same thing again." not in "".join(
        m.extract_text(" ") for m in context.history
    )
    # The recovery nudge reached the provider as a real user message.
    second_history = provider.histories[1]
    assert second_history[-1].role == "user"
    assert "[loop-recovery]" in second_history[-1].extract_text(" ")
    notices = [
        msg.text for msg in seen
        if isinstance(msg, TextPart) and "Recovering from LLM repetition loop" in msg.text
    ]
    assert notices == ["\n[Recovering from LLM repetition loop (1/2)...]\n"]


@pytest.mark.asyncio
async def test_step_reasoning_loop_exhausts_nudges_without_step_retries(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the provider keeps looping after the bounded nudges, raise
    ``LoopDetectedError`` (never tenacity step retries or session restart) so
    outer layers can fail over to a backup model."""
    from kimi_cli.llm import LoopDetectedError, _wrap_generate_with_loop_detection

    monkeypatch.delenv("KIMIX_LOOP_DETECTION_ENABLED", raising=False)
    runtime.config.loop_control.stream_loop_recovery_rounds = 2
    runtime.config.loop_control.max_retries_per_step = 5
    provider = _LoopThenRecoverProvider(loop_times=99)
    _wrap_generate_with_loop_detection(provider)  # type: ignore[arg-type]
    llm = LLM(
        chat_provider=provider,  # type: ignore[arg-type]
        max_context_size=100_000,
        capabilities=set(),
    )
    soul, _ = _make_soul(runtime, llm, tmp_path)
    seen: list[object] = []

    with pytest.raises(LoopDetectedError, match="reasoning stream"):
        await run_soul(
            soul,
            "trigger reasoning loop",
            lambda wire: _collect_ui_messages(wire, seen),
            asyncio.Event(),
        )

    assert provider.generate_attempts == 3  # initial + 2 recovery nudges
    assert not any(isinstance(msg, StepRetry) for msg in seen)
    notices = [
        msg.text for msg in seen
        if isinstance(msg, TextPart) and "Recovering from LLM repetition loop" in msg.text
    ]
    assert notices == [
        "\n[Recovering from LLM repetition loop (1/2)...]\n",
        "\n[Recovering from LLM repetition loop (2/2)...]\n",
    ]


@pytest.mark.asyncio
async def test_step_reasoning_loop_recovery_disabled(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``stream_loop_recovery_rounds = 0`` restores immediate fail-fast."""
    from kimi_cli.llm import LoopDetectedError, _wrap_generate_with_loop_detection

    monkeypatch.delenv("KIMIX_LOOP_DETECTION_ENABLED", raising=False)
    runtime.config.loop_control.stream_loop_recovery_rounds = 0
    provider = _LoopThenRecoverProvider(loop_times=99)
    _wrap_generate_with_loop_detection(provider)  # type: ignore[arg-type]
    llm = LLM(
        chat_provider=provider,  # type: ignore[arg-type]
        max_context_size=100_000,
        capabilities=set(),
    )
    soul, _ = _make_soul(runtime, llm, tmp_path)

    with pytest.raises(LoopDetectedError):
        await run_soul(
            soul,
            "trigger reasoning loop",
            _drain_ui_messages,
            asyncio.Event(),
        )

    assert provider.generate_attempts == 1
