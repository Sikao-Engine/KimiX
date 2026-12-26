"""Deterministic, strict, test-only chat provider.

This provider is test infrastructure: production code never imports it.  It is
placed in the same layer as :mod:`kosong.chat_provider.mock`, ``echo`` and
:mod:`kosong.chat_provider.chaos` so both root ``tests/`` and ``kimi-cli/tests/``
can import it without packaging changes.

Design goals:

- Record every request (system prompt, tools, history, hashes) for assertions.
- Consume a script of replies; an unexpected extra request fails loudly with a
  :class:`SimulatedBackendError` (subclass of ``AssertionError``) that names the
  request index, tool names and last user text instead of raising
  ``StopIteration``/``IndexError``.
- Strictly validate tool-call names against the declared tool list and validate
  JSON arguments before any tool runs.
- Support error replies for retry/overflow tests.
- Clones created by ``with_thinking`` / ``with_generation_kwargs`` share the
  same mutable script/recording state so retries and per-step clones continue
  the script instead of replaying it from the beginning.
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import AsyncIterator, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self

import orjson
import xxhash

from kosong.chat_provider import (
    ChatProvider,
    StreamedMessage,
    StreamedMessagePart,
    ThinkingEffort,
    TokenUsage,
)
from kosong.message import Message, TextPart, ThinkPart, ToolCall
from kosong.tooling import Tool

if TYPE_CHECKING:

    def type_check(simulated: SimulatedChatProvider):
        _: ChatProvider = simulated


class SimulatedBackendError(AssertionError):
    """Raised when the simulated backend receives an unexpected request or
    a script entry is invalid. Subclasses AssertionError so pytest reports the
    exact expectation mismatch."""


@dataclass(frozen=True, slots=True)
class SimulatedToolCall:
    name: str
    arguments: dict[str, Any] | str = field(default_factory=dict)
    call_id: str | None = None


@dataclass(frozen=True, slots=True)
class SimulatedReply:
    text: str = ""
    think: str = ""
    tool_calls: tuple[SimulatedToolCall, ...] = ()
    usage: TokenUsage | None = None
    error: BaseException | None = None
    response_id: str | None = None

    @classmethod
    def text_reply(cls, text: str, *, usage: TokenUsage | None = None) -> SimulatedReply:
        return cls(text=text, usage=usage)

    @classmethod
    def tool_call(
        cls,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        call_id: str | None = None,
        text: str = "",
        think: str = "",
        usage: TokenUsage | None = None,
    ) -> SimulatedReply:
        return cls(
            text=text,
            think=think,
            tool_calls=(SimulatedToolCall(name=name, arguments=arguments or {}, call_id=call_id),),
            usage=usage,
        )

    @classmethod
    def error_reply(cls, exc: BaseException) -> SimulatedReply:
        return cls(error=exc)

    def with_usage(
        self,
        *,
        input_other: int = 0,
        output: int = 0,
        input_cache_read: int = 0,
        input_cache_creation: int = 0,
        reasoning_tokens: int | None = None,
    ) -> SimulatedReply:
        """Return a copy of this reply with explicit deterministic usage."""
        return SimulatedReply(
            text=self.text,
            think=self.think,
            tool_calls=self.tool_calls,
            usage=TokenUsage(
                input_other=input_other,
                output=output,
                input_cache_read=input_cache_read,
                input_cache_creation=input_cache_creation,
                reasoning_tokens=reasoning_tokens,
            ),
            error=self.error,
            response_id=self.response_id,
        )


def simulated_usage(
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read: int = 0,
    cache_write: int = 0,
    reasoning_tokens: int | None = None,
) -> TokenUsage:
    """Helper building a :class:`TokenUsage` with predictable values."""
    return TokenUsage(
        input_other=input_tokens,
        output=output_tokens,
        input_cache_read=cache_read,
        input_cache_creation=cache_write,
        reasoning_tokens=reasoning_tokens,
    )


@dataclass(frozen=True, slots=True)
class RecordedRequest:
    index: int
    """0-based request index."""
    system_prompt: str
    tools: tuple[Tool, ...]
    history: tuple[Message, ...]
    tool_names: tuple[str, ...]
    system_prompt_hash: str
    tools_hash: str
    input_tokens_estimate: int
    thinking_effort: Any = None

    def last_user_text(self, sep: str = "\n") -> str:
        for message in reversed(self.history):
            if message.role == "user":
                return message.extract_text(sep)
        return ""

    def tool_message_texts(self, sep: str = "\n") -> list[str]:
        return [m.extract_text(sep) for m in self.history if m.role == "tool"]


def _hash_text(text: str) -> str:
    return xxhash.xxh64(text.encode("utf-8")).hexdigest()


def _hash_tools(tools: Sequence[Tool]) -> str:
    try:
        payload = orjson.dumps([tool.model_dump(exclude_none=True) for tool in tools])
    except Exception:  # noqa: BLE001 - hashing must never break the fake
        payload = repr(tools).encode("utf-8")
    return xxhash.xxh64(payload).hexdigest()


def _estimate_input_tokens(history: Sequence[Message], model: str | None = None) -> int:
    try:
        from kimi_cli.utils.tokens import count_message_tokens

        return int(count_message_tokens(list(history), model=model))
    except Exception:  # noqa: BLE001 - test infra must degrade gracefully
        serialized = "".join(m.model_dump_json() for m in history)
        return len(serialized) // 4


class _SimulatedState:
    """Mutable state shared by all clones of one provider instance."""

    def __init__(self, script: Iterable[SimulatedReply | Any]) -> None:
        self.script: deque[SimulatedReply | Any] = deque(script)
        self.requests: list[RecordedRequest] = []
        self.next_index = 0
        self.last_reply: SimulatedReply | None = None


class SimulatedChatProvider:
    """Strict scripted chat provider for offline efficiency verification."""

    name = "simulated"

    def __init__(
        self,
        script: Iterable[SimulatedReply | Any] = (),
        *,
        model_name: str = "simulated-model",
        default_usage: TokenUsage | None = None,
        strict: bool = True,
        allow_repeat_last: bool = False,
        extra_tool_names: Iterable[str] = (),
    ) -> None:
        self._state = _SimulatedState(script)
        self._model_name = model_name
        self._default_usage = default_usage
        self._strict = strict
        self._allow_repeat_last = allow_repeat_last
        self._extra_tool_names = tuple(extra_tool_names)
        self._thinking_effort: ThinkingEffort | None = None
        self._generation_kwargs: dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    # ChatProvider interface
    # ------------------------------------------------------------------ #
    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return self._thinking_effort

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> SimulatedStreamedMessage:
        index = self._state.next_index
        self._state.next_index += 1
        tool_list = tuple(tools)
        tool_names = tuple(tool.name for tool in tool_list)
        try:
            history_copy = tuple(message.model_copy(deep=True) for message in history)
            tools_copy = tuple(tool.model_copy(deep=True) for tool in tool_list)
        except Exception:  # noqa: BLE001 - tests can pass duck-typed fakes
            history_copy = tuple(history)
            tools_copy = tuple(tool_list)

        record = RecordedRequest(
            index=index,
            system_prompt=system_prompt,
            tools=tools_copy,
            history=history_copy,
            tool_names=tool_names,
            system_prompt_hash=_hash_text(system_prompt),
            tools_hash=_hash_tools(tool_list),
            input_tokens_estimate=_estimate_input_tokens(history_copy, model=self._model_name),
            thinking_effort=self._thinking_effort,
        )
        self._state.requests.append(record)

        reply = self._resolve_reply(record)
        if reply.error is not None:
            raise reply.error

        parts = self._build_parts(reply, record, tool_names)
        if not parts:
            raise SimulatedBackendError(
                f"invalid script entry for request #{index}: reply must produce at least "
                "one of think/text/tool_call unless error is set"
            )
        return SimulatedStreamedMessage(
            parts=parts,
            message_id=reply.response_id or f"sim-{index}",
            usage=reply.usage if reply.usage is not None else self._default_usage,
        )

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        copied = copy.copy(self)
        copied._thinking_effort = effort
        return copied

    def with_generation_kwargs(self, **kwargs: Any) -> Self:
        copied = copy.copy(self)
        copied._generation_kwargs = {**self._generation_kwargs, **kwargs}
        return copied

    # ------------------------------------------------------------------ #
    # inspection
    # ------------------------------------------------------------------ #
    @property
    def requests(self) -> list[RecordedRequest]:
        return self._state.requests

    @property
    def remaining(self) -> int:
        return len(self._state.script)

    def assert_consumed(self) -> None:
        """Fail if any script entry remains (i.e. fewer requests than planned,
        or an expected request never happened)."""
        remaining = len(self._state.script)
        if remaining:
            raise SimulatedBackendError(
                f"simulated script not fully consumed: {remaining} entr"
                f"{'y' if remaining == 1 else 'ies'} remaining after "
                f"{len(self._state.requests)} request(s)"
            )

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _resolve_reply(self, record: RecordedRequest) -> SimulatedReply:
        if not self._state.script:
            if self._allow_repeat_last and self._state.last_reply is not None:
                return self._state.last_reply
            raise SimulatedBackendError(
                f"unexpected request #{record.index}: script exhausted. "
                f"system_prompt_len={len(record.system_prompt)} "
                f"tools={list(record.tool_names)} "
                f"history_len={len(record.history)}. "
                f"Last user text: {record.last_user_text()!r}"
            )
        entry = self._state.script.popleft()
        if callable(entry):
            reply = entry(record)
        else:
            reply = entry
        if not isinstance(reply, SimulatedReply):
            raise SimulatedBackendError(
                f"invalid script entry for request #{record.index}: expected SimulatedReply, "
                f"got {type(reply).__name__}"
            )
        self._state.last_reply = reply
        return reply

    def _build_parts(
        self,
        reply: SimulatedReply,
        record: RecordedRequest,
        tool_names: tuple[str, ...],
    ) -> list[StreamedMessagePart]:
        parts: list[StreamedMessagePart] = []
        if reply.think:
            parts.append(ThinkPart(think=reply.think))
        if reply.text:
            parts.append(TextPart(text=reply.text))
        allowed = set(tool_names) | set(self._extra_tool_names)
        for position, call in enumerate(reply.tool_calls):
            if self._strict and call.name not in allowed:
                raise SimulatedBackendError(
                    f"unexpected tool call {call.name!r} in request #{record.index}: "
                    f"declared tools={list(tool_names)}; "
                    f"extra allowed={list(self._extra_tool_names)}"
                )
            arguments = self._encode_arguments(call, record)
            parts.append(
                ToolCall(
                    id=call.call_id or f"call-{record.index}-{position}",
                    function=ToolCall.FunctionBody(name=call.name, arguments=arguments),
                )
            )
        return parts

    def _encode_arguments(self, call: SimulatedToolCall, record: RecordedRequest) -> str:
        arguments = call.arguments
        if isinstance(arguments, str):
            try:
                orjson.loads(arguments)
            except orjson.JSONDecodeError as exc:
                raise SimulatedBackendError(
                    f"invalid tool-call arguments for {call.name!r} in request "
                    f"#{record.index}: string is not valid JSON: {arguments!r}"
                ) from exc
            return arguments
        if isinstance(arguments, dict):
            try:
                return orjson.dumps(arguments).decode("utf-8")
            except orjson.JSONEncodeError as exc:
                raise SimulatedBackendError(
                    f"invalid tool-call arguments for {call.name!r} in request "
                    f"#{record.index}: dict is not JSON-serializable: {arguments!r}"
                ) from exc
        raise SimulatedBackendError(
            f"invalid tool-call arguments for {call.name!r} in request #{record.index}: "
            f"expected dict or JSON string, got {type(arguments).__name__}"
        )


class SimulatedStreamedMessage(StreamedMessage):
    """Streamed message backing :class:`SimulatedChatProvider`."""

    def __init__(
        self,
        *,
        parts: list[StreamedMessagePart],
        message_id: str,
        usage: TokenUsage | None,
    ) -> None:
        self._iter = self._to_stream(parts)
        self._id = message_id
        self._usage = usage

    def __aiter__(self) -> AsyncIterator[StreamedMessagePart]:
        return self

    async def __anext__(self) -> StreamedMessagePart:
        return await self._iter.__anext__()

    async def _to_stream(
        self, parts: list[StreamedMessagePart]
    ) -> AsyncIterator[StreamedMessagePart]:
        for part in parts:
            yield part

    @property
    def id(self) -> str | None:
        return self._id

    @property
    def usage(self) -> TokenUsage | None:
        return self._usage
