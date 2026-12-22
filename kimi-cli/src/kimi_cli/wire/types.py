from __future__ import annotations

import asyncio
from typing import Any, Literal, TypeGuard, cast

from kosong.chat_provider import TokenUsage
from kosong.message import (
    AudioURLPart,
    ContentPart,
    ImageURLPart,
    TextPart,
    ThinkPart,
    ToolCall,
    ToolCallPart,
    VideoURLPart,
)
from kosong.tooling import (
    BriefDisplayBlock,
    DisplayBlock,
    ToolResult,
    ToolReturnValue,
    UnknownDisplayBlock,
)
from kosong.utils.typing import JsonType
from pydantic import BaseModel, Field, field_serializer, field_validator, model_validator

from kimi_cli.tools.display import (
    BackgroundTaskDisplayBlock,
    DiffDisplayBlock,
    ShellDisplayBlock,
    TodoDisplayBlock,
    TodoDisplayItem,
)
from kimi_cli.utils.typing import flatten_union


class TurnBegin(BaseModel):
    """
    Indicates the beginning of a new agent turn.
    This event must be sent before any other event in the turn.
    """

    user_input: str | list[ContentPart]


class SteerInput(BaseModel):
    """
    Indicates that the user appended follow-up input to the current running turn.
    This event is emitted after the current step finishes and the input is appended
    to context, before the next step begins.
    """

    user_input: str | list[ContentPart]


class TurnEnd(BaseModel):
    """
    Indicates the end of the current agent turn.
    This event must be sent after all other events in the turn.
    If the turn is interrupted, this event may be omitted.
    """

    pass


class StepBegin(BaseModel):
    """
    Indicates the beginning of a new agent step.
    This event must be sent before any other event in the step.
    """

    n: int
    """The step number."""


class StepInterrupted(BaseModel):
    """Indicates the current step was interrupted, either by user intervention or an error."""

    pass


class StepRetry(BaseModel):
    """Indicates that the current step attempt failed and will be retried."""

    n: int
    """The step number."""
    next_attempt: int
    """The next attempt number, 1-based."""
    max_attempts: int
    """The maximum number of attempts for this step."""
    wait_s: float
    """Seconds to wait before retrying."""
    error_type: str
    """The exception class name that triggered the retry."""
    status_code: int | None = None
    """HTTP status code when available."""


class ReasoningBegin(BaseModel):
    """
    Indicates that the LLM backend has started emitting reasoning content.

    Sent once per response immediately before its first visible ``ThinkPart``.
    Unlike ``ThinkPart`` (a mergeable part that ``WireSoulSide`` buffers until
    the reasoning block ends when ``merge_wire_messages=True``), this event is
    never merged or held back, so UI consumers can open the collapsed
    ``thinking...`` indicator as soon as reasoning starts instead of waiting
    for the whole block to finish.
    """

    pass


class CompactionBegin(BaseModel):
    """
    Indicates that a compaction just began.
    This event must be sent during a step, which means, between `StepBegin` and the next
    `StepBegin` or `StepInterrupted`. And, there must be a `CompactionEnd` directly following
    this event.
    """

    compaction_id: str | None = None
    """Unique ID for this compaction transaction, pairing Begin with End."""
    trigger: Literal["auto", "manual", "overflow"] | None = None
    """What triggered this compaction: 'auto' (ratio/reserved boundary),
    'manual' (/compact), or 'overflow' (context-window-exceeded recovery)."""
    shadowed_tokens: int | None = None
    """Estimated tokens being replaced (best-effort)."""


class CompactionEnd(BaseModel):
    """
    Indicates that a compaction just ended.
    This event must be sent directly after a `CompactionBegin` event.
    """

    compaction_id: str | None = None
    """Unique ID for this compaction transaction, pairing End with Begin."""
    trigger: Literal["auto", "manual", "overflow"] | None = None
    """What triggered this compaction: 'auto', 'manual', or 'overflow'."""
    shadowed_tokens: int | None = None
    """Estimated tokens being replaced (best-effort)."""
    estimated_token_count: int | None = None
    """Post-compaction token-count estimate."""
    error: str | None = None
    """Set when compaction failed after Begin."""


class HookTriggered(BaseModel):
    """A batch of hooks has been triggered and is now executing."""

    event: str
    """The hook event type, e.g. 'PreToolUse', 'Stop'."""
    target: str = ""
    """What the hooks are targeting: tool name for tool hooks,
    agent name for subagent hooks, etc."""
    hook_count: int = 1
    """Number of matched hooks running in parallel."""


class HookResolved(BaseModel):
    """A batch of hooks has finished executing."""

    event: str
    """The hook event type, e.g. 'PreToolUse', 'Stop'."""
    target: str = ""
    """Same as HookTriggered.target."""
    action: Literal["allow", "block"] = "allow"
    """Aggregate decision: 'block' if any hook blocked, 'allow' otherwise."""
    reason: str = ""
    """Reason for blocking. Empty if allowed."""
    duration_ms: int = 0
    """Wall-clock time for the entire batch, in milliseconds."""


class MCPLoadingBegin(BaseModel):
    """Indicates that MCP tool loading is in progress."""

    pass


class MCPLoadingEnd(BaseModel):
    """Indicates that MCP tool loading has finished."""

    pass


class MCPServerSnapshot(BaseModel):
    """A snapshot of one MCP server during startup."""

    name: str
    status: Literal["pending", "connecting", "connected", "failed", "unauthorized"]
    tools: tuple[str, ...] = ()
    resources: tuple[str, ...] = ()
    prompts: tuple[str, ...] = ()


class MCPStatusSnapshot(BaseModel):
    """A snapshot of MCP startup progress."""

    loading: bool
    connected: int
    total: int
    tools: int
    servers: tuple[MCPServerSnapshot, ...] = ()


class LLMToolSchema(BaseModel):
    """A single tool schema as sent to (or discovered for) the LLM."""

    name: str
    description: str
    parameters: dict[str, JsonType]


class LLMToolsSnapshot(BaseModel):
    """
    A content-addressed snapshot of the tool table sent to the LLM.
    Emitted once per unique ``hash``; subsequent `LLMRequest` events
    reference the snapshot by ``tools_hash``.

    This is an observability record: it is persisted to wire.jsonl but
    never replayed to UI clients (persisted != replayed).
    """

    hash: str
    """sha256 over the canonicalized (sorted-keys JSON) tool schemas."""
    tools: list[LLMToolSchema]


class LLMRequest(BaseModel):
    """
    A trace record of one outbound LLM request.

    This is an observability record: it is persisted to wire.jsonl but
    never replayed to UI clients (persisted != replayed).
    """

    kind: Literal["loop", "compaction"] = "loop"
    provider: str
    """The chat provider name, e.g. "kimi"."""
    model: str
    thinking_effort: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    """The effective max completion tokens cap, when derivable."""
    system_prompt_hash: str
    system_prompt: str | None = None
    """Inlined only on the first occurrence of ``system_prompt_hash``."""
    tools_hash: str
    """References the `LLMToolsSnapshot` with the same hash."""
    message_count: int
    turn_step: int | None = None
    """The step number within the turn. None for compaction requests."""
    attempt: int = 1
    """1-based attempt number across retries of the same step."""
    dropped_count: int | None = None
    """Number of messages dropped from history. Compaction only."""


class MCPToolsDiscovered(BaseModel):
    """
    The verbatim result of an MCP server ``tools/list`` discovery,
    together with the registration outcome (enabled names and collisions).

    This is an observability record: it is persisted to wire.jsonl but
    never replayed to UI clients (persisted != replayed).
    """

    server_name: str
    hash: str
    """sha256 covering tools + enabled_names + collisions."""
    tools: list[LLMToolSchema]
    """The verbatim ``tools/list`` result."""
    enabled_names: list[str]
    """Names of tools actually registered into the toolset."""
    collisions: list[str] = Field(default_factory=list)
    """Names skipped because they clashed with already-registered tools."""


class StatusUpdate(BaseModel):
    """
    An update on the current status of the soul.
    None fields indicate no change from the previous status.
    """

    context_usage: float | None = None
    """The usage of the context, in percentage."""
    context_tokens: int | None = None
    """The number of tokens currently in the context."""
    max_context_tokens: int | None = None
    """The maximum number of tokens the context can hold."""
    token_usage: TokenUsage | None = None
    """The token usage statistics of the current step."""
    stream_seconds: float | None = None
    """How long the step's LLM response kept streaming parts.

    Measured inside the receive loop of `kosong.generate`, between the first
    and the last streamed part, so it excludes the provider's
    time-to-first-token and every client-side rendering delay.
    """
    tokens_per_second: float | None = None
    """Completion throughput of the step's LLM response, in tokens/second.

    ``token_usage.output`` divided by `stream_seconds` — i.e. the real rate of
    the network stream, not of the time the client spent consuming it. None
    when either value is unknown, or when the response was not measurably
    streamed (a single-shot provider delivers every part at once).
    """
    time_to_first_token: float | None = None
    """Seconds from sending the request to receiving its first streamed part."""
    message_id: str | None = None
    """The message ID of the current step."""

    mcp_status: MCPStatusSnapshot | None = None
    """The current MCP startup snapshot. None means no change."""

    # ── Task budget / cost telemetry (optional, backward compatible) ──
    usage_recorded: bool | None = None
    """True when the producing soul already appended this step's usage to the
    per-api-key ledger; consumers must not record the same step twice."""
    total_cost_usd: float | None = None
    """Cumulative estimated USD cost of the task ledger so far."""
    budget_tokens_used: int | None = None
    """Cumulative tokens used against the task token budget."""
    budget_tokens_limit: int | None = None
    """Configured task token budget, or None when unlimited."""
    budget_cost_used_usd: float | None = None
    """Cumulative USD used against the task cost budget."""
    budget_cost_limit_usd: float | None = None
    """Configured task cost budget in USD, or None when unlimited."""


class BudgetExhausted(BaseModel):
    """Indicates the task token/cost budget was exhausted and the turn stopped.

    Emitted after a structured ``budget_checkpoint.json`` + conversation
    checkpoint were written so the turn can be resumed with a higher budget.
    """

    kind: str = "tokens"
    """Binding budget kind: ``tokens`` or ``cost``."""
    used: float = 0.0
    """Budget usage that triggered the stop (tokens or USD)."""
    limit: float = 0.0
    """Configured budget limit (tokens or USD)."""
    tokens_used: int = 0
    """Total tokens used this turn."""
    cost_used_usd: float = 0.0
    """Total USD used this turn."""
    checkpoint_path: str | None = None
    """Path to the persisted budget checkpoint, when written."""
    message: str = ""
    """Human-readable stop summary."""


class Notification(BaseModel):
    """A generic system notification for UI and client consumption."""

    id: str
    category: str
    type: str
    source_kind: str
    source_id: str
    title: str
    body: str
    severity: str
    created_at: float
    payload: dict[str, JsonType] = Field(default_factory=dict)


class BtwBegin(BaseModel):
    """Indicates that a side question (/btw) has started processing."""

    id: str
    """Unique ID to pair with the corresponding BtwEnd."""
    question: str
    """The user's original side question text."""


class BtwEnd(BaseModel):
    """Indicates that a side question (/btw) has finished."""

    id: str
    """Unique ID matching the BtwBegin."""
    response: str | None = None
    """The LLM's response text, or None if it failed."""
    error: str | None = None
    """Error message if the side question failed."""


class SubagentEvent(BaseModel):
    """
    An event from a subagent.
    """

    parent_tool_call_id: str | None = None
    """The ID of the parent Agent tool call associated with this subagent."""
    agent_id: str | None = None
    """The subagent instance ID."""
    subagent_type: str | None = None
    """The built-in subagent type used by this instance."""
    event: Event
    """The event from the subagent."""
    # TODO: maybe restrict the event types? to exclude approval request, etc.

    @model_validator(mode="before")
    @classmethod
    def _compat_legacy_fields(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        data = dict(cast(dict[str, Any], value))
        if "parent_tool_call_id" not in data and "task_tool_call_id" in data:
            data["parent_tool_call_id"] = data["task_tool_call_id"]
        return data

    @field_serializer("event", when_used="json")
    def _serialize_event(self, event: Event) -> dict[str, Any]:
        envelope = WireMessageEnvelope.from_wire_message(event)
        return envelope.model_dump(mode="json")

    @field_validator("event", mode="before")
    @classmethod
    def _validate_event(cls, value: Any) -> Event:
        if is_wire_message(value):
            if is_event(value):
                return value
            raise ValueError("SubagentEvent event must be an Event")

        if not isinstance(value, dict):
            raise ValueError("SubagentEvent event must be a dict")
        event_type = cast(dict[str, Any], value).get("type")
        event_payload = cast(dict[str, Any], value).get("payload")
        envelope = WireMessageEnvelope.model_validate(
            {"type": event_type, "payload": event_payload}
        )
        event = envelope.to_wire_message()
        if not is_event(event):
            raise ValueError("SubagentEvent event must be an Event")
        return event


class ApprovalResponse(BaseModel):
    """
    Indicates that an approval request has been resolved.
    """

    type Kind = Literal["approve", "approve_for_session", "reject"]

    request_id: str
    """The ID of the resolved approval request."""
    response: Kind
    """The response to the approval request."""
    feedback: str = ""
    """Optional user feedback when rejecting (e.g. instructions for the model)."""


class ApprovalRequest(BaseModel):
    """
    A request for user approval before proceeding with an action.
    """

    id: str
    tool_call_id: str
    sender: str
    action: str
    description: str
    source_kind: Literal["foreground_turn", "background_agent"] | None = None
    source_id: str | None = None
    agent_id: str | None = None
    subagent_type: str | None = None
    source_description: str | None = None
    display: list[DisplayBlock] = Field(default_factory=list[DisplayBlock])
    """Defaults to an empty list for backwards-compatible wire.jsonl loading."""

    # Note that the above fields are just a copy of `kimi_cli.soul.approval.Request`, but
    # we cannot directly use that class here because we want to avoid dependency from Wire
    # to Soul.

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._future: asyncio.Future[ApprovalResponse.Kind] | None = None
        self._feedback: str = ""

    def _get_future(self) -> asyncio.Future[ApprovalResponse.Kind]:
        if self._future is None:
            self._future = asyncio.get_event_loop().create_future()
        return self._future

    async def wait(self) -> ApprovalResponse.Kind:
        """
        Wait for the request to be resolved or cancelled.

        Returns:
            ApprovalResponse.Kind: The response to the approval request.
        """
        return await self._get_future()

    def resolve(self, response: ApprovalResponse.Kind, feedback: str = "") -> None:
        """
        Resolve the approval request with the given response.
        This will cause the `wait()` method to return the response.
        """
        self._feedback = feedback
        future = self._get_future()
        if not future.done():
            future.set_result(response)

    @property
    def feedback(self) -> str:
        """User feedback text provided with a rejection, if any."""
        return self._feedback

    @property
    def resolved(self) -> bool:
        """Whether the request is resolved."""
        return self._future is not None and self._future.done()


class QuestionOption(BaseModel):
    """A single option for a question."""

    label: str
    """The display text for this option."""
    description: str = ""
    """Explanation of what this option means."""


class QuestionItem(BaseModel):
    """A single question to ask the user."""

    question: str
    """The complete question text."""
    header: str = ""
    """Short label displayed as a tag (max 12 chars)."""
    options: list[QuestionOption]
    """The available choices for this question (2-4 options)."""
    multi_select: bool = False
    """Whether multiple options can be selected."""
    body: str = ""
    """Optional body content (markdown) displayed above options."""
    other_label: str = ""
    """Custom label for the synthetic 'Other' free-text option. Empty uses default."""
    other_description: str = ""
    """Custom description for the synthetic 'Other' option. Empty uses default."""


class QuestionResponse(BaseModel):
    """Response to a question request."""

    request_id: str
    """The ID of the resolved question request."""
    answers: dict[str, str]
    """Mapping from question text to selected option label(s). Multi-select answers are
    comma-separated."""


class QuestionNotSupported(Exception):
    """Raised when the connected client does not support interactive questions."""


class QuestionRequest(BaseModel):
    """
    A request to ask the user structured questions during execution.
    """

    id: str
    """The unique request ID."""
    tool_call_id: str
    """The ID of the tool call that initiated this question."""
    questions: list[QuestionItem]
    """The questions to ask the user (1-4 questions)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._future: asyncio.Future[dict[str, str]] | None = None

    def _get_future(self) -> asyncio.Future[dict[str, str]]:
        if self._future is None:
            self._future = asyncio.get_event_loop().create_future()
        return self._future

    async def wait(self) -> dict[str, str]:
        """
        Wait for the question to be answered.

        Returns:
            dict[str, str]: Mapping from question text to answer.
        """
        return await self._get_future()

    def resolve(self, answers: dict[str, str]) -> None:
        """
        Resolve the question request with the given answers.
        This will cause the `wait()` method to return the answers.
        """
        future = self._get_future()
        if not future.done():
            future.set_result(answers)

    def set_exception(self, exc: BaseException) -> None:
        """Resolve the question request with an exception."""
        future = self._get_future()
        if not future.done():
            future.set_exception(exc)

    @property
    def resolved(self) -> bool:
        """Whether the question request is resolved."""
        return self._future is not None and self._future.done()


class ToolCallRequest(BaseModel):
    """
    A tool call request routed to the Wire client for execution.
    """

    id: str
    """The ID of the tool call."""
    name: str
    """The name of the tool to call."""
    arguments: str | None
    """Arguments of the tool call in JSON string format."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._future: asyncio.Future[ToolReturnValue] | None = None

    def _get_future(self) -> asyncio.Future[ToolReturnValue]:
        if self._future is None:
            self._future = asyncio.get_event_loop().create_future()
        return self._future

    @staticmethod
    def from_tool_call(tool_call: ToolCall) -> ToolCallRequest:
        return ToolCallRequest(
            id=tool_call.id,
            name=tool_call.function.name,
            arguments=tool_call.function.arguments,
        )

    async def wait(self) -> ToolReturnValue:
        """
        Wait for the tool call to be resolved or cancelled.

        Returns:
            ToolReturnValue: The tool execution result.
        """
        return await self._get_future()

    def resolve(self, result: ToolReturnValue) -> None:
        """
        Resolve the tool call with the given result.
        This will cause the `wait()` method to return the result.
        """
        future = self._get_future()
        if not future.done():
            future.set_result(result)

    @property
    def resolved(self) -> bool:
        """Whether the tool call is resolved."""
        return self._future is not None and self._future.done()


type Event = (
    TurnBegin
    | SteerInput
    | TurnEnd
    | StepBegin
    | StepInterrupted
    | StepRetry
    | ReasoningBegin
    | HookTriggered
    | HookResolved
    | CompactionBegin
    | CompactionEnd
    | MCPLoadingBegin
    | MCPLoadingEnd
    | StatusUpdate
    | LLMToolsSnapshot
    | LLMRequest
    | MCPToolsDiscovered
    | Notification
    | ContentPart
    | ToolCall
    | ToolCallPart
    | ToolResult
    | ApprovalResponse
    | SubagentEvent
 | BtwBegin
 | BtwEnd
 | BudgetExhausted
)
"""Any event, including control flow and content/tooling events."""


class HookResponse(BaseModel):
    """
    Client response to a HookRequest.
    """

    request_id: str
    """The ID of the HookRequest being responded to."""
    action: Literal["allow", "block"] = "allow"
    """The decision: allow the action or block it."""
    reason: str = ""
    """Reason for blocking. Empty if allowed."""


class HookRequest(BaseModel):
    """
    A request for the wire client to handle a hook event.
    The client runs its own logic and responds with allow/block.
    """

    type Action = Literal["allow", "block"]

    id: str
    """Unique request ID."""
    subscription_id: str = ""
    """Which subscription triggered this request."""
    event: str
    """The hook event type, e.g. 'PreToolUse', 'Stop'."""
    target: str = ""
    """What triggered the hook: tool name, agent name, etc."""
    input_data: dict[str, Any] = Field(default_factory=dict)
    """Full event payload (same as what shell hooks get on stdin)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._future: asyncio.Future[tuple[HookRequest.Action, str]] | None = None

    def _get_future(self) -> asyncio.Future[tuple[HookRequest.Action, str]]:
        if self._future is None:
            self._future = asyncio.get_event_loop().create_future()
        return self._future

    async def wait(self) -> tuple[Action, str]:
        """Wait for client response. Returns (action, reason)."""
        return await self._get_future()

    def resolve(self, action: Action, reason: str = "") -> None:
        """Resolve with client's decision."""
        future = self._get_future()
        if not future.done():
            future.set_result((action, reason))

    @property
    def resolved(self) -> bool:
        return self._future is not None and self._future.done()


type Request = ApprovalRequest | ToolCallRequest | QuestionRequest | HookRequest
"""Any request. Request is a message that expects a response."""

type WireMessage = Event | Request
"""Any message sent over the `Wire`."""


_EVENT_TYPES = cast(tuple[type[Event], ...], flatten_union(Event))
_REQUEST_TYPES = cast(tuple[type[Request], ...], flatten_union(Request))
_WIRE_MESSAGE_TYPES = cast(tuple[type[WireMessage], ...], flatten_union(WireMessage))


def is_event(msg: Any) -> TypeGuard[Event]:
    """Check if the message is an Event."""
    return isinstance(msg, _EVENT_TYPES)


_OBSERVABILITY_TYPES = (LLMToolsSnapshot, LLMRequest, MCPToolsDiscovered)


def is_observability(msg: Any) -> bool:
    """Check if the message is an observability-only record.

    Observability records are persisted to wire.jsonl for debugging and
    tracing, but are never replayed to UI clients (persisted != replayed).
    """
    return isinstance(msg, _OBSERVABILITY_TYPES)


def is_request(msg: Any) -> TypeGuard[Request]:
    """Check if the message is a Request."""
    return isinstance(msg, _REQUEST_TYPES)


def is_wire_message(msg: Any) -> TypeGuard[WireMessage]:
    """Check if the message is a WireMessage."""
    return isinstance(msg, _WIRE_MESSAGE_TYPES)


_NAME_TO_WIRE_MESSAGE_TYPE: dict[str, type[WireMessage]] = {
    cls.__name__: cls for cls in _WIRE_MESSAGE_TYPES
}
# for backwards compatibility with Wire v1
_NAME_TO_WIRE_MESSAGE_TYPE["ApprovalRequestResolved"] = ApprovalResponse


class WireMessageEnvelope(BaseModel):
    type: str
    payload: dict[str, JsonType]

    @classmethod
    def from_wire_message(cls, msg: WireMessage) -> WireMessageEnvelope:
        typename: str | None = None
        for name, typ in _NAME_TO_WIRE_MESSAGE_TYPE.items():
            if issubclass(type(msg), typ):
                typename = name
                break
        assert typename is not None, f"Unknown wire message type: {type(msg)}"
        return cls(
            type=typename,
            payload=msg.model_dump(mode="json"),
        )

    def to_wire_message(self) -> WireMessage:
        """
        Convert the envelope back into a `WireMessage`.

        Raises:
            ValueError: If the message type is unknown or the payload is invalid.
        """
        msg_type = _NAME_TO_WIRE_MESSAGE_TYPE.get(self.type)
        if msg_type is None:
            raise ValueError(f"Unknown wire message type: {self.type}")
        return msg_type.model_validate(self.payload)


__all__ = [
    # `WireMessage` variants
    "TurnBegin",
    "SteerInput",
    "TurnEnd",
    "StepBegin",
    "StepInterrupted",
    "StepRetry",
    "ReasoningBegin",
    "CompactionBegin",
    "CompactionEnd",
    "MCPLoadingBegin",
    "MCPLoadingEnd",
    "StatusUpdate",
    "LLMToolsSnapshot",
    "LLMRequest",
    "MCPToolsDiscovered",
    "MCPServerSnapshot",
    "MCPStatusSnapshot",
    "LLMToolSchema",
    "Notification",
    "ContentPart",
    "ToolCall",
    "ToolCallPart",
    "ToolResult",
    "ApprovalResponse",
    "SubagentEvent",
    "BtwBegin",
    "BtwEnd",
    "BudgetExhausted",
    "ApprovalRequest",
    "ToolCallRequest",
    "QuestionOption",
    "QuestionItem",
    "QuestionResponse",
    "QuestionRequest",
    "QuestionNotSupported",
    # helpers
    "WireMessageEnvelope",
    "is_observability",
    # `StatusUpdate`-related
    "TokenUsage",
    # `ContentPart` types
    "TextPart",
    "ThinkPart",
    "ImageURLPart",
    "AudioURLPart",
    "VideoURLPart",
    # `ToolResult`-related
    "ToolReturnValue",
    # `DisplayBlock` types
    "DisplayBlock",
    "UnknownDisplayBlock",
    "BriefDisplayBlock",
    "DiffDisplayBlock",
    "TodoDisplayBlock",
    "TodoDisplayItem",
    "ShellDisplayBlock",
    "BackgroundTaskDisplayBlock",
]
