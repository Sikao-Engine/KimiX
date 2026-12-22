import inspect

import pytest
from inline_snapshot import snapshot
from pydantic import BaseModel

from kimi_cli.wire.file import WireMessageRecord
from kimi_cli.wire.serde import deserialize_wire_message, serialize_wire_message
from kimi_cli.wire.types import (
    ApprovalRequest,
    ApprovalResponse,
    BriefDisplayBlock,
    CompactionBegin,
    CompactionEnd,
    ImageURLPart,
    MCPLoadingBegin,
    MCPLoadingEnd,
    MCPServerSnapshot,
    MCPStatusSnapshot,
    Notification,
    QuestionItem,
    QuestionOption,
    QuestionRequest,
    QuestionResponse,
    ReasoningBegin,
    StatusUpdate,
    SteerInput,
    StepBegin,
    StepInterrupted,
    StepRetry,
    SubagentEvent,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolCallRequest,
    ToolResult,
    ToolReturnValue,
    TurnBegin,
    TurnEnd,
    WireMessage,
    WireMessageEnvelope,
    is_event,
    is_observability,
    is_request,
    is_wire_message,
)
from kimi_cli.wire.types import (
    LLMRequest,
    LLMToolSchema,
    LLMToolsSnapshot,
    MCPToolsDiscovered,
)


def _test_serde(msg: WireMessage):
    serialized = serialize_wire_message(msg)
    deserialized = deserialize_wire_message(serialized)
    assert deserialized == msg


async def test_wire_message_serde():
    """Test serialization of all WireMessage types."""

    msg = TurnBegin(user_input="Hello, world!")
    assert serialize_wire_message(msg) == snapshot(
        {"type": "TurnBegin", "payload": {"user_input": "Hello, world!"}}
    )
    _test_serde(msg)

    msg = TurnBegin(user_input=[TextPart(text="Hello"), TextPart(text="world!")])
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "TurnBegin",
            "payload": {
                "user_input": [
                    {"type": "text", "text": "Hello"},
                    {"type": "text", "text": "world!"},
                ]
            },
        }
    )
    _test_serde(msg)

    msg = TurnEnd()
    assert serialize_wire_message(msg) == snapshot({"type": "TurnEnd", "payload": {}})
    _test_serde(msg)

    msg = SteerInput(user_input="Follow up")
    assert serialize_wire_message(msg) == snapshot(
        {"type": "SteerInput", "payload": {"user_input": "Follow up"}}
    )
    _test_serde(msg)

    msg = SteerInput(
        user_input=[
            TextPart(text="Look"),
            ImageURLPart(image_url=ImageURLPart.ImageURL(url="https://example.com/image")),
        ]
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "SteerInput",
            "payload": {
                "user_input": [
                    {"type": "text", "text": "Look"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/image", "id": None},
                    },
                ]
            },
        }
    )
    _test_serde(msg)

    msg = StepBegin(n=1)
    assert serialize_wire_message(msg) == snapshot({"type": "StepBegin", "payload": {"n": 1}})
    _test_serde(msg)

    msg = StepInterrupted()
    assert serialize_wire_message(msg) == snapshot({"type": "StepInterrupted", "payload": {}})
    _test_serde(msg)

    msg = ReasoningBegin()
    assert serialize_wire_message(msg) == snapshot({"type": "ReasoningBegin", "payload": {}})
    _test_serde(msg)
    assert is_wire_message(msg)
    assert is_event(msg)
    assert not is_request(msg)
    assert not is_observability(msg)

    msg = StepRetry(
        n=1,
        next_attempt=2,
        max_attempts=3,
        wait_s=1.25,
        error_type="APIStatusError",
        status_code=429,
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "StepRetry",
            "payload": {
                "n": 1,
                "next_attempt": 2,
                "max_attempts": 3,
                "wait_s": 1.25,
                "error_type": "APIStatusError",
                "status_code": 429,
            },
        }
    )
    _test_serde(msg)

    msg = CompactionBegin()
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "CompactionBegin",
            "payload": {
                "compaction_id": None,
                "trigger": None,
                "shadowed_tokens": None,
            },
        }
    )
    _test_serde(msg)

    msg = CompactionEnd()
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "CompactionEnd",
            "payload": {
                "compaction_id": None,
                "trigger": None,
                "shadowed_tokens": None,
                "estimated_token_count": None,
                "error": None,
            },
        }
    )
    _test_serde(msg)

    msg = MCPLoadingBegin()
    assert serialize_wire_message(msg) == snapshot({"type": "MCPLoadingBegin", "payload": {}})
    _test_serde(msg)

    msg = MCPLoadingEnd()
    assert serialize_wire_message(msg) == snapshot({"type": "MCPLoadingEnd", "payload": {}})
    _test_serde(msg)

    msg = StatusUpdate(
        context_usage=0.5,
        stream_seconds=12.5,
        tokens_per_second=48.0,
        time_to_first_token=0.75,
        mcp_status=MCPStatusSnapshot(
            loading=True,
            connected=0,
            total=1,
            tools=0,
            servers=(MCPServerSnapshot(name="context7", status="connecting"),),
        ),
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "StatusUpdate",
            "payload": {
                "context_usage": 0.5,
                "context_tokens": None,
                "max_context_tokens": None,
                "token_usage": None,
                "stream_seconds": 12.5,
                "tokens_per_second": 48.0,
                "time_to_first_token": 0.75,
                "message_id": None,
                "mcp_status": {
                    "loading": True,
                    "connected": 0,
                    "total": 1,
                    "tools": 0,
                    "servers": [
                        {
                            "name": "context7",
                            "status": "connecting",
                            "tools": [],
                            "resources": [],
                            "prompts": [],
                        }
                    ],
                },
                "usage_recorded": None,
                "total_cost_usd": None,
                "budget_tokens_used": None,
                "budget_tokens_limit": None,
                "budget_cost_used_usd": None,
                "budget_cost_limit_usd": None,
            },
        }
    )
    _test_serde(msg)

    msg = Notification(
        id="n1234567",
        category="task",
        type="task.completed",
        source_kind="background_task",
        source_id="b1234567",
        title="Background task completed",
        body="Task ID: b1234567",
        severity="success",
        created_at=123.456,
        payload={"task_id": "b1234567"},
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "Notification",
            "payload": {
                "id": "n1234567",
                "category": "task",
                "type": "task.completed",
                "source_kind": "background_task",
                "source_id": "b1234567",
                "title": "Background task completed",
                "body": "Task ID: b1234567",
                "severity": "success",
                "created_at": 123.456,
                "payload": {"task_id": "b1234567"},
            },
        }
    )
    _test_serde(msg)

    msg = TextPart(text="Hello world")
    assert serialize_wire_message(msg) == snapshot(
        {"type": "ContentPart", "payload": {"type": "text", "text": "Hello world"}}
    )
    _test_serde(msg)

    msg = ImageURLPart(image_url=ImageURLPart.ImageURL(url="http://example.com/image.png"))
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "ContentPart",
            "payload": {
                "type": "image_url",
                "image_url": {"url": "http://example.com/image.png", "id": None},
            },
        }
    )
    _test_serde(msg)

    msg = ToolCall(
        id="call_123",
        function=ToolCall.FunctionBody(name="bash", arguments='{"command": "ls -la"}'),
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "ToolCall",
            "payload": {
                "type": "function",
                "id": "call_123",
                "function": {"name": "bash", "arguments": '{"command": "ls -la"}'},
                "extras": None,
            },
        }
    )
    _test_serde(msg)

    msg = ToolCallPart(arguments_part="}")
    assert serialize_wire_message(msg) == snapshot(
        {"type": "ToolCallPart", "payload": {"arguments_part": "}"}}
    )
    _test_serde(msg)

    msg = ToolResult(
        tool_call_id="call_123",
        return_value=ToolReturnValue(
            is_error=False,
            output="",
            message="Command completed",
            display=[BriefDisplayBlock(text="Command completed")],
        ),
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "ToolResult",
            "payload": {
                "tool_call_id": "call_123",
                "return_value": {
                    "is_error": False,
                    "output": "",
                    "message": "Command completed",
                    "display": [{"type": "brief", "text": "Command completed"}],
                    "extras": None,
                },
            },
        }
    )
    _test_serde(msg)

    msg = ApprovalResponse(
        request_id="request_123",
        response="approve",
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "ApprovalResponse",
            "payload": {"request_id": "request_123", "response": "approve", "feedback": ""},
        }
    )
    _test_serde(msg)

    msg = SubagentEvent(
        parent_tool_call_id="call_parent_789",
        agent_id="a1234567",
        subagent_type="coder",
        event=StepBegin(n=2),
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "SubagentEvent",
            "payload": {
                "parent_tool_call_id": "call_parent_789",
                "agent_id": "a1234567",
                "subagent_type": "coder",
                "event": {"type": "StepBegin", "payload": {"n": 2}},
            },
        }
    )
    _test_serde(msg)

    legacy_msg = deserialize_wire_message(
        {
            "type": "SubagentEvent",
            "payload": {
                "task_tool_call_id": "call_parent_legacy",
                "event": {"type": "StepBegin", "payload": {"n": 3}},
            },
        }
    )
    assert isinstance(legacy_msg, SubagentEvent)
    assert legacy_msg.parent_tool_call_id == "call_parent_legacy"
    assert legacy_msg.agent_id is None
    assert legacy_msg.subagent_type is None
    assert legacy_msg.event == StepBegin(n=3)

    with pytest.raises(ValueError):
        ApprovalResponse(request_id="request_123", response="invalid_response")  # type: ignore

    msg = ApprovalRequest(
        id="request_123",
        tool_call_id="call_999",
        sender="bash",
        action="Execute dangerous command",
        description="This command will delete files",
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "ApprovalRequest",
            "payload": {
                "id": "request_123",
                "tool_call_id": "call_999",
                "sender": "bash",
                "action": "Execute dangerous command",
                "description": "This command will delete files",
                "source_kind": None,
                "source_id": None,
                "agent_id": None,
                "subagent_type": None,
                "source_description": None,
                "display": [],
            },
        }
    )
    _test_serde(msg)

    msg = ToolCallRequest(
        id="call_123",
        name="bash",
        arguments='{"command": "ls -la"}',
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "ToolCallRequest",
            "payload": {
                "id": "call_123",
                "name": "bash",
                "arguments": '{"command": "ls -la"}',
            },
        }
    )
    _test_serde(msg)

    msg = QuestionRequest(
        id="question_001",
        tool_call_id="call_456",
        questions=[
            QuestionItem(
                question="Which library?",
                header="Library",
                options=[
                    QuestionOption(label="React", description="A JS library"),
                    QuestionOption(label="Vue", description="A progressive framework"),
                ],
                multi_select=False,
            )
        ],
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "QuestionRequest",
            "payload": {
                "id": "question_001",
                "tool_call_id": "call_456",
                "questions": [
                    {
                        "question": "Which library?",
                        "header": "Library",
                        "options": [
                            {"label": "React", "description": "A JS library"},
                            {"label": "Vue", "description": "A progressive framework"},
                        ],
                        "multi_select": False,
                        "body": "",
                        "other_label": "",
                        "other_description": "",
                    }
                ],
            },
        }
    )
    _test_serde(msg)


async def test_observability_wire_message_serde():
    """Envelope round-trip for the request-trace observability records."""
    schema = LLMToolSchema(
        name="bash",
        description="Run a command",
        parameters={"type": "object", "properties": {}},
    )

    msg = LLMToolsSnapshot(hash="abc123", tools=[schema])
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "LLMToolsSnapshot",
            "payload": {
                "hash": "abc123",
                "tools": [
                    {
                        "name": "bash",
                        "description": "Run a command",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
            },
        }
    )
    _test_serde(msg)

    msg = LLMRequest(
        kind="loop",
        provider="kimi",
        model="kimi-for-coding",
        thinking_effort="high",
        temperature=1.0,
        top_p=0.9,
        max_tokens=32000,
        system_prompt_hash="p1",
        system_prompt="You are Kimi.",
        tools_hash="abc123",
        message_count=5,
        turn_step=2,
        attempt=1,
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "LLMRequest",
            "payload": {
                "kind": "loop",
                "provider": "kimi",
                "model": "kimi-for-coding",
                "thinking_effort": "high",
                "temperature": 1.0,
                "top_p": 0.9,
                "max_tokens": 32000,
                "system_prompt_hash": "p1",
                "system_prompt": "You are Kimi.",
                "tools_hash": "abc123",
                "message_count": 5,
                "turn_step": 2,
                "attempt": 1,
                "dropped_count": None,
            },
        }
    )
    _test_serde(msg)

    msg = MCPToolsDiscovered(
        server_name="context7",
        hash="h1",
        tools=[schema],
        enabled_names=["bash"],
        collisions=["clash"],
    )
    assert serialize_wire_message(msg) == snapshot(
        {
            "type": "MCPToolsDiscovered",
            "payload": {
                "server_name": "context7",
                "hash": "h1",
                "tools": [
                    {
                        "name": "bash",
                        "description": "Run a command",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
                "enabled_names": ["bash"],
                "collisions": ["clash"],
            },
        }
    )
    _test_serde(msg)


async def test_is_observability_classification():
    schema = LLMToolSchema(name="t", description="d", parameters={})

    for msg in (
        LLMToolsSnapshot(hash="h", tools=[schema]),
        LLMRequest(
            provider="kimi",
            model="m",
            system_prompt_hash="p",
            tools_hash="t",
            message_count=1,
        ),
        MCPToolsDiscovered(server_name="s", hash="h", tools=[], enabled_names=[]),
    ):
        assert is_observability(msg)
        assert is_wire_message(msg)
        assert is_event(msg)
        assert not is_request(msg)

    assert not is_observability(TurnBegin(user_input="hi"))
    assert not is_observability(StepBegin(n=1))
    assert not is_observability(StatusUpdate())


async def test_approval_request_deserialize_without_display():
    msg = deserialize_wire_message(
        {
            "type": "ApprovalRequest",
            "payload": {
                "id": "request_123",
                "tool_call_id": "call_999",
                "sender": "bash",
                "action": "Execute dangerous command",
                "description": "This command will delete files",
            },
        }
    )

    assert isinstance(msg, ApprovalRequest)
    assert msg.display == []


def test_wire_message_record_roundtrip():
    envelope = WireMessageEnvelope.from_wire_message(TurnBegin(user_input=[TextPart(text="hi")]))
    record = WireMessageRecord(timestamp=123.456, message=envelope)

    assert record.model_dump(mode="json") == snapshot(
        {
            "timestamp": 123.456,
            "message": {
                "type": "TurnBegin",
                "payload": {"user_input": [{"type": "text", "text": "hi"}]},
            },
        }
    )

    parsed = WireMessageRecord.model_validate_json(record.model_dump_json())
    assert parsed.message == envelope
    assert parsed.to_wire_message() == TurnBegin(user_input=[TextPart(text="hi")])


def test_bad_wire_message_serde():
    with pytest.raises(ValueError):
        deserialize_wire_message(None)

    with pytest.raises(ValueError):
        deserialize_wire_message([])

    with pytest.raises(ValueError):
        deserialize_wire_message({})

    with pytest.raises(ValueError):
        deserialize_wire_message(
            {
                "timestamp": 123,
                "message": {
                    "type": "ContentPart",
                    "payload": {"type": "text", "text": "Hello world"},
                },
            }
        )


def test_approval_request_resolved_compat():
    msg = deserialize_wire_message(
        {
            "type": "ApprovalRequestResolved",
            "payload": {"request_id": "request_123", "response": "approve"},
        }
    )

    assert msg == ApprovalResponse(request_id="request_123", response="approve")


async def test_type_inspection():
    msg = StepBegin(n=1)
    assert is_wire_message(msg)
    assert is_event(msg)
    assert not is_request(msg)

    msg = Notification(
        id="n1234567",
        category="system",
        type="system.info",
        source_kind="test",
        source_id="source-1",
        title="Info",
        body="body",
        severity="info",
        created_at=1.0,
    )
    assert is_wire_message(msg)
    assert is_event(msg)
    assert not is_request(msg)

    msg = TextPart(text="Hello world")
    assert is_wire_message(msg)
    assert is_event(msg)
    assert not is_request(msg)

    msg = ApprovalResponse(
        request_id="request_123",
        response="approve",
    )
    assert is_wire_message(msg)
    assert is_event(msg)
    assert not is_request(msg)

    msg = ApprovalRequest(
        id="request_123",
        tool_call_id="call_999",
        sender="bash",
        action="Execute dangerous command",
        description="This command will delete files",
    )
    assert is_wire_message(msg)
    assert not is_event(msg)
    assert is_request(msg)

    msg = ToolCallRequest(
        id="call_123",
        name="bash",
        arguments="{}",
    )
    assert is_wire_message(msg)
    assert not is_event(msg)
    assert is_request(msg)

    msg = QuestionRequest(
        id="question_001",
        tool_call_id="call_456",
        questions=[
            QuestionItem(
                question="Pick one?",
                options=[
                    QuestionOption(label="A", description=""),
                    QuestionOption(label="B", description=""),
                ],
            )
        ],
    )
    assert is_wire_message(msg)
    assert not is_event(msg)
    assert is_request(msg)


async def test_question_request_resolve():
    """Test basic resolve → wait flow for QuestionRequest."""
    request = QuestionRequest(
        id="q1",
        tool_call_id="tc1",
        questions=[
            QuestionItem(
                question="Pick?",
                options=[
                    QuestionOption(label="A", description=""),
                    QuestionOption(label="B", description=""),
                ],
            )
        ],
    )
    assert not request.resolved
    request.resolve({"Pick?": "A"})
    assert request.resolved
    result = await request.wait()
    assert result == {"Pick?": "A"}


async def test_question_request_resolve_empty():
    """Test resolve with empty answers dict."""
    request = QuestionRequest(
        id="q2",
        tool_call_id="tc2",
        questions=[
            QuestionItem(
                question="Pick?",
                options=[
                    QuestionOption(label="A", description=""),
                    QuestionOption(label="B", description=""),
                ],
            )
        ],
    )
    request.resolve({})
    result = await request.wait()
    assert result == {}
    assert request.resolved


def test_wire_message_type_alias():
    import kimi_cli.wire.types

    module = kimi_cli.wire.types
    # Helper types that are BaseModel subclasses but not WireMessage types
    from kimi_cli.wire.types import HookResponse

    from kimi_cli.wire.types import LLMToolSchema

    _NON_WIRE_TYPES = {
        WireMessageEnvelope,
        MCPServerSnapshot,
        MCPStatusSnapshot,
        LLMToolSchema,
        QuestionOption,
        QuestionItem,
        QuestionResponse,
        HookResponse,
    }

    wire_message_types = {
        obj
        for _, obj in inspect.getmembers(module, inspect.isclass)
        if obj.__module__ == module.__name__
        and issubclass(obj, BaseModel)
        and obj not in _NON_WIRE_TYPES
    }

    for type_ in wire_message_types:
        assert type_ in module._WIRE_MESSAGE_TYPES


async def test_merged_wire_delivers_reasoning_begin_before_merged_think_part():
    """``ReasoningBegin`` bypasses merging while ``ThinkPart`` chunks stay buffered.

    Callers such as ``subagent`` and the supervisor implementation step consume
    ``wire.ui_side(merge=True)``: without an unmerged start signal, they would
    not see anything until the whole reasoning block finished.
    """
    import asyncio

    from kimi_cli.utils.aioqueue import QueueShutDown
    from kimi_cli.wire import Wire

    wire = Wire()
    ui = wire.ui_side(merge=True)
    wire.soul_side.send(StepBegin(n=1))
    wire.soul_side.send(ReasoningBegin())
    wire.soul_side.send(TextPart(text="chunk 1"))
    wire.soul_side.send(TextPart(text="chunk 2"))

    assert await asyncio.wait_for(ui.receive(), timeout=1) == StepBegin(n=1)
    assert await asyncio.wait_for(ui.receive(), timeout=1) == ReasoningBegin()
    # The content chunks are still merged in the background, not yet emitted.
    wire.soul_side.send(TurnEnd())
    assert await asyncio.wait_for(ui.receive(), timeout=1) == TextPart(text="chunk 1chunk 2")
    assert await asyncio.wait_for(ui.receive(), timeout=1) == TurnEnd()

    wire.shutdown()
    with pytest.raises(QueueShutDown):
        await ui.receive()


