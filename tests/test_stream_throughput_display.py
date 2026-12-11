"""Display of the measured throughput of one LLM response.

The rate is measured by ``kosong.generate`` inside its receive loop (first
streamed part → last one) and reaches the UI on the step's ``StatusUpdate``.
Printing it from there — instead of from the collapsed ``thinking...`` summary —
is what makes the number the real rate of the network stream: that summary is
printed mid-response, and a merged wire stream hands the whole reasoning block
over as a single ``ThinkPart`` (≈0 s for thousands of tokens, i.e. the absurd
values the first implementation showed).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from kimi_cli.wire.types import StatusUpdate, StepBegin, ToolCall, ToolResult
from kosong.chat_provider import TokenUsage
from kosong.message import TextPart, ThinkPart
from kosong.tooling import ToolOk

import kimix.base as base
import kimix.ui.printing as printing_mod
import kimix.ui.stream as stream_mod
import kimix.utils.prompting as prompt_mod
from kimix.ui.printing import MessageType


@dataclass
class FakeStatus:
    context_usage: float = 0.0
    context_tokens: int = 0


class FakeSession:
    """Minimal session double carrying the attributes the printers touch."""

    def __init__(self) -> None:
        self.status = FakeStatus()
        self._tmp_data: dict[str, Any] = {}


def _capture_stream(monkeypatch: Any) -> list[str]:
    chunks: list[str] = []

    def print_func(*values: object, sep: str = " ", end: str = "\n", **_kwargs: Any) -> None:
        chunks.append(sep.join(str(value) for value in values) + end)

    new_stream = base.PrintStream(print_func=print_func)
    monkeypatch.setattr(base, "_stream", new_stream)
    monkeypatch.setattr(stream_mod, "_stream", new_stream)
    monkeypatch.setattr(stream_mod._text_buffer_tls, "buf", None)
    monkeypatch.setattr(base, "_quiet", False)
    monkeypatch.setattr(base, "_colorful_print", True)
    return chunks


def _plain(chunks: list[str]) -> str:
    return printing_mod._strip_ansi("".join(chunks))


def _status_update(
    *,
    output: int | None = 1500,
    tps: float | None = 72.5,
    seconds: float | None = 20.7,
    ttft: float | None = 4.2,
) -> StatusUpdate:
    return StatusUpdate(
        token_usage=None if output is None else TokenUsage(input_other=900, output=output),
        stream_seconds=seconds,
        tokens_per_second=tps,
        time_to_first_token=ttft,
    )


# ---------------------------------------------------------------------------
# The printer
# ---------------------------------------------------------------------------


def test_reports_the_measured_rate(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)

    stream_mod.print_stream_throughput(_status_update(), None, FakeSession())

    assert _plain(chunks) == " 1,500 tokens, 72.5 tps\n"


def test_starts_its_own_line(monkeypatch: Any) -> None:
    """The line belongs to the response, never to a half-written tool line."""
    chunks = _capture_stream(monkeypatch)
    session = FakeSession()
    # An assistant text is still open (no trailing newline), and a tool call was
    # announced just before the stream ended.
    stream_mod._stream.print_word("partial answer", require_new_line=True)
    stream_mod._handle_tool_call(
        ToolCall(
            id="call-1",
            function=ToolCall.FunctionBody(name="bash", arguments='{"command": "ls"}'),
        ),
        None,
        session,
    )

    stream_mod.print_stream_throughput(_status_update(), None, session)

    plain = _plain(chunks)
    assert "partial answer" in plain
    # The rate line is a whole line of its own, after the tool header.
    assert " 1,500 tokens, 72.5 tps\n" in plain
    assert plain.splitlines()[-1] == " 1,500 tokens, 72.5 tps"


def test_skips_updates_without_a_rate(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    session = FakeSession()

    # A status-only update (MCP progress, a slash command, ...).
    stream_mod.print_stream_throughput(StatusUpdate(mcp_status=None), None, session)
    # A response that was not measurably streamed (single-shot provider).
    stream_mod.print_stream_throughput(_status_update(tps=None), None, session)
    # A rate without a token count cannot be described.
    stream_mod.print_stream_throughput(_status_update(output=None), None, session)

    assert chunks == []


def test_silent_in_quiet_mode(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    # ``stream`` holds the flag by value, so patch the name it reads.
    monkeypatch.setattr(stream_mod, "_quiet", True)

    stream_mod.print_stream_throughput(_status_update(), None, FakeSession())

    assert chunks == []


def test_never_leaks_into_the_output_function(monkeypatch: Any) -> None:
    """The line is terminal chrome, not assistant content."""
    _capture_stream(monkeypatch)
    received: list[tuple[str, MessageType]] = []

    def output_function(text: str, msg_type: MessageType) -> None:
        received.append((text, msg_type))

    stream_mod.print_stream_throughput(_status_update(), output_function, FakeSession())

    assert received == []


# ---------------------------------------------------------------------------
# Wiring through ``print_agent_json``
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_print_agent_json_routes_status_updates_to_the_rate(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    session = FakeSession()

    await stream_mod.print_agent_json(TextPart(text="answer"), session)
    await stream_mod.print_agent_json(_status_update(), session)

    plain = _plain(chunks)
    assert "answer" in plain
    assert plain.index("answer") < plain.index(" 1,500 tokens, 72.5 tps\n")


@pytest.mark.asyncio
async def test_print_agent_json_terminates_an_open_tool_line(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    session = FakeSession()
    await stream_mod.print_agent_json(
        ToolCall(
            id="call-1",
            function=ToolCall.FunctionBody(name="bash", arguments='{"command": "ls"}'),
        ),
        session,
    )

    await stream_mod.print_agent_json(_status_update(), session)

    lines = _plain(chunks).splitlines()
    assert lines[-1] == " 1,500 tokens, 72.5 tps"
    # The tool header was finished before the rate line took the terminal.
    assert any("bash" in line for line in lines[:-1])


@pytest.mark.asyncio
async def test_print_agent_json_keeps_status_updates_quiet_without_a_rate(
    monkeypatch: Any,
) -> None:
    chunks = _capture_stream(monkeypatch)

    await stream_mod.print_agent_json(StatusUpdate(mcp_status=None), FakeSession())

    assert chunks == []


def test_rate_line_is_cyan_like_the_reasoning_summary(monkeypatch: Any) -> None:
    """One visual language for model-stream statistics."""
    chunks = _capture_stream(monkeypatch)

    stream_mod.print_stream_throughput(_status_update(), None, FakeSession())

    expected = printing_mod.colorful_text(
        " 1,500 tokens, 72.5 tps\n", fg=printing_mod.Color.BRIGHT_CYAN
    )
    assert "".join(chunks) == expected


def test_each_step_reports_its_own_rate(monkeypatch: Any) -> None:
    """Every ``StatusUpdate`` describes exactly one response, in wire order."""
    chunks = _capture_stream(monkeypatch)
    session = FakeSession()

    stream_mod.print_stream_throughput(_status_update(), None, session)
    stream_mod.print_stream_throughput(
        _status_update(output=90, tps=30.0, seconds=3.0), None, session
    )

    plain = _plain(chunks)
    assert plain.index(" 1,500 tokens, 72.5 tps\n") < plain.index(" 90 tokens, 30.0 tps\n")


def test_printing_needs_no_event_loop(monkeypatch: Any) -> None:
    """The printer is synchronous: wire delivery never needs an await."""
    chunks = _capture_stream(monkeypatch)

    stream_mod.print_stream_throughput(_status_update(), None, FakeSession())

    assert _plain(chunks) == " 1,500 tokens, 72.5 tps\n"

# ---------------------------------------------------------------------------
# End to end through the prompt loop
# ---------------------------------------------------------------------------


class _PromptSession(FakeSession):
    """A session double replaying a scripted wire stream through the prompt loop."""

    def __init__(self, parts: list[Any]) -> None:
        super().__init__()
        self.status.context_usage = 0.42
        self.status.context_tokens = 4200
        self._cancel_event = None
        self._parts = parts
        self._cli = SimpleNamespace(
            soul=SimpleNamespace(
                agent=SimpleNamespace(
                    runtime=SimpleNamespace(
                        config=SimpleNamespace(show_thinking_stream=False)
                    )
                )
            )
        )

    async def prompt(self, _prompt_str: str, *, merge_wire_messages: bool = False):
        del merge_wire_messages
        for part in self._parts:
            yield part

    def cancel(self) -> None:
        pass


@pytest.mark.asyncio
async def test_prompt_loop_reports_the_rate_where_the_response_ended(monkeypatch: Any) -> None:
    """Reason → answer → banner → tool header → rate → tool result.

    The rate line belongs to the response that just ended, so it lands exactly
    where that response ended: after the tool header the model already streamed
    and before the tool's own output.
    """
    chunks = _capture_stream(monkeypatch)
    monkeypatch.setattr(prompt_mod, "_print_usage", lambda *args, **kwargs: None)
    session = _PromptSession(
        [
            StepBegin(n=1),
            ThinkPart(think="considering the options " * 20),
            TextPart(text="I will run the tests."),
            ToolCall(
                id="call-1",
                function=ToolCall.FunctionBody(name="bash", arguments='{"command": "pytest"}'),
            ),
            _status_update(output=420, tps=65.6, seconds=6.4, ttft=2.1),
            ToolResult(tool_call_id="call-1", return_value=ToolOk(output="3 passed")),
        ]
    )

    await prompt_mod._run_prompt_attempts(
        session,
        "hi",
        output_function=None,
        cancel_callable=None,
        merge_wire_messages=False,
        info_print=False,
        format_output=False,
        deadline=None,
        show_thinking_stream=False,
    )

    plain = _plain(chunks)
    assert "thinking... " in plain
    assert " tokens\n" in plain  # reasoning summary, no rate attached to it
    assert plain.index("I will run the tests.") < plain.index("Context usage:")
    assert plain.index("Context usage:") < plain.index("⚡ bash")
    assert plain.index("⚡ bash") < plain.index(" 420 tokens, 65.6 tps") < plain.index("✓ bash")


@pytest.mark.asyncio
async def test_merged_stream_reports_the_network_rate_not_the_display_window(
    monkeypatch: Any,
) -> None:
    """The regression this fixes: a merged wire stream hands a whole reasoning
    block over as *one* ``ThinkPart``, so any clock started when the UI received
    it spans ≈0 s for thousands of tokens and reports a six-figure rate."""
    chunks = _capture_stream(monkeypatch)
    monkeypatch.setattr(prompt_mod, "_print_usage", lambda *args, **kwargs: None)
    session = _PromptSession(
        [
            StepBegin(n=1),
            # One merged reasoning block (~2k characters) delivered instantly.
            ThinkPart(think="step by step " * 160),
            TextPart(text="answer"),
            _status_update(output=1500, tps=48.2, seconds=31.1, ttft=3.4),
        ]
    )

    await prompt_mod._run_prompt_attempts(
        session,
        "hi",
        output_function=None,
        cancel_callable=None,
        merge_wire_messages=True,  # the merged wire path, as used by SSE clients
        info_print=False,
        format_output=False,
        deadline=None,
        show_thinking_stream=False,
    )

    plain = _plain(chunks)
    # Exactly one rate, and it is the measured one — not a value derived from
    # the ~instant moment the merged part reached this process.
    assert plain.count(" tps") == 1
    assert " 1,500 tokens, 48.2 tps\n" in plain
