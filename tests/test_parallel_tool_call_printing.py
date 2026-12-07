"""Parallel tool calls must keep their own arguments on their own line.

Providers that stream a parallel tool-call batch header-first — Anthropic's
``tool_use`` blocks and the OpenAI *Responses* style ``ToolCall(arguments="")``
+ one ``ToolCallPart`` per call — used to print every ``⚡ tool`` header and
*then* deliver the argument fragments::

    ToolCall(id=0, "bash", "")                 → ⚡ bash
    ToolCall(id=1, "bash", "")                 → ⚡ bash   (took the line over)
    ToolCallPart('{"command": "command0"}')    → printed on call #1's line
    ToolCallPart('{"command": "command1"}')

The single "last tool call wins" printer slot swallowed call #0's arguments::

    ⚡ bash
    ⚡ bash command1

Each call now keeps its own printing record, and exactly one of them owns the
open terminal line at a time (a terminal only appends), so the batch renders
as the user expects::

    ⚡ bash command0
    ⚡ bash command1

The records are held in a bounded LRU, so a long session with thousands of tool
calls cannot grow per-session printing state without limit while a late
fragment of a just-finished call still lands on its own line.
"""

from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace
from typing import Any

import pytest

import kimix.ui.printing as printing
import kimix.ui.stream as stream_mod
from kimi_cli.wire.types import (
    ShellDisplayBlock,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolResult,
)
from kosong.tooling import ToolReturnValue

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

_TOOL_NAMES = ("bash", "pwsh", "write", "glob", "read", "todo_list")


def _plain(chunks: list[str]) -> str:
    return _ANSI_RE.sub("", "".join(chunks))


class FakeSession:
    """Minimal Session double carrying the printing scratch state."""

    def __init__(self, tool_names: tuple[str, ...] = _TOOL_NAMES) -> None:
        self.status = SimpleNamespace(context_usage=0.125, context_tokens=1024)
        self._tmp_data: dict[str, Any] = {}
        self._cli = SimpleNamespace(
            soul=SimpleNamespace(
                agent=SimpleNamespace(
                    toolset=SimpleNamespace(
                        tools=[SimpleNamespace(name=n) for n in tool_names],
                        find=lambda *a, **k: None,
                    )
                )
            )
        )


@pytest.fixture()
def chunks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Capture everything printed through the shared stream."""
    return _install_capture(monkeypatch)


def _install_capture(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    collected: list[str] = []

    def print_func(*values: object, sep: str = " ", end: str = "\n", **_kw: Any) -> None:
        collected.append(sep.join(str(value) for value in values) + end)

    monkeypatch.setattr(
        stream_mod, "_stream", printing.PrintStream(print_func=print_func)
    )
    return collected


def _send(session: FakeSession, *messages: Any) -> None:
    for message in messages:
        asyncio.run(stream_mod.print_agent_json(message, session))


def _call(call_id: str, name: str = "bash", arguments: str | None = "") -> ToolCall:
    return ToolCall(
        id=call_id, function=ToolCall.FunctionBody(name=name, arguments=arguments)
    )


def _result(call_id: str, message: str = "ok", is_error: bool = False) -> ToolResult:
    return ToolResult(
        tool_call_id=call_id,
        return_value=ToolReturnValue(
            is_error=is_error,
            message=message,
            output="",
            display=[ShellDisplayBlock(language="text")],
        ),
    )


# ---------------------------------------------------------------------------
# The reported regression
# ---------------------------------------------------------------------------


def test_parallel_calls_keep_their_own_arguments(
    monkeypatch: pytest.MonkeyPatch, chunks: list[str]
) -> None:
    """Two parallel ``bash`` calls announced before their arguments arrive.

    Reproduces the issue verbatim: ``⚡bash`` / ``⚡bash <command1>`` used to be
    printed because the second header stole the first call's line.
    """
    session = FakeSession()
    _send(
        session,
        _call("call-0"),
        _call("call-1"),
        ToolCallPart(arguments_part='{"command": "command0"}'),
        ToolCallPart(arguments_part='{"command": "command1"}'),
    )
    plain = _plain(chunks)

    assert "⚡ bash command0" in plain, f"first call's arguments swallowed: {plain!r}"
    assert "⚡ bash command1" in plain, plain
    # Exactly one header per call, each followed by *its* argument.
    header_lines = [line for line in plain.splitlines() if "⚡" in line]
    assert header_lines == ["⚡ bash command0", "⚡ bash command1"], header_lines


def test_parallel_calls_fragmented_arguments_are_not_mixed(
    monkeypatch: pytest.MonkeyPatch, chunks: list[str]
) -> None:
    """Fragment-by-fragment arguments stay attached to the right call."""
    session = FakeSession()
    _send(
        session,
        _call("call-0"),
        _call("call-1"),
        ToolCallPart(arguments_part='{"command"'),
        ToolCallPart(arguments_part=': "comm'),
        ToolCallPart(arguments_part='and0"}'),
        ToolCallPart(arguments_part='{"command": "command1"}'),
        TextPart(text="done"),
    )
    plain = _plain(chunks)

    assert "⚡ bash command0" in plain, plain
    assert "⚡ bash command1" in plain, plain
    # No fragment may leak onto the other call's line.
    assert "command0command1" not in plain, plain
    header_lines = [line for line in plain.splitlines() if "⚡" in line]
    assert header_lines == ["⚡ bash command0", "⚡ bash command1"], header_lines


def test_parallel_call_fragments_arriving_before_their_header_turn(
    monkeypatch: pytest.MonkeyPatch, chunks: list[str]
) -> None:
    """Fragments of a queued call are buffered and replayed after its header."""
    session = FakeSession()
    _send(
        session,
        _call("call-0"),
        _call("call-1"),
        # Call #1's arguments are fully buffered while call #0 still streams.
        ToolCallPart(arguments_part='{"command": "one"}'),
        # ... then call #0's arguments arrive and complete its line.
        ToolCallPart(arguments_part='{"command": "zero"}'),
        TextPart(text="done"),
    )
    plain = _plain(chunks)

    assert "⚡ bash zero" in plain, plain
    assert "⚡ bash one" in plain, plain


def test_parallel_no_argument_call_does_not_lose_the_next_call(
    monkeypatch: pytest.MonkeyPatch, chunks: list[str]
) -> None:
    """A header-only call must not swallow the next call's arguments.

    Wire ``ToolCallPart`` carries no call id, so a fragment arriving while an
    earlier call announced itself without (yet) printing any argument is
    attributed to that earlier call — the only order the wire format
    justifies.  What must never happen is the fragment disappearing: the next
    call still gets its own header line and its arguments reach the terminal.
    """
    session = FakeSession()
    _send(
        session,
        _call("call-0", name="todo_list"),
        _call("call-1"),
        ToolCallPart(arguments_part='{"command": "command1"}'),
        _result("call-0"),
    )
    plain = _plain(chunks)

    # The header-only call keeps its own line, ...
    assert "⚡ todo_list" in plain, plain
    # ... the second call still gets its own header, ...
    assert "⚡ bash" in plain, plain
    # ... and no argument text is dropped or glued onto the result line.
    assert "command1" in plain, plain
    assert "⚡ todo_list" in plain.split("command1")[0], plain
    assert "✓ todo_list" in plain.splitlines()[-2], plain


def test_three_parallel_calls_each_get_one_complete_line(
    monkeypatch: pytest.MonkeyPatch, chunks: list[str]
) -> None:
    """A whole parallel batch renders as one line per call, in arrival order."""
    session = FakeSession()
    _send(
        session,
        _call("call-0"),
        _call("call-1"),
        _call("call-2"),
        ToolCallPart(arguments_part='{"command": "one"}'),
        ToolCallPart(arguments_part='{"command": "two"}'),
        ToolCallPart(arguments_part='{"command": "three"}'),
        TextPart(text="done"),
    )
    header_lines = [line for line in _plain(chunks).splitlines() if "⚡" in line]
    assert header_lines == [
        "⚡ bash one",
        "⚡ bash two",
        "⚡ bash three",
    ], header_lines


def test_queued_call_keeps_its_whole_streamed_content(
    monkeypatch: pytest.MonkeyPatch, chunks: list[str]
) -> None:
    """A queued call's multi-line streamed argument survives verbatim."""
    body = "# Plan\n\n1. first\n2. second\n"
    escaped = body.replace("\n", "\\n")
    session = FakeSession()
    _send(
        session,
        _call("call-0"),
        _call("call-1", name="write"),
        ToolCallPart(arguments_part='{"command": "zero"}'),
        # Streamed, JSON-escaped, and delivered while call #0 still owns the
        # line: the write call's content must be buffered and replayed intact.
        ToolCallPart(arguments_part='{"path": "p.md", "content": "'),
        ToolCallPart(arguments_part=escaped[:11]),
        ToolCallPart(arguments_part=escaped[11:]),
        ToolCallPart(arguments_part='"}'),
    )
    plain = _plain(chunks)

    assert "⚡ bash zero" in plain, plain
    assert "# Plan" in plain, plain
    assert "1. first" in plain, plain
    assert "2. second" in plain, plain
    # The write call's header is not duplicated by the replay.
    assert plain.count("⚡ write") == 1, plain


def test_sequential_tool_calls_are_unchanged(
    monkeypatch: pytest.MonkeyPatch, chunks: list[str]
) -> None:
    """A complete ``ToolCall`` per call prints header + arguments as before."""
    session = FakeSession()
    _send(
        session,
        _call("call-0", arguments='{"command": "ls"}'),
        _call("call-1", arguments='{"command": "pwd"}'),
        TextPart(text="done"),
    )
    plain = _plain(chunks)

    assert plain.count("⚡ bash") == 2, plain
    assert "⚡ bash command:ls" in plain or "⚡ bash ls" in plain, plain
    assert "done" in plain


# ---------------------------------------------------------------------------
# Bounded record history (LRU)
# ---------------------------------------------------------------------------


def test_tool_call_records_are_bounded(monkeypatch: pytest.MonkeyPatch, chunks: list[str]) -> None:
    """A long session must not keep one record per tool call forever."""
    session = FakeSession()
    total = stream_mod._TOOL_CALL_RECORD_HISTORY * 5
    for index in range(total):
        _send(
            session,
            _call(f"call-{index}", arguments='{"command": "ls"}'),
            ToolCallPart(arguments_part=""),
        )
    streams = session._tmp_data[stream_mod._TOOL_CALL_STREAMS_KEY]
    assert len(streams.records()) <= stream_mod._TOOL_CALL_RECORD_HISTORY, (
        f"{len(streams.records())} records kept for {total} tool calls"
    )
    # The unbounded per-id tool-call dict of the old design is gone: nothing
    # else may scale with the number of calls either.
    assert not [
        key for key in session._tmp_data if key.startswith("call-")
    ], f"per-call entries left behind: {sorted(session._tmp_data)}"


def test_recent_records_stay_reachable_for_late_fragments(
    monkeypatch: pytest.MonkeyPatch, chunks: list[str]
) -> None:
    """History keeps just-finished calls so a late fragment still resolves."""
    session = FakeSession()
    _send(session, _call("call-0"), TextPart(text="after"))
    streams = session._tmp_data[stream_mod._TOOL_CALL_STREAMS_KEY]
    assert streams.get("call-0") is not None
    # A fragment for the finished call must not be printed onto other output.
    _send(session, ToolCallPart(arguments_part='{"command": "late"}'))
    plain = _plain(chunks)
    assert "⚡ bash" in plain
    assert "after" in plain


def test_tool_result_resolves_its_own_call(
    monkeypatch: pytest.MonkeyPatch, chunks: list[str]
) -> None:
    """A result printed while a parallel call streams must not borrow its name."""
    session = FakeSession()
    _send(
        session,
        _call("call-0", name="glob"),
        _call("call-1", name="bash"),
        ToolCallPart(arguments_part='{"pattern": "*.py"}'),
        _result("call-0"),
    )
    plain = _plain(chunks)
    assert "✓ glob" in plain, plain
    # The in-flight bash call must not be mistaken for the finished one.
    assert "✓ bash" not in plain, plain


def test_error_result_color_and_message(
    monkeypatch: pytest.MonkeyPatch, chunks: list[str]
) -> None:
    session = FakeSession()
    _send(session, _call("call-0", name="pwsh", arguments='{"command": "x"}'), _result("call-0", "boom", True))
    output = "".join(chunks)
    assert "\x1b[91m✗ pwsh\x1b[0m" in output, output
    assert "  boom" in _plain(chunks)


# ---------------------------------------------------------------------------
# PrintStream primitive used for cross-thread safety
# ---------------------------------------------------------------------------


def test_holds_terminal_is_thread_local_and_newline_independent() -> None:
    """``holds_terminal`` survives a multi-line write by the same thread."""
    stream = printing.PrintStream(print_func=lambda *a, **k: None)
    assert stream.holds_terminal() is False
    stream.print_word("label:\n", require_new_line=False)
    # The line is terminated by the write, yet this thread still owns the
    # terminal — the tool-call block is in the middle of its output.
    assert stream.own_line_open() is False
    assert stream.holds_terminal() is True
