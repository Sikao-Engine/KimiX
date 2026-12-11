"""Display of a step's ``StatusUpdate``.

``kosong.generate`` measures the stream window of every LLM response (first
part → last part) and reports it, together with the provider's completion token
count, on the step's ``StatusUpdate``.  That report is *bookkeeping* for the UI
layer — it must not print anything: a rate is shown in exactly one place, the
collapsed ``thinking...`` summary of the block it describes
(``kimix.utils.prompting``), so a turn never ends with a second, duplicate
``<n> tokens, <rate> tps`` line.

``StatusUpdate`` therefore falls through to the generic handler, which only
marks the print state as ``Other`` so whatever follows starts on a fresh line.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from kimi_cli.wire.types import StatusUpdate
from kosong.chat_provider import TokenUsage
from kosong.message import TextPart

import kimix.base as base
import kimix.ui.printing as printing_mod
import kimix.ui.stream as stream_mod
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


@pytest.mark.asyncio
async def test_status_update_prints_no_throughput_line(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)

    await stream_mod.print_agent_json(_status_update(), FakeSession())

    assert chunks == []


@pytest.mark.asyncio
async def test_status_update_without_a_rate_prints_nothing(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)

    await stream_mod.print_agent_json(
        _status_update(output=None, tps=None, seconds=None, ttft=None), FakeSession()
    )

    assert chunks == []


@pytest.mark.asyncio
async def test_status_update_marks_the_print_state_as_other(monkeypatch: Any) -> None:
    """Whatever follows the report (next step's text, tool results) starts fresh."""
    _capture_stream(monkeypatch)
    session = FakeSession()

    await stream_mod.print_agent_json(TextPart(text="answer"), session)
    assert stream_mod._stream._state is stream_mod.StreamPrintState.Text

    await stream_mod.print_agent_json(_status_update(), session)

    assert stream_mod._stream._state is stream_mod.StreamPrintState.Other


@pytest.mark.asyncio
async def test_status_update_never_reaches_the_output_function(monkeypatch: Any) -> None:
    _capture_stream(monkeypatch)
    received: list[tuple[str, MessageType]] = []

    await stream_mod.print_agent_json(
        _status_update(),
        FakeSession(),
        output_function=lambda text, msg_type: received.append((text, msg_type)),
    )

    assert received == []


@pytest.mark.asyncio
async def test_status_update_stays_silent_in_quiet_mode(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    monkeypatch.setattr(base, "_quiet", True)

    await stream_mod.print_agent_json(_status_update(), FakeSession())

    assert chunks == []


@pytest.mark.asyncio
async def test_repeated_status_updates_print_nothing(monkeypatch: Any) -> None:
    """One step per report: the rate line is never emitted by any of them."""
    chunks = _capture_stream(monkeypatch)
    session = FakeSession()

    for output, tps in ((1500, 72.5), (90, 30.0), (420, 65.6)):
        await stream_mod.print_agent_json(
            _status_update(output=output, tps=tps), session
        )

    plain = _plain(chunks)
    assert plain == ""
    assert " tps" not in plain
