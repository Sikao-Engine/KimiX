"""Collapsed reasoning display for ``show_thinking_stream = false``.

With streaming disabled the prompt loop must not dump the raw reasoning text:
it prints ``thinking...`` once, one liveness dot every few seconds while the
model is still thinking, and a one-line ``<n> tokens`` summary when the block
ends.  The throughput of the response is reported separately, from the step's
``StatusUpdate``, once the stream actually ended — see
:func:`kimix.ui.stream.print_stream_throughput`.  ``output_function`` consumers
(SSE feeds, CoT extraction) keep receiving every reasoning chunk — the setting
is display-only.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from kimi_cli.config import Config
from kimi_cli.utils.tokens import count_tokens
from kimi_cli.wire.types import StatusUpdate
from kosong.chat_provider import TokenUsage
from kosong.message import TextPart, ThinkPart

import kimix.base as base
import kimix.ui.printing as printing_mod
import kimix.ui.stream as stream_mod
import kimix.utils.prompting as prompt_mod
from kimix.ui.printing import MessageType


def _status_update(
    *,
    output: int,
    tps: float | None,
    seconds: float | None = None,
    ttft: float | None = None,
) -> StatusUpdate:
    """A step's usage report, i.e. what the soul sends once the response ended."""
    return StatusUpdate(
        token_usage=TokenUsage(input_other=100, output=output),
        stream_seconds=seconds,
        tokens_per_second=tps,
        time_to_first_token=ttft,
    )


@dataclass
class FakeStatus:
    context_usage: float = 0.0
    context_tokens: int = 0


class FakeSession:
    """Minimal ``Session`` double playing a scripted wire-message stream."""

    def __init__(self, parts: list[Any], *, show_thinking_stream: bool | None = None) -> None:
        self.status = FakeStatus()
        self.cancelled = False
        self._cancel_event = None
        self._tmp_data: dict[str, Any] = {}
        self._parts = parts
        if show_thinking_stream is not None:
            # Mirrors the live path kimix.utils.prompting resolves the setting from:
            # session._cli.soul.agent.runtime.config
            self._cli = SimpleNamespace(
                soul=SimpleNamespace(
                    agent=SimpleNamespace(
                        runtime=SimpleNamespace(
                            config=SimpleNamespace(show_thinking_stream=show_thinking_stream)
                        )
                    )
                )
            )

    async def prompt(self, _prompt_str: str, *, merge_wire_messages: bool = False):
        del merge_wire_messages
        for part in self._parts:
            yield part

    def cancel(self) -> None:
        self.cancelled = True


def _capture_stream(monkeypatch: Any) -> list[str]:
    """Redirect the shared PrintStream into a list of raw (ANSI-carrying) chunks."""
    chunks: list[str] = []

    def print_func(*values: object, sep: str = " ", end: str = "\n", **_kwargs: Any) -> None:
        chunks.append(sep.join(str(value) for value in values) + end)

    new_stream = base.PrintStream(print_func=print_func)
    monkeypatch.setattr(base, "_stream", new_stream)
    monkeypatch.setattr(stream_mod, "_stream", new_stream)
    monkeypatch.setattr(stream_mod._text_buffer_tls, "buf", None)
    monkeypatch.setattr(base, "_quiet", False)
    monkeypatch.setattr(base, "_colorful_print", True)
    monkeypatch.setattr(prompt_mod, "_print_usage", lambda *args, **kwargs: None)
    return chunks


def _plain(chunks: list[str]) -> str:
    return printing_mod._strip_ansi("".join(chunks))


async def _run_attempts(
    session: FakeSession,
    output_function: Any = None,
    *,
    format_output: bool = False,
    show_thinking_stream: bool | None = None,
) -> None:
    await prompt_mod._run_prompt_attempts(
        session,
        "hi",
        output_function=output_function,
        cancel_callable=None,
        merge_wire_messages=False,
        info_print=False,
        format_output=format_output,
        deadline=None,
        show_thinking_stream=show_thinking_stream,
    )
    # Let a cancelled heartbeat task settle before the test loop closes.
    await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# Config wiring
# ---------------------------------------------------------------------------


def test_config_defaults_to_collapsed_reasoning() -> None:
    assert Config.model_fields["show_thinking_stream"].default is False
    assert Config().show_thinking_stream is False


def test_resolve_reads_live_config() -> None:
    assert prompt_mod._resolve_show_thinking_stream(
        FakeSession([], show_thinking_stream=True)
    ) is True
    assert prompt_mod._resolve_show_thinking_stream(
        FakeSession([], show_thinking_stream=False)
    ) is False


def test_resolve_falls_back_to_custom_config() -> None:
    class _Session:
        def get_custom_config(self) -> dict[str, Any]:
            return {"show_thinking_stream": True}

    assert prompt_mod._resolve_show_thinking_stream(_Session()) is True


def test_resolve_defaults_to_off_for_unknown_sessions() -> None:
    class _Bare:
        pass

    class _NonBool:
        _cli = SimpleNamespace(
            soul=SimpleNamespace(
                agent=SimpleNamespace(
                    runtime=SimpleNamespace(
                        config=SimpleNamespace(show_thinking_stream="yes")
                    )
                )
            )
        )

    assert prompt_mod._resolve_show_thinking_stream(_Bare()) is False
    # A non-bool config value must never re-enable full reasoning streaming.
    assert prompt_mod._resolve_show_thinking_stream(_NonBool()) is False


# ---------------------------------------------------------------------------
# ``show_thinking_stream`` as a prompt API argument
# ---------------------------------------------------------------------------


def test_resolve_prefers_the_prompt_api_argument() -> None:
    """The prompt API's argument wins over whatever the session config says."""
    assert (
        prompt_mod._resolve_show_thinking_stream(
            FakeSession([], show_thinking_stream=False), override=True
        )
        is True
    )
    assert (
        prompt_mod._resolve_show_thinking_stream(
            FakeSession([], show_thinking_stream=True), override=False
        )
        is False
    )
    # None means "not specified": the session-derived value is kept.
    assert (
        prompt_mod._resolve_show_thinking_stream(
            FakeSession([], show_thinking_stream=True), override=None
        )
        is True
    )
    # Non-bool overrides are ignored rather than trusted (mock sessions).
    assert (
        prompt_mod._resolve_show_thinking_stream(
            FakeSession([], show_thinking_stream=False), override="yes"  # type: ignore[arg-type]
        )
        is False
    )


def test_prompt_api_exposes_show_thinking_stream() -> None:
    import inspect

    for fn in (prompt_mod.prompt, prompt_mod.prompt_async):
        assert "show_thinking_stream" in inspect.signature(fn).parameters
        assert (
            inspect.signature(fn).parameters["show_thinking_stream"].default is None
        )
    # ``prompt_path`` forwards it to ``prompt``, so it has to accept it too.
    assert "show_thinking_stream" in inspect.signature(prompt_mod.prompt_path).parameters


async def test_prompt_async_forwards_show_thinking_stream(monkeypatch: Any) -> None:
    _capture_stream(monkeypatch)
    captured: dict[str, Any] = {}

    async def fake_run_single_prompt(*args: Any, **kwargs: Any) -> bool:
        captured.update(kwargs)
        return True

    monkeypatch.setattr(prompt_mod, "_run_single_prompt", fake_run_single_prompt)
    await prompt_mod.prompt_async(
        "hi",
        FakeSession([]),
        info_print=False,
        ensure_todo_finished=False,
        show_thinking_stream=True,
    )

    assert captured["show_thinking_stream"] is True


async def test_run_single_prompt_forwards_show_thinking_stream(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    async def fake_attempts(*args: Any, **kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(prompt_mod, "_run_prompt_attempts", fake_attempts)
    ok = await prompt_mod._run_single_prompt(
        FakeSession([]),
        "hi",
        None,
        None,
        False,
        False,
        show_thinking_stream=False,
    )

    assert ok is True
    assert captured["show_thinking_stream"] is False


def test_prompt_sync_forwards_show_thinking_stream(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def fake_prompt_async(*args: Any, **kwargs: Any) -> Any:
        # The synchronous wrapper builds the coroutine eagerly, so recording the
        # call arguments here does not require running it.
        captured.update(kwargs)

        async def _noop() -> None:
            return None

        return _noop()

    monkeypatch.setattr(prompt_mod, "prompt_async", fake_prompt_async)
    monkeypatch.setattr(prompt_mod, "run_on_event_loop", lambda coro: coro.close())

    prompt_mod.prompt("hi", session=object(), show_thinking_stream=True)

    assert captured["show_thinking_stream"] is True


def test_prompt_path_forwards_show_thinking_stream(
    monkeypatch: Any, tmp_path: Any
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(prompt_mod, "prompt", lambda *a, **kw: calls.append(kw))

    path = tmp_path / "prompts.txt"
    path.write_text("firstSPLITsecond", encoding="utf-8")
    prompt_mod.prompt_path(path, split_word="SPLIT", show_thinking_stream=False)

    assert len(calls) == 2
    assert all(call["show_thinking_stream"] is False for call in calls)


# ---------------------------------------------------------------------------
# Indicator unit tests
# ---------------------------------------------------------------------------


def test_format_thinking_summary_reports_tokens_only() -> None:
    """The block summary never claims a rate: it is printed mid-response.

    A tokens/second figure is only defined over the whole response, so it can
    only be printed once the stream ended (``StatusUpdate`` → see
    :func:`kimix.ui.stream.print_stream_throughput`). Dividing by the time the
    block was *displayed* is what produced the old, wildly wrong values.
    """
    assert prompt_mod._format_thinking_summary(1234) == " 1,234 tokens\n"
    assert prompt_mod._format_thinking_summary(0) == " 0 tokens\n"


def test_indicator_collapses_reasoning_and_reports_tokens(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)
    reasoning = "step one. " * 40
    tokens = count_tokens(reasoning)

    assert indicator.absorb(ThinkPart(think=reasoning)) is True
    assert indicator.active is True
    indicator.finish()
    assert indicator.active is False

    plain = _plain(chunks)
    assert plain == f"thinking... {tokens:,} tokens\n"
    assert "step one." not in plain
    assert " tps" not in plain


def test_indicator_reports_each_reasoning_block_separately(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)

    assert indicator.absorb(ThinkPart(think="first block")) is True
    assert indicator.absorb(TextPart(text="answer")) is False
    assert indicator.absorb(ThinkPart(think="second")) is True
    indicator.finish()

    plain = _plain(chunks)
    assert plain.count("thinking...") == 2
    assert f" {count_tokens('first block'):,} tokens\n" in plain
    assert f" {count_tokens('second'):,} tokens\n" in plain


def test_indicator_without_a_started_block_still_reports_tokens(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)
    indicator._active = True
    indicator._chunks.append("manual")

    indicator.finish()

    assert _plain(chunks) == f" {count_tokens('manual'):,} tokens\n"


def test_indicator_passes_non_reasoning_messages_through(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)

    assert indicator.absorb(TextPart(text="hi")) is False
    assert indicator.absorb(ThinkPart(think="hmm")) is True
    # Closing a block on the next visible message keeps the summary in order.
    assert indicator.absorb(TextPart(text="bye")) is False
    assert indicator.active is False

    plain = _plain(chunks)
    assert plain.startswith("thinking...")
    assert f" {count_tokens('hmm'):,} tokens\n" in plain
    assert " tps" not in plain


def test_indicator_ignores_encrypted_reasoning(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)

    assert indicator.absorb(ThinkPart(think="secret", encrypted="sig")) is False
    assert indicator.active is False
    assert chunks == []


def test_indicator_disabled_is_a_noop(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=False)

    assert indicator.absorb(ThinkPart(think="streamed normally")) is False
    assert indicator.active is False
    assert chunks == []


def test_indicator_finish_is_idempotent(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)

    indicator.finish()
    indicator.finish()
    assert chunks == []


@pytest.mark.asyncio
async def test_indicator_prints_one_dot_per_interval(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    monkeypatch.setattr(prompt_mod, "_THINKING_DOT_INTERVAL", 0.02)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)

    indicator.absorb(ThinkPart(think="thinking hard"))
    await asyncio.sleep(0.1)
    dots_while_thinking = indicator._dots
    indicator.finish()
    await asyncio.sleep(0.05)

    assert 1 <= dots_while_thinking <= prompt_mod._THINKING_DOTS_PER_LINE
    # The heartbeat must stop as soon as the block ends.
    assert indicator._dots == dots_while_thinking
    plain = _plain(chunks)
    # ``thinking...`` contributes three dots; one more is printed per interval.
    indicator_part = plain[: plain.index(" tokens\n")]
    assert indicator_part.count(".") == 3 + dots_while_thinking


@pytest.mark.asyncio
async def test_indicator_starts_a_new_line_every_dot_batch(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    monkeypatch.setattr(prompt_mod, "_THINKING_DOT_INTERVAL", 0.005)
    monkeypatch.setattr(prompt_mod, "_THINKING_DOTS_PER_LINE", 2)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)

    indicator.absorb(ThinkPart(think="long reasoning"))
    await asyncio.sleep(0.06)
    indicator.finish()
    await asyncio.sleep(0.05)

    plain = _plain(chunks)
    lines = [line for line in plain.splitlines() if line.strip()]
    # One short "thinking" group per batch of dots — never one endless line.
    assert plain.count("thinking...") == len(lines)
    assert len(lines) == 1 + (indicator._dots - 1) // 2
    assert all(len(line) <= len("thinking.... 1,234 tokens") for line in lines)


# ---------------------------------------------------------------------------
# Prompt-loop integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_collapses_reasoning_when_stream_disabled(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    received: list[tuple[str, MessageType]] = []

    def output_function(text: str, msg_type: MessageType) -> None:
        received.append((text, msg_type))

    reasoning = "secret chain of thought " * 20
    session = FakeSession(
        [
            ThinkPart(think=reasoning[:120]),
            ThinkPart(think=reasoning[120:]),
            TextPart(text="final answer"),
        ],
        show_thinking_stream=False,
    )

    await _run_attempts(session, output_function=output_function)

    plain = _plain(chunks)
    assert "secret chain of thought" not in plain
    assert plain.count("thinking...") == 1
    assert f" {count_tokens(reasoning):,} tokens\n" in plain
    assert "final answer" in plain
    # The block summary is printed before the visible answer, and it carries no
    # rate: a tokens/second figure is only knowable once the stream is over.
    assert plain.index(" tokens\n") < plain.index("final answer")
    assert " tps" not in plain
    # Data consumers are not affected by the display setting.
    assert [t for t, ty in received if ty == MessageType.Thinking] == [
        reasoning[:120],
        reasoning[120:],
    ]


@pytest.mark.asyncio
async def test_prompt_flushes_buffered_text_before_the_indicator(monkeypatch: Any) -> None:
    """Buffered assistant text must be rendered before ``thinking...`` appears."""
    chunks = _capture_stream(monkeypatch)
    session = FakeSession(
        [
            TextPart(text="buffered answer"),
            ThinkPart(think="reasoning"),
            TextPart(text="tail"),
        ],
        show_thinking_stream=False,
    )

    await _run_attempts(session, format_output=True)

    plain = _plain(chunks)
    assert "buffered answer" in plain
    assert plain.index("buffered answer") < plain.index("thinking...")


@pytest.mark.asyncio
async def test_prompt_streams_reasoning_when_enabled(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    session = FakeSession(
        [
            ThinkPart(think="visible thought"),
            TextPart(text="answer"),
            _status_update(output=240, tps=61.5, seconds=3.9),
        ],
        show_thinking_stream=True,
    )

    await _run_attempts(session)

    plain = _plain(chunks)
    assert "[Think] visible thought" in plain
    assert "thinking..." not in plain
    # The measured throughput belongs to the response, not to the reasoning
    # display: it is reported whether the reasoning was collapsed or streamed.
    assert " 240 tokens, 61.5 tps\n" in plain


@pytest.mark.asyncio
async def test_prompt_argument_streams_over_a_collapsed_session(monkeypatch: Any) -> None:
    """``show_thinking_stream=True`` prints reasoning even if *session* collapses it."""
    chunks = _capture_stream(monkeypatch)
    session = FakeSession(
        [ThinkPart(think="visible thought"), TextPart(text="answer")],
        show_thinking_stream=False,
    )

    await _run_attempts(session, show_thinking_stream=True)

    plain = _plain(chunks)
    assert "[Think] visible thought" in plain
    assert "thinking..." not in plain
    # No StatusUpdate in this stream, so no throughput measurement is available.
    assert " tps" not in plain


@pytest.mark.asyncio
async def test_prompt_argument_collapses_over_a_streaming_session(monkeypatch: Any) -> None:
    """``show_thinking_stream=False`` hides reasoning even if *session* streams it."""
    chunks = _capture_stream(monkeypatch)
    reasoning = "secret chain of thought " * 10
    session = FakeSession(
        [ThinkPart(think=reasoning), TextPart(text="answer")],
        show_thinking_stream=True,
    )

    await _run_attempts(session, show_thinking_stream=False)

    plain = _plain(chunks)
    assert "secret chain of thought" not in plain
    assert plain.count("thinking...") == 1
    assert f" {count_tokens(reasoning):,} tokens\n" in plain
    assert "answer" in plain


@pytest.mark.asyncio
async def test_prompt_reports_the_measured_throughput_of_the_response(monkeypatch: Any) -> None:
    """The rate printed is the step's measured one, after the stream ended."""
    chunks = _capture_stream(monkeypatch)
    session = FakeSession(
        [
            ThinkPart(think="reasoning"),
            TextPart(text="answer"),
            _status_update(output=1500, tps=72.5, seconds=20.7, ttft=4.2),
        ],
        show_thinking_stream=False,
    )

    await _run_attempts(session)

    plain = _plain(chunks)
    assert " 1,500 tokens, 72.5 tps\n" in plain
    # The reasoning summary counts reasoning tokens only; the throughput line
    # reports the whole response, so it lands after the visible answer.
    assert plain.index(" tokens\n") < plain.index("answer") < plain.index(" tps\n")


@pytest.mark.asyncio
async def test_prompt_skips_throughput_when_the_stream_was_not_measurable(
    monkeypatch: Any,
) -> None:
    """A response with no stream window (single-shot provider) reports no rate."""
    chunks = _capture_stream(monkeypatch)
    session = FakeSession(
        [TextPart(text="answer"), _status_update(output=420, tps=None)],
        show_thinking_stream=False,
    )

    await _run_attempts(session)

    plain = _plain(chunks)
    assert "answer" in plain
    assert " tps" not in plain
    assert "420 tokens" not in plain


@pytest.mark.asyncio
async def test_prompt_keeps_loop_detection_while_reasoning_is_collapsed(
    monkeypatch: Any,
) -> None:
    monkeypatch.setenv("KIMIX_LOOP_DETECTION_ENABLED", "1")
    monkeypatch.setenv("KIMIX_LOOP_WORD_THRESHOLD", "5")
    chunks = _capture_stream(monkeypatch)

    session = FakeSession(
        [ThinkPart(think="again ")] * 60,
        show_thinking_stream=False,
    )

    await _run_attempts(session)

    plain = _plain(chunks)
    assert session.cancelled
    assert "Loop detected; cancelling session." in plain
    assert plain.count("thinking...") == 1
    assert "again again" not in plain
