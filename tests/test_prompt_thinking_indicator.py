"""Collapsed reasoning display for ``show_thinking_stream = false``.

With streaming disabled the prompt loop must not dump the raw reasoning text:
it prints ``thinking...`` once, one liveness dot every few seconds while the
model is still thinking, and a one-line ``<n> tokens, <tps> tps`` summary when
the block ends — that summary is the *only* place a rate is printed, so a step
never gets a second throughput line after its stream is over.  ``output_function``
consumers (SSE feeds, CoT extraction) keep receiving every reasoning chunk — the
setting is display-only.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from kimi_cli.config import Config
from kimi_cli.llm import LoopDetectedError
from kimi_cli.utils.tokens import count_tokens
from kimi_cli.wire.types import ReasoningBegin, StatusUpdate, ToolCall, ToolResult
from kosong.chat_provider import TokenUsage
from kosong.message import TextPart, ThinkPart
from kosong.tooling import ToolReturnValue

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


def test_printer_gate_reads_the_same_setting_as_the_indicator() -> None:
    """``stream.thinking_stream_enabled`` is the print side of the switch.

    The indicator decides whether reasoning is collapsed; the printer gate must
    answer identically — same sources, same precedence — or a ``[Think]``
    banner could slip out while the collapsed display is active.
    """
    assert stream_mod.thinking_stream_enabled(
        FakeSession([], show_thinking_stream=True)
    ) is True
    assert stream_mod.thinking_stream_enabled(
        FakeSession([], show_thinking_stream=False)
    ) is False
    # Same precedence as the indicator: prompt argument → config → default.
    assert (
        stream_mod.thinking_stream_enabled(
            FakeSession([], show_thinking_stream=False), True
        )
        is True
    )
    assert (
        stream_mod.thinking_stream_enabled(
            FakeSession([], show_thinking_stream=True), False
        )
        is False
    )
    # Unknown sessions resolve to the schema default (collapsed).
    assert stream_mod.thinking_stream_enabled(None) is False
    assert stream_mod.thinking_stream_enabled(SimpleNamespace()) is False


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


@pytest.mark.parametrize("thinking_stream", [True, False, None])
@pytest.mark.parametrize("goal", [False, True])
async def test_prompt_async_forwards_show_thinking_stream(
    monkeypatch: Any, thinking_stream: bool | None, goal: bool
) -> None:
    _capture_stream(monkeypatch)
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    async def fake_run_single_prompt(*args: Any, **kwargs: Any) -> bool:
        calls.append((args, kwargs))
        return True

    monkeypatch.setattr(prompt_mod, "_run_single_prompt", fake_run_single_prompt)
    session = FakeSession([])
    await prompt_mod.prompt_async(
        "hi",
        session,
        info_print=False,
        show_thinking_stream=thinking_stream,
        goal=goal,
    )

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] is session
    assert args[1] == "hi"
    assert kwargs["show_thinking_stream"] is thinking_stream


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


def test_format_thinking_summary_reports_tokens_and_rate() -> None:
    """The block summary carries both the cost and the measured rate."""
    assert prompt_mod._format_thinking_summary(1234, 10.0) == " 1,234 tokens, 123.4 tps\n"
    assert prompt_mod._format_thinking_summary(0, 4.0) == " 0 tokens, 0.0 tps\n"
    # Without a window to divide by (a block that never really streamed) the
    # rate is reported as zero rather than as an astronomically inflated number.
    assert prompt_mod._format_thinking_summary(1234, 0.0) == " 1,234 tokens, 0.0 tps\n"


class _FakeTime:
    """A stand-in for the ``time`` module with a hand-advanced clock."""

    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now


def _session_with_request_clock(now: float | None) -> FakeSession:
    """A session whose soul reports *now* as its latest request instant."""
    session = FakeSession([], show_thinking_stream=False)
    session._cli.soul.last_request_started_at = now
    return session


def test_session_request_started_at_reads_the_live_soul() -> None:
    """The soul's request stamp is resolved through the session, defensively."""
    assert prompt_mod._session_request_started_at(_session_with_request_clock(1000.0)) == 1000.0
    # No soul at all: a bare test double has no stamp to report.
    assert prompt_mod._session_request_started_at(FakeSession([])) is None
    # A soul that never issued a request yet.
    assert prompt_mod._session_request_started_at(_session_with_request_clock(None)) is None
    # Non-numeric stamps are ignored rather than trusted (mock souls).
    bad = _session_with_request_clock(1000.0)
    bad._cli.soul.last_request_started_at = "soon"
    assert prompt_mod._session_request_started_at(bad) is None
    # ``bool`` is an ``int`` — a flag is not a timestamp.
    assert prompt_mod._session_request_started_at(_session_with_request_clock(True)) is None


def test_indicator_times_the_block_from_the_request_including_prefill(
    monkeypatch: Any,
) -> None:
    """The window opens when the request went out, not at the first chunk.

    The gap between those two instants is the provider's time-to-first-token:
    leaving it out of the denominator made a long prefill look like a faster
    model, so the rate has to cover the whole wait the user actually had.
    """
    chunks = _capture_stream(monkeypatch)
    clock = _FakeTime()
    monkeypatch.setattr(prompt_mod, "time", clock)
    session = _session_with_request_clock(clock.now)  # request went out at t0
    indicator = prompt_mod._ThinkingIndicator(session, None, enabled=True)

    clock.now = 1_003.0  # 3 s of prefill before the first reasoning chunk
    reasoning = "deep thought " * 25
    assert indicator.absorb(ThinkPart(think=reasoning)) is True
    clock.now = 1_005.0  # the block ends 2 s after its first chunk
    indicator.finish()

    tokens = count_tokens(reasoning)
    plain = _plain(chunks)
    # 5 s since the request — not the 2 s between the block's two edges.
    assert plain == f"thinking... {tokens:,} tokens, {tokens / 5.0:.1f} tps\n"
    assert f"{tokens / 2.0:.1f} tps" != f"{tokens / 5.0:.1f} tps"


def test_indicator_falls_back_to_the_first_chunk_without_a_request_stamp(
    monkeypatch: Any,
) -> None:
    """A session that exposes no request instant keeps the previous measurement."""
    chunks = _capture_stream(monkeypatch)
    clock = _FakeTime()
    monkeypatch.setattr(prompt_mod, "time", clock)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)

    clock.now = 1_001.0
    reasoning = "short thought"
    indicator.absorb(ThinkPart(think=reasoning))
    clock.now = 1_003.5
    indicator.finish()

    tokens = count_tokens(reasoning)
    assert _plain(chunks) == f"thinking... {tokens:,} tokens, {tokens / 2.5:.1f} tps\n"


def test_indicator_ignores_a_stamp_from_a_later_request(monkeypatch: Any) -> None:
    """A consumer lagging behind the wire must never get a negative window.

    If the soul already stamped the *next* request, that instant lies after the
    block's first chunk and cannot belong to this block; the first chunk is then
    the only trustworthy anchor.
    """
    chunks = _capture_stream(monkeypatch)
    clock = _FakeTime()
    monkeypatch.setattr(prompt_mod, "time", clock)
    session = _session_with_request_clock(clock.now + 10.0)
    indicator = prompt_mod._ThinkingIndicator(session, None, enabled=True)

    clock.now = 1_002.0
    indicator.absorb(ThinkPart(think="lagging"))
    clock.now = 1_004.0
    indicator.finish()

    tokens = count_tokens("lagging")
    assert _plain(chunks) == f"thinking... {tokens:,} tokens, {tokens / 2.0:.1f} tps\n"


def test_indicator_reanchors_every_block_on_its_own_request(monkeypatch: Any) -> None:
    """Each block measures from the request that produced it, not the first one."""
    chunks = _capture_stream(monkeypatch)
    clock = _FakeTime(100.0)
    monkeypatch.setattr(prompt_mod, "time", clock)
    session = _session_with_request_clock(100.0)
    indicator = prompt_mod._ThinkingIndicator(session, None, enabled=True)

    clock.now = 101.0
    assert indicator.absorb(ThinkPart(think="first block")) is True
    clock.now = 103.0
    # A visible answer closes the first block: 3 s since its request.
    assert indicator.absorb(TextPart(text="answer")) is False

    session._cli.soul.last_request_started_at = 200.0  # the next step's request
    clock.now = 202.0
    assert indicator.absorb(ThinkPart(think="second")) is True
    clock.now = 205.0
    indicator.finish()  # 5 s since its own request

    plain = _plain(chunks)
    first = count_tokens("first block")
    second = count_tokens("second")
    assert f" {first:,} tokens, {first / 3.0:.1f} tps\n" in plain
    assert f" {second:,} tokens, {second / 5.0:.1f} tps\n" in plain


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
    assert plain.startswith(f"thinking... {tokens:,} tokens, ")
    assert plain.endswith(" tps\n")
    assert "step one." not in plain


def test_indicator_reports_each_reasoning_block_separately(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)

    assert indicator.absorb(ThinkPart(think="first block")) is True
    assert indicator.absorb(TextPart(text="answer")) is False
    assert indicator.absorb(ThinkPart(think="second")) is True
    indicator.finish()

    plain = _plain(chunks)
    assert plain.count("thinking...") == 2
    assert f" {count_tokens('first block'):,} tokens, " in plain
    assert f" {count_tokens('second'):,} tokens, " in plain


def test_indicator_without_a_started_block_still_reports_tokens(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    indicator = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)
    indicator._active = True
    indicator._chunks.append("manual")

    indicator.finish()

    # No block was ever begun, so there is no window to measure a rate over:
    # the summary still reports the tokens, with a zero rate.
    assert _plain(chunks) == f" {count_tokens('manual'):,} tokens, 0.0 tps\n"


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
    assert f" {count_tokens('hmm'):,} tokens, " in plain
    assert " tps\n" in plain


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
    indicator_part = plain[: plain.index(" tokens, ")]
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
    assert all(len(line) <= len("thinking.... 1,234 tokens, 56.7 tps") for line in lines)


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
    assert f" {count_tokens(reasoning):,} tokens, " in plain
    assert "final answer" in plain
    # The rate is reported by the block summary itself, before the visible
    # answer, and nowhere else in the step.
    assert plain.index(" tps\n") < plain.index("final answer")
    assert plain.count(" tps") == 1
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
    # Reasoning was streamed verbatim, so there is no summary line — and the
    # step's ``StatusUpdate`` never prints one of its own: the rate lives only
    # in the collapsed block's summary.
    assert " tps" not in plain
    assert "240 tokens" not in plain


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
    # Streamed reasoning prints no summary line, so nothing reports a rate.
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
    assert f" {count_tokens(reasoning):,} tokens, " in plain
    assert " tps\n" in plain
    assert "answer" in plain


@pytest.mark.asyncio
async def test_prompt_collapses_encrypted_reasoning_parts(monkeypatch: Any) -> None:
    """Encrypted reasoning must not print a bare ``[Think]`` banner either.

    Anthropic thinking signatures and OpenAI ``encrypted_content`` arrive as
    ``ThinkPart(think="", encrypted=...)``.  The collapsed indicator passes
    them through (there is no reasoning text to absorb), so they used to reach
    the printer and print an empty ``[Think]`` line on every step even though
    ``show_thinking_stream`` was off.
    """
    chunks = _capture_stream(monkeypatch)
    received: list[tuple[str, MessageType]] = []

    def output_function(text: str, msg_type: MessageType) -> None:
        received.append((text, msg_type))

    session = FakeSession(
        [
            ThinkPart(think="", encrypted="opaque-signature"),
            ThinkPart(think="visible reasoning"),
            TextPart(text="answer"),
        ],
        show_thinking_stream=False,
    )

    await _run_attempts(session, output_function=output_function)

    plain = _plain(chunks)
    assert "[Think]" not in plain
    assert "visible reasoning" not in plain
    assert "visible reasoning" in [
        text for text, msg_type in received if msg_type == MessageType.Thinking
    ]
    assert plain.count("thinking...") == 1
    assert "answer" in plain


@pytest.mark.asyncio
async def test_prompt_prints_no_think_banner_in_a_collapsed_turn(monkeypatch: Any) -> None:
    """No message of a collapsed turn may print the ``[Think]`` symbol."""
    chunks = _capture_stream(monkeypatch)
    tool_call = ToolCall(
        id="call-1",
        function=ToolCall.FunctionBody(name="bash", arguments='{"command": "ls"}'),
    )
    session = FakeSession(
        [
            ThinkPart(think="step one reasoning"),
            tool_call,
            ToolResult(
                tool_call_id="call-1",
                return_value=ToolReturnValue(is_error=False, message="ok", output="", display=[]),
            ),
            ThinkPart(think="step two reasoning", encrypted="opaque-signature"),
            TextPart(text="done"),
        ],
        show_thinking_stream=False,
    )

    await _run_attempts(session)

    plain = _plain(chunks)
    assert "[Think]" not in plain
    assert "step one reasoning" not in plain
    assert "step two reasoning" not in plain
    assert "done" in plain


@pytest.mark.asyncio
async def test_prompt_prints_the_think_banner_when_streaming_is_on(monkeypatch: Any) -> None:
    """The banner is only suppressed while the switch is off."""
    chunks = _capture_stream(monkeypatch)
    session = FakeSession(
        [ThinkPart(think="visible thought"), TextPart(text="answer")],
        show_thinking_stream=True,
    )

    await _run_attempts(session)

    assert "[Think] visible thought" in _plain(chunks)


@pytest.mark.asyncio
async def test_prompt_prints_no_rate_line_after_the_step(monkeypatch: Any) -> None:
    """A step's ``StatusUpdate`` adds no throughput line of its own.

    The rate is printed once, by the collapsed block's summary; the step report
    that follows must stay silent so a turn never ends with a second, duplicate
    ``tokens, tps`` line.
    """
    chunks = _capture_stream(monkeypatch)
    session = FakeSession(
        [TextPart(text="answer"), _status_update(output=1500, tps=72.5, seconds=20.7)],
        show_thinking_stream=False,
    )

    await _run_attempts(session)

    plain = _plain(chunks)
    assert "answer" in plain
    assert " tps" not in plain
    assert "1,500 tokens" not in plain


@pytest.mark.asyncio
async def test_prompt_prints_the_throughput_in_the_block_summary(monkeypatch: Any) -> None:
    """The rate belongs to the reasoning block, not to the end of the step."""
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
    # ``thinking... <n> tokens, <rate> tps`` closes the block, then the answer
    # of the same step follows it — and no throughput line follows that answer.
    summary_line = plain.splitlines()[0]
    assert summary_line.startswith("thinking... ")
    assert summary_line.endswith(" tps")
    assert plain.index(" tps") < plain.index("answer")
    assert plain.count(" tps") == 1


@pytest.mark.asyncio
async def test_prompt_loop_measures_the_block_from_the_request(monkeypatch: Any) -> None:
    """End to end: the loop's summary spans the request, not just the chunks.

    The soul stamps the request before the response starts; the first reasoning
    chunk only arrives once the provider's prefill is done.  The printed rate has
    to cover both, which is what keeps it stable across cache hits and misses.
    """
    chunks = _capture_stream(monkeypatch)
    clock = _FakeTime()
    monkeypatch.setattr(prompt_mod, "time", clock)
    reasoning = "reasoning " * 30
    session = _session_with_request_clock(clock.now)
    session._parts = [ThinkPart(think=reasoning), TextPart(text="answer")]

    original_prompt = session.prompt

    async def prompt_after_prefill(prompt_str: str, *, merge_wire_messages: bool = False):
        clock.now += 4.0  # the provider spent 4 s prefill-ing the request
        async for part in original_prompt(prompt_str, merge_wire_messages=merge_wire_messages):
            yield part

    session.prompt = prompt_after_prefill  # type: ignore[method-assign]

    await _run_attempts(session)

    tokens = count_tokens(reasoning)
    plain = _plain(chunks)
    assert f" {tokens:,} tokens, {tokens / 4.0:.1f} tps\n" in plain
    assert "answer" in plain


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

    with pytest.raises(LoopDetectedError, match="reasoning stream"):
        await _run_attempts(session)

    plain = _plain(chunks)
    # The looping stream is aborted without cancelling/closing the session,
    # so the caller can still recover in-turn or fail over to a backup model.
    assert not session.cancelled
    assert "Loop detected" in plain
    assert "discarded repeated output." in plain
    assert plain.count("thinking...") == 1
    assert "again again" not in plain


# ---------------------------------------------------------------------------
# ``ReasoningBegin`` — live start signal under ``merge_wire_messages=True``
# ---------------------------------------------------------------------------


def test_indicator_reasoning_begin_opens_block_before_first_chunk(monkeypatch: Any) -> None:
    """``ReasoningBegin`` prints ``thinking...`` at once, once per block.

    With ``merge_wire_messages=True`` the ``ThinkPart`` chunks only reach the
    prompt loop as one merged part *after* reasoning has ended. The unmerged
    ``ReasoningBegin`` signal opens the indicator at the true start of the
    block, and the late merged part must neither reprint the header nor reset
    the request-anchored measurement window.
    """
    chunks = _capture_stream(monkeypatch)
    clock = _FakeTime(100.0)
    monkeypatch.setattr(prompt_mod, "time", clock)
    session = _session_with_request_clock(100.0)
    indicator = prompt_mod._ThinkingIndicator(session, None, enabled=True)

    clock.now = 103.0  # 3 s prefill, then the backend starts reasoning
    assert indicator.absorb(ReasoningBegin()) is True
    assert indicator.active is True
    assert _plain(chunks) == "thinking..."

    # A duplicate signal must not restart the window or print a second header.
    clock.now = 104.0
    assert indicator.absorb(ReasoningBegin()) is True
    assert _plain(chunks) == "thinking..."

    reasoning = "merged thought " * 20
    clock.now = 110.0
    assert indicator.absorb(ThinkPart(think=reasoning)) is True
    assert indicator.absorb(TextPart(text="answer")) is False

    tokens = count_tokens(reasoning)
    plain = _plain(chunks)
    assert plain == f"thinking... {tokens:,} tokens, {tokens / 10.0:.1f} tps\n"


def test_indicator_reasoning_begin_respects_disabled_and_quiet(monkeypatch: Any) -> None:
    chunks = _capture_stream(monkeypatch)
    disabled = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=False)
    assert disabled.absorb(ReasoningBegin()) is False
    assert disabled.active is False
    assert chunks == []

    monkeypatch.setattr(base, "_quiet", True)
    quiet = prompt_mod._ThinkingIndicator(FakeSession([]), None, enabled=True)
    assert quiet.absorb(ReasoningBegin()) is False
    assert quiet.active is False
    assert chunks == []


@pytest.mark.asyncio
async def test_prompt_merged_wire_prints_thinking_before_block_finishes(
    monkeypatch: Any,
) -> None:
    """Reproduces the subagent / supervisor-worker stall with ``merge_wire_messages=True``.

    The soul streams ``ReasoningBegin`` and the ``ThinkPart`` chunks, then keeps
    thinking. While the merged queue is still holding those chunks, the CLI must
    already show ``thinking...`` and liveness dots below the previous block —
    not sit frozen until the provider finishes reasoning.
    """
    from kimi_cli.utils.aioqueue import QueueShutDown
    from kimi_cli.wire import Wire
    from kimi_cli.wire.types import StepBegin

    chunks = _capture_stream(monkeypatch)
    monkeypatch.setattr(prompt_mod, "_THINKING_DOT_INTERVAL", 0.02)
    wire = Wire()
    # Subscribe before the soul publishes, mirroring ``KimiCLI.run``'s wire Future.
    ui = wire.ui_side(merge=True)
    base_session = FakeSession([], show_thinking_stream=False)
    received: list[tuple[str, MessageType]] = []

    class _WireSession:
        status = base_session.status
        _cancel_event = asyncio.Event()
        _tmp_data: dict[str, Any] = {}

        async def prompt(self, _prompt_str: str, *, merge_wire_messages: bool = False):
            assert merge_wire_messages is True
            try:
                while True:
                    yield await ui.receive()
            except QueueShutDown:
                return

        def cancel(self) -> None:
            pass

    reasoning = "deep reasoning " * 30
    wire.soul_side.send(StepBegin(n=1))
    wire.soul_side.send(TextPart(text="previous step output"))
    wire.soul_side.send(ReasoningBegin())
    wire.soul_side.send(ThinkPart(think=reasoning[:80]))
    wire.soul_side.send(ThinkPart(think=reasoning[80:]))

    task = asyncio.create_task(
        prompt_mod._run_prompt_attempts(
            _WireSession(),
            "hi",
            output_function=lambda text, msg_type: received.append((text, msg_type)),
            cancel_callable=None,
            merge_wire_messages=True,
            info_print=False,
            format_output=False,
            deadline=None,
        )
    )
    try:
        # The provider has not sent its closing TextPart yet, so the merged
        # ThinkPart is still buffered inside WireSoulSide.
        assert wire.soul_side._merge_buffer == ThinkPart(think=reasoning)
        await asyncio.sleep(0.08)
        mid_stream = _plain(chunks)
        assert "previous step output" in mid_stream
        assert mid_stream.index("previous step output") < mid_stream.index("thinking...")
        assert "thinking...." in mid_stream  # header + at least one liveness dot
        assert " tps" not in mid_stream
        assert not task.done()
    finally:
        wire.soul_side.send(TextPart(text="final answer"))
        wire.shutdown()
        await asyncio.wait_for(task, timeout=5)
        await asyncio.sleep(0.05)

    plain = _plain(chunks)
    assert "thinking..." in plain
    assert f" {count_tokens(reasoning):,} tokens, " in plain
    assert " tps\n" in plain
    assert "final answer" in plain
    assert [t for t, ty in received if ty == MessageType.Thinking] == [reasoning]


@pytest.mark.asyncio
async def test_print_agent_json_reasoning_begin_keeps_thinking_stream_state(
    monkeypatch: Any,
) -> None:
    """With raw streaming on, ``ReasoningBegin`` must not reset ``[Think]`` state."""
    chunks = _capture_stream(monkeypatch)
    session = FakeSession([], show_thinking_stream=True)

    await stream_mod.print_agent_json(ReasoningBegin(), session, None)
    assert chunks == []

    await stream_mod.print_agent_json(ThinkPart(think="first "), session, None)
    assert stream_mod._stream._state == stream_mod.StreamPrintState.Thinking
    await stream_mod.print_agent_json(ReasoningBegin(), session, None)
    assert stream_mod._stream._state == stream_mod.StreamPrintState.Thinking
    await stream_mod.print_agent_json(ThinkPart(think="second"), session, None)

    plain = _plain(chunks)
    assert plain.count("[Think]") == 1
    assert "first second" in plain
