"""Thread isolation of the terminal printing state.

Multiple subagents stream fragments (text, thinking, tool blocks) from their
own threads through the shared ``kimix.ui.printing._stream`` /
``kimix.ui.stream`` helpers (``kimix.utils.prompt`` is called once per agent
thread).  These tests pin the two halves of the fix:

* decision state (newline bookkeeping, ``StreamPrintState``, the
  ``format_output`` text buffer, the ``thinking...`` indicator) is per thread;
* the writes themselves are serialized, and a ``require_new_line`` write
  terminates a line left open by *another* thread instead of gluing itself
  onto it.
"""

from __future__ import annotations

import importlib
import threading
from types import SimpleNamespace
from typing import Any, Callable

import kimix.base as base
import kimix.ui.printing as printing
import kimix.ui.stream as stream_mod
from kimix.ui.printing import PrintStream, StreamPrintState
from kimi_cli.wire.types import TextPart, ThinkPart

# ``kimix.utils.prompt`` re-exports the ``prompt`` *function*, shadowing the
# submodule — go through importlib to get the module itself.
prompt_mod = importlib.import_module("kimix.utils.prompt")


def _collector() -> tuple[list[str], Any]:
    """A print_func capturing (text + end) per call, plus the chunk list."""
    chunks: list[str] = []

    def print_func(*values: object, sep: str = " ", end: str = "\n", **_kw: Any) -> None:
        chunks.append(sep.join(str(value) for value in values) + end)

    return chunks, print_func


def _run_threads(*targets: Callable[[], None]) -> None:
    """Run targets concurrently; failures inside a thread fail the test."""
    errors: list[BaseException] = []

    def wrap(fn: Callable[[], None]) -> Callable[[], None]:
        def inner() -> None:
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001 - re-raised via assert
                errors.append(exc)

        return inner

    threads = [threading.Thread(target=wrap(fn)) for fn in targets]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert all(not t.is_alive() for t in threads), "worker thread(s) hung"
    assert not errors, f"worker thread(s) raised: {errors!r}"


# ---------------------------------------------------------------------------
# Per-thread decision state on PrintStream
# ---------------------------------------------------------------------------


def test_stream_state_is_thread_local() -> None:
    """``_state`` / ``_last_char_was_newline`` set in one thread are invisible
    in another; each thread starts from the fresh-stream defaults."""
    stream = PrintStream(print_func=lambda *a, **k: None)
    stream._state = StreamPrintState.Thinking
    stream._last_char_was_newline = False

    seen: dict[str, Any] = {}

    def worker() -> None:
        seen["state"] = stream._state
        seen["newline"] = stream._last_char_was_newline
        stream._state = StreamPrintState.Text
        stream._last_char_was_newline = True

    _run_threads(worker)

    # The worker saw the defaults, not the main thread's values...
    assert seen["state"] is StreamPrintState.Other
    assert seen["newline"] is True
    # ...and the worker's writes did not leak back into the main thread.
    assert stream._state is StreamPrintState.Thinking
    assert stream._last_char_was_newline is False


def test_single_thread_newline_behaviour_unchanged() -> None:
    """Same-thread semantics are exactly the pre-threading ones."""
    chunks, print_func = _collector()
    stream = PrintStream(print_func=print_func)

    stream.print_word("abc", require_new_line=False)
    stream.print_word("def", require_new_line=False)  # continuation: no newline
    assert "".join(chunks) == "abcdef"

    stream.print_word("ghi", require_new_line=True)  # own open line: one newline
    assert "".join(chunks) == "abcdef\nghi"

    stream.print_word("", require_new_line=True)  # empty word closes the line
    assert "".join(chunks) == "abcdef\nghi\n"
    stream.print_word("", require_new_line=True)  # closed line: no-op
    assert "".join(chunks) == "abcdef\nghi\n"


def test_own_line_open_tracks_the_writing_thread() -> None:
    chunks, print_func = _collector()
    del chunks
    stream = PrintStream(print_func=print_func)
    assert not stream.own_line_open()

    stream.print_word("x", require_new_line=False)
    assert stream.own_line_open()

    seen: dict[str, bool] = {}

    def worker() -> None:
        seen["foreign"] = stream.own_line_open()

    _run_threads(worker)
    assert seen["foreign"] is False

    stream.print_word("y\n", require_new_line=False)
    assert not stream.own_line_open()


# ---------------------------------------------------------------------------
# Serialized writes on the shared terminal
# ---------------------------------------------------------------------------


def test_require_new_line_terminates_a_foreign_open_line() -> None:
    """A ``require_new_line`` write from thread B must not glue itself onto a
    line thread A left open (the ``thinking...`` / ``⚡ tool`` fusion bug)."""
    chunks, print_func = _collector()
    stream = PrintStream(print_func=print_func)

    stream.print_word("thinking...", require_new_line=True)  # left open by main

    def worker() -> None:
        stream.print_word("⚡ write", require_new_line=True)

    _run_threads(worker)
    assert "".join(chunks) == "thinking...\n⚡ write"


def test_print_word_calls_are_serialized() -> None:
    """Concurrent require_new_line writes never tear: every word gets its own
    line, with no fused or interleaved fragments."""
    chunks, print_func = _collector()
    stream = PrintStream(print_func=print_func)
    thread_count, words_per_thread = 4, 50
    words = [f"t{t}w{i}" for t in range(thread_count) for i in range(words_per_thread)]
    barrier = threading.Barrier(thread_count)

    def make_worker(tag: int) -> Callable[[], None]:
        def worker() -> None:
            barrier.wait(10)
            for i in range(words_per_thread):
                stream.print_word(f"t{tag}w{i}", require_new_line=True)

        return worker

    _run_threads(*(make_worker(t) for t in range(thread_count)))

    lines = [line for line in "".join(chunks).split("\n") if line]
    assert sorted(lines) == sorted(words)


# ---------------------------------------------------------------------------
# Per-thread format_output text buffer
# ---------------------------------------------------------------------------


def test_text_buffer_is_thread_local(monkeypatch: Any) -> None:
    """``format_output=True`` buffers assistant text per thread: one agent's
    flush must neither print nor discard another agent's buffered text."""
    records: list[tuple[str, str]] = []

    def print_func(*values: object, sep: str = " ", end: str = "\n", **_kw: Any) -> None:
        records.append(
            (threading.current_thread().name, sep.join(str(v) for v in values) + end)
        )

    monkeypatch.setattr(stream_mod, "_stream", PrintStream(print_func=print_func))
    monkeypatch.setattr(stream_mod._text_buffer_tls, "buf", None)
    session = SimpleNamespace(_tmp_data={})

    def worker() -> None:
        stream_mod._handle_text_part(
            TextPart(text="worker-buffer-text"), None, session, format_output=True
        )
        stream_mod._flush_agent_json_text()

    stream_mod._handle_text_part(
        TextPart(text="main-buffer-text"), None, session, format_output=True
    )
    worker_thread = threading.Thread(target=worker, name="worker")
    worker_thread.start()
    worker_thread.join(10)
    assert not worker_thread.is_alive()
    # The worker's flush printed its own buffer only; main's is still pending.
    stream_mod._flush_agent_json_text()

    worker_out = printing._strip_ansi("".join(text for name, text in records if name == "worker"))
    main_out = printing._strip_ansi(
        "".join(text for name, text in records if name != "worker")
    )
    assert "worker-buffer-text" in worker_out
    assert "main-buffer-text" not in worker_out
    assert "main-buffer-text" in main_out
    assert "worker-buffer-text" not in main_out


# ---------------------------------------------------------------------------
# The collapsed ``thinking...`` indicator under interleaving
# ---------------------------------------------------------------------------


def test_thinking_indicator_interleaved_threads(monkeypatch: Any) -> None:
    """Two agents collapsing reasoning at the same time: each gets its own
    ``thinking...`` header on its own line and its own token summary — no
    fused headers, no summary glued onto the other agent's line."""
    chunks, print_func = _collector()
    monkeypatch.setattr(printing, "_colorful_print", False)
    # prompt.py prints through ``base._stream`` while ``finish_streamed_line``
    # uses ``stream_mod._stream`` — both must be the *same* instance.
    stream = PrintStream(print_func=print_func)
    monkeypatch.setattr(base, "_stream", stream)
    monkeypatch.setattr(stream_mod, "_stream", stream)

    text_a = "alpha reasoning text, somewhat longer than beta"
    text_b = "beta reasoning"
    a_open = threading.Event()
    b_open = threading.Event()
    a_done = threading.Event()

    def worker_a() -> None:
        indicator = prompt_mod._ThinkingIndicator(
            SimpleNamespace(_tmp_data={}), None, enabled=True
        )
        assert indicator.absorb(ThinkPart(think=text_a))
        a_open.set()
        assert b_open.wait(10)
        indicator.finish()
        a_done.set()

    def worker_b() -> None:
        assert a_open.wait(10)
        indicator = prompt_mod._ThinkingIndicator(
            SimpleNamespace(_tmp_data={}), None, enabled=True
        )
        assert indicator.absorb(ThinkPart(think=text_b))
        b_open.set()
        assert a_done.wait(10)
        indicator.finish()

    _run_threads(worker_a, worker_b)

    tokens_a = prompt_mod._count_thinking_tokens(text_a)
    tokens_b = prompt_mod._count_thinking_tokens(text_b)
    plain = printing._strip_ansi("".join(chunks))
    # A opens "thinking..." (line left open); B's header first terminates it;
    # A's summary can no longer append to its own line (B owns the open line),
    # so it lands on a fresh line; B's summary follows on its own line.
    assert plain == (
        "thinking...\n"
        "thinking...\n"
        f" done, {tokens_a:,} tokens\n"
        f" done, {tokens_b:,} tokens\n"
    )
    # The pre-fix corruption fused these onto shared lines.
    assert "thinking...thinking..." not in plain
    assert "thinking... done," not in plain


def test_thinking_indicator_tick_recovers_taken_over_line(monkeypatch: Any) -> None:
    """A liveness dot must not glue itself into another agent's output: when
    the indicator's line was taken over, the tick reprints the header."""
    chunks, print_func = _collector()
    monkeypatch.setattr(printing, "_colorful_print", False)
    stream = PrintStream(print_func=print_func)
    monkeypatch.setattr(base, "_stream", stream)

    indicator = prompt_mod._ThinkingIndicator(None, None, enabled=True)
    indicator._active = True

    indicator._print_header()  # "thinking...", line left open by main
    indicator._tick()  # own line still open: a plain dot is appended
    assert "".join(chunks) == "thinking...."

    def worker() -> None:
        # Another agent prints a complete line, taking over the terminal.
        stream.print_word("⚡ other\n", require_new_line=True)

    _run_threads(worker)

    indicator._tick()  # line lost: reprint the header instead of a stray dot
    assert "".join(chunks) == "thinking....\n⚡ other\nthinking..."
