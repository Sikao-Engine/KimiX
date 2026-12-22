"""The ``subagent`` tool always saves a run's result to ``.kimix_cache``.

The parent agent is handed the *path* (``.kimix_cache/temp_<session id>.md``)
instead of the full text, so a long sub-agent report is read on demand and
never floods the parent's context.  These probes pin the file location (one
file per sub-agent session, path-hostile ids flattened), the save fallbacks
(the shared temp folder, then a pathless failure notice) and — importantly —
that the tool result never echoes the sub-agent's own text back to the parent.
"""

from __future__ import annotations

import importlib
from pathlib import Path

from kaos.path import KaosPath
from kimi_cli.tools import subagent as sa
from kimi_cli.tools.subagent import Agent, SubAgentParams, _PreparedRun

MessageType = importlib.import_module("kimix.ui.printing").MessageType


class _FakeSession:
    """Minimal stand-in for an SDK session (only what the tool touches)."""

    def __init__(self, work_dir: Path, session_id: str = "parent-1") -> None:
        self.id = session_id
        self.work_dir = KaosPath(str(work_dir))
        self.custom_data: dict = {}
        self.custom_config: dict = {}


def _patch_utils(monkeypatch, *, text: str | None = None, error: str | None = None):
    """Patch ``kimix.utils`` prompt/close entry points; record closed sessions."""
    utils = importlib.import_module("kimix.utils")
    closed: list = []

    async def fake_prompt_async(prompt_str, session, output_function=None, **kwargs):
        if error is not None:
            raise RuntimeError(error)
        if output_function is not None and text:
            output_function(text, MessageType.Text)

    async def fake_close_session(session):
        closed.append(session)

    monkeypatch.setattr(utils, "prompt_async", fake_prompt_async)
    monkeypatch.setattr(utils, "close_session_async", fake_close_session)
    return closed


def _prepared(session, params: SubAgentParams, prompt: str) -> _PreparedRun:
    return _PreparedRun(
        params=params,
        session=session,
        session_id="child-1",
        is_reused=False,
        prompt=prompt,
        # A real _prepare_run reserves the session; here the run is driven
        # directly, so any token will do (releasing it is a no-op).
        claim=object(),
    )


# --------------------------------------------------------------------------- #
# _write_subagent_output / _display_output_path
# --------------------------------------------------------------------------- #


def test_write_subagent_output_uses_cache_dir_and_session_id(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session = _FakeSession(tmp_path)

    saved = sa._write_subagent_output(session, "child-1", "the final report")

    assert saved == ".kimix_cache/temp_child-1.md"
    assert (tmp_path / Path(saved)).read_text(encoding="utf-8") == "the final report"
    # The session cache root holds the file, not a sibling directory.
    assert (tmp_path / ".kimix_cache").is_dir()


def test_write_subagent_output_is_one_file_per_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session = _FakeSession(tmp_path)

    first = sa._write_subagent_output(session, "child-1", "first turn")
    again = sa._write_subagent_output(session, "child-1", "second turn")
    other = sa._write_subagent_output(session, "child-2", "first turn")

    assert first == again, "one file per sub-agent session"
    assert (tmp_path / Path(again)).read_text(encoding="utf-8") == "second turn"
    assert other == ".kimix_cache/temp_child-2.md"
    assert (tmp_path / Path(other)).read_text(encoding="utf-8") == "first turn"


def test_output_file_name_flattens_path_hostile_session_ids(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session = _FakeSession(tmp_path)

    saved = sa._write_subagent_output(session, "../evil/../id:with spaces", "text")

    assert saved == ".kimix_cache/temp_.._evil_.._id_with_spaces.md"
    assert (tmp_path / ".kimix_cache").is_dir()
    assert (tmp_path / Path(saved)).parent == tmp_path / ".kimix_cache"
    # Degenerate ids still yield a usable file name.
    assert sa._output_file_name("") == "temp_unknown.md"
    assert sa._output_file_name("..") == "temp_unknown.md"


def test_write_subagent_output_falls_back_to_the_shared_temp_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    saved = sa._write_subagent_output(_FakeSession(blocker), "child-1", "rescued text")

    assert saved.startswith(".kimix_cache/tmp_")
    assert saved.endswith(".md")
    assert (tmp_path / Path(saved)).read_text(encoding="utf-8") == "rescued text"


def test_write_subagent_output_returns_empty_when_no_write_succeeds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    def _boom(*args, **kwargs):
        raise OSError("no temp folder either")

    monkeypatch.setattr(sa, "_create_script_file", _boom)

    assert sa._write_subagent_output(_FakeSession(blocker), "child-1", "text") == ""


def test_display_output_path_falls_back_to_absolute_outside_the_cwd(tmp_path, monkeypatch):
    other = tmp_path / "cwd"
    other.mkdir()
    monkeypatch.chdir(other)
    target = tmp_path / "elsewhere" / "temp_child-1.md"

    shown = sa._display_output_path(target)

    assert shown.endswith("temp_child-1.md")
    assert "\\" not in shown
    assert Path(shown).is_absolute()


# --------------------------------------------------------------------------- #
# Result message
# --------------------------------------------------------------------------- #


def test_output_message_returns_path_when_saved():
    assert sa._output_message("child-1", ".kimix_cache/temp_child-1.md") == (
        "Output saved to .kimix_cache/temp_child-1.md\nSession ID: child-1"
    )


def test_output_message_never_contains_the_result_text():
    message = sa._output_message("child-1", "")

    assert message == "Output could not be saved to a file\nSession ID: child-1"
    assert "(no text output)" not in message


def test_output_message_inlines_short_report_and_previews_long_report():
    saved = ".kimix_cache/temp_child-1.md"
    short = sa._output_message("child-1", saved, "short report")
    assert short.startswith("short report")
    assert "Session ID: child-1" in short
    assert f"Output saved to: {saved}" in short
    assert "---" in short

    long_report = "REPORT_HEAD-" + ("abcdefghij" * 2000) + "-REPORT_TAIL"
    message = sa._output_message("child-1", saved, long_report)
    assert "REPORT_HEAD-" in message
    assert "-REPORT_TAIL" in message
    assert "chars /" in message and "lines omitted" in message
    assert saved in message
    assert "Session ID: child-1" in message
    assert len(message) < 4500
    assert f"report preview: {len(long_report)} chars" in message


# --------------------------------------------------------------------------- #
# Agent._execute
# --------------------------------------------------------------------------- #


async def test_execute_writes_result_and_returns_the_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _patch_utils(monkeypatch, text="final answer")
    tool = Agent(_FakeSession(tmp_path))

    result = await tool._execute(
        _prepared(
            _FakeSession(tmp_path, "child-1"),
            SubAgentParams(name="agent-179", prompt="do it"),
            "do it",
        )
    )

    assert not result.is_error
    saved = result.extras["output_file"]
    assert saved == ".kimix_cache/temp_child-1.md"
    assert result.output.startswith("final answer")
    assert "Session ID: child-1" in result.output
    assert f"Output saved to: {saved}" in result.output
    assert (tmp_path / Path(saved)).read_text(encoding="utf-8") == "final answer"


async def test_execute_writes_partial_result_and_reports_the_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    closed = _patch_utils(monkeypatch, error="boom")
    tool = Agent(_FakeSession(tmp_path))
    child = _FakeSession(tmp_path, "child-1")

    result = await tool._execute(
        _prepared(child, SubAgentParams(name="agent-199", prompt="do it"), "do it")
    )

    assert result.is_error
    assert result.message.startswith("boom")
    saved = result.extras["output_file"]
    assert result.output.startswith("(no text output)")
    assert "Session ID: child-1" in result.output
    assert f"Output saved to: {saved}" in result.output
    assert (tmp_path / Path(saved)).read_text(encoding="utf-8") == "(no text output)"
    assert closed == [child]


async def test_execute_never_returns_the_text_when_the_primary_save_fails(
    tmp_path, monkeypatch
):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    _patch_utils(monkeypatch, text="final answer")
    tool = Agent(_FakeSession(blocker))

    result = await tool._execute(
        _prepared(
            _FakeSession(tmp_path, "child-1"),
            SubAgentParams(name="agent-222", prompt="do it"),
            "do it",
        )
    )

    saved = result.extras["output_file"]
    assert saved.startswith(".kimix_cache/tmp_"), "temp-folder fallback"
    assert result.output.startswith("final answer")
    assert "Session ID: child-1" in result.output
    assert f"Output saved to: {saved}" in result.output
    assert (tmp_path / Path(saved)).read_text(encoding="utf-8") == "final answer"


async def test_execute_reports_a_failed_save_without_echoing_the_text(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    _patch_utils(monkeypatch, text="final answer")
    tool = Agent(_FakeSession(blocker))

    def _boom(*args, **kwargs):
        raise OSError("no temp folder either")

    monkeypatch.setattr(sa, "_create_script_file", _boom)

    result = await tool._execute(
        _prepared(
            _FakeSession(tmp_path, "child-1"),
            SubAgentParams(name="agent-249", prompt="do it"),
            "do it",
        )
    )

    assert result.output.startswith("final answer")
    assert "Session ID: child-1" in result.output
    assert "Output saved to" not in result.output
    assert "output_file" not in result.extras


async def test_execute_prints_thinking_live_while_merged_wire_buffers_reasoning(
    tmp_path, monkeypatch
):
    """End-to-end through real ``prompt_async``: ``ReasoningBegin`` opens ``thinking...``.

    The subagent keeps ``merge_wire_messages=True`` for ``output_function``, so
    its ``ThinkPart`` chunks stay buffered until the block ends. The soul's
    unmerged ``ReasoningBegin`` must still make the CLI print ``thinking...``
    while the child is actively reasoning, not after it finishes.
    """
    import asyncio

    import kimix.base as base
    import kimix.ui.printing as printing_mod
    import kimix.ui.stream as stream_mod
    import kimix.utils as utils
    import kimix.utils.prompting as prompt_mod
    from kimi_cli.utils.aioqueue import QueueShutDown
    from kimi_cli.wire import Wire
    from kimi_cli.wire.types import ReasoningBegin, StepBegin
    from kosong.message import TextPart, ThinkPart

    monkeypatch.chdir(tmp_path)
    chunks: list[str] = []

    def print_func(*values: object, sep: str = " ", end: str = "\n", **_kwargs):
        chunks.append(sep.join(str(value) for value in values) + end)

    new_stream = base.PrintStream(print_func=print_func)
    monkeypatch.setattr(base, "_stream", new_stream)
    monkeypatch.setattr(stream_mod, "_stream", new_stream)
    monkeypatch.setattr(stream_mod._text_buffer_tls, "buf", None)
    monkeypatch.setattr(base, "_quiet", False)
    monkeypatch.setattr(base, "_colorful_print", True)
    monkeypatch.setattr(prompt_mod, "_print_usage", lambda *a, **kw: None)
    monkeypatch.setattr(prompt_mod, "_THINKING_DOT_INTERVAL", 0.02)

    wire = Wire()
    # Subscribe before the soul publishes, mirroring ``KimiCLI.run``'s wire Future.
    ui = wire.ui_side(merge=True)

    class _ChildSession(_FakeSession):
        _cancel_event = None
        _tmp_data: dict = {}
        status = None

        async def prompt(self, _prompt_str, *, merge_wire_messages: bool = False):
            assert merge_wire_messages is True
            try:
                while True:
                    yield await ui.receive()
            except QueueShutDown:
                return

        def cancel(self):
            pass

    async def fake_close_session(session):
        return None

    monkeypatch.setattr(utils, "close_session_async", fake_close_session)
    parent = _FakeSession(tmp_path)
    parent.custom_config["show_thinking_stream"] = False
    tool = Agent(parent)
    child = _ChildSession(tmp_path, "child-1")

    wire.soul_side.send(StepBegin(n=1))
    wire.soul_side.send(ReasoningBegin())
    wire.soul_side.send(ThinkPart(think="pondering the task"))

    task = asyncio.create_task(
        tool._execute(_prepared(child, SubAgentParams(name="agent-330", prompt="do it"), "do it"))
    )
    try:
        await asyncio.sleep(0.08)
        mid_stream = printing_mod._strip_ansi("".join(chunks))
        assert "thinking...." in mid_stream
        assert " tps" not in mid_stream
        assert not task.done()
    finally:
        wire.soul_side.send(TextPart(text="final answer"))
        wire.shutdown()
        result = await asyncio.wait_for(task, timeout=5)
        await asyncio.sleep(0.05)

    assert not result.is_error
    assert (tmp_path / Path(result.extras["output_file"])).read_text(encoding="utf-8") == (
        "final answer"
    )
    plain = printing_mod._strip_ansi("".join(chunks))
    assert " tps\n" in plain
