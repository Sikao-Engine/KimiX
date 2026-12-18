"""Tests for the ``ask`` tool and its session-local bridges.

``ask`` is enabled only by a bridge injected into ``Session.custom_data`` before
the toolset is built: ``kimix.utils.supervisor`` injects a
``SupervisorAskBridge`` for its Student (a single worker thread serializes the
review-stage compaction and questions on the supervisor session), while the
``subagent`` tool injects a ``MainAgentAskBridge`` for sub-agents (or propagates
the parent's supervisor bridge). Sessions without a bridge still never see the
tool at all.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kimi_cli.session import Session
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.ask import (
    BRIDGE_CUSTOM_DATA_KEY,
    Ask,
    AskParams,
    MainAgentAskBridge,
    SupervisorAskBridge,
)


def _repo_root() -> Path:
    """Locate the repository root from this test file."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "src" / "kimix" / "agent_subagent.json").is_file():
            return parent
    raise AssertionError("repository root not found")


def _session(**custom_data: Any) -> SimpleNamespace:
    return SimpleNamespace(custom_data=dict(custom_data))


def _load_tools(session: Any) -> KimiToolset:
    toolset = KimiToolset()
    toolset.load_tools(
        ["kimi_cli.tools.ask:Ask"],
        {Session: session},
    )
    return toolset


def _wait_for(predicate: Any, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class TestVisibility:
    def test_raises_skip_this_tool_without_a_bridge(self):
        with pytest.raises(SkipThisTool):
            Ask(_session())

    def test_loader_hides_the_tool_without_a_bridge(self):
        toolset = _load_tools(_session())
        assert toolset.find("ask") is None

    def test_loader_shows_the_tool_with_a_bridge(self):
        bridge = SupervisorAskBridge(_session())
        try:
            toolset = _load_tools(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))
            tool = toolset.find("ask")
            assert tool is not None
        finally:
            bridge.close()

    def test_schema_has_exactly_one_required_prompt(self):
        bridge = SupervisorAskBridge(_session())
        try:
            tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))
        finally:
            bridge.close()
        schema = tool.base.parameters
        assert schema["required"] == ["prompt"]
        assert list(schema["properties"]) == ["prompt"]
        assert schema["properties"]["prompt"]["description"]

    @pytest.mark.parametrize(
        "manifest_name", ["agent_worker.json", "agent_subagent.json"]
    )
    def test_student_manifests_register_ask(self, manifest_name: str):
        manifest = _repo_root() / "src" / "kimix" / manifest_name
        data = json.loads(manifest.read_text(encoding="utf-8"))
        entries = data["agent"]["tools"]
        assert "kimi_cli.tools.ask:ask" in entries
        disabled = data["agent"].get("disabled_tools", [])
        # Hidden by SkipThisTool, never by a manifest exclusion.
        assert "kimi_cli.tools.ask:ask" not in disabled


class TestPromptCollection:
    def test_returns_exact_question_and_collects_only_text(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import kimix.utils as utils
        from kimix.ui.printing import MessageType

        default_session = SimpleNamespace(name="supervisor")
        bridge = SupervisorAskBridge(default_session)
        tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))
        seen: dict[str, Any] = {}

        def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
            seen["prompt"] = prompt_str
            seen["session"] = session
            seen["kwargs"] = kwargs
            kwargs["output_function"]("Answer part 1. ", MessageType.Text)
            kwargs["output_function"]("private reasoning", MessageType.Thinking)
            kwargs["output_function"]("Answer part 2.", MessageType.Text)
            kwargs["output_function"]("", MessageType.Text)

        monkeypatch.setattr(utils, "prompt", fake_prompt)
        try:
            result = asyncio.run(
                tool(AskParams(prompt="What does the reviewer expect?"))
            )
        finally:
            bridge.close()

        assert not result.is_error
        assert result.output == "Answer part 1. Answer part 2."
        assert seen["prompt"] == "What does the reviewer expect?"
        assert seen["session"] is default_session
        assert seen["kwargs"]["ensure_todo_finished"] is False
        assert seen["kwargs"]["info_print"] is False
        assert seen["kwargs"]["merge_wire_messages"] is True
        assert seen["kwargs"]["format_output"] is True

    @pytest.mark.parametrize("question", ["", "   ", "\n\t "])
    def test_rejects_blank_prompts(
        self, monkeypatch: pytest.MonkeyPatch, question: str
    ):
        import kimix.utils as utils

        bridge = SupervisorAskBridge(_session())
        tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))
        called: list[str] = []
        monkeypatch.setattr(
            utils, "prompt", lambda prompt_str, session, **kwargs: called.append(prompt_str)
        )
        try:
            result = asyncio.run(tool(AskParams(prompt=question)))
        finally:
            bridge.close()

        assert result.is_error
        assert result.message
        assert called == []

    def test_no_text_output_is_reported_explicitly(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import kimix.utils as utils
        from kimix.ui.printing import MessageType

        bridge = SupervisorAskBridge(_session())
        tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))
        monkeypatch.setattr(
            utils,
            "prompt",
            lambda prompt_str, session, **kwargs: kwargs["output_function"](
                "thinking only", MessageType.Thinking
            ),
        )
        try:
            result = asyncio.run(tool(AskParams(prompt="Anything?")))
        finally:
            bridge.close()

        assert not result.is_error
        assert "no text output" in result.output

    def test_prompt_failure_becomes_tool_error_with_partial_text(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import kimix.utils as utils
        from kimix.ui.printing import MessageType

        bridge = SupervisorAskBridge(_session())
        tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))

        def failing_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
            kwargs["output_function"]("partial answer", MessageType.Text)
            raise ConnectionError("supervisor disconnected")

        monkeypatch.setattr(utils, "prompt", failing_prompt)
        try:
            result = asyncio.run(tool(AskParams(prompt="Are you there?")))
        finally:
            bridge.close()

        assert result.is_error
        assert "ConnectionError" in result.message
        assert "supervisor disconnected" in result.message
        assert result.output == "partial answer"

    def test_accepts_common_question_aliases(self, monkeypatch: pytest.MonkeyPatch):
        import kimix.utils as utils
        from kimix.ui.printing import MessageType

        bridge = SupervisorAskBridge(_session())
        tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))
        prompts: list[str] = []
        monkeypatch.setattr(
            utils,
            "prompt",
            lambda prompt_str, session, **kwargs: (
                prompts.append(prompt_str),
                kwargs["output_function"]("ok", MessageType.Text),
            ),
        )
        try:
            for alias in ("question", "query", "request", "instruction", "task"):
                result = asyncio.run(tool.call({alias: f"ask via {alias}"}))
                assert not result.is_error, result.message
        finally:
            bridge.close()
        assert prompts == [
            "ask via question",
            "ask via query",
            "ask via request",
            "ask via instruction",
            "ask via task",
        ]


class TestBridgeSerialization:
    def test_question_waits_behind_compaction_on_one_worker_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import kimix.utils as utils
        import kimix.utils.session as session_utils
        from kimix.ui.printing import MessageType

        log: list[str] = []
        thread_ids: dict[str, int] = {}
        started = threading.Event()
        release = threading.Event()

        def fake_compact(_session: Any) -> None:
            thread_ids["compact"] = threading.get_ident()
            log.append("compact-start")
            started.set()
            assert release.wait(5)
            log.append("compact-end")

        def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
            thread_ids["question"] = threading.get_ident()
            log.append(f"question:{prompt_str}")
            kwargs["output_function"]("answered", MessageType.Text)

        monkeypatch.setattr(session_utils, "compact_context", fake_compact)
        monkeypatch.setattr(utils, "prompt", fake_prompt)

        bridge = SupervisorAskBridge(_session())
        compaction = bridge.submit_compaction()
        tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))
        try:
            assert started.wait(5)

            def run_question() -> Any:
                return asyncio.run(tool(AskParams(prompt="decision?")))

            result_box: dict[str, Any] = {}

            def runner() -> None:
                result_box["result"] = run_question()

            question_thread = threading.Thread(target=runner)
            question_thread.start()
            # The question is queued behind the blocked compaction; it cannot
            # have started yet.
            time.sleep(0.1)
            assert log == ["compact-start"]
            release.set()
            question_thread.join(timeout=5)
            assert not question_thread.is_alive()
            assert result_box["result"].output == "answered"
            compaction.result()
        finally:
            release.set()
            bridge.close()

        assert log == ["compact-start", "compact-end", "question:decision?"]
        assert thread_ids["compact"] == thread_ids["question"]
        assert thread_ids["compact"] != threading.get_ident()

    def test_two_questions_do_not_overlap(self, monkeypatch: pytest.MonkeyPatch):
        import kimix.utils as utils
        from kimix.ui.printing import MessageType

        active = 0
        max_active = 0
        lock = threading.Lock()
        entered = threading.Event()

        def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            entered.set()
            time.sleep(0.05)
            with lock:
                active -= 1
            kwargs["output_function"](f"answer:{prompt_str}", MessageType.Text)

        monkeypatch.setattr(utils, "prompt", fake_prompt)
        bridge = SupervisorAskBridge(_session())
        try:
            first = bridge.submit_question("one")
            second = bridge.submit_question("two")
            assert first.result(timeout=5) == "answer:one"
            assert second.result(timeout=5) == "answer:two"
        finally:
            bridge.close()
        assert max_active == 1

    def test_close_closes_the_worker_process_event_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import kimix.utils.session as session_utils
        from kimix.utils.event_loop import get_process_event_loop

        loops = []

        def fake_compact(_session: Any) -> None:
            loops.append(get_process_event_loop())

        monkeypatch.setattr(session_utils, "compact_context", fake_compact)
        bridge = SupervisorAskBridge(_session())
        bridge.submit_compaction().result(timeout=5)
        bridge.close()

        assert len(loops) == 1
        assert loops[0].is_closed()

    def test_close_drains_accepted_work_and_is_idempotent(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import kimix.utils as utils
        from kimix.ui.printing import MessageType

        finished = threading.Event()

        def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
            time.sleep(0.05)
            finished.set()
            kwargs["output_function"]("late answer", MessageType.Text)

        monkeypatch.setattr(utils, "prompt", fake_prompt)
        bridge = SupervisorAskBridge(_session())
        future = bridge.submit_question("slow")
        bridge.close()
        assert finished.is_set()
        assert future.result(timeout=5) == "late answer"
        # Safe to call again.
        bridge.close()
        with pytest.raises(RuntimeError, match="closed"):
            bridge.submit_question("too late")


class TestCancellation:
    def test_cancelled_ask_drops_a_queued_question(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import kimix.utils as utils
        import kimix.utils.session as session_utils

        started = threading.Event()
        release = threading.Event()
        questions: list[str] = []

        def fake_compact(_session: Any) -> None:
            started.set()
            assert release.wait(5)

        def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
            questions.append(prompt_str)

        monkeypatch.setattr(session_utils, "compact_context", fake_compact)
        monkeypatch.setattr(utils, "prompt", fake_prompt)

        bridge = SupervisorAskBridge(_session())
        compaction = bridge.submit_compaction()
        tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))

        async def cancel_while_queued() -> None:
            task = asyncio.create_task(tool(AskParams(prompt="never delivered")))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        try:
            assert started.wait(5)
            asyncio.run(cancel_while_queued())
        finally:
            release.set()
            compaction.result(timeout=5)
            bridge.close()

        # The queued question was cancelled before it ever ran on the worker.
        assert questions == []

class _FakeSoul:
    """Duck-typed soul double for the main-agent ask bridge."""

    context = object()
    _runtime = object()

    def __init__(self, *, running: bool) -> None:
        self._running = running

    def is_running(self) -> bool:
        return self._running


class TestMainAgentBridge:
    def test_running_parent_answers_as_a_side_question(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import kimi_cli.soul.btw as btw

        soul = _FakeSoul(running=True)
        seen: list[tuple[Any, str]] = []

        async def fake_side_question(parent: Any, question: str):
            seen.append((parent, question))
            return "banana", None

        monkeypatch.setattr(btw, "execute_side_question", fake_side_question)
        bridge = MainAgentAskBridge(_session(), soul)
        tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))
        result = asyncio.run(tool(AskParams(prompt="Which fruit?")))

        assert not result.is_error
        assert result.output == "banana"
        assert seen == [(soul, "Which fruit?")]

    def test_side_question_failure_becomes_a_tool_error(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import kimi_cli.soul.btw as btw

        async def failing_side_question(parent: Any, question: str):
            return None, "parent provider unavailable"

        monkeypatch.setattr(btw, "execute_side_question", failing_side_question)
        bridge = MainAgentAskBridge(_session(), _FakeSoul(running=True))
        tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))
        result = asyncio.run(tool(AskParams(prompt="Are you there?")))

        assert result.is_error
        assert "parent provider unavailable" in result.message

    def test_idle_parent_session_falls_back_to_a_normal_prompt(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import kimix.utils as utils
        from kimix.ui.printing import MessageType

        parent_session = SimpleNamespace(name="parent")
        seen: dict[str, Any] = {}

        def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
            seen["prompt"] = prompt_str
            seen["session"] = session
            kwargs["output_function"]("answer text", MessageType.Text)

        monkeypatch.setattr(utils, "prompt", fake_prompt)
        bridge = MainAgentAskBridge(parent_session, _FakeSoul(running=False))
        tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))
        result = asyncio.run(tool(AskParams(prompt="Question?")))

        assert not result.is_error
        assert result.output == "answer text"
        assert seen == {"prompt": "Question?", "session": parent_session}

    def test_closed_bridge_rejects_new_questions(self):
        bridge = MainAgentAskBridge(_session())
        bridge.close()
        tool = Ask(_session(**{BRIDGE_CUSTOM_DATA_KEY: bridge}))
        result = asyncio.run(tool(AskParams(prompt="too late")))

        assert result.is_error
        assert "closed" in result.message
