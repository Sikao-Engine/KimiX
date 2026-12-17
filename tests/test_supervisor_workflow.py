"""Tests for the resumable supervisor plan/implement/review state machine."""

from __future__ import annotations

import asyncio
import gc
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import kimix.base as base
import kimix.utils as utils
import kimix.utils.session as session_utils
from kimix.ui.printing import MessageType
from kimix.utils import _globals, supervisor
from kimix.utils.system_prompt import SystemPromptType


class _EventLog:
    """Thread-safe ordered event recorder.

    Compaction deliberately runs on the supervisor bridge's worker thread, so
    the ordering asserts in these tests must never touch a bare list from two
    threads.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.events: list[str] = []

    def add(self, event: str) -> None:
        with self._lock:
            self.events.append(event)

    def index(self, event: str) -> int:
        with self._lock:
            return self.events.index(event)

    def count(self, event: str) -> int:
        with self._lock:
            return self.events.count(event)

    def clear(self) -> None:
        with self._lock:
            self.events.clear()


@pytest.fixture
def default_session() -> Any:
    return SimpleNamespace(
        get_custom_config=lambda: {"provider_dict": {"type": "main", "model": "main-model"}}
    )


@pytest.fixture
def worker_session() -> Any:
    return SimpleNamespace(get_custom_config=lambda: {"provider_dict": {"type": "sub"}})


def _install_common_mocks(
    monkeypatch: pytest.MonkeyPatch, default: Any, worker: Any
) -> list[str]:
    monkeypatch.setattr(supervisor, "_default_session", lambda: default)
    monkeypatch.setattr(
        supervisor,
        "_create_implementation_session",
        lambda _default, _state, _work_dir, _bridge: worker,
    )
    destroyed: list[str] = []
    monkeypatch.setattr(
        supervisor,
        "_destroy_implementation_session",
        lambda _session, _work_dir, session_id: destroyed.append(session_id),
    )
    return destroyed


def _write_plan(work_dir: Path, name: str = "task") -> None:
    plan_dir = supervisor.supervisor_workflow_dir(name, work_dir) / "plan"
    plan_dir.mkdir(parents=True, exist_ok=True)
    (plan_dir / "implementation-plan.md").write_text(
        "# Plan\n\n1. Change the code.\n2. Run the tests.\n", encoding="utf-8"
    )


def test_supervisor_runs_all_stages_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any, worker_session: Any
) -> None:
    _install_common_mocks(monkeypatch, default_session, worker_session)
    log = _EventLog()
    compact_started = threading.Event()
    monkeypatch.setattr(
        supervisor,
        "_destroy_implementation_session",
        lambda _session, _work_dir, _session_id: log.add("destroy"),
    )
    prompts: dict[str, str] = {}

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        assert kwargs["ensure_todo_finished"] is False
        if session is worker_session:
            # The compaction was submitted before the implementation step and
            # is really running on another thread by the time it starts.
            assert compact_started.wait(5), "background compaction never started"
            log.add("implement")
            prompts["implement"] = prompt_str
            assert kwargs["info_print"] is False
            assert kwargs["merge_wire_messages"] is True
            kwargs["output_function"]("Changed `app.py`.\n", MessageType.Text)
            kwargs["output_function"]("private reasoning", MessageType.Thinking)
            return
        if "planning specialist" in prompt_str:
            log.add("plan")
            prompts["plan"] = prompt_str
            assert "do not alter source code" in prompt_str
            assert "implement a feature" in prompt_str
            _write_plan(tmp_path)
            return
        log.add("review")
        prompts["review"] = prompt_str

    def fake_compact(_session: Any) -> None:
        compact_started.set()
        log.add("compact")

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(session_utils, "compact_context", fake_compact)

    supervisor.run_supervisor("task", "implement a feature", work_dir=tmp_path)

    assert log.events[0] == "plan"
    assert log.index("plan") < log.index("implement") < log.index("review")
    assert log.index("implement") < log.index("destroy")
    assert log.index("compact") < log.index("review")
    assert "implementation-plan.md" not in prompts["implement"]
    assert str((tmp_path / ".kimix_cache" / "spvs_task" / "plan").resolve()) in prompts["implement"]
    # The generic implementation role and handoff moved into the Student system
    # prompt; the turn prompt keeps only dynamic plan/request material.
    assert "implementation subagent" not in prompts["implement"]
    assert "Completed work and intentional plan deviations" not in prompts["implement"]
    assert "<user_request>\nimplement a feature\n</user_request>" in prompts["implement"]
    review = prompts["review"]
    plan_path = str((tmp_path / ".kimix_cache" / "spvs_task" / "plan").resolve())
    assert "<user_request>\nimplement a feature\n</user_request>" in review
    assert f"<plan_directory>\n{plan_path}\n</plan_directory>" in review
    assert "<implementation_report>\nChanged `app.py`." in review
    assert "## Review instructions" in review
    assert review.index("## Original user request") < review.index("## Plan directory")
    assert review.index("## Plan directory") < review.index("## Worker agent text output")
    assert review.index("## Worker agent text output") < review.index("## Review instructions")
    assert "private reasoning" not in review
    assert all("requested_scope" not in prompt for prompt in prompts.values())
    assert not supervisor.supervisor_workflow_dir("task", tmp_path).exists()


def test_plan_artifact_is_salvaged_after_prompt_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any, worker_session: Any
) -> None:
    _install_common_mocks(monkeypatch, default_session, worker_session)
    first_attempt = True
    log = _EventLog()

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        nonlocal first_attempt
        if session is worker_session:
            log.add("implement")
            kwargs["output_function"]("Implementation complete.", MessageType.Text)
        elif "planning specialist" in prompt_str:
            log.add("plan")
            _write_plan(tmp_path, "recover")
            if first_attempt:
                first_attempt = False
                raise ConnectionError("planner disconnected after writing")
        else:
            log.add("review")

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(
        session_utils, "compact_context", lambda _session: log.add("compact")
    )
    directory = supervisor.supervisor_workflow_dir("recover", tmp_path)

    with pytest.raises(ConnectionError, match="planner disconnected"):
        supervisor.run_supervisor("recover", "build the feature", work_dir=tmp_path)

    state = supervisor.SupervisorState.load(directory, expected_name="recover")
    assert state.stage == "plan"
    assert state.plan_attempts == 1
    assert "planner disconnected" in (state.last_error or "")
    assert directory.exists()
    # A failed planning attempt never starts the implementation-stage compaction.
    assert "compact" not in log.events

    log.clear()
    supervisor.run_supervisor("recover", work_dir=tmp_path)

    # The durable plan is sufficient; a second planner turn is unnecessary.
    assert "plan" not in log.events
    assert log.count("review") == 1
    assert log.index("implement") < log.index("review")
    assert log.index("compact") < log.index("review")
    assert not directory.exists()


def test_implementation_failure_preserves_partial_report_and_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any, worker_session: Any
) -> None:
    destroyed = _install_common_mocks(monkeypatch, default_session, worker_session)
    fail_implementation = True
    implementation_prompts: list[str] = []
    review_prompts: list[str] = []
    compactions: list[Any] = []

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        nonlocal fail_implementation
        if session is worker_session:
            implementation_prompts.append(prompt_str)
            kwargs["output_function"]("Partial implementation report.", MessageType.Text)
            if fail_implementation:
                fail_implementation = False
                raise TimeoutError("worker timed out")
            kwargs["output_function"]("\nFinal implementation report.", MessageType.Text)
        elif "planning specialist" in prompt_str:
            _write_plan(tmp_path, "worker")
        else:
            review_prompts.append(prompt_str)

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(session_utils, "compact_context", lambda s: compactions.append(s))
    directory = supervisor.supervisor_workflow_dir("worker", tmp_path)

    with pytest.raises(TimeoutError, match="worker timed out"):
        supervisor.run_supervisor("worker", "implement safely", work_dir=tmp_path)

    state = supervisor.SupervisorState.load(directory, expected_name="worker")
    assert state.stage == "implement"
    assert state.implementation_attempts == 1
    assert destroyed == ["spvs_worker_implementation"]
    # The background compaction overlapped the failed attempt and finished
    # successfully, so the workflow records it and a retry need not compact.
    assert compactions == [default_session]
    assert state.review_compacted is True
    assert "Partial implementation report." in (directory / "implementation.md").read_text(
        encoding="utf-8"
    )

    supervisor.run_supervisor("worker", work_dir=tmp_path)

    assert len(implementation_prompts) == 2
    assert "previous implementation attempt" in implementation_prompts[1]
    assert len(review_prompts) == 1
    assert "Partial implementation report." in review_prompts[0]
    assert "Final implementation report." in review_prompts[0]
    # No second compaction: the first attempt's background compaction counted.
    assert compactions == [default_session]
    assert destroyed == ["spvs_worker_implementation", "spvs_worker_implementation"]
    assert not directory.exists()


def test_review_retry_skips_completed_compaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any, worker_session: Any
) -> None:
    _install_common_mocks(monkeypatch, default_session, worker_session)
    fail_review = True
    review_prompts: list[str] = []
    log = _EventLog()

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        nonlocal fail_review
        if session is worker_session:
            log.add("implement")
            kwargs["output_function"]("Claims tests passed.", MessageType.Text)
        elif "planning specialist" in prompt_str:
            log.add("plan")
            _write_plan(tmp_path, "review")
        else:
            log.add("review")
            review_prompts.append(prompt_str)
            if fail_review:
                fail_review = False
                raise ConnectionError("review provider unavailable")

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(
        session_utils, "compact_context", lambda _session: log.add("compact")
    )
    directory = supervisor.supervisor_workflow_dir("review", tmp_path)

    with pytest.raises(ConnectionError, match="review provider unavailable"):
        supervisor.run_supervisor("review", "fix the defect", work_dir=tmp_path)

    state = supervisor.SupervisorState.load(directory, expected_name="review")
    assert state.stage == "review"
    assert state.review_compacted is True
    assert state.review_attempts == 1
    assert log.events[0] == "plan"
    assert log.index("implement") < log.index("review")
    assert log.index("compact") < log.index("review")

    log.clear()
    supervisor.run_supervisor("review", work_dir=tmp_path)

    # The retry goes straight to review: no second implementation, no second
    # compaction.
    assert log.events == ["review"]
    assert len(review_prompts) == 2
    assert "previous review attempt" in review_prompts[1]
    assert "Claims tests passed." in review_prompts[1]
    assert not directory.exists()


def test_plan_requires_nonempty_utf8_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any
) -> None:
    monkeypatch.setattr(supervisor, "_default_session", lambda: default_session)

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        plan_dir = supervisor.supervisor_workflow_dir("empty", tmp_path) / "plan"
        (plan_dir / "empty.md").write_text("  \n", encoding="utf-8")
        (plan_dir / "binary.dat").write_bytes(b"abc\x00def")

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    directory = supervisor.supervisor_workflow_dir("empty", tmp_path)

    with pytest.raises(supervisor.SupervisorWorkflowError, match="without a non-empty UTF-8 text plan"):
        supervisor.run_supervisor("empty", "plan this", work_dir=tmp_path)

    assert supervisor.SupervisorState.load(directory, expected_name="empty").stage == "plan"


def test_new_workflow_does_not_clobber_unrelated_directory(tmp_path: Path) -> None:
    directory = supervisor.supervisor_workflow_dir("occupied", tmp_path)
    directory.mkdir(parents=True)
    marker = directory / "keep.txt"
    marker.write_text("do not delete", encoding="utf-8")

    with pytest.raises(supervisor.SupervisorWorkflowError, match="exists but has no valid"):
        supervisor.run_supervisor("occupied", "task", work_dir=tmp_path)

    assert marker.read_text(encoding="utf-8") == "do not delete"


@pytest.mark.parametrize("name", ["", "../escape", "a/b", "a\\b", " leading", "a" * 65])
def test_supervisor_rejects_unsafe_names(name: str) -> None:
    with pytest.raises(ValueError):
        supervisor.validate_supervisor_name(name)


def test_implementation_session_uses_the_worker_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any
) -> None:
    captured: dict[str, Any] = {}
    child_config: dict[str, Any] = {}
    child = SimpleNamespace(get_custom_config=lambda: child_config)
    sub_provider = {"type": "sub", "model": "sub-model"}
    bridge = object()

    def fake_create_session(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return child

    monkeypatch.setattr(utils, "create_session", fake_create_session)
    monkeypatch.setattr(base, "get_default_sub_provider", lambda role: sub_provider)
    monkeypatch.setattr("kimix.utils.config.sub_provider_differs", lambda role, main: True)
    state = supervisor.SupervisorState(name="config", requirement="task")

    result = supervisor._create_implementation_session(default_session, state, tmp_path, bridge)

    assert result is child
    assert captured["session_id"] == "spvs_config_implementation"
    assert captured["agent_file"] == base._default_agent_file_dir / "agent_worker.json"
    # The second step is a supervised Student on the full worker toolset, not a
    # generic sub-agent (so it has todo_list and subagent).
    assert captured["agent_type"] is SystemPromptType.Student
    assert captured["provider_dict"] is sub_provider
    assert captured["resume"] is True
    assert captured["anonymous"] is False
    assert captured["weaker_provider"] is True
    # The bridge must exist while the toolset is built, otherwise `ask` is
    # skipped for this session forever.
    assert captured["custom_data"] == {"supervisor_ask_bridge": bridge}
    # `is_sub_agent` is the recursion guard that blocks the `subagent` tool;
    # the Student must not carry it (and a resumed session is repaired).
    assert child_config["is_sub_agent"] is False


def test_destroy_implementation_session_untracks_closes_deletes_and_releases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(session_utils, "_session_close_hooks", [])
    events: list[str] = []

    class Storage:
        def delete_sync(self) -> None:
            events.append("delete")

    class Worker:
        def __init__(self) -> None:
            self._closed = False
            self._cli = SimpleNamespace(session=Storage())

        async def close(self) -> None:
            events.append("close")
            self._closed = True

    worker = Worker()
    worker_directory = tmp_path / ".kimix_cache" / "spvs_release_implementation"
    worker_directory.mkdir(parents=True)
    (worker_directory / "context.jsonl").write_text("scratch", encoding="utf-8")
    _globals._live_sessions.append(worker)
    reference = weakref.ref(worker)

    supervisor._destroy_implementation_session(
        worker, tmp_path, "spvs_release_implementation"
    )

    assert events == ["close", "delete"]
    assert worker._closed is True
    assert worker not in _globals._live_sessions
    assert not worker_directory.exists()

    del worker
    gc.collect()
    assert reference() is None


def test_implementation_session_creation_failure_destroys_partially_configured_worker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any
) -> None:
    class BrokenWorker:
        def get_custom_config(self) -> dict[str, Any]:
            raise RuntimeError("child config unavailable")

    worker = BrokenWorker()
    destroyed: list[tuple[Any, str]] = []
    monkeypatch.setattr(utils, "create_session", lambda **_kwargs: worker)
    monkeypatch.setattr(base, "get_default_sub_provider", lambda _role: None)
    monkeypatch.setattr("kimix.utils.config.sub_provider_differs", lambda role, main: False)
    monkeypatch.setattr(
        supervisor,
        "_destroy_implementation_session",
        lambda session, _work_dir, session_id: destroyed.append((session, session_id)),
    )
    state = supervisor.SupervisorState(name="broken", requirement="task")

    with pytest.raises(RuntimeError, match="child config unavailable"):
        supervisor._create_implementation_session(default_session, state, tmp_path)

    assert destroyed == [(worker, "spvs_broken_implementation")]


def _session_with_usage(usage: float | None) -> Any:
    """Main-session double reporting a fixed context-usage ratio."""
    return SimpleNamespace(
        get_custom_config=lambda: {"provider_dict": {"type": "main"}},
        status=SimpleNamespace(context_usage=usage),
    )


def test_three_steps_use_main_session_for_planning_and_review_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any, worker_session: Any
) -> None:
    _install_common_mocks(monkeypatch, default_session, worker_session)
    sessions: list[tuple[str, Any]] = []

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        if session is worker_session:
            sessions.append(("implement", session))
            kwargs["output_function"]("Done.", MessageType.Text)
        elif "planning specialist" in prompt_str:
            sessions.append(("plan", session))
            _write_plan(tmp_path, "three-steps")
        else:
            sessions.append(("review", session))

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(session_utils, "compact_context", lambda _session: None)

    supervisor.run_supervisor("three-steps", "implement the request", work_dir=tmp_path)

    assert [stage for stage, _session in sessions] == ["plan", "implement", "review"]
    # The first and third step share the user's main session; only the second
    # step gets the workflow-owned worker.
    assert sessions[0][1] is default_session
    assert sessions[2][1] is default_session
    assert sessions[1][1] is worker_session
    assert not supervisor.supervisor_workflow_dir("three-steps", tmp_path).exists()


def test_failed_workflow_removes_worker_session_but_keeps_resume_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any, worker_session: Any
) -> None:
    _install_common_mocks(monkeypatch, default_session, worker_session)
    # Simulate a lost live session (nothing can be closed or deleted through the
    # SDK object): the workflow itself must still remove the worker's session.
    monkeypatch.setattr(supervisor, "_destroy_implementation_session", lambda *_args: None)
    worker_dir = tmp_path / ".kimix_cache" / "spvs_failing_implementation"
    worker_dir.mkdir(parents=True)
    (worker_dir / "context.jsonl").write_text("scratch", encoding="utf-8")

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        if session is worker_session:
            raise TimeoutError("worker timed out")
        _write_plan(tmp_path, "failing")

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(session_utils, "compact_context", lambda _session: None)
    directory = supervisor.supervisor_workflow_dir("failing", tmp_path)

    with pytest.raises(TimeoutError, match="worker timed out"):
        supervisor.run_supervisor("failing", "implement the request", work_dir=tmp_path)

    assert not worker_dir.exists()
    state = supervisor.SupervisorState.load(directory, expected_name="failing")
    assert state.stage == "implement"
    assert state.implementation_session_id == "spvs_failing_implementation"
    assert directory.exists()


def test_worker_creation_failure_removes_partial_session_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any
) -> None:
    worker_dir = tmp_path / ".kimix_cache" / "spvs_partial_implementation"

    def failing_create_session(**_kwargs: Any) -> Any:
        worker_dir.mkdir(parents=True)
        (worker_dir / "context.jsonl").write_text("scratch", encoding="utf-8")
        raise ConnectionError("provider unavailable")

    monkeypatch.setattr(utils, "create_session", failing_create_session)
    monkeypatch.setattr(base, "get_default_sub_provider", lambda _role: None)
    monkeypatch.setattr("kimix.utils.config.sub_provider_differs", lambda *_args: False)
    state = supervisor.SupervisorState(name="partial", requirement="task")

    with pytest.raises(ConnectionError, match="provider unavailable"):
        supervisor._create_implementation_session(default_session, state, tmp_path)

    assert not worker_dir.exists()
    assert state.implementation_session_id == "spvs_partial_implementation"


@pytest.mark.parametrize(
    ("usage", "compacted"),
    [(0.0, False), (0.049, False), (0.05, True), (0.75, True)],
)
def test_review_compaction_depends_on_main_session_usage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    worker_session: Any,
    usage: float,
    compacted: bool,
) -> None:
    main_session = _session_with_usage(usage)
    _install_common_mocks(monkeypatch, main_session, worker_session)
    log = _EventLog()

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        if session is worker_session:
            log.add("implement")
            kwargs["output_function"]("Done.", MessageType.Text)
        elif "planning specialist" in prompt_str:
            log.add("plan")
            _write_plan(tmp_path, "usage")
        else:
            log.add("review")

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(
        session_utils, "compact_context", lambda _session: log.add("compact")
    )

    supervisor.run_supervisor("usage", "implement the request", work_dir=tmp_path)

    assert log.events[0] == "plan"
    assert log.index("implement") < log.index("review")
    if compacted:
        assert log.index("compact") < log.index("review")
    else:
        assert "compact" not in log.events


@pytest.mark.parametrize(
    ("session", "expected"),
    [
        (SimpleNamespace(), True),
        (SimpleNamespace(status=None), True),
        (_session_with_usage(None), True),
        (_session_with_usage(-1.0), True),
        (_session_with_usage(0.0), False),
        (_session_with_usage(0.0499), False),
        (_session_with_usage(0.05), True),
    ],
)
def test_review_compaction_policy_treats_unknown_usage_as_compaction(
    session: Any, expected: bool
) -> None:
    assert supervisor._review_needs_compaction(session) is expected


def test_review_retry_compacts_once_usage_rises_above_threshold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, worker_session: Any
) -> None:
    main_session = _session_with_usage(0.01)
    _install_common_mocks(monkeypatch, main_session, worker_session)
    events: list[str] = []
    fail_review = True

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        nonlocal fail_review
        if session is worker_session:
            events.append("implement")
            kwargs["output_function"]("Done.", MessageType.Text)
        elif "planning specialist" in prompt_str:
            events.append("plan")
            _write_plan(tmp_path, "grow")
        else:
            events.append("review")
            if fail_review:
                fail_review = False
                raise ConnectionError("review provider unavailable")

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(
        session_utils, "compact_context", lambda _session: events.append("compact")
    )
    directory = supervisor.supervisor_workflow_dir("grow", tmp_path)

    with pytest.raises(ConnectionError, match="review provider unavailable"):
        supervisor.run_supervisor("grow", "implement the request", work_dir=tmp_path)

    state = supervisor.SupervisorState.load(directory, expected_name="grow")
    assert state.stage == "review"
    # A skipped compaction is not recorded as done, so a later resume may still
    # compact once the main session has grown.
    assert state.review_compacted is False
    assert events == ["plan", "implement", "review"]

    main_session.status.context_usage = 0.4
    events.clear()
    supervisor.run_supervisor("grow", work_dir=tmp_path)

    assert events == ["compact", "review"]
    assert not directory.exists()


def test_worker_directory_removal_ignores_an_empty_session_id(tmp_path: Path) -> None:
    cache = tmp_path / ".kimix_cache"
    cache.mkdir()
    (cache / "keep.json").write_text("{}", encoding="utf-8")

    supervisor._remove_worker_directory(tmp_path, "")

    assert (cache / "keep.json").exists()
# ---------------------------------------------------------------------------
# Background compaction: overlap, failure, and cleanup
# ---------------------------------------------------------------------------


def test_background_compaction_overlaps_implementation_on_a_worker_thread(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any, worker_session: Any
) -> None:
    """The review compaction runs concurrently with the implementation step.

    The implementation turn blocks until the compaction has really started on
    another thread, then keeps it blocked until its own turn is underway. The
    exact event order is enforced with two events, not by timing luck.
    """
    _install_common_mocks(monkeypatch, default_session, worker_session)
    log = _EventLog()
    compact_started = threading.Event()
    release_compaction = threading.Event()
    compact_threads: list[int] = []
    implement_threads: list[int] = []

    def fake_compact(_session: Any) -> None:
        compact_threads.append(threading.get_ident())
        log.add("compact-start")
        compact_started.set()
        assert release_compaction.wait(5), "implementation never released compaction"
        log.add("compact-end")

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        if session is worker_session:
            implement_threads.append(threading.get_ident())
            assert compact_started.wait(5), "compaction did not start before implementation"
            log.add("implement")
            # Still blocked: both steps really overlap.
            assert not release_compaction.is_set()
            release_compaction.set()
            kwargs["output_function"]("Done.", MessageType.Text)
        elif "planning specialist" in prompt_str:
            log.add("plan")
            _write_plan(tmp_path, "overlap")
        else:
            assert release_compaction.is_set(), "review started before compaction finished"
            log.add("review")

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(session_utils, "compact_context", fake_compact)

    supervisor.run_supervisor("overlap", "implement the request", work_dir=tmp_path)

    assert compact_threads and compact_threads[0] != threading.get_ident()
    assert implement_threads == [threading.get_ident()]
    assert log.events == ["plan", "compact-start", "implement", "compact-end", "review"]


def test_background_compaction_failure_blocks_review_and_resumes_in_foreground(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any, worker_session: Any
) -> None:
    _install_common_mocks(monkeypatch, default_session, worker_session)
    log = _EventLog()
    fail_compaction = True
    review_prompts: list[str] = []

    def fake_compact(_session: Any) -> None:
        log.add("compact")
        if fail_compaction:
            raise ConnectionError("compaction provider unavailable")

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        if session is worker_session:
            log.add("implement")
            kwargs["output_function"]("Done.", MessageType.Text)
        elif "planning specialist" in prompt_str:
            log.add("plan")
            _write_plan(tmp_path, "compact-fail")
        else:
            log.add("review")
            review_prompts.append(prompt_str)

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(session_utils, "compact_context", fake_compact)
    directory = supervisor.supervisor_workflow_dir("compact-fail", tmp_path)

    with pytest.raises(ConnectionError, match="compaction provider unavailable"):
        supervisor.run_supervisor("compact-fail", "implement the request", work_dir=tmp_path)

    state = supervisor.SupervisorState.load(directory, expected_name="compact-fail")
    # The implementation finished, so the durable stage advanced; review must
    # not run until compaction has succeeded.
    assert state.stage == "review"
    assert state.review_compacted is False
    assert "implement" in log.events
    assert "review" not in log.events

    fail_compaction = False
    log.clear()
    supervisor.run_supervisor("compact-fail", work_dir=tmp_path)

    assert log.events == ["compact", "review"]
    assert len(review_prompts) == 1
    assert not directory.exists()


def test_implementation_failure_drains_compaction_and_preserves_primary_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any, worker_session: Any
) -> None:
    _install_common_mocks(monkeypatch, default_session, worker_session)
    log = _EventLog()
    compact_started = threading.Event()
    release_compaction = threading.Event()
    compact_threads: list[int] = []

    def fake_compact(_session: Any) -> None:
        compact_threads.append(threading.get_ident())
        log.add("compact-start")
        compact_started.set()
        assert release_compaction.wait(5)
        log.add("compact-end")
        raise RuntimeError("compaction exploded")

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        if session is worker_session:
            assert compact_started.wait(5)
            log.add("implement")
            release_compaction.set()
            raise TimeoutError("worker timed out")
        elif "planning specialist" in prompt_str:
            log.add("plan")
            _write_plan(tmp_path, "drain")
        else:
            log.add("review")

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(session_utils, "compact_context", fake_compact)
    directory = supervisor.supervisor_workflow_dir("drain", tmp_path)

    with pytest.raises(TimeoutError, match="worker timed out"):
        supervisor.run_supervisor("drain", "implement the request", work_dir=tmp_path)

    # The background operation was drained before the workflow returned and the
    # implementation error stayed primary (no review, no orphaned promise).
    assert log.events == ["plan", "compact-start", "implement", "compact-end"]
    assert compact_threads and compact_threads[0] != threading.get_ident()
    state = supervisor.SupervisorState.load(directory, expected_name="drain")
    assert state.stage == "implement"
    assert state.review_compacted is False
    assert "worker timed out" in (state.last_error or "")
    assert directory.exists()


def test_student_ask_tool_reaches_the_supervisor_while_compaction_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any, worker_session: Any
) -> None:
    """A Student `ask` call is queued behind compaction and returns its text."""
    from kimi_cli.tools.ask import Ask, AskParams

    _install_common_mocks(monkeypatch, default_session, worker_session)
    log = _EventLog()
    compact_started = threading.Event()
    release_compaction = threading.Event()
    thread_ids: dict[str, int] = {}
    answers: list[str] = []
    question = "Which module owns the workflow state machine?"
    bridge_holder: dict[str, Any] = {}

    def capture_create(_default: Any, _state: Any, _work_dir: Any, bridge: Any) -> Any:
        bridge_holder["bridge"] = bridge
        return worker_session

    monkeypatch.setattr(supervisor, "_create_implementation_session", capture_create)

    def fake_compact(_session: Any) -> None:
        thread_ids["compact"] = threading.get_ident()
        log.add("compact-start")
        compact_started.set()
        assert release_compaction.wait(5)
        log.add("compact-end")

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        if session is worker_session:
            assert compact_started.wait(5)
            log.add("implement")
            assert not release_compaction.is_set()
            bridge = bridge_holder["bridge"]
            tool = Ask(
                SimpleNamespace(custom_data={"supervisor_ask_bridge": bridge})
            )

            def release_when_queued() -> None:
                """Release compaction once the question is really queued."""
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if len(bridge._futures) >= 2:  # compaction + question
                        release_compaction.set()
                        return
                    time.sleep(0.01)
                release_compaction.set()

            watcher = threading.Thread(target=release_when_queued, daemon=True)
            watcher.start()
            result = asyncio.run(
                asyncio.wait_for(tool(AskParams(prompt=question)), timeout=10)
            )
            watcher.join(timeout=5)
            assert not result.is_error
            answers.append(result.output)
            kwargs["output_function"]("Done.", MessageType.Text)
        elif "planning specialist" in prompt_str:
            log.add("plan")
            _write_plan(tmp_path, "ask")
        elif prompt_str == question:
            thread_ids["answer"] = threading.get_ident()
            log.add("answer")
            assert session is default_session
            assert kwargs["ensure_todo_finished"] is False
            assert kwargs["info_print"] is False
            assert kwargs["merge_wire_messages"] is True
            kwargs["output_function"]("`kimix/utils/supervisor.py`", MessageType.Text)
            kwargs["output_function"]("hidden reasoning", MessageType.Thinking)
        else:
            assert answers == ["`kimix/utils/supervisor.py`"]
            log.add("review")

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    monkeypatch.setattr(session_utils, "compact_context", fake_compact)
    directory = supervisor.supervisor_workflow_dir("ask", tmp_path)

    supervisor.run_supervisor("ask", "implement the request", work_dir=tmp_path)

    # The question waited behind the blocked compaction on the same single
    # worker thread, and only the assistant text (never reasoning) came back.
    assert answers == ["`kimix/utils/supervisor.py`"]
    assert thread_ids["compact"] == thread_ids["answer"] != threading.get_ident()
    assert log.events == [
        "plan",
        "compact-start",
        "implement",
        "compact-end",
        "answer",
        "review",
    ]
    assert not directory.exists()


def test_real_student_session_exposes_ask_only_with_a_bridge(tmp_path: Path) -> None:
    """End-to-end visibility: the real loader, the real manifest, the real gate.

    Two throw-away sessions are created from the Student's ``agent_worker.json``
    manifest with an offline provider; only the one whose creation-time
    ``custom_data`` carries the workflow bridge gets the ``ask`` tool, while
    both expose the worker tools.
    """
    from kaos.path import KaosPath
    from kimi_cli.tools.ask import SupervisorAskBridge

    provider = {
        "model": "test-model",
        "max_context_size": 131072,
        "capabilities": [],
        "url": "http://127.0.0.1",
        "type": "openai_legacy",
        "api_key": "test-key",
    }

    def _create(session_id: str, bridge: Any) -> Any:
        return utils.create_session(
            session_id=session_id,
            work_dir=KaosPath(str(tmp_path)),
            agent_file=base._default_agent_file_dir / "agent_worker.json",
            agent_type=SystemPromptType.Student,
            provider_dict=dict(provider),
            resume=False,
            custom_data={"supervisor_ask_bridge": bridge},
        )

    plain = _create("spvs_visibility_plain", None)
    try:
        toolset = plain._cli.soul.agent.toolset
        assert toolset.find("ask") is None
        assert toolset.find("todo_list") is not None
        assert toolset.find("subagent") is not None
    finally:
        utils.close_session(plain)

    bridge = SupervisorAskBridge(SimpleNamespace(name="supervisor"))
    session = _create("spvs_visibility_bridge", bridge)
    try:
        toolset = session._cli.soul.agent.toolset
        assert toolset.find("ask") is not None
        assert toolset.find("todo_list") is not None
        assert toolset.find("subagent") is not None
    finally:
        utils.close_session(session)
        bridge.close()



def test_implementation_forwards_main_session_reasoning_display(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, default_session: Any, worker_session: Any
) -> None:
    """The implementation Student prints on the supervisor's console.

    It must therefore follow the main session's ``show_thinking_stream``
    preference (just like ``subagent``), whether disabled (collapsed
    ``thinking...`` opened live by ``ReasoningBegin``) or enabled (raw stream).
    """
    _install_common_mocks(monkeypatch, default_session, worker_session)
    # Low usage keeps the review stage from trying to compact the SimpleNamespace.
    default_session.status = SimpleNamespace(context_usage=0.0)
    monkeypatch.setattr(supervisor, "_schedule_review_compaction", lambda *_a, **_kw: None)
    monkeypatch.setattr(supervisor, "_commit_background_compaction", lambda *_a, **_kw: None)
    seen: list[bool | None] = []

    def fake_prompt(prompt_str: str, session: Any, **kwargs: Any) -> None:
        if session is worker_session:
            seen.append(kwargs.get("show_thinking_stream"))
            kwargs["output_function"]("Implemented.\n", MessageType.Text)
        elif "planning specialist" in prompt_str:
            _write_plan(tmp_path, "reasoning-display")

    monkeypatch.setattr(utils, "prompt", fake_prompt)
    directory = supervisor.supervisor_workflow_dir("reasoning-display", tmp_path)

    # Default (unset): collapsed reasoning display.
    supervisor.run_supervisor("reasoning-display", "implement it", work_dir=tmp_path)
    assert seen == [False]

    # Main session live Config opts into full reasoning streaming.
    seen.clear()
    default_session._cli = SimpleNamespace(
        soul=SimpleNamespace(
            agent=SimpleNamespace(
                runtime=SimpleNamespace(config=SimpleNamespace(show_thinking_stream=True))
            )
        )
    )
    state = supervisor.SupervisorState(
        name="reasoning-display",
        requirement="implement it",
        stage="implement",
    )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "plan").mkdir(exist_ok=True)
    state.save(directory)
    supervisor.run_supervisor("reasoning-display", work_dir=tmp_path)
    assert seen == [True]
