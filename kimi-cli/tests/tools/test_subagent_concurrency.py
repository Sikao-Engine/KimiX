"""Concurrency tests for subagent registries and output files."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path

import pytest

from kaos.path import KaosPath
from kimi_cli.session import Session
from kimi_cli.tools import subagent as subagent_mod
from kimi_cli.tools.subagent import (
    _claim_session_run,
    _forget_child_session,
    _register_agent_session,
    _register_child_session,
    _release_session_run,
    _take_child_sessions,
    _unregister_agent_session,
    _write_subagent_output,
)


def test_concurrent_claim_session_run_one_winner() -> None:
    sid = f"claim-{uuid.uuid4().hex}"
    barrier = threading.Barrier(2)
    results: list[object] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def attempt() -> None:
        barrier.wait(10)
        try:
            token = _claim_session_run(sid)
        except BaseException as exc:
            with lock:
                errors.append(exc)
        else:
            with lock:
                results.append(token)

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    try:
        assert len(results) == 1
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)
        assert "currently running" in str(errors[0])
        _release_session_run(sid, results[0])
        # Claim is free again after release.
        again = _claim_session_run(sid)
        _release_session_run(sid, again)
    finally:
        for token in results:
            _release_session_run(sid, token)


def test_concurrent_child_registry_operations() -> None:
    parent = f"parent-{uuid.uuid4().hex}"
    children = [f"child-{uuid.uuid4().hex}-{i}" for i in range(60)]
    barrier = threading.Barrier(3)
    errors: list[BaseException] = []

    def register_all() -> None:
        barrier.wait(10)
        try:
            for child in children:
                _register_child_session(parent, child)
                _register_agent_session(child, object())  # type: ignore[arg-type]
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def forget_some() -> None:
        barrier.wait(10)
        try:
            for child in children[::2]:
                _forget_child_session(child)
                _unregister_agent_session(child)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def reader() -> None:
        barrier.wait(10)
        try:
            for _ in range(200):
                with subagent_mod._REGISTRY_LOCK:
                    list(subagent_mod._children_by_parent.get(parent, ()))
                subagent_mod._get_agent_session(children[0])
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [
        threading.Thread(target=register_all),
        threading.Thread(target=forget_some),
        threading.Thread(target=reader),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(15)
    assert not any(t.is_alive() for t in threads)
    assert errors == []
    taken = _take_child_sessions(parent)
    assert set(taken) <= set(children)
    with subagent_mod._REGISTRY_LOCK:
        assert parent not in subagent_mod._children_by_parent
        assert all(subagent_mod._child_parent.get(c) != parent for c in children)
    for child in children:
        _unregister_agent_session(child)


def test_write_subagent_output_atomic(session: Session, temp_work_dir: KaosPath) -> None:
    content = ("Result line\n" * 5000)
    saved = _write_subagent_output(session, "sid-atomic", content)
    assert saved
    path = Path(saved)
    if not path.is_absolute():
        path = Path(str(temp_work_dir)) / path
    if not path.exists():
        # The display path may be relative to the current process cwd.
        path = Path(saved)
    assert path.read_text(encoding="utf-8") == content


def test_write_subagent_output_fallback(
    session: Session, temp_work_dir: KaosPath, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_work_dir: KaosPath) -> Path:
        raise OSError("cannot resolve sdk dir")

    import kimi_agent_sdk._session as sdk_session

    monkeypatch.setattr(sdk_session, "_sdk_sessions_dir", boom)
    content = "fallback content"
    saved = _write_subagent_output(session, "sid-fallback", content)
    assert saved
    assert Path(saved).read_text(encoding="utf-8") == content
