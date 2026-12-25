"""Tests for best-of-N sampling + selection (P7)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from kimi_cli.tools.swarm.best_of_n import (
    AllCandidatesFailedError,
    SampleCandidate,
    VerificationRejectedError,
    apply_diff_to_workspace,
    best_of_n,
    collect_diff,
    create_worker_workspace,
    format_candidates_for_review,
    run_parallel_sample,
    select_best_candidate,
)


def _worker_index(worker_dir: Path) -> int:
    """Extract the worker index from the deterministic workspace prefix."""
    import regex as re

    match = re.search(r"best_of_n_(\d+)_", worker_dir.name)
    assert match, f"unexpected workspace name: {worker_dir.name}"
    return int(match.group(1))


def _make_runner(fail_on: set[int] | None = None):
    """Sample runner that writes a unique file per worker workspace."""
    fail_on = fail_on or set()
    calls: list[Path] = []

    async def _runner(prompt: str, worker_dir: Path) -> tuple[str, int, int]:
        calls.append(worker_dir)
        idx = _worker_index(worker_dir)
        if idx in fail_on:
            raise RuntimeError(f"worker {idx} boom")
        (worker_dir / f"solution_{idx}.txt").write_text(
            f"solution from worker {idx}\n", encoding="utf-8"
        )
        return f"report {idx}", 10 + idx, 100 * (idx + 1)

    return _runner, calls


async def test_parallel_sample_isolation_and_diffs(tmp_path: Path) -> None:
    runner, calls = _make_runner()
    (tmp_path / "base.txt").write_text("base\n", encoding="utf-8")
    candidates = await run_parallel_sample("do the task", 4, tmp_path, runner)

    assert len(candidates) == 4
    assert all(c.success for c in candidates)
    assert len(set(calls)) == 4  # 4 distinct workspaces

    # Each candidate produced a diff containing only its own file.
    for c in candidates:
        assert f"solution_{c.index}.txt" in c.diff
        for other in range(4):
            if other != c.index:
                assert f"solution_{other}.txt" not in c.diff


async def test_best_of_n_self_eval_applies_and_verifies(tmp_path: Path) -> None:
    runner, _ = _make_runner()
    verify_calls: list[Path] = []

    async def _selector(prompt: str, review: str) -> int:
        return 2

    async def _verify(work_dir: Path) -> tuple[bool, str]:
        verify_calls.append(work_dir)
        ok = (work_dir / "solution_2.txt").exists()
        return ok, "solution_2 present" if ok else "missing"

    result = await best_of_n(
        "task", tmp_path, runner, _selector, n=4, verify_fn=_verify
    )
    assert result.winner_index == 2
    assert result.verified
    assert verify_calls == [tmp_path]
    # Winner applied to the main workspace; other candidates' files absent.
    assert (tmp_path / "solution_2.txt").read_text(encoding="utf-8") == "solution from worker 2\n"
    assert not (tmp_path / "solution_0.txt").exists()
    assert not (tmp_path / "solution_1.txt").exists()


async def test_best_of_n_all_candidates_failed(tmp_path: Path) -> None:
    runner, _ = _make_runner(fail_on={0, 1, 2, 3})

    async def _selector(prompt: str, review: str) -> int:
        raise AssertionError("selector must not be called")

    with pytest.raises(AllCandidatesFailedError, match="all 4 sampled candidates failed"):
        await best_of_n("task", tmp_path, runner, _selector, n=4)


async def test_best_of_n_degenerate_single_run(tmp_path: Path) -> None:
    runner, _ = _make_runner()
    selector_called = False

    async def _selector(prompt: str, review: str) -> int:
        nonlocal selector_called
        selector_called = True
        return 0

    result = await best_of_n("task", tmp_path, runner, _selector, n=1)
    assert result.winner_index == 0
    assert not selector_called  # no selection overhead for n=1


async def test_best_of_n_verification_rejected(tmp_path: Path) -> None:
    runner, _ = _make_runner()

    async def _selector(prompt: str, review: str) -> int:
        return 1

    async def _verify(work_dir: Path) -> tuple[bool, str]:
        return False, "tests failed"

    with pytest.raises(VerificationRejectedError, match="failed verification"):
        await best_of_n("task", tmp_path, runner, _selector, n=3, verify_fn=_verify)


async def test_majority_vote_selection(tmp_path: Path) -> None:
    runner, _ = _make_runner()
    candidates = await run_parallel_sample("task", 3, tmp_path, runner)

    async def _always_b(prompt: str, pair_text: str) -> int:
        # Pairwise text embeds "Candidate B (#j)" — always pick B.
        import regex as re

        match = re.search(r"Candidate B \(#(\d+)\)", pair_text)
        return int(match.group(1))

    winner, reason = await select_best_candidate(
        "task", candidates, _always_b, strategy="majority"
    )
    assert winner == 2  # candidate 2 beats both 0 and 1
    assert "majority vote" in reason


async def test_select_skips_failed_candidates(tmp_path: Path) -> None:
    runner, _ = _make_runner(fail_on={0, 2})
    candidates = await run_parallel_sample("task", 3, tmp_path, runner)
    assert [c.success for c in candidates] == [False, True, False]

    async def _selector(prompt: str, review: str) -> int:
        return 99  # invalid index -> falls back to the only viable one

    winner, reason = await select_best_candidate("task", candidates, _selector)
    assert winner == 1
    assert "only one viable candidate" in reason


async def test_cancelled_worker_propagates(tmp_path: Path) -> None:
    async def _runner(prompt: str, worker_dir: Path) -> tuple[str, int, int]:
        if _worker_index(worker_dir) == 1:
            raise asyncio.CancelledError()
        return "ok", 1, 1

    with pytest.raises(asyncio.CancelledError):
        await run_parallel_sample("task", 2, tmp_path, _runner)


def test_worker_workspace_copy_mode(tmp_path: Path) -> None:
    (tmp_path / "file.txt").write_text("hello\n", encoding="utf-8")
    worker, kind = create_worker_workspace(tmp_path, 0)
    try:
        assert kind == "copy"  # tmp_path is not a git repo
        assert (worker / "file.txt").read_text(encoding="utf-8") == "hello\n"
        # Changes in the worker do not leak into the main workspace.
        (worker / "new.txt").write_text("new\n", encoding="utf-8")
        assert not (tmp_path / "new.txt").exists()
        diff = collect_diff(worker, kind, before_snapshot={})
        assert "new.txt" in diff
    finally:
        from kimi_cli.tools.swarm.best_of_n import cleanup_worker_workspace

        cleanup_worker_workspace(worker, kind, tmp_path)
    assert not worker.exists()


# ---------------------------------------------------------------------------
# Phase 2 Part B: isolation, copy deletions, cleanup, objective verification
# ---------------------------------------------------------------------------


async def test_concurrent_samples_edit_distinct_isolated_dirs_main_untouched(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.txt").write_text("main original\n", encoding="utf-8")
    started: list[Path] = []
    both_started = asyncio.Event()
    main_seen: list[str] = []

    async def _runner(prompt: str, worker_dir: Path) -> tuple[str, int, int]:
        started.append(worker_dir)
        # Prove concurrency: both workers enter before either proceeds.
        if len(started) >= 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=5)
        main_seen.append((tmp_path / "main.txt").read_text(encoding="utf-8"))
        idx = _worker_index(worker_dir)
        (worker_dir / f"worker_{idx}.txt").write_text(f"from {idx}\n", encoding="utf-8")
        (worker_dir / "main.txt").write_text(f"changed by {idx}\n", encoding="utf-8")
        return f"report {idx}", 1, 10

    candidates = await run_parallel_sample("task", 2, tmp_path, _runner)
    assert all(c.success for c in candidates)
    assert len(started) == 2 and len(set(started)) == 2
    assert main_seen == ["main original\n", "main original\n"]
    # Main workspace remained untouched while samples ran.
    assert (tmp_path / "main.txt").read_text(encoding="utf-8") == "main original\n"
    assert not (tmp_path / "worker_0.txt").exists()
    assert not (tmp_path / "worker_1.txt").exists()
    # Each candidate changed only its own file in its own workspace.
    assert any(c.changed_files == ("main.txt", "worker_0.txt") for c in candidates)
    from kimi_cli.tools.swarm.best_of_n import cleanup_worker_workspace

    for c in candidates:
        cleanup_worker_workspace(c.work_dir, c.kind, tmp_path)


async def test_copy_mode_deletion_applied_to_main(tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_text("keep\n", encoding="utf-8")
    (tmp_path / "obsolete.txt").write_text("remove me\n", encoding="utf-8")

    async def _runner(prompt: str, worker_dir: Path) -> tuple[str, int, int]:
        assert (worker_dir / "obsolete.txt").exists()
        (worker_dir / "obsolete.txt").unlink()
        (worker_dir / "keep.txt").write_text("updated\n", encoding="utf-8")
        return "removed obsolete", 1, 5

    async def _selector(prompt: str, review: str) -> int:
        return 0

    result = await best_of_n("task", tmp_path, _runner, _selector, n=2)
    assert result.winner_index == 0
    assert not (tmp_path / "obsolete.txt").exists()
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "updated\n"


def test_copy_mode_deletion_sync_apply(tmp_path: Path) -> None:
    main = tmp_path / "main"
    winner = tmp_path / "winner"
    main.mkdir()
    winner.mkdir()
    (main / "gone.txt").write_text("old", encoding="utf-8")
    (winner / "new.txt").write_text("new", encoding="utf-8")
    candidate = SampleCandidate(
        index=0,
        work_dir=winner,
        success=True,
        before_files=frozenset({"gone.txt", "new.txt"}),
    )
    apply_diff_to_workspace(candidate, main, "copy")
    assert not (main / "gone.txt").exists()
    assert (main / "new.txt").read_text(encoding="utf-8") == "new"


async def test_cleanup_on_success_error_rejection_and_single_run(tmp_path: Path) -> None:
    seen: list[Path] = []

    def _recording_runner(fail: bool = False):
        async def _runner(prompt: str, worker_dir: Path) -> tuple[str, int, int]:
            seen.append(worker_dir)
            if fail:
                raise RuntimeError("worker failed")
            (worker_dir / "out.txt").write_text("ok\n", encoding="utf-8")
            return "ok", 1, 1

        return _runner

    async def _selector(prompt: str, review: str) -> int:
        return 0

    # Success path.
    await best_of_n("task", tmp_path, _recording_runner(), _selector, n=2)
    assert seen and all(not p.exists() for p in seen)
    seen.clear()

    # n <= 1 path.
    await best_of_n("task", tmp_path, _recording_runner(), _selector, n=1)
    assert seen and all(not p.exists() for p in seen)
    seen.clear()

    # All candidates failed path.
    with pytest.raises(AllCandidatesFailedError):
        await best_of_n("task", tmp_path, _recording_runner(fail=True), _selector, n=2)
    assert seen and all(not p.exists() for p in seen)
    seen.clear()

    # Verification rejection path.
    async def _reject(work_dir: Path) -> tuple[bool, str]:
        return False, "tests failed"

    with pytest.raises(VerificationRejectedError):
        await best_of_n(
            "task", tmp_path, _recording_runner(), _selector, n=2, verify_fn=_reject
        )
    assert seen and all(not p.exists() for p in seen)


async def test_cleanup_on_selection_error_and_cancellation(tmp_path: Path) -> None:
    seen: list[Path] = []

    async def _runner(prompt: str, worker_dir: Path) -> tuple[str, int, int]:
        seen.append(worker_dir)
        return "ok", 1, 1

    async def _broken_selector(prompt: str, review: str) -> int:
        raise RuntimeError("selector crashed")

    with pytest.raises(RuntimeError, match="selector crashed"):
        await best_of_n("task", tmp_path, _runner, _broken_selector, n=2)
    assert seen and all(not p.exists() for p in seen)
    seen.clear()

    # Cancellation while candidate verification is in flight.
    started = asyncio.Event()

    async def _waiting_verify(candidate: SampleCandidate) -> tuple[bool, str]:
        started.set()
        await asyncio.sleep(30)
        return True, "never"

    task = asyncio.create_task(
        best_of_n(
            "task",
            tmp_path,
            _runner,
            _selector_zero,
            n=2,
            candidate_verify_fn=_waiting_verify,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert seen and all(not p.exists() for p in seen)


async def _selector_zero(prompt: str, review: str) -> int:
    return 0


async def test_candidate_verification_filters_failing_candidates(tmp_path: Path) -> None:
    async def _runner(prompt: str, worker_dir: Path) -> tuple[str, int, int]:
        idx = _worker_index(worker_dir)
        (worker_dir / f"cand_{idx}.txt").write_text(str(idx), encoding="utf-8")
        return f"report {idx}", 1, 1

    async def _candidate_verify(candidate: SampleCandidate) -> tuple[bool, str]:
        if candidate.index == 0:
            return False, "exit_code=1 command=`pytest`"
        return True, "exit_code=0 command=`pytest`"

    selector_called = False

    async def _selector(prompt: str, review: str) -> int:
        nonlocal selector_called
        selector_called = True
        return 0  # would pick the failing candidate if it were viable

    result = await best_of_n(
        "task",
        tmp_path,
        _runner,
        _selector,
        n=2,
        candidate_verify_fn=_candidate_verify,
    )
    assert result.winner_index == 1
    assert selector_called is False  # only one viable candidate
    by_index = {c.index: c for c in result.candidates}
    assert by_index[0].verified is False
    assert "exit_code=1" in by_index[0].verify_detail
    assert by_index[1].verified is True


async def test_all_candidates_failing_candidate_verification_raises(tmp_path: Path) -> None:
    async def _runner(prompt: str, worker_dir: Path) -> tuple[str, int, int]:
        return "ok", 1, 1

    async def _candidate_verify(candidate: SampleCandidate) -> tuple[bool, str]:
        return False, "exit_code=1 command=`pytest`"

    with pytest.raises(AllCandidatesFailedError, match="failed verification"):
        await best_of_n(
            "task",
            tmp_path,
            _runner,
            _selector_zero,
            n=2,
            candidate_verify_fn=_candidate_verify,
        )


def test_format_candidates_for_review_includes_objective_summary() -> None:
    passed = SampleCandidate(
        index=0,
        work_dir=Path("."),
        success=True,
        steps=3,
        diff="[workspace:copy]\n+added line\n",
        self_report="did it",
        changed_files=("a.py", "b.py"),
        verified=True,
        verify_detail="exit_code=0 commands=[pytest -q]\n2 passed",
    )
    failed = SampleCandidate(
        index=1,
        work_dir=Path("."),
        success=True,
        steps=5,
        diff="[workspace:copy]\n" + "x" * 50,
        self_report="maybe",
        changed_files=("c.py",),
        verified=False,
        verify_detail="exit_code=1 command=`pytest -q`\n1 failed",
    )
    text = format_candidates_for_review([passed, failed])
    assert "Objective check: passed; exit_code=0" in text
    assert "Objective check: failed; exit_code=1" in text
    assert "changed_files=2" in text
    assert "changed_files=1" in text
    assert "diff_chars=" in text
    assert "1 failed" in text and "2 passed" in text


async def test_rejected_verification_rolls_back_main_workspace(tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_text("ORIGINAL", encoding="utf-8")
    seen: list[Path] = []

    async def _runner(prompt: str, worker_dir: Path) -> tuple[str, int, int]:
        seen.append(worker_dir)
        (worker_dir / "keep.txt").write_text("CHANGED", encoding="utf-8")
        (worker_dir / "new_file.txt").write_text("brand new", encoding="utf-8")
        return "changed", 1, 1

    async def _selector(prompt: str, review: str) -> int:
        return 0

    async def _verify(work_dir: Path) -> tuple[bool, str]:
        # Applied diff is present when verification runs...
        assert (work_dir / "keep.txt").read_text(encoding="utf-8") == "CHANGED"
        assert (work_dir / "new_file.txt").exists()
        return False, "exit_code=1 pytest failed"

    with pytest.raises(VerificationRejectedError, match="failed verification"):
        await best_of_n("task", tmp_path, _runner, _selector, n=2, verify_fn=_verify)

    # ...but the rejected winner left the main workspace completely clean.
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "ORIGINAL"
    assert not (tmp_path / "new_file.txt").exists()
    assert seen and all(not p.exists() for p in seen)


async def test_parallel_sample_readonly_selector_and_isolated_worker_dirs(
    tmp_path: Path, monkeypatch
) -> None:
    """Samples run in isolated worker dirs; the selector is read-only Reader."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from kaos.path import KaosPath

    from kimix.ui.printing import MessageType
    from kimix.utils.system_prompt import SystemPromptType
    from kimi_cli.tools.swarm import AgentSwarm, AgentSwarmParams

    parent = MagicMock()
    parent.custom_data = {}
    parent.custom_config = {"provider_dict": {"name": "mock"}}
    parent.work_dir = KaosPath(str(tmp_path))

    created: list[dict] = []
    sessions: list[SimpleNamespace] = []

    async def fake_create_session_async(**kwargs):
        created.append(kwargs)
        runtime = SimpleNamespace(read_only=False)
        session = SimpleNamespace(
            id=kwargs.get("session_id"),
            get_custom_config=lambda: {},
            _cli=SimpleNamespace(_runtime=runtime),
            custom_data={},
            runtime=runtime,
        )
        sessions.append(session)
        return session

    prompt_calls: list[dict] = []

    async def fake_prompt_async(*, prompt_str, session, output_function, **kwargs):
        prompt_calls.append(kwargs)
        if "reviewing multiple candidate solutions" in prompt_str:
            output_function("1", MessageType.Text)
        else:
            output_function("candidate finished", MessageType.Text)

    monkeypatch.setattr("kimix.utils._create_session_async", fake_create_session_async)
    monkeypatch.setattr("kimix.utils.prompt_async", fake_prompt_async)
    monkeypatch.setattr("kimix.utils.close_session_async", AsyncMock())

    tool = AgentSwarm(parent)
    result = await tool(
        AgentSwarmParams(
            description="best of n",
            mode="parallel_sample",
            sample_n=2,
            prompt_template="do {{item}}",
        )
    )
    assert not result.is_error
    assert "<winner>1</winner>" in result.output

    sample_kwargs = [c for c in created if Path(c["agent_file"]).name == "agent_subagent.json"]
    selector_kwargs = [c for c in created if Path(c["agent_file"]).name == "agent_readonly.json"]
    assert len(sample_kwargs) == 2
    assert len(selector_kwargs) == 1
    assert all(c.get("anonymous") is True for c in sample_kwargs)
    assert selector_kwargs[0].get("anonymous") is True
    assert len(prompt_calls) == 3
    assert all(call.get("ensure_todo_finished") is False for call in prompt_calls)
    assert all("show_thinking_stream" in call for call in prompt_calls)
    sample_dirs = [Path(str(c["work_dir"])) for c in sample_kwargs]
    assert all(d != tmp_path and d.name.startswith("best_of_n_") for d in sample_dirs)
    assert len(set(sample_dirs)) == 2

    sel = selector_kwargs[0]
    assert sel["agent_type"] is SystemPromptType.Reader
    assert Path(str(sel["work_dir"])) == tmp_path
    # The selector session was marked read-only (write/edit blocked).
    selector_sessions = [
        s for s, c in zip(sessions, created) if Path(c["agent_file"]).name == "agent_readonly.json"
    ]
    assert selector_sessions and selector_sessions[0].runtime.read_only is True
    # All worker workspaces are cleaned up after the tool returns.
    assert all(not d.exists() for d in sample_dirs)
