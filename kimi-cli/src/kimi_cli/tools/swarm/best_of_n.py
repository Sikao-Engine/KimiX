"""Best-of-N sampling + trajectory selection (P7, gap G8).

Extends the swarm concept from "task-decomposition parallelism" to
"same-task multi-sampling + selection":

1. **Sample**: the same task prompt runs in N independent worker
   workspaces (git worktree when inside a git repo, otherwise a temp
   copy), so concurrent writes never pollute each other.
2. **Select**: a selector picks the winning candidate —
   ``self_eval`` (default, one model review call over all candidates)
   or ``majority`` (pairwise comparisons, N >= 3).
3. **Verify**: the winning diff is applied to the main workspace and a
   verification callable runs; failure or an all-failed sample set is an
   explicit error, never a silent accept.

All LLM-facing pieces (worker runner, selector review, verification) are
injectable callables so the machinery is fully testable offline.
"""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import inspect
import os
import shutil
import subprocess
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import anyio
import regex as re

from kimi_cli.tools.concurrency import canonical_file_key
from kimi_cli.utils.io import (
    _run_blocking_cancellation_safe,
    atomic_write_bytes,
)
from kimi_cli.utils.keyed_lock import keyed_lock

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SampleCandidate:
    """One sampled run's outcome."""

    index: int
    work_dir: Path
    diff: str = ""
    self_report: str = ""
    steps: int = 0
    output_tokens: int = 0
    success: bool = False
    error: str | None = None
    kind: str = ""
    #: Relative file paths present in the worker workspace BEFORE the sample ran
    #: (copy mode): a file in ``before_files`` missing afterwards was deleted.
    before_files: frozenset[str] = frozenset()
    changed_files: tuple[str, ...] = ()
    #: Objective pre-selection verification outcome (``None`` = not run).
    verified: bool | None = None
    verify_detail: str = ""


# Runs one sample: (task_prompt, worker_work_dir) -> (self_report, steps, output_tokens).
SampleRunner = Callable[[str, Path], Awaitable[tuple[str, int, int]]]

# Reviews candidates: (task_prompt, formatted_candidates) -> chosen index (0-based).
SelectorFn = Callable[[str, str], Awaitable[int]]

# Verifies the applied result in the main workspace: work_dir -> (ok, detail).
# A verifier may optionally accept the winning SampleCandidate as a second
# positional argument (``verify_fn(work_dir, winner)``) to inspect its changed
# files; one-argument callables keep working unchanged.
VerifyFn = Callable[..., Awaitable[tuple[bool, str]]]

# Verifies one candidate inside its isolated worker workspace before selection.
CandidateVerifyFn = Callable[[SampleCandidate], Awaitable[tuple[bool, str]]]


@dataclass(slots=True)
class BestOfNResult:
    """Outcome of the full sample -> select -> verify loop."""

    winner_index: int
    selection_reason: str
    candidates: list[SampleCandidate] = field(default_factory=list)
    verified: bool = False
    verify_detail: str = ""


class AllCandidatesFailedError(RuntimeError):
    """Every sampled worker failed — nothing to select."""


class VerificationRejectedError(RuntimeError):
    """The selected candidate failed post-application verification."""


# ---------------------------------------------------------------------------
# Workspace isolation
# ---------------------------------------------------------------------------


def _is_git_repo(path: Path) -> bool:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(path),
            capture_output=True,
            text=True,
            timeout=15,
        )
        return result.returncode == 0 and result.stdout.strip() == "true"
    except (OSError, subprocess.TimeoutExpired):
        return False


_COPY_IGNORE = shutil.ignore_patterns(
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".kimix_cache",
    "bench_runs", ".mypy_cache", ".pytest_cache", ".ruff_cache",
)


def create_worker_workspace(work_dir: Path, index: int) -> tuple[Path, str]:
    """Create an isolated worker workspace.

    Returns ``(worker_path, kind)`` where kind is ``"worktree"`` or ``"copy"``.
    """
    if _is_git_repo(work_dir):
        worker_path = Path(tempfile.mkdtemp(prefix=f"best_of_n_wt_{index}_"))
        # git worktree add requires the target to not exist yet.
        worker_path.rmdir()
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(worker_path), "HEAD"],
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return worker_path, "worktree"
    worker_path = Path(tempfile.mkdtemp(prefix=f"best_of_n_{index}_"))
    shutil.copytree(work_dir, worker_path, dirs_exist_ok=True, ignore=_COPY_IGNORE)
    return worker_path, "copy"


def cleanup_worker_workspace(worker_path: Path, kind: str, main_work_dir: Path) -> None:
    """Remove a worker workspace created by :func:`create_worker_workspace`."""
    try:
        if kind == "worktree":
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(worker_path)],
                cwd=str(main_work_dir),
                capture_output=True,
                text=True,
                timeout=60,
            )
        if worker_path.exists():
            shutil.rmtree(worker_path, ignore_errors=True)
    except Exception:
        shutil.rmtree(worker_path, ignore_errors=True)


def _snapshot_files(root: Path) -> dict[str, bytes]:
    """Snapshot relative path -> content bytes for diff computation."""

    snapshot: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in (".git", ".venv", "venv", "node_modules", "__pycache__")
        ]
        for filename in filenames:
            full = Path(dirpath) / filename
            rel = str(full.relative_to(root))
            try:
                snapshot[rel] = full.read_bytes()
            except OSError:
                continue
    return snapshot


def collect_diff(worker_path: Path, kind: str, before_snapshot: dict[str, bytes] | None = None) -> str:
    """Compute the worker's changes as a unified diff string."""
    if kind == "worktree":
        result = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=str(worker_path),
            capture_output=True,
            text=True,
            timeout=60,
        )
        diff = result.stdout or ""
        # Include untracked files.
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=str(worker_path),
            capture_output=True,
            text=True,
            timeout=60,
        )
        for rel in (untracked.stdout or "").splitlines():
            rel = rel.strip()
            if not rel:
                continue
            full = worker_path / rel
            try:
                content = full.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            diff += "".join(
                difflib.unified_diff(
                    [], content.splitlines(keepends=True),
                    fromfile="/dev/null", tofile=rel,
                )
            )
        return diff

    # Copy mode: diff before/after snapshots textually.
    before = before_snapshot or {}
    after = _snapshot_files(worker_path)

    chunks: list[str] = []
    for rel in sorted(set(before) | set(after)):
        old = before.get(rel, b"").decode("utf-8", errors="replace").splitlines(keepends=True)
        new = after.get(rel, b"").decode("utf-8", errors="replace").splitlines(keepends=True)
        if old == new:
            continue
        chunks.extend(
            difflib.unified_diff(old, new, fromfile=f"a/{rel}", tofile=f"b/{rel}")
        )
    return "".join(chunks)


def _worktree_changed_names(worker_dir: Path) -> list[str]:
    """Changed + untracked file names of a worktree worker."""
    changed = subprocess.run(
        ["git", "diff", "--name-only", "HEAD"],
        cwd=str(worker_dir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    names = [n.strip() for n in (changed.stdout or "").splitlines() if n.strip()]
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=str(worker_dir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    names += [n.strip() for n in (untracked.stdout or "").splitlines() if n.strip()]
    return names


def _iter_copy_files(root: Path) -> list[tuple[Path, str]]:
    """List ``(source_path, relative_path)`` files copied back in copy mode.

    Applies the same ignore patterns as the previous ``shutil.copytree`` call
    so ignored directories/files stay skipped.
    """
    files: list[tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        ignored = set(_COPY_IGNORE(dirpath, list(dirnames) + list(filenames)))
        dirnames[:] = [d for d in dirnames if d not in ignored]
        for filename in filenames:
            if filename in ignored:
                continue
            full = Path(dirpath) / filename
            rel = str(full.relative_to(root))
            files.append((full, rel))
    return files


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(dst, src.read_bytes())


def _delete_file_if_exists(path: Path) -> None:
    path.unlink(missing_ok=True)


def _copy_changed_names(
    worker_path: Path, before_snapshot: dict[str, bytes] | None
) -> list[str]:
    """Relative paths changed/added/deleted in copy mode vs *before_snapshot*."""
    before = before_snapshot or {}
    after = _snapshot_files(worker_path)
    return [
        rel
        for rel in sorted(set(before) | set(after))
        if before.get(rel) != after.get(rel)
    ]


def apply_diff_to_workspace(winner: SampleCandidate, main_work_dir: Path, kind: str) -> None:
    """Apply the winning candidate's changes onto the main workspace.

    For copy-mode workers the worker tree (minus ignored dirs) is copied
    back over the main workspace; files deleted by the candidate (present in
    ``winner.before_files`` but gone from the worker) are removed from the
    main workspace too. For worktree mode the worker's changed files are copied
    back (deletions applied too).

    Synchronous compatibility helper (unit tests); tool call paths use
    :func:`apply_diff_to_workspace_async`, which holds the shared per-file
    path lock while atomically publishing each file.
    """
    if kind == "worktree":
        for rel in _worktree_changed_names(winner.work_dir):
            src = winner.work_dir / rel
            dst = main_work_dir / rel
            if src.exists():
                _copy_file_atomic(src, dst)
            elif dst.exists():
                dst.unlink()
        return
    current_rels: set[str] = set()
    for src, rel in _iter_copy_files(winner.work_dir):
        current_rels.add(rel)
        _copy_file_atomic(src, main_work_dir / rel)
    for rel in sorted(winner.before_files - current_rels):
        _delete_file_if_exists(main_work_dir / rel)


async def apply_diff_to_workspace_async(
    winner: SampleCandidate, main_work_dir: Path, kind: str
) -> None:
    """Apply the winning candidate's changes one file at a time under locks."""
    if kind == "worktree":
        names = await asyncio.to_thread(_worktree_changed_names, winner.work_dir)
        for rel in names:
            src = winner.work_dir / rel
            dst = main_work_dir / rel
            async with keyed_lock(canonical_file_key(dst)):
                if await asyncio.to_thread(src.exists):
                    await _run_blocking_cancellation_safe(_copy_file_atomic, src, dst)
                elif await asyncio.to_thread(dst.exists):
                    await _run_blocking_cancellation_safe(_delete_file_if_exists, dst)
        return
    files = await asyncio.to_thread(_iter_copy_files, winner.work_dir)
    current_rels = {rel for _, rel in files}
    for src, rel in files:
        dst = main_work_dir / rel
        async with keyed_lock(canonical_file_key(dst)):
            await _run_blocking_cancellation_safe(_copy_file_atomic, src, dst)
    for rel in sorted(winner.before_files - current_rels):
        dst = main_work_dir / rel
        async with keyed_lock(canonical_file_key(dst)):
            await _run_blocking_cancellation_safe(_delete_file_if_exists, dst)


def _apply_target_paths(winner: SampleCandidate, kind: str) -> list[str]:
    """Relative main-workspace paths that applying *winner* may touch."""
    rels: set[str] = set(winner.changed_files)
    if kind == "worktree":
        with contextlib.suppress(Exception):
            rels.update(_worktree_changed_names(winner.work_dir))
    else:
        with contextlib.suppress(Exception):
            worker_rels = {rel for _, rel in _iter_copy_files(winner.work_dir)}
            rels.update(worker_rels)
            rels.update(winner.before_files - worker_rels)
    return sorted(rel for rel in rels if rel)


def snapshot_apply_targets(
    winner: SampleCandidate, main_work_dir: Path, kind: str
) -> dict[str, bytes | None]:
    """Snapshot the main-workspace files an apply may overwrite/delete.

    Returns ``relative path -> original bytes`` (or ``None`` when the target did
    not exist). Used to roll back a rejected winner cleanly.
    """
    snapshot: dict[str, bytes | None] = {}
    for rel in _apply_target_paths(winner, kind):
        target = main_work_dir / rel
        try:
            snapshot[rel] = target.read_bytes() if target.is_file() else None
        except OSError:
            snapshot[rel] = None
    return snapshot


def _restore_snapshot_file(target: Path, data: bytes | None) -> None:
    if data is None:
        target.unlink(missing_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(target, data)


async def rollback_workspace_snapshot_async(
    main_work_dir: Path, snapshot: dict[str, bytes | None]
) -> None:
    """Restore *main_work_dir* files from a pre-apply snapshot (best-effort)."""
    for rel, data in snapshot.items():
        target = main_work_dir / rel
        try:
            async with keyed_lock(canonical_file_key(target)):
                await _run_blocking_cancellation_safe(
                    _restore_snapshot_file, target, data
                )
        except Exception:
            continue


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


async def run_parallel_sample(
    task_prompt: str,
    n: int,
    work_dir: Path,
    runner: SampleRunner,
    *,
    max_concurrency: int = 5,
) -> list[SampleCandidate]:
    """Run the same task prompt in N isolated worker workspaces.

    On success the worker workspaces are left alive for the caller to apply
    and clean up (``best_of_n`` guarantees cleanup in a ``finally``). If
    sampling is cancelled or fails, every workspace created here is cleaned up
    before the error propagates.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    created: list[tuple[Path, str]] = []

    async def _one(index: int) -> SampleCandidate:
        async with semaphore:
            # `create_worker_workspace` / `_snapshot_files` / `collect_diff` do
            # copytree, os.walk, git subprocesses and file reads: blocking work
            # that must not run on the event loop (FP-12).
            worker_path, kind = await anyio.to_thread.run_sync(
                create_worker_workspace, work_dir, index
            )
            created.append((worker_path, kind))
            before: dict[str, bytes] | None = None
            if kind == "copy":
                before = await anyio.to_thread.run_sync(_snapshot_files, worker_path)
            candidate = SampleCandidate(
                index=index,
                work_dir=worker_path,
                kind=kind,
                before_files=frozenset(before) if before is not None else frozenset(),
            )
            try:
                report, steps, tokens = await runner(task_prompt, worker_path)
                candidate.self_report = report
                candidate.steps = steps
                candidate.output_tokens = tokens
                candidate.diff = await anyio.to_thread.run_sync(
                    collect_diff, worker_path, kind, before
                )
                candidate.success = True
            except asyncio.CancelledError:
                candidate.error = "cancelled"
                raise
            except Exception as exc:  # noqa: BLE001 — isolation per worker
                candidate.error = f"{type(exc).__name__}: {exc}"
                candidate.success = False
            try:
                if kind == "copy":
                    changed = await anyio.to_thread.run_sync(
                        _copy_changed_names, worker_path, before
                    )
                else:
                    changed = await anyio.to_thread.run_sync(
                        _worktree_changed_names, worker_path
                    )
                candidate.changed_files = tuple(changed)
            except Exception:
                candidate.changed_files = ()
            candidate.work_dir = worker_path
            # Stash kind on the candidate via diff marker for apply step.
            candidate.diff = f"[workspace:{kind}]\n" + candidate.diff
            return candidate

    tasks = [asyncio.create_task(_one(i)) for i in range(n)]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        # Cancel any still-running sibling samples before releasing workspaces
        # (a gather() error does not cancel the remaining tasks itself).
        for task in tasks:
            if not task.done():
                task.cancel()
        with contextlib.suppress(BaseException):
            await asyncio.gather(*tasks, return_exceptions=True)
        for worker_path, kind in created:
            with contextlib.suppress(BaseException):
                await anyio.to_thread.run_sync(
                    cleanup_worker_workspace, worker_path, kind, work_dir
                )
        raise


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def format_candidates_for_review(candidates: list[SampleCandidate]) -> str:
    """Render candidates (objective check summary + diff + self-report)."""
    parts: list[str] = []
    for c in candidates:
        status = "ok" if c.success else f"failed: {c.error}"
        parts.append(
            f"=== Candidate {c.index} ({status}, {c.steps} steps, "
            f"changed_files={len(c.changed_files)}, "
            f"diff_chars={len(c.diff)}) ===\n"
            f"Objective check: {_candidate_verification_summary(c)}\n"
            f"Self-report:\n{c.self_report}\n\nDiff:\n{c.diff}"
        )
    return "\n\n".join(parts)


def _candidate_verification_summary(candidate: SampleCandidate) -> str:
    """Objective per-candidate check summary for the selector review."""
    if candidate.verified is True:
        verdict = "passed"
    elif candidate.verified is False:
        verdict = "failed"
    else:
        verdict = "not run"
    exit_code: str | None = None
    detail = (candidate.verify_detail or "").strip()
    match = re.search(r"exit[_ ]code\s*[=:]?\s*(-?\d+)", detail, re.IGNORECASE)
    if match:
        exit_code = match.group(1)
    if len(detail) > 600:
        detail = detail[:600].rstrip() + "…"
    changed = ", ".join(candidate.changed_files[:10])
    if len(candidate.changed_files) > 10:
        changed += f", … (+{len(candidate.changed_files) - 10} more)"
    return (
        f"{verdict}; exit_code={exit_code if exit_code is not None else 'n/a'}; "
        f"changed_files={len(candidate.changed_files)}"
        + (f" [{changed}]" if changed else "")
        + (f"; detail: {detail}" if detail else "")
    )


async def select_best_candidate(
    task_prompt: str,
    candidates: list[SampleCandidate],
    selector_fn: SelectorFn,
    *,
    strategy: str = "self_eval",
) -> tuple[int, str]:
    """Pick the winning candidate index.

    ``self_eval``: one review call over all candidates.
    ``majority``: pairwise comparisons aggregated into votes (N >= 3).
    """
    viable = [c for c in candidates if c.success and c.verified is not False]
    if not viable:
        verified_failures = [c for c in candidates if c.success and c.verified is False]
        if verified_failures:
            raise AllCandidatesFailedError(
                f"all {len(candidates)} sampled candidates failed verification: "
                + "; ".join(
                    f"#{c.index}: {c.verify_detail or 'verification failed'}"
                    for c in verified_failures
                )
            )
        raise AllCandidatesFailedError(
            f"all {len(candidates)} sampled candidates failed: "
            + "; ".join(f"#{c.index}: {c.error}" for c in candidates)
        )
    if len(viable) == 1:
        return viable[0].index, "only one viable candidate"

    if strategy == "majority" and len(viable) >= 3:
        votes: dict[int, int] = {c.index: 0 for c in viable}
        for i in range(len(viable)):
            for j in range(i + 1, len(viable)):
                a, b = viable[i], viable[j]
                pair_text = (
                    f"=== Candidate A (#{a.index}) ===\n{a.diff}\n"
                    f"=== Candidate B (#{b.index}) ===\n{b.diff}"
                )
                chosen = await selector_fn(task_prompt, pair_text)
                # selector returns the candidate *index* it prefers.
                if chosen == b.index:
                    votes[b.index] += 1
                else:
                    votes[a.index] += 1
        winner = max(votes, key=lambda idx: (votes[idx], -idx))
        return winner, f"majority vote {votes}"

    review_text = format_candidates_for_review(viable)
    chosen = await selector_fn(task_prompt, review_text)
    viable_indices = {c.index for c in viable}
    if chosen not in viable_indices:
        # Defensive: fall back to the first viable candidate.
        return viable[0].index, f"selector returned invalid index {chosen}; fell back"
    return chosen, "self-eval selection"


# ---------------------------------------------------------------------------
# Full loop: sample -> select -> apply -> verify
# ---------------------------------------------------------------------------


async def _cleanup_candidates(
    candidates: Sequence[SampleCandidate], main_work_dir: Path
) -> None:
    """Remove every candidate worker workspace (never leaks on any path)."""
    pending_cancel: BaseException | None = None
    for candidate in candidates:
        kind = candidate.kind or (
            "worktree" if candidate.diff.startswith("[workspace:worktree]") else "copy"
        )
        try:
            await anyio.to_thread.run_sync(
                cleanup_worker_workspace, candidate.work_dir, kind, main_work_dir
            )
        except BaseException as exc:  # noqa: BLE001 — keep cleaning the rest
            if isinstance(exc, asyncio.CancelledError):
                pending_cancel = exc
            continue
    if pending_cancel is not None:
        raise pending_cancel


async def _call_verify_fn(
    verify_fn: VerifyFn, work_dir: Path, winner: SampleCandidate
) -> tuple[bool, str]:
    """Call a 1-arg or 2-arg verify callable (sync or async)."""
    accepts_winner = False
    try:
        params = inspect.signature(verify_fn).parameters.values()
        positional = [
            p
            for p in params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
        )
        accepts_winner = has_varargs or len(positional) >= 2
    except (TypeError, ValueError):
        accepts_winner = False
    result = verify_fn(work_dir, winner) if accepts_winner else verify_fn(work_dir)
    if inspect.isawaitable(result):
        result = await result
    ok, detail = result
    return bool(ok), str(detail or "")


async def best_of_n(
    task_prompt: str,
    work_dir: Path,
    runner: SampleRunner,
    selector_fn: SelectorFn,
    *,
    n: int = 4,
    strategy: str = "self_eval",
    verify_fn: VerifyFn | None = None,
    candidate_verify_fn: CandidateVerifyFn | None = None,
    max_concurrency: int = 5,
) -> BestOfNResult:
    """Run the complete best-of-N loop. Never silently accepts failure.

    Every worker workspace is cleaned up in a ``finally`` block on every exit
    path (normal completion, n<=1, selection error, verification rejection,
    cancellation).
    """
    if n <= 1:
        # Degenerate: a single plain run, no selection overhead.
        candidates = await run_parallel_sample(
            task_prompt, 1, work_dir, runner, max_concurrency=1
        )
        try:
            candidate = candidates[0]
            if not candidate.success:
                raise AllCandidatesFailedError(f"single run failed: {candidate.error}")
            return BestOfNResult(
                winner_index=candidate.index,
                selection_reason="n=1: no selection",
                candidates=candidates,
            )
        finally:
            await _cleanup_candidates(candidates, work_dir)

    candidates = await run_parallel_sample(
        task_prompt, n, work_dir, runner, max_concurrency=max_concurrency
    )
    try:
        # Objective pre-selection verification inside EACH isolated worker dir
        # so failing candidates are filtered before the model selector sees
        # them (objective evidence, not self-report prose).
        if candidate_verify_fn is not None:
            for candidate in candidates:
                if not candidate.success:
                    continue
                try:
                    ok, detail = await candidate_verify_fn(candidate)
                except Exception as exc:  # noqa: BLE001 — isolation per worker
                    ok, detail = False, f"verification error: {type(exc).__name__}: {exc}"
                candidate.verified = bool(ok)
                candidate.verify_detail = detail or ""

        winner_index, reason = await select_best_candidate(
            task_prompt, candidates, selector_fn, strategy=strategy
        )
        winner = next(c for c in candidates if c.index == winner_index)

        kind = winner.kind or (
            "worktree" if winner.diff.startswith("[workspace:worktree]") else "copy"
        )
        pre_apply_snapshot = await anyio.to_thread.run_sync(
            snapshot_apply_targets, winner, work_dir, kind
        )
        await apply_diff_to_workspace_async(winner, work_dir, kind)

        verified = False
        verify_detail = ""
        if verify_fn is not None:
            try:
                ok, verify_detail = await _call_verify_fn(verify_fn, work_dir, winner)
            except Exception as exc:  # noqa: BLE001 — verification error rejects
                ok, verify_detail = False, f"verification error: {type(exc).__name__}: {exc}"
            verified = bool(ok)
            if not ok:
                # A rejected winner must leave the main workspace clean.
                await rollback_workspace_snapshot_async(work_dir, pre_apply_snapshot)
                raise VerificationRejectedError(
                    f"selected candidate #{winner_index} failed verification: {verify_detail}"
                )

        return BestOfNResult(
            winner_index=winner_index,
            selection_reason=reason,
            candidates=candidates,
            verified=verified,
            verify_detail=verify_detail,
        )
    finally:
        await _cleanup_candidates(candidates, work_dir)
