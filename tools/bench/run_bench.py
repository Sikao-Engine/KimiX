"""Isolated benchmark runner for agent tasks (Phase 6 §2.1/§2.9).

Each ``(task, run_idx)`` pair gets its own directory::

    <out_dir>/<task.id>/<run_idx>/
        workspace/        # isolated working directory for the agent + verify
        result.json       # full metrics + config snapshot + metadata
        wire.jsonl        # written by the runner (when it is a real agent)
        token_ledger.jsonl  # optional total-attempt ledger from a real agent
        crash.txt         # written on runner crash/timeout

Public API (pinned by ``tests/test_bench_runner.py``)::

    BenchTask, AgentRunStats, RunResult, load_tasks(path),
    run_bench(tasks, runs_per_task, out_dir, runner, *,
              concurrency=1, config_snapshot=None, token_budgets=None)
"""

from __future__ import annotations

import asyncio
import shutil
import time
import traceback
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson

__all__ = [
    "AgentRunStats",
    "BenchTask",
    "RunResult",
    "atomic_write_json",
    "load_tasks",
    "run_bench",
]

REQUIRED_TASK_KEYS = ("id", "prompt", "verify_command")
_TAIL_CHARS = 4000
_METADATA_FIELDS = ("category", "difficulty", "language", "repo_size", "ambiguity")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BenchTask:
    """One benchmark task definition (JSONL row)."""

    id: str
    prompt: str
    verify_command: str
    timeout_s: int = 300
    setup_commands: list[str] = field(default_factory=list)
    # Stratification metadata (§2.9 task-stratified benchmarks)
    category: str = "general"
    difficulty: str = "medium"
    language: str = "python"
    repo_size: str = "medium"
    ambiguity: str = "low"
    token_budget: int | None = None

    def metadata(self, *, token_budget: int | None = None) -> dict[str, Any]:
        effective_budget = self.token_budget if self.token_budget is not None else token_budget
        return {
            "category": self.category,
            "difficulty": self.difficulty,
            "language": self.language,
            "repo_size": self.repo_size,
            "ambiguity": self.ambiguity,
            "token_budget": effective_budget,
        }


@dataclass(slots=True)
class AgentRunStats:
    """Statistics reported by a runner for one agent execution."""

    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    subagent_tokens: int = 0
    retry_tokens: int = 0
    compaction_tokens: int = 0


@dataclass(slots=True)
class RunResult:
    """Outcome of one ``(task, run_idx)`` benchmark execution."""

    task_id: str
    run_idx: int
    solved: bool = False
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_s: float = 0.0
    error_category: str | None = None
    verify_output_tail: str = ""
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    subagent_tokens: int = 0
    retry_tokens: int = 0
    compaction_tokens: int = 0
    total_tokens: int = 0
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "run_idx": self.run_idx,
            "solved": self.solved,
            "steps": self.steps,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cost_usd": self.cost_usd,
            "subagent_tokens": self.subagent_tokens,
            "retry_tokens": self.retry_tokens,
            "compaction_tokens": self.compaction_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_s": self.elapsed_s,
            "error_category": self.error_category,
            "verify_output_tail": self.verify_output_tail,
            "config_snapshot": dict(self.config_snapshot),
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Small IO helpers
# ---------------------------------------------------------------------------


def _windows_replace(src: Path, dst: Path) -> None:
    """``os.replace`` with retries for transient Windows sharing violations."""
    import os

    last_exc: OSError | None = None
    for attempt in range(5):
        try:
            os.replace(src, dst)
            return
        except OSError as exc:  # pragma: no cover - Windows only race
            last_exc = exc
            if attempt < 4:
                time.sleep(0.02 * (attempt + 1))
    if last_exc is not None:
        raise last_exc


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write *data* as UTF-8 JSON to *path*."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = orjson.dumps(data, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS)
    tmp = path.with_name(f".{path.name}.{time.time_ns()}.tmp")
    try:
        tmp.write_bytes(payload)
        _windows_replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _tail(text: str, limit: int = _TAIL_CHARS) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[-limit:]


def _int_or(raw: Any, default: int = 0) -> int:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    return int(raw)


def _float_or(raw: Any, default: float = 0.0) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    return float(raw)


# ---------------------------------------------------------------------------
# Task loading
# ---------------------------------------------------------------------------


def load_tasks(path: Path | str) -> list[BenchTask]:
    """Load benchmark tasks from a JSONL file.

    Raises ``ValueError("missing required keys: ...")`` when a row lacks
    ``id`` / ``prompt`` / ``verify_command`` and ``ValueError("no tasks ...")``
    when the file contains no task records.
    """
    path = Path(path)
    raw = path.read_bytes()
    tasks: list[BenchTask] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            data = orjson.loads(line)
        except orjson.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"line {line_no} of {path} must be a JSON object")
        missing = [key for key in REQUIRED_TASK_KEYS if not data.get(key)]
        if missing:
            raise ValueError(
                f"missing required keys {', '.join(missing)} on line {line_no} of {path}"
            )
        setup_raw = data.get("setup_commands") or []
        setup_commands = (
            [str(cmd) for cmd in setup_raw] if isinstance(setup_raw, (list, tuple)) else []
        )
        token_budget_raw = data.get("token_budget")
        token_budget = (
            int(token_budget_raw)
            if isinstance(token_budget_raw, (int, float)) and not isinstance(token_budget_raw, bool)
            else None
        )
        tasks.append(
            BenchTask(
                id=str(data["id"]),
                prompt=str(data["prompt"]),
                verify_command=str(data["verify_command"]),
                timeout_s=int(data.get("timeout_s") or 300),
                setup_commands=setup_commands,
                category=str(data.get("category") or "general"),
                difficulty=str(data.get("difficulty") or "medium"),
                language=str(data.get("language") or "python"),
                repo_size=str(data.get("repo_size") or "medium"),
                ambiguity=str(data.get("ambiguity") or "low"),
                token_budget=token_budget,
            )
        )
    if not tasks:
        raise ValueError(f"no tasks found in {path}")
    return tasks


# ---------------------------------------------------------------------------
# Token ledger ingestion (Phase 1 total-attempt accounting)
# ---------------------------------------------------------------------------


def read_token_ledger(path: Path | str) -> dict[str, Any]:
    """Summarize a ``token_ledger.jsonl`` file into total-attempt counters.

    Consumes every ``llm_call`` entry regardless of ``call_kind`` so retries,
    compaction, subagents, reviewers, and abandoned attempts all count toward
    the totals. Returns ``{"entries": 0, ...}`` when the file is missing.
    """
    path = Path(path)
    summary: dict[str, Any] = {
        "entries": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "subagent_tokens": 0,
        "retry_tokens": 0,
        "compaction_tokens": 0,
        "failed_tokens": 0,
    }
    if not path.is_file():
        return summary
    try:
        raw = path.read_bytes()
    except OSError:
        return summary
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = orjson.loads(line)
        except orjson.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        kind = data.get("kind")
        if kind not in (None, "llm_call"):
            continue
        input_other = _int_or(data.get("input_other"))
        cache_read = _int_or(data.get("input_cache_read"))
        cache_creation = _int_or(data.get("input_cache_creation"))
        output = _int_or(data.get("output"))
        reasoning = _int_or(data.get("reasoning"))
        input_tokens = input_other + cache_read + cache_creation
        total = input_tokens + output
        call_kind = str(data.get("call_kind") or "main")
        attempt = data.get("attempt")
        success = data.get("success", True)
        summary["entries"] += 1
        summary["input_tokens"] += input_tokens
        summary["output_tokens"] += output
        summary["cache_read_tokens"] += cache_read
        summary["cache_creation_tokens"] += cache_creation
        summary["reasoning_tokens"] += reasoning
        summary["total_tokens"] += total
        summary["cost_usd"] += _float_or(data.get("cost_usd"))
        if call_kind == "subagent" or data.get("agent_id") is not None:
            summary["subagent_tokens"] += total
        if call_kind == "retry" or (
            isinstance(attempt, (int, float)) and not isinstance(attempt, bool) and attempt > 1
        ):
            summary["retry_tokens"] += total
        if call_kind in {"compaction", "async_compaction", "summarizer"}:
            summary["compaction_tokens"] += total
        if success is False:
            summary["failed_tokens"] += total
    summary["cost_usd"] = round(summary["cost_usd"], 10)
    return summary


def _apply_stats(result: RunResult, stats: AgentRunStats | None, ledger: dict[str, Any]) -> None:
    """Fill token/cost fields from runner stats, preferring total-attempt ledger."""
    if stats is not None:
        result.steps = int(stats.steps or 0)
        result.input_tokens = int(stats.input_tokens or 0)
        result.output_tokens = int(stats.output_tokens or 0)
        result.cache_read_tokens = int(stats.cache_read_tokens or 0)
        result.cache_creation_tokens = int(stats.cache_creation_tokens or 0)
        result.reasoning_tokens = int(stats.reasoning_tokens or 0)
        result.cost_usd = float(stats.cost_usd or 0.0)
        result.subagent_tokens = int(stats.subagent_tokens or 0)
        result.retry_tokens = int(stats.retry_tokens or 0)
        result.compaction_tokens = int(stats.compaction_tokens or 0)
    if ledger.get("entries", 0) > 0:
        # The ledger is the authoritative total-attempt accounting source:
        # it includes subagents, retries, compaction, and failed attempts.
        result.input_tokens = int(ledger["input_tokens"])
        result.output_tokens = int(ledger["output_tokens"])
        result.cache_read_tokens = int(ledger["cache_read_tokens"])
        result.cache_creation_tokens = int(ledger["cache_creation_tokens"])
        result.reasoning_tokens = int(ledger["reasoning_tokens"])
        result.cost_usd = float(ledger["cost_usd"])
        result.subagent_tokens = int(ledger["subagent_tokens"])
        result.retry_tokens = int(ledger["retry_tokens"])
        result.compaction_tokens = int(ledger["compaction_tokens"])
        result.total_tokens = int(ledger["total_tokens"])
    else:
        result.total_tokens = result.input_tokens + result.output_tokens


# ---------------------------------------------------------------------------
# Process execution
# ---------------------------------------------------------------------------


async def _run_shell_command(command: str, cwd: Path, timeout_s: float) -> tuple[int, str]:
    """Run *command* in *cwd* through the platform shell; return (rc, output)."""
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    except (OSError, NotImplementedError) as exc:
        return -1, f"failed to start command: {exc}"
    timeout = max(1.0, float(timeout_s or 0))
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:  # pragma: no cover - race
            pass
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        except Exception:  # noqa: BLE001 - best-effort reap
            stdout = b""
        text = (stdout or b"").decode("utf-8", errors="replace")
        return -9, text + f"\ncommand timed out after {timeout:g}s"
    rc = proc.returncode if proc.returncode is not None else -1
    return rc, (stdout or b"").decode("utf-8", errors="replace")


def _resolve_budget(
    task: BenchTask, token_budgets: int | Mapping[str, Any] | None
) -> int | None:
    if task.token_budget is not None:
        return task.token_budget
    if token_budgets is None:
        return None
    if isinstance(token_budgets, Mapping):
        for key in (task.id, "default"):
            raw = token_budgets.get(key)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                return int(raw)
        return None
    if isinstance(token_budgets, (int, float)) and not isinstance(token_budgets, bool):
        return int(token_budgets)
    return None


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


RunnerFn = Callable[[str, Path, Path, int], Awaitable[AgentRunStats]]


async def _run_one(
    task: BenchTask,
    run_idx: int,
    out_dir: Path,
    runner: RunnerFn,
    *,
    config_snapshot: dict[str, Any],
    token_budgets: int | Mapping[str, Any] | None,
) -> RunResult:
    run_dir = out_dir / task.id / str(run_idx)
    work_dir = run_dir / "workspace"
    # Fresh, isolated workspace for every run.
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    metadata = task.metadata(token_budget=_resolve_budget(task, token_budgets))
    result = RunResult(
        task_id=task.id,
        run_idx=run_idx,
        config_snapshot=dict(config_snapshot),
        metadata=metadata,
    )
    started = time.perf_counter()

    def _finish() -> RunResult:
        result.elapsed_s = max(0.0, time.perf_counter() - started)
        atomic_write_json(run_dir / "result.json", result.to_dict())
        return result

    # 1. Setup commands -----------------------------------------------------
    for setup_cmd in task.setup_commands:
        rc, output = await _run_shell_command(setup_cmd, work_dir, task.timeout_s)
        if rc != 0:
            result.solved = False
            result.error_category = "setup_failed"
            result.verify_output_tail = _tail(
                f"setup command failed: {setup_cmd} (exit {rc})\n{output}"
            )
            return _finish()

    # 2. Runner (crash-isolated) --------------------------------------------
    stats: AgentRunStats | None = None
    try:
        stats = await asyncio.wait_for(
            runner(task.prompt, work_dir, run_dir, task.timeout_s),
            timeout=max(1.0, float(task.timeout_s or 300)),
        )
    except asyncio.TimeoutError:
        crash_text = f"TimeoutError: runner exceeded timeout_s={task.timeout_s}\n"
        try:
            (run_dir / "crash.txt").write_text(crash_text, encoding="utf-8")
        except OSError:
            pass
        result.solved = False
        result.error_category = "timeout"
        result.verify_output_tail = _tail(crash_text)
        return _finish()
    except Exception as exc:  # noqa: BLE001 — one crash must never abort siblings
        crash_text = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        try:
            (run_dir / "crash.txt").write_text(crash_text, encoding="utf-8")
        except OSError:
            pass
        result.solved = False
        result.error_category = "crash"
        result.verify_output_tail = _tail(crash_text)
        return _finish()

    ledger = read_token_ledger(run_dir / "token_ledger.jsonl")
    _apply_stats(result, stats, ledger)

    # 3. Verify command ------------------------------------------------------
    rc, output = await _run_shell_command(task.verify_command, work_dir, task.timeout_s)
    result.verify_output_tail = _tail(output)
    if rc == 0:
        result.solved = True
        result.error_category = None
    else:
        result.solved = False
        result.error_category = "unsolved"
    return _finish()


async def run_bench(
    tasks: Sequence[BenchTask],
    runs_per_task: int,
    out_dir: Path | str,
    runner: RunnerFn,
    *,
    concurrency: int = 1,
    config_snapshot: dict[str, Any] | None = None,
    token_budgets: int | Mapping[str, Any] | None = None,
) -> list[RunResult]:
    """Run every task ``runs_per_task`` times with bounded concurrency."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    snapshot = dict(config_snapshot or {})
    semaphore = asyncio.Semaphore(max(1, int(concurrency or 1)))

    async def _guarded(task: BenchTask, run_idx: int) -> RunResult:
        async with semaphore:
            try:
                return await _run_one(
                    task,
                    run_idx,
                    out_path,
                    runner,
                    config_snapshot=snapshot,
                    token_budgets=token_budgets,
                )
            except Exception as exc:  # noqa: BLE001 — final crash isolation net
                run_dir = out_path / task.id / str(run_idx)
                run_dir.mkdir(parents=True, exist_ok=True)
                crash_text = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                try:
                    (run_dir / "crash.txt").write_text(crash_text, encoding="utf-8")
                except OSError:
                    pass
                metadata = task.metadata(token_budget=_resolve_budget(task, token_budgets))
                result = RunResult(
                    task_id=task.id,
                    run_idx=run_idx,
                    solved=False,
                    error_category="crash",
                    verify_output_tail=_tail(crash_text),
                    config_snapshot=dict(snapshot),
                    metadata=metadata,
                )
                try:
                    atomic_write_json(run_dir / "result.json", result.to_dict())
                except OSError:
                    pass
                return result

    coros = [
        _guarded(task, run_idx)
        for task in tasks
        for run_idx in range(max(0, int(runs_per_task)))
    ]
    if not coros:
        return []
    return list(await asyncio.gather(*coros))
