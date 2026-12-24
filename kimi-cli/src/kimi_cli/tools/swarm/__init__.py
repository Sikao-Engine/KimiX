"""AgentSwarm tool for dispatching parallel sub-agent tasks."""
from __future__ import annotations

import asyncio
import contextlib
import html
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import orjson
import regex as re

from kimi_cli.session import Session
from kimi_cli.tools import SkipThisTool
from kimi_cli.utils.io import atomic_write_bytes_async
from pydantic import BaseModel, Field, model_validator

from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

# NOTE: ``kimi_cli`` must not import ``kimix`` at module load (``kimix`` depends
# on ``kimi_cli``).  The SDK ``kimi_agent_sdk`` package imports ``kimi_cli.app``,
# which would also form an import cycle, so all ``kimix.*`` and
# ``kimi_agent_sdk``-only symbols are imported lazily inside the functions that
# use them (``base``, ``utils``, ``SystemPromptType``, ``_AgentConversationCollector``).
# ``MessageType`` was only ever used in parameter annotations, which are strings
# under ``from __future__ import annotations``, so it needs no import at all.


def _subagent_type_map() -> dict:
    """Return the subagent-type -> ``SystemPromptType`` map, built lazily.

    ``SystemPromptType`` comes from ``kimix.utils.system_prompt``, so it cannot
    be referenced at module scope; import it here on first use.
    """
    from kimix.utils.system_prompt import SystemPromptType

    return {
        "coder": SystemPromptType.Worker,
        "explore": SystemPromptType.Reader,
        "plan": SystemPromptType.TodoMaker,
    }

#: Default policy cap (``scope.max_subagents`` in ``.kimix/config.json``).
#: The old unconstrained 128 default was replaced with 16; a repository
#: may raise it up to ``_HARD_MAX_SUB_AGENTS``.
_MAX_SUB_AGENTS = 16
_HARD_MAX_SUB_AGENTS = 128
_DEFAULT_BURST = 5
_DEFAULT_INTERVAL_SECONDS = 0.7
_MAX_RETRIES = 3
_RETRY_BASE_SECONDS = 1.0


@dataclass
class SwarmTask:
    """A single sub-agent task."""

    prompt: str
    agent_id: str | None
    index: int


class SwarmSubagentResult:
    """Result of a single sub-agent task."""

    def __init__(
        self,
        index: int,
        agent_id: str,
        output: str,
        success: bool,
        error: str | None = None,
        elapsed: float | None = None,
    ):
        self.index = index
        self.agent_id = agent_id
        self.output = output
        self.success = success
        self.error = error
        self.elapsed = elapsed


class AgentSwarmParams(BaseModel):
    """Parameters for the AgentSwarm tool."""

    description: str = Field(description="Short description of the whole swarm.")
    mode: Literal["fanout", "parallel_sample"] = Field(
        default="fanout",
        description="'fanout' (default): run one sub-agent per item. "
        "'parallel_sample': run the same task N times in isolated workspaces, "
        "select and apply the best result (best-of-N).",
    )
    sample_n: int | None = Field(
        default=None,
        description="Sample count for mode='parallel_sample' (default 4).",
    )
    selector: Literal["self_eval", "majority"] | None = Field(
        default=None,
        description="Selection strategy for mode='parallel_sample' (default 'self_eval').",
    )
    verify_command: str | None = Field(
        default=None,
        description=
        "Optional verification command for mode='parallel_sample'. Runs inside "
        "each candidate's isolated workspace before selection and in the main "
        "workspace after applying the winner (non-zero exit rejects and rolls back). "
        "When omitted, auto-discovers .kimix/config.json verify_commands/test_commands "
        "or the repo test runner, else syntax/parse-checks changed files.",
    )
    subagent_type: str = Field(
        default="coder",
        description="Sub-agent type: 'coder', 'explore', 'plan', or a custom registered type.",
    )
    prompt_template: str | None = Field(
        default=None,
        description="Prompt template containing {{item}}. Mutually exclusive with prompt_prefix.",
    )
    prompt_prefix: str | None = Field(
        default=None,
        description="Text prepended to each item; alternative to prompt_template (mutually exclusive).",
    )
    prompt_suffix: str | None = Field(
        default=None,
        description="Text appended after each item (with prompt_prefix).",
    )
    items: list[str] = Field(
        default_factory=list,
        description="Items substituted into the template/prefix (>=2 in fanout mode).",
    )
    resume_agent_ids: dict[str, str] | None = Field(
        default=None,
        description="agent_id -> new prompt, to resume failed sub-agents with adjusted prompts.",
    )

    @model_validator(mode="after")
    def _validate(self) -> "AgentSwarmParams":
        if self.mode == "parallel_sample":
            if self.sample_n is not None and self.sample_n < 1:
                raise ValueError("sample_n must be >= 1.")
            _require_exactly_one_prompt_source(
                self.prompt_template is not None,
                self.prompt_prefix is not None,
                mode_hint=(
                    "parallel_sample mode requires the task prompt via prompt_template "
                    "or prompt_prefix (+prompt_suffix)."
                ),
            )
            return self
        resume_count = len(self.resume_agent_ids) if self.resume_agent_ids else 0
        if len(self.items) < 2 and resume_count == 0:
            raise ValueError("Provide at least 2 items or resume_agent_ids.")
        total = len(self.items) + resume_count
        if total > _HARD_MAX_SUB_AGENTS:
            raise ValueError(f"Max {_HARD_MAX_SUB_AGENTS} sub-agents per swarm.")
        has_template = bool(self.prompt_template and "{{item}}" in self.prompt_template)
        _require_exactly_one_prompt_source(
            has_template,
            self.prompt_prefix is not None,
            mode_hint="Set prompt_template containing {{item}}, or set prompt_prefix.",
        )
        # (The former trailing `if has_template and "{{item}}" not in
        # self.prompt_template:` raise was unreachable: `has_template` is only
        # truthy when the placeholder IS present. Removed as dead code, F-47.)
        return self


class _RateLimiter:
    """Simple token-bucket rate limiter.

    Starts with ``burst`` tokens and refills 1 token every ``interval``
    seconds, capped at ``burst``.  The first ``burst`` acquisitions are
    therefore immediate.
    """

    def __init__(self, burst: int, interval: float) -> None:
        self.burst = burst
        self.interval = interval
        self._tokens = float(burst)
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            self._tokens = min(
                self.burst, self._tokens + (now - self._last) / self.interval
            )
            if self._tokens < 1:
                wait_seconds = (1 - self._tokens) * self.interval
                await asyncio.sleep(wait_seconds)
                now = time.monotonic()
                self._tokens = min(
                    self.burst, self._tokens + (now - self._last) / self.interval
                )
            self._tokens -= 1
            self._last = time.monotonic()


class AgentSwarm(CallableTool2):
    name: str = "workflow"
    first_class: ClassVar[bool] = False
    brief_description: ClassVar[str] = "Run parallel subagent fan-out or best-of-N sampling."
    description: str = (
        "Dispatch parallel subagents for homogeneous fan-out or isolated best-of-N sampling. "
        "In 'fanout' mode, split the request into independent items, provide a prompt "
        "template containing {{item}} plus an items list (or prompt_prefix/prompt_suffix), "
        "and receive an aggregated XML result. In 'parallel_sample' mode, the same task is "
        "run N times in isolated workspaces and the best verified result is selected and "
        "applied. Use for work that fans out across many independent pieces (file audits, "
        "migrations, multi-angle research)."
    )
    params: type[BaseModel] = AgentSwarmParams

    def __init__(self, session: Session):
        super().__init__()
        self._session = session
        if not session.custom_data.get("is_swarm_session"):
            raise SkipThisTool()

    async def __call__(self, params: AgentSwarmParams) -> ToolReturnValue:
        # Recursive guard: sub-agents must not spawn further swarms.
        if self._session.custom_config.get("is_sub_agent"):
            return ToolError(
                output="",
                message="Recursive sub-agent swarm call detected.",
                brief="sub-agent recursively called workflow",
            )

        # Enforce a single AgentSwarm call per response.
        if self._session.custom_data.get("agent_swarm_in_flight"):
            return ToolError(
                output="",
                message="Another workflow call is already in progress.",
                brief="concurrent workflow call rejected",
            )

        self._session.custom_data["agent_swarm_in_flight"] = True
        try:
            return await self._execute(params)
        finally:
            self._session.custom_data.pop("agent_swarm_in_flight", None)

    async def _enforce_subagent_policy(self, params: AgentSwarmParams) -> ToolReturnValue | None:
        """Enforce ``scope.max_subagents`` from the repo policy (default 16)."""
        try:
            from kimi_cli.repo.policy import policy_max_subagents

            parent_work_dir = getattr(self._session, "work_dir", None)
            limit = policy_max_subagents(
                str(parent_work_dir) if parent_work_dir is not None else None
            )
        except Exception:
            limit = _MAX_SUB_AGENTS
        if params.mode == "parallel_sample":
            requested = int(params.sample_n or 0)
            if requested > limit:
                return ToolError(
                    output="",
                    message=(
                        f"Max {limit} sub-agents per swarm "
                        "(scope.max_subagents in .kimix/config.json)."
                    ),
                    brief="swarm exceeds max_subagents",
                )
            return None
        total = len(params.items) + (
            len(params.resume_agent_ids) if params.resume_agent_ids else 0
        )
        if total > limit:
            return ToolError(
                output="",
                message=(
                    f"Max {limit} sub-agents per swarm "
                    "(scope.max_subagents in .kimix/config.json)."
                ),
                brief="swarm exceeds max_subagents",
            )
        return None

    async def _execute(self, params: AgentSwarmParams) -> ToolReturnValue:
        policy_error = await self._enforce_subagent_policy(params)
        if policy_error is not None:
            return policy_error
        # Budget guard: refuse to spawn a swarm batch once the hard task budget
        # is exhausted.
        reason = _budget_block_reason(self._session)
        if reason:
            return ToolError(output="", message=reason, brief="budget exhausted")
        if params.mode == "parallel_sample":
            return await self._execute_parallel_sample(params)
        expanded_prompts = _expand_template(
            params.prompt_template, params.items,
            prefix=params.prompt_prefix, suffix=params.prompt_suffix,
        )
        _validate_uniqueness(expanded_prompts)

        tasks: list[SwarmTask] = [
            SwarmTask(prompt=prompt, agent_id=None, index=index)
            for index, prompt in enumerate(expanded_prompts)
        ]
        if params.resume_agent_ids:
            offset = len(tasks)
            for rel_index, (agent_id, prompt) in enumerate(
                params.resume_agent_ids.items()
            ):
                tasks.append(
                    SwarmTask(prompt=prompt, agent_id=agent_id, index=offset + rel_index)
                )

        results = await _run_swarm(tasks, params.subagent_type, self._session)
        results.sort(key=lambda r: r.index)
        return ToolOk(output=_render_results(results, params.description))

    async def _execute_parallel_sample(self, params: AgentSwarmParams) -> ToolReturnValue:
        """Best-of-N: sample the same task N times, select, apply, report."""
        from kaos.path import KaosPath

        import kimix.utils as utils
        from kimi_cli.tools.swarm import best_of_n as bon
        from kimi_cli.tools.subagent import _AgentConversationCollector

        if params.prompt_template is not None:
            task_prompt = params.prompt_template.replace("{{item}}", "").strip()
        else:
            task_prompt = f"{params.prompt_prefix or ''}{params.prompt_suffix or ''}".strip()

        n = params.sample_n if params.sample_n is not None else 4
        strategy = params.selector or "self_eval"
        parent = self._session
        subagent_type = params.subagent_type

        parent_work_dir = getattr(parent, "work_dir", None)
        work_dir = (
            Path(str(parent_work_dir))
            if parent_work_dir is not None
            else Path(str(KaosPath.cwd()))
        )
        parent_custom_config = getattr(parent, "custom_config", None)
        config_json = (
            parent_custom_config.get("config_json")
            if isinstance(parent_custom_config, dict)
            else None
        )
        verify_commands = _resolve_verify_commands(
            params.verify_command, work_dir, config_json
        )
        verifier = _ObjectiveVerifier(verify_commands)

        async def _sample_runner(prompt: str, worker_dir: Path) -> tuple[str, int, int]:
            """Run one sample as a sub-agent rooted in the worker workspace."""
            budget_reason = _budget_block_reason(parent)
            if budget_reason:
                raise RuntimeError(budget_reason)
            task = SwarmTask(prompt=prompt, agent_id=None, index=0)
            session, session_id, resolved_prompt = await _resolve_subagent_session(
                task,
                subagent_type,
                parent,
                work_dir_override=worker_dir,
            )
            collector = _AgentConversationCollector()
            collector.finalize_user_turn(resolved_prompt)
            from kimi_cli.soul.token_ledger import ledger_from_session

            ledger = ledger_from_session(session) or ledger_from_session(parent)
            start_ts = time.time()
            try:
                await utils.prompt_async(
                    prompt_str=resolved_prompt,
                    session=session,
                    output_function=lambda text, msg_type: collector.consume(text, msg_type) if text else None,
                    info_print=False,
                    merge_wire_messages=True,
                    format_output=True,
                )
                report = collector.finalize_assistant_turn() or "(no text output)"
                steps = 0
                output_tokens = 0
                if ledger is not None:
                    try:
                        slice_totals = ledger.totals(agent_id=session_id, since_ts=start_ts)
                        steps = slice_totals.calls
                        output_tokens = slice_totals.output
                    except Exception:
                        steps = 0
                        output_tokens = 0
                return report, steps, output_tokens
            finally:
                with contextlib.suppress(Exception):
                    await utils.close_session_async(session)

        async def _selector(prompt: str, review_text: str) -> int:
            """Read-only model selector (agent_readonly.json + Reader)."""
            import kimix.base as base
            from kimix.utils.system_prompt import SystemPromptType

            review_prompt = (
                "You are reviewing multiple candidate solutions for the same task.\n\n"
                f"Task:\n{prompt}\n\n{review_text}\n\n"
                "Use the objective check summaries (passed/failed, exit code, "
                "changed files) as primary evidence: treat failing checks as "
                "disqualifying unless every candidate failed.\n"
                "Reply with ONLY the integer index of the best candidate "
                "(most correct, complete, and verified). No explanation."
            )
            task = SwarmTask(prompt=review_prompt, agent_id=None, index=0)
            session, _session_id, resolved_prompt = await _resolve_subagent_session(
                task,
                subagent_type,
                parent,
                work_dir_override=work_dir,
                agent_file_override=base._default_agent_file_dir / "agent_readonly.json",
                agent_type_override=SystemPromptType.Reader,
            )
            collector = _AgentConversationCollector()
            collector.finalize_user_turn(resolved_prompt)
            try:
                _mark_session_read_only(session)
                await utils.prompt_async(
                    prompt_str=resolved_prompt,
                    session=session,
                    output_function=lambda text, msg_type: collector.consume(text, msg_type) if text else None,
                    info_print=False,
                    merge_wire_messages=True,
                    format_output=True,
                )
                report = collector.finalize_assistant_turn() or ""
            finally:
                with contextlib.suppress(Exception):
                    await utils.close_session_async(session)
            import regex as _re

            match = _re.search(r"-?\d+", report)
            return int(match.group(0)) if match else 0

        async def _verify_candidate(candidate: bon.SampleCandidate) -> tuple[bool, str]:
            return await verifier.verify(candidate.work_dir, candidate.changed_files)

        async def _verify_applied(
            applied_work_dir: Path, winner: bon.SampleCandidate
        ) -> tuple[bool, str]:
            return await verifier.verify(applied_work_dir, winner.changed_files)

        try:
            result = await bon.best_of_n(
                task_prompt,
                work_dir,
                _sample_runner,
                _selector,
                n=n,
                strategy=strategy,
                verify_fn=_verify_applied,
                candidate_verify_fn=_verify_candidate,
            )
        except bon.AllCandidatesFailedError as exc:
            return ToolError(output="", message=str(exc), brief="all samples failed")
        except bon.VerificationRejectedError as exc:
            return ToolError(output="", message=str(exc), brief="selected sample failed verification")

        lines = [
            "<best_of_n_result>",
            f"  <description>{_xml_escape(params.description)}</description>",
            f"  <samples>{len(result.candidates)}</samples>",
            f"  <winner>{result.winner_index}</winner>",
            f"  <selection>{_xml_escape(result.selection_reason)}</selection>",
        ]
        for candidate in result.candidates:
            status = "ok" if candidate.success else f"failed: {_xml_escape(candidate.error or '')}"
            lines.append(
                f'  <candidate index="{candidate.index}" status="{_xml_escape(status)}"/>'
            )
        lines.append("</best_of_n_result>")
        return ToolOk(output="\n".join(lines))


def _expand_template(template: str | None, items: list[str], prefix: str | None = None, suffix: str | None = None) -> list[str]:
    if template is not None and "{{item}}" in template:
        return [template.replace("{{item}}", item) for item in items]
    elif prefix is not None:
        suffix_str = suffix or ""
        return [f"{prefix}{item}{suffix_str}" for item in items]
    return list(items)


def _validate_uniqueness(prompts: list[str]) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for prompt in prompts:
        if prompt in seen:
            duplicates.add(prompt)
        seen.add(prompt)
    if duplicates:
        raise ValueError(f"Expanded prompts must be unique; duplicates: {duplicates}")


def _xml_escape(text: str) -> str:
    return html.escape(text, quote=True)


def _render_results(results: list[SwarmSubagentResult], description: str) -> str:
    success_count = sum(1 for r in results if r.success)
    failed_count = len(results) - success_count
    lines: list[str] = ["<agent_swarm_result>"]
    lines.append(f"  <description>{_xml_escape(description)}</description>")
    lines.append(f"  <total>{len(results)}</total>")
    lines.append(f"  <succeeded>{success_count}</succeeded>")
    lines.append(f"  <failed>{failed_count}</failed>")
    if failed_count > 0:
        lines.append(
            "  <resume_hint>Re-run with resume_agent_ids mapping failed agent IDs "
            "to adjusted prompts.</resume_hint>"
        )
    lines.append("  <subagents>")
    for result in results:
        success_str = "true" if result.success else "false"
        elapsed_str = f'{result.elapsed:.1f}s' if result.elapsed else '-'
        lines.append(
            f'    <subagent id="{_xml_escape(result.agent_id)}" index="{result.index}" '
            f'success="{success_str}" elapsed="{elapsed_str}">'
        )
        lines.append(f"      <output>{_xml_escape(result.output)}</output>")
        if result.error:
            lines.append(f"      <error>{_xml_escape(result.error)}</error>")
        lines.append("    </subagent>")
    lines.append("  </subagents>")
    lines.append("</agent_swarm_result>")
    return "\n".join(lines)


async def _run_swarm(
    tasks: list[SwarmTask], subagent_type: str, parent_session: Session
) -> list[SwarmSubagentResult]:
    raw_max = os.environ.get("KIMI_CODE_AGENT_SWARM_MAX_CONCURRENCY")
    if raw_max is not None:
        try:
            max_concurrency = max(1, int(raw_max))
        except ValueError:
            max_concurrency = _DEFAULT_BURST
    else:
        max_concurrency = _DEFAULT_BURST

    semaphore = asyncio.Semaphore(max_concurrency)
    rate_limiter = _RateLimiter(
        burst=min(_DEFAULT_BURST, max_concurrency),
        interval=_DEFAULT_INTERVAL_SECONDS,
    )

    async def _run_one(task: SwarmTask) -> SwarmSubagentResult:
        await rate_limiter.acquire()
        async with semaphore:
            # BudgetGuard: refuse to launch a new worker once the task
            # budget is exhausted (mid-batch workers included).
            budget_reason = _budget_block_reason(parent_session)
            if budget_reason:
                return SwarmSubagentResult(
                    index=task.index,
                    agent_id=task.agent_id or "unknown",
                    output="",
                    success=False,
                    error=budget_reason,
                )
            return await _run_subagent_task(task, subagent_type, parent_session)

    coroutines = [_run_one(task) for task in tasks]
    return await asyncio.gather(*coroutines)


def _is_rate_limit_error(exc: Exception) -> bool:
    """Best-effort detection of rate-limit / capacity errors."""
    text = f"{type(exc).__name__} {exc}".lower()
    return any(
        marker in text
        for marker in (
            "rate limit",
            "rate-limit",
            "too many requests",
            "429",
            "capacity",
            "throttled",
            "quota exceeded",
        )
    )


async def _run_subagent_task(
    task: SwarmTask, subagent_type: str, parent_session: Session
) -> SwarmSubagentResult:
    import kimix.utils as utils
    from kimi_cli.tools.subagent import _AgentConversationCollector

    session: Session | None = None
    session_id: str | None = task.agent_id
    last_error: Exception | None = None
    start_time = time.monotonic()
    try:
        session, session_id, task_prompt = await _resolve_subagent_session(
            task, subagent_type, parent_session
        )

        for attempt in range(_MAX_RETRIES + 1):
            collector = _AgentConversationCollector()
            collector.finalize_user_turn(task_prompt)

            def output_function(text: str, msg_type: MessageType) -> None:
                if text:
                    collector.consume(text, msg_type)

            try:
                await utils.prompt_async(
                    prompt_str=task_prompt,
                    session=session,
                    output_function=output_function,
                    info_print=False,
                    merge_wire_messages=True,
                    format_output=True,
                )
                output_text = collector.finalize_assistant_turn()
                if not output_text:
                    output_text = "(no text output)"
                elapsed = time.monotonic() - start_time
                return SwarmSubagentResult(
                    index=task.index,
                    agent_id=session_id,
                    output=output_text,
                    success=True,
                    elapsed=elapsed,
                )
            except Exception as exc:
                last_error = exc
                if attempt < _MAX_RETRIES and _is_rate_limit_error(exc):
                    await asyncio.sleep(_RETRY_BASE_SECONDS * (2**attempt))
                    continue
                raise

        # Unreachable; satisfies type checker.
        raise last_error or RuntimeError("sub-agent task failed")
    except Exception as exc:
        elapsed = time.monotonic() - start_time
        return SwarmSubagentResult(
            index=task.index,
            agent_id=session_id or task.agent_id or "unknown",
            output=str(exc),
            success=False,
            error=str(exc),
            elapsed=elapsed,
        )
    finally:
        if session is not None:
            with contextlib.suppress(Exception):
                await utils.close_session_async(session)


async def _resolve_subagent_session(
    task: SwarmTask,
    subagent_type: str,
    parent_session: Session,
    *,
    work_dir_override: Path | None = None,
    agent_file_override: Path | None = None,
    agent_type_override: Any | None = None,
) -> tuple[Session, str, str]:
    import kimix.base as base
    import kimix.utils as utils
    from kimi_cli.soul.token_ledger import ledger_from_session
    from kimix.utils.system_prompt import SystemPromptType

    custom_config = parent_session.custom_config
    chat_provider = custom_config.get("chat_provider")
    default_sub_provider = (
        base.get_default_sub_provider("sub_agent")
        or custom_config.get("provider_dict", base._default_provider)
    )

    session_id = task.agent_id or str(uuid.uuid4())
    agent_type = (
        agent_type_override
        if agent_type_override is not None
        else _subagent_type_map().get(subagent_type, SystemPromptType.Worker)
    )
    agent_file = (
        agent_file_override
        if agent_file_override is not None
        else base._default_agent_file_dir / "agent_subagent.json"
    )

    # Offload very long prompts to a temp file, matching the Agent tool pattern.
    prompt_bytes = task.prompt.encode("utf-8")
    if len(prompt_bytes) > 100 * 1024:
        cache_dir = Path(".kimix_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        temp_path = cache_dir / f"prompt_{uuid.uuid4().hex}.md"
        await atomic_write_bytes_async(temp_path, prompt_bytes)
        task_prompt = f"Please read the task from `{temp_path}` and execute it."
    else:
        task_prompt = task.prompt

    if work_dir_override is not None:
        from kaos.path import KaosPath

        session_work_dir: Any = KaosPath(str(work_dir_override))
    else:
        session_work_dir = parent_session.work_dir

    parent_ledger = ledger_from_session(parent_session)
    session = await utils._create_session_async(
        session_id=session_id,
        work_dir=session_work_dir,
        agent_file=agent_file,
        agent_type=agent_type,
        provider_dict=default_sub_provider,
        chat_provider=chat_provider,
        resume=task.agent_id is not None,
        anonymous=False,
        token_ledger=parent_ledger,
        token_ledger_agent_id=session_id,
        token_ledger_call_kind="subagent",
    )

    sub_custom_config = session.get_custom_config()
    if sub_custom_config is not None:
        sub_custom_config["is_sub_agent"] = True

    return session, session_id, task_prompt


def _soul_from_session(session: Any) -> Any:
    """Best-effort lookup of the KimiSoul owning a kimix SDK session."""
    try:
        cli = getattr(session, "_cli", None)
        return getattr(cli, "soul", None)
    except Exception:
        return None


def _budget_block_reason(session: Any) -> str | None:
    """Return a block message when the BudgetGuard is exhausted.

    Checks the owning soul's ``budget_dispatch_block_reason`` hook first and
    falls back to the raw ``_budget_guard.check()`` decision so swarm workers
    cannot blow past ``task_token_budget``.
    """
    try:
        soul = _soul_from_session(session)
        if soul is None:
            return None
        hook = getattr(soul, "budget_dispatch_block_reason", None)
        if callable(hook):
            reason = hook()
            if isinstance(reason, str) and reason.strip():
                return reason.strip()
        guard = getattr(soul, "_budget_guard", None)
        if guard is not None:
            check = getattr(guard, "check", None)
            if callable(check):
                decision = check()
                if getattr(decision, "kind", None) == "hard":
                    message = getattr(decision, "message", "") or ""
                    if message.strip():
                        return message.strip()
                    return (
                        "[budget-exhausted] Task budget exhausted; refusing to "
                        "spawn more subagents."
                    )
    except Exception:
        return None
    return None


def _mark_session_read_only(session: Any) -> None:
    """Best-effort read-only lock for the selector sub-agent session.

    The selector runs with ``agent_readonly.json`` + ``SystemPromptType.Reader``
    (no shell/python tools); marking its Runtime read-only additionally blocks
    write/edit at the toolset guard so it can never modify the workspace.
    """
    try:
        cli = getattr(session, "_cli", None)
        runtime = getattr(cli, "_runtime", None)
        if runtime is None:
            runtime = getattr(getattr(cli, "soul", None), "runtime", None)
        if runtime is not None:
            runtime.read_only = True
        custom_data = getattr(session, "custom_data", None)
        if isinstance(custom_data, dict):
            custom_data["is_selector"] = True
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Objective verification for parallel_sample (best-of-N)
# ---------------------------------------------------------------------------

_PARSEABLE_VERIFY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".pyw",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".xml",
        ".js",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
    }
)

_VERIFY_TIMEOUT_SECONDS = 300.0


def _normalize_verify_commands(raw: Any) -> list[str | list[str]]:
    """Normalize a config value (str | list[str] | list[list[str]]) to commands."""
    if isinstance(raw, str):
        stripped = raw.strip()
        return [stripped] if stripped else []
    if isinstance(raw, (list, tuple)):
        commands: list[str | list[str]] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                commands.append(item.strip())
            elif (
                isinstance(item, (list, tuple))
                and item
                and all(isinstance(part, str) for part in item)
            ):
                commands.append([str(part) for part in item])
        return commands
    return []


def _read_repo_config_json(work_dir: Path) -> dict[str, Any]:
    cfg_path = work_dir / ".kimix" / "config.json"
    try:
        if cfg_path.is_file():
            data = orjson.loads(cfg_path.read_bytes())
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def _discover_repo_test_commands(work_dir: Path) -> list[str | list[str]]:
    """Best-effort discovery of the repository's own test runner."""
    commands: list[str | list[str]] = []
    try:
        package_json = work_dir / "package.json"
        if package_json.is_file():
            data = orjson.loads(package_json.read_bytes())
            scripts = data.get("scripts") if isinstance(data, dict) else None
            test_script = scripts.get("test") if isinstance(scripts, dict) else None
            if (
                isinstance(test_script, str)
                and test_script.strip()
                and "no test specified" not in test_script
            ):
                manager = "npm"
                if (work_dir / "pnpm-lock.yaml").exists():
                    manager = "pnpm"
                elif (work_dir / "yarn.lock").exists():
                    manager = "yarn"
                elif (work_dir / "bun.lockb").exists() or (work_dir / "bun.lock").exists():
                    manager = "bun"
                commands.append([manager, "test"])

        pytest_configured = False
        pyproject = work_dir / "pyproject.toml"
        if pyproject.is_file():
            try:
                if "[tool.pytest" in pyproject.read_text(encoding="utf-8", errors="replace"):
                    pytest_configured = True
            except OSError:
                pass
        if not pytest_configured:
            for cfg in ("pytest.ini", "tox.ini", "setup.cfg"):
                cfg_path = work_dir / cfg
                if not cfg_path.is_file():
                    continue
                try:
                    text = cfg_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                if (
                    cfg == "pytest.ini"
                    or "[pytest]" in text
                    or "[tool:pytest]" in text
                ):
                    pytest_configured = True
                    break
        if not pytest_configured and (work_dir / "tests").is_dir():
            try:
                pytest_configured = any((work_dir / "tests").glob("test_*.py"))
            except OSError:
                pytest_configured = False
        if pytest_configured:
            commands.append([sys.executable, "-m", "pytest", "-q"])

        if (work_dir / "Cargo.toml").is_file():
            commands.append(["cargo", "test"])
        if (work_dir / "go.mod").is_file():
            commands.append(["go", "test", "./..."])
        makefile = work_dir / "Makefile"
        if makefile.is_file():
            try:
                if re.search(
                    r"(?m)^test\s*:", makefile.read_text(encoding="utf-8", errors="replace")
                ):
                    commands.append(["make", "test"])
            except OSError:
                pass
    except Exception:
        pass
    return commands


def _resolve_verify_commands(
    explicit: str | None, work_dir: Path, config_json: Any
) -> list[str | list[str]]:
    """Resolve verification commands: explicit > repo config > repo runner > [] .

    An empty list means the verifier falls back to syntax/parse verification of
    the changed files.
    """
    if isinstance(explicit, str) and explicit.strip():
        return [explicit.strip()]
    commands: list[str | list[str]] = []
    cfg_dict = config_json if isinstance(config_json, dict) else {}
    for key in ("verify_commands", "test_commands"):
        if key in cfg_dict:
            commands.extend(_normalize_verify_commands(cfg_dict.get(key)))
    if commands:
        return commands
    repo_cfg = _read_repo_config_json(work_dir)
    for key in ("verify_commands", "test_commands"):
        if key in repo_cfg:
            commands.extend(_normalize_verify_commands(repo_cfg.get(key)))
    if commands:
        return commands
    return _discover_repo_test_commands(work_dir)


def _command_label(command: str | list[str]) -> str:
    label = " ".join(command) if isinstance(command, (list, tuple)) else str(command)
    label = " ".join(label.split())
    return label[:200]


def _truncate_verify_output(output: str, limit: int = 2000) -> str:
    text = (output or "").strip()
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head - 32
    return f"{text[:head]}\n... (truncated {len(text) - limit} chars) ...\n{text[-tail:]}"


def _run_verify_command_sync(
    command: str | list[str], work_dir: Path, timeout: float
) -> tuple[int | None, str]:
    try:
        if isinstance(command, (list, tuple)):
            completed = subprocess.run(
                [str(part) for part in command],
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        else:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        output = completed.stdout or ""
        if completed.stderr:
            output = f"{output}\n{completed.stderr}" if output else completed.stderr
        return completed.returncode, output
    except subprocess.TimeoutExpired as exc:
        parts: list[str] = [f"timed out after {timeout:.0f}s"]
        for stream in (exc.stdout, exc.stderr):
            if isinstance(stream, bytes):
                parts.append(stream.decode("utf-8", errors="replace"))
            elif isinstance(stream, str):
                parts.append(stream)
        return None, "\n".join(parts)
    except OSError as exc:
        return None, f"failed to start: {exc}"


async def _run_verify_commands_async(
    commands: list[str | list[str]], work_dir: Path, *, timeout: float
) -> tuple[bool, str]:
    outputs: list[str] = []
    for command in commands:
        label = _command_label(command)
        exit_code, output = await asyncio.to_thread(
            _run_verify_command_sync, command, work_dir, timeout
        )
        truncated = _truncate_verify_output(output)
        if exit_code != 0:
            code_text = str(exit_code) if exit_code is not None else "timeout"
            detail = f"exit_code={code_text} command=`{label}`"
            if truncated:
                detail += f"\n{truncated}"
            return False, detail
        if truncated:
            outputs.append(truncated)
    labels = ", ".join(_command_label(c) for c in commands)
    detail = f"exit_code=0 commands=[{labels[:300]}]"
    combined = "\n".join(outputs)
    if combined:
        detail += f"\n{_truncate_verify_output(combined, 1200)}"
    return True, detail


def _syntax_verify_changed_files(
    work_dir: Path, changed_files: tuple[str, ...]
) -> tuple[bool, str]:
    """Fallback objective check: parse/compile every changed code file."""
    from kimi_cli.tools.file.parse_check import source_parses

    targets: list[tuple[str, Path]] = []
    for rel in changed_files:
        path = work_dir / rel
        if path.suffix.lower() not in _PARSEABLE_VERIFY_SUFFIXES:
            continue
        if not path.is_file():
            continue
        targets.append((rel, path))
    if not targets:
        return (
            True,
            "exit_code=0 syntax/parse verification: no changed parseable code files",
        )
    failures: list[str] = []
    passed: list[str] = []
    for rel, path in targets:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            failures.append(f"{rel}: unreadable ({exc})")
            continue
        try:
            if source_parses(text, rel):
                passed.append(rel)
            else:
                failures.append(f"{rel}: syntax/parse error")
        except Exception as exc:
            failures.append(f"{rel}: parse check failed ({exc})")
    if failures:
        return (
            False,
            "exit_code=1 syntax/parse verification failed: " + "; ".join(failures[:10]),
        )
    shown = ", ".join(passed[:10])
    if len(passed) > 10:
        shown += f", … (+{len(passed) - 10} more)"
    return (
        True,
        f"exit_code=0 syntax/parse verification passed ({len(passed)} file(s): {shown})",
    )


class _ObjectiveVerifier:
    """Runs configured verification commands or the syntax/parse fallback."""

    def __init__(
        self, commands: list[str | list[str]], timeout: float = _VERIFY_TIMEOUT_SECONDS
    ) -> None:
        self._commands = list(commands)
        self._timeout = timeout

    @property
    def commands(self) -> list[str | list[str]]:
        return list(self._commands)

    async def verify(
        self, target_dir: Path, changed_files: tuple[str, ...]
    ) -> tuple[bool, str]:
        if self._commands:
            return await _run_verify_commands_async(
                self._commands, target_dir, timeout=self._timeout
            )
        return await asyncio.to_thread(
            _syntax_verify_changed_files, target_dir, tuple(changed_files)
        )


def _require_exactly_one_prompt_source(
    has_template: bool, has_prefix: bool, *, mode_hint: str
) -> None:
    """Enforce the ``prompt_template`` XOR ``prompt_prefix`` contract.

    Extracted from ``AgentSwarmParams._validate`` (which used it twice) so the
    validator stays under the G1 complexity threshold (finding F-19).
    """
    if has_template and has_prefix:
        raise ValueError("Use either prompt_template or prompt_prefix+suffix, not both.")
    if not has_template and not has_prefix:
        raise ValueError(mode_hint)
