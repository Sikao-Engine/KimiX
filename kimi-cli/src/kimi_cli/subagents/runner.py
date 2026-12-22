from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kosong.chat_provider import APIStatusError, ChatProviderError
from kosong.tooling import ToolError, ToolOk, ToolReturnValue

from kimi_cli.approval_runtime import (
    ApprovalSource,
    reset_current_approval_source,
    set_current_approval_source,
)
from kimi_cli.llm import LoopDetectedError
from kimi_cli.soul import MaxStepsReached, RunCancelled, UILoopFn, get_wire_or_none, run_soul
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.toolset import get_current_tool_call_or_none
from kimi_cli.subagents.builder import SubagentBuilder
from kimi_cli.subagents.core import SubagentRunSpec, prepare_soul
from kimi_cli.subagents.models import AgentInstanceRecord, AgentLaunchSpec
from kimi_cli.subagents.output import SubagentOutputWriter
from kimi_cli.subagents.store import SubagentStore
from kimi_cli.utils.logging import logger
from kimi_cli.wire import Wire
from kimi_cli.wire.file import WireFile
from kimi_cli.wire.types import (
    ApprovalRequest,
    ApprovalResponse,
    HookRequest,
    QuestionRequest,
    SubagentEvent,
    ToolCallRequest,
)

if TYPE_CHECKING:
    from kimi_cli.soul.agent import Runtime

SUMMARY_MIN_LENGTH = 1
"""Default minimum non-whitespace summary length (characters).

A value of 1 means only a structurally empty/whitespace-only final response
triggers the continuation turn; concise but valid summaries are returned
as-is without an extra LLM round-trip. Overridable per session via
``LoopControl.subagent_min_summary_chars``.
"""
SUMMARY_CONTINUATION_ATTEMPTS = 1
SUMMARY_CONTINUATION_PROMPT = """
Your previous response was empty. Please provide a concise summary of the work
you completed, including the key findings the parent agent needs.
""".strip()


def _record_subagent_report(
    runtime: Runtime | None,
    output_path: Path,
    *,
    subagent_type: str = "",
    agent_id: str = "",
) -> str | None:
    """Persist the full subagent transcript as a durable artifact (guarded).

    Returns the artifact id or ``None`` on any failure.
    """
    try:
        if runtime is None:
            return None
        from kimi_cli.soul.artifact_store import get_artifact_store

        store = getattr(runtime, "artifact_store", None)
        if store is None:
            session = getattr(runtime, "session", None)
            if session is None:
                return None
            store = get_artifact_store(session)
        if store is None:
            return None
        text = Path(output_path).read_text(encoding="utf-8", errors="replace")
        return store.store_text(
            text,
            kind="subagent_report",
            tool_name=subagent_type or "subagent",
            source_path=str(output_path),
            extra={"agent_id": agent_id or None, "subagent_type": subagent_type or None},
        )
    except Exception:  # noqa: BLE001 — transcript archival must never break a run
        return None


def _subagent_handoff_text(soul: KimiSoul, runtime: Runtime | None) -> str | None:
    try:
        from kimi_cli.soul.working_state import build_subagent_handoff

        # Prefer the child soul's runtime (it carries the scoped working state
        # and copy-on-write constraint ledger), falling back to the parent
        # runtime when the soul is a stub.
        child_runtime = getattr(soul, "runtime", None) or runtime
        return build_subagent_handoff(soul, child_runtime)
    except Exception:  # noqa: BLE001
        return None


def _subagent_structured_handoff_text(
    soul: KimiSoul,
    runtime: Runtime | None,
    *,
    final_response: str | None,
    agent_id: str = "",
    subagent_type: str = "",
    transcript_artifact_id: str | None = None,
    failure: Any | None = None,
) -> str | None:
    """Render the Phase 6 structured handoff block (failure-isolated)."""
    try:
        from kimi_cli.subagents.handoff import build_handoff_for_soul

        handoff = build_handoff_for_soul(
            soul,
            runtime,
            final_response=final_response,
            agent_id=agent_id,
            subagent_type=subagent_type,
            transcript_artifact_id=transcript_artifact_id,
            failure=failure,
        )
        return handoff.render() if handoff is not None else None
    except Exception:  # noqa: BLE001 — handoff must never break completion
        return None


async def _finalize_subagent_memories(soul: KimiSoul, agent_id: str) -> None:
    """SessionEnd extraction for a completed subagent (failure-isolated).

    Scoped to ``source_session_id=agent_id`` and limited to *verified*
    solutions/facts from the subagent's structured working state.
    """
    try:
        from kimi_cli.memory.lifecycle import finalize_session_memories

        await finalize_session_memories(
            soul,
            timeout=2.0,
            verified_only=True,
            source_session_id=agent_id,
        )
    except Exception:
        pass


def _summary_min_length(soul: KimiSoul) -> int:
    """Return the configured minimum summary length for *soul* (default 1)."""
    runtime = getattr(soul, "runtime", None)
    config = getattr(runtime, "config", None)
    loop_control = getattr(config, "loop_control", None)
    value = getattr(loop_control, "subagent_min_summary_chars", SUMMARY_MIN_LENGTH)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return SUMMARY_MIN_LENGTH


# ---------------------------------------------------------------------------
# Shared result types and execution helpers (used by both foreground and
# background runners).
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class SoulRunFailure:
    """Describes why a soul run did not produce a usable result."""

    message: str
    brief: str


async def run_soul_checked(
    soul: KimiSoul,
    prompt: str,
    ui_loop_fn: UILoopFn,
    wire_path: Path,
    phase: str,
) -> SoulRunFailure | None:
    """Run a single soul turn and validate the result.

    Returns a ``SoulRunFailure`` if the run failed or produced an invalid
    result, or ``None`` on success.  Most exceptions (``MaxStepsReached``,
    ``ChatProviderError``, generic ``Exception``) are converted to failures.
    Only ``CancelledError`` and ``RunCancelled`` are re-raised.
    """
    try:
        await run_soul(
            soul,
            prompt,
            ui_loop_fn,
            asyncio.Event(),
            wire_file=WireFile(wire_path),
            runtime=soul.runtime,
        )
    except MaxStepsReached as exc:
        logger.warning(
            "Subagent max steps reached ({n_steps}) when {phase}",
            n_steps=exc.n_steps,
            phase=phase,
        )
        return SoulRunFailure(
            message=(
                f"Max steps {exc.n_steps} reached when {phase}. "
                "Please try splitting the task into smaller subtasks."
            ),
            brief="Max steps reached",
        )
    except RunCancelled:
        raise
    except asyncio.CancelledError:
        raise
    except APIStatusError as exc:
        logger.warning(
            "Subagent LLM API error (HTTP {status_code}) when {phase}: {error}",
            status_code=exc.status_code,
            phase=phase,
            error=exc,
        )
        return SoulRunFailure(
            message=f"LLM API error (HTTP {exc.status_code}) when {phase}: {exc}",
            brief=f"API error ({exc.status_code})",
        )
    except LoopDetectedError as exc:
        logger.warning(
            "Subagent stopped on LLM provider repetition loop when {phase}: {error}",
            phase=phase,
            error=exc,
        )
        return SoulRunFailure(
            message=f"LLM provider repetition loop detected when {phase}: {exc}",
            brief="LLM provider loop detected",
        )
    except ChatProviderError as exc:
        logger.warning(
            "Subagent LLM provider error when {phase}: {error}",
            phase=phase,
            error=exc,
        )
        return SoulRunFailure(
            message=f"LLM provider error when {phase}: {exc}",
            brief="LLM provider error",
        )
    except Exception as exc:
        logger.exception("Subagent soul run failed when {phase}", phase=phase)
        return SoulRunFailure(
            message=f"Unexpected error when {phase}: {exc}",
            brief="Agent run error",
        )

    context = soul.context
    if not context.history or context.history[-1].role != "assistant":
        return SoulRunFailure(
            message="The agent did not produce a valid assistant response.",
            brief="Invalid agent result",
        )
    return None


async def run_with_summary_continuation(
    soul: KimiSoul,
    prompt: str,
    ui_loop_fn: UILoopFn,
    wire_path: Path,
) -> tuple[str | None, SoulRunFailure | None]:
    """Run soul, then optionally request a summary if the response is empty.

    The continuation is driven by structural emptiness (whitespace-only final
    response with the default ``subagent_min_summary_chars == 1``), never by a
    brittle character-count threshold: a concise, complete answer is returned
    without an extra LLM round-trip.  ``LoopControl.subagent_min_summary_chars``
    can raise the minimum length when a project wants longer summaries.

    Returns ``(final_response, failure)``.  On success ``failure`` is
    ``None`` and ``final_response`` contains the agent's output text.
    On failure ``final_response`` is ``None``.
    """
    failure = await run_soul_checked(soul, prompt, ui_loop_fn, wire_path, "running agent")
    if failure is not None:
        return None, failure

    min_summary_chars = _summary_min_length(soul)
    final_response = soul.context.history[-1].extract_text(sep="\n")
    remaining = SUMMARY_CONTINUATION_ATTEMPTS
    while remaining > 0 and len(final_response.strip()) < min_summary_chars:
        remaining -= 1
        failure = await run_soul_checked(
            soul,
            SUMMARY_CONTINUATION_PROMPT,
            ui_loop_fn,
            wire_path,
            "continuing the agent summary",
        )
        if failure is not None:
            return None, failure
        final_response = soul.context.history[-1].extract_text(sep="\n")

    return final_response, None


# ---------------------------------------------------------------------------
# Foreground runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class ForegroundRunRequest:
    description: str
    prompt: str
    requested_type: str
    model: str | None
    resume: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedInstance:
    record: AgentInstanceRecord
    actual_type: str
    resumed: bool


class ForegroundSubagentRunner:
    def __init__(self, runtime: Runtime):
        self._runtime = runtime
        assert runtime.subagent_store is not None
        self._store: SubagentStore = runtime.subagent_store
        self._builder = SubagentBuilder(runtime)

    async def run(self, req: ForegroundRunRequest) -> ToolReturnValue:
        prepared = await self._prepare_instance(req)
        agent_id = prepared.record.agent_id
        actual_type = prepared.actual_type
        resumed = prepared.resumed

        type_def = self._runtime.labor_market.require_builtin_type(actual_type)
        launch_spec = prepared.record.launch_spec
        if req.model is not None:
            launch_spec = replace(
                launch_spec,
                model_override=req.model,
                effective_model=req.model,
            )

        output_writer = SubagentOutputWriter(self._store.output_path(agent_id))
        output_writer.stage("runner_started")

        spec = SubagentRunSpec(
            agent_id=agent_id,
            type_def=type_def,
            launch_spec=launch_spec,
            prompt=req.prompt,
            resumed=resumed,
        )
        soul, prompt = await prepare_soul(
            spec,
            self._runtime,
            self._builder,
            self._store,
            on_stage=output_writer.stage,
        )

        self._store.update_instance(
            agent_id,
            status="running_foreground",
            description=req.description.strip(),
        )
        approval_source: ApprovalSource | None = None
        approval_source_token = None
        try:
            # Propagate hook engine from parent runtime to subagent soul
            if self._runtime.hook_engine is not None:
                soul.set_hook_engine(self._runtime.hook_engine)
            tool_call = get_current_tool_call_or_none()
            ui_loop_fn = self._make_ui_loop_fn(
                parent_tool_call_id=tool_call.id if tool_call is not None else None,
                agent_id=agent_id,
                subagent_type=actual_type,
                output_writer=output_writer,
            )

            # Use a single stable ApprovalSource for the entire run (including summary
            # continuation).  This ensures cancel_by_source can reliably cancel all
            # pending approval requests belonging to this foreground subagent execution.
            approval_source = ApprovalSource(
                kind="foreground_turn",
                id=uuid.uuid4().hex,
                agent_id=agent_id,
                subagent_type=actual_type,
            )
            approval_source_token = set_current_approval_source(approval_source)

            # --- SubagentStart hook ---
            hook_engine = soul.hook_engine
            from kimi_cli.hooks import events as hook_events

            await hook_engine.trigger(
                "SubagentStart",
                matcher_value=actual_type,
                input_data=hook_events.subagent_start(
                    session_id=self._runtime.session.id,
                    cwd=str(self._runtime.session.work_dir),
                    agent_name=actual_type,
                    prompt=req.prompt[:500],
                ),
            )

            output_writer.stage("run_soul_start")
            final_response, failure = await run_with_summary_continuation(
                soul,
                prompt,
                ui_loop_fn,
                self._store.wire_path(agent_id),
            )
            if failure is not None:
                self._store.update_instance(agent_id, status="failed")
                output_writer.stage(f"failed: {failure.brief}")
                return ToolError(message=failure.message, brief=failure.brief)
            output_writer.stage("run_soul_finished")
            # Phase 5 D9: subagent completion → verified-only memories scoped
            # to this agent_id (never blocks the result; failure-isolated).
            await _finalize_subagent_memories(soul, agent_id)

            # --- SubagentStop hook ---
            # fire_and_forget_trigger keeps a strong reference to the task on
            # the hook engine so it cannot be garbage-collected before it
            # finishes. Without that, asyncio's WeakSet bookkeeping would let
            # GC reap the still-pending task and trigger the broken
            # "Exception None" loop-handler path.
            hook_engine.fire_and_forget_trigger(
                "SubagentStop",
                matcher_value=actual_type,
                input_data=hook_events.subagent_stop(
                    session_id=self._runtime.session.id,
                    cwd=str(self._runtime.session.work_dir),
                    agent_name=actual_type,
                    response=(final_response or "")[:500],
                ),
            )
        except asyncio.CancelledError:
            self._store.update_instance(agent_id, status="killed")
            output_writer.stage("cancelled")
            raise
        except RunCancelled as exc:
            self._store.update_instance(agent_id, status="killed")
            output_writer.stage("cancelled")
            raise RunCancelled("Subagent run was cancelled.") from exc
        except Exception:
            self._store.update_instance(agent_id, status="failed")
            output_writer.stage("failed_exception")
            raise
        finally:
            if approval_source_token is not None:
                reset_current_approval_source(approval_source_token)
            if approval_source is not None and self._runtime.approval_runtime is not None:
                self._runtime.approval_runtime.cancel_by_source(
                    approval_source.kind, approval_source.id
                )

        if final_response is None:
            self._store.update_instance(agent_id, status="failed")
            output_writer.stage("failed: empty output")
            return ToolError(
                message="Agent completed but produced no output.",
                brief="Empty agent output",
            )
        self._store.update_instance(agent_id, status="idle")
        output_writer.summary(final_response)
        report_artifact = _record_subagent_report(
            self._runtime,
            self._store.output_path(agent_id),
            subagent_type=actual_type,
            agent_id=agent_id,
        )
        lines = [
            f"agent_id: {agent_id}",
            "resumed: true" if resumed else "resumed: false",
        ]
        if resumed and req.requested_type and req.requested_type != actual_type:
            lines.append(f"requested_subagent_type: {req.requested_type}")
        lines.extend(
            [
                f"actual_subagent_type: {actual_type}",
                "status: completed",
            ]
        )
        if report_artifact:
            lines.append(f"report_artifact: {report_artifact}")
        lines.extend(
            [
                "",
                "[summary]",
                final_response,
            ]
        )
        handoff = _subagent_handoff_text(soul, self._runtime)
        if handoff:
            lines.extend(["", handoff])
        structured_handoff = _subagent_structured_handoff_text(
            soul,
            self._runtime,
            final_response=final_response,
            agent_id=agent_id,
            subagent_type=actual_type,
            transcript_artifact_id=report_artifact,
        )
        if structured_handoff:
            lines.extend(["", structured_handoff])
        return ToolOk(output="\n".join(lines))

    async def _prepare_instance(self, req: ForegroundRunRequest) -> PreparedInstance:
        if req.resume:
            record = self._store.require_instance(req.resume)
            if record.status in {"running_foreground", "running_background"}:
                raise RuntimeError(
                    f"Agent instance {record.agent_id} is still {record.status} and cannot be "
                    "resumed concurrently."
                )
            return PreparedInstance(
                record=record,
                actual_type=record.subagent_type,
                resumed=True,
            )

        actual_type = req.requested_type or "coder"
        type_def = self._runtime.labor_market.require_builtin_type(actual_type)
        agent_id = f"a{uuid.uuid4().hex[:8]}"
        record = self._store.create_instance(
            agent_id=agent_id,
            description=req.description.strip(),
            launch_spec=AgentLaunchSpec(
                agent_id=agent_id,
                subagent_type=actual_type,
                model_override=req.model,
                effective_model=req.model or type_def.default_model,
            ),
        )

        return PreparedInstance(
            record=record,
            actual_type=actual_type,
            resumed=False,
        )

    @staticmethod
    def _make_ui_loop_fn(
        *,
        parent_tool_call_id: str | None,
        agent_id: str,
        subagent_type: str,
        output_writer: SubagentOutputWriter,
    ):
        super_wire = get_wire_or_none()

        async def _ui_loop_fn(wire: Wire) -> None:
            wire_ui = wire.ui_side(merge=True)
            while True:
                msg = await wire_ui.receive()
                # Always write to output file regardless of wire availability.
                output_writer.write_wire_message(msg)
                if super_wire is None or parent_tool_call_id is None:
                    continue
                if isinstance(
                    msg,
                    ApprovalRequest | ApprovalResponse | ToolCallRequest | QuestionRequest,
                ):
                    super_wire.soul_side.send(msg)
                    continue
                if isinstance(msg, HookRequest):
                    continue
                super_wire.soul_side.send(
                    SubagentEvent(
                        parent_tool_call_id=parent_tool_call_id,
                        agent_id=agent_id,
                        subagent_type=subagent_type,
                        event=msg,
                    )
                )

        return _ui_loop_fn
