"""The ``ask`` tool: a supervised Student asks its supervisor one question.

Only the supervisor workflow's implementation session receives this tool. The
workflow (``kimix.utils.supervisor``) injects a :class:`SupervisorAskBridge`
into that session's ``custom_data`` when the session is created; a session
without a bridge raises :class:`SkipThisTool`, so every other session sharing
the manifests that register ``ask`` (``agent_worker.json`` and
``agent_subagent.json``) never sees the tool at all.

The bridge owns **one** worker thread dedicated to the *default* (supervisor)
session. The workflow submits the review-stage context compaction first and
``ask`` questions afterwards, so both are serialized on that thread while the
Student's own turn — and its independent provider — keeps running on the main
workflow thread. Compaction and a question can therefore never mutate the
supervisor session concurrently, and the Student only waits when it actually
needs the answer.

``kimi_cli`` must not import ``kimix`` at module load (``kimix`` depends on
``kimi_cli``, and the SDK imports ``kimi_cli.app``, which would form a cycle);
every ``kimix.*`` symbol is imported lazily inside the function that uses it,
exactly like ``kimi_cli.tools.research``.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, override

from pydantic import AliasChoices, BaseModel, Field

from kimi_cli.session import Session
from kimi_cli.tools import SkipThisTool
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

#: ``custom_data`` key carrying the workflow-injected bridge into the Student
#: session. Its presence *is* the enablement: there is no process-global flag,
#: so one workflow cannot expose ``ask`` in an unrelated sub-agent session.
BRIDGE_CUSTOM_DATA_KEY = "supervisor_ask_bridge"


def _error_text(exc: BaseException) -> str:
    """A never-empty description of *exc* (``str(exc)`` is empty for many)."""
    text = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {text}" if text else name


def _brief(text: str, limit: int = 80) -> str:
    """One-line display summary of a supervisor answer."""
    first = text.strip().splitlines()[0] if text.strip() else ""
    return first if len(first) <= limit else first[: limit - 1] + "..."


class _SupervisorPromptError(RuntimeError):
    """A default-session prompt failed; keeps any partial text it produced."""

    def __init__(self, cause: BaseException, partial: str) -> None:
        super().__init__(_error_text(cause))
        self.partial = partial


def _compact_default_session(session: Any) -> None:
    """Compact *session* on the bridge worker thread (lazy ``kimix`` import)."""
    from kimix.utils.session import compact_context

    compact_context(session)


def _close_worker_event_loop() -> None:
    """Close the finite worker thread's process-style loop before it exits."""
    from kimix.utils.event_loop import close_process_event_loop

    close_process_event_loop()


def _ask_default_session(session: Any, question: str) -> str:
    """Prompt the supervisor session and return only its assistant text.

    Runs on the bridge worker thread. ``prompt`` is the synchronous entry point:
    it drives that thread's own long-lived event loop, so it neither nests
    inside a running loop nor shares the main thread's loop. Only
    ``MessageType.Text`` fragments are collected — reasoning, tool calls and
    tool results never become the answer.
    """
    from kimix.ui.printing import MessageType
    from kimix.utils import prompt as prompt_session

    fragments: list[str] = []

    def output_function(text: str, message_type: Any) -> None:
        if text and message_type == MessageType.Text:
            fragments.append(text)

    try:
        prompt_session(
            prompt_str=question,
            session=session,
            output_function=output_function,
            info_print=False,
            merge_wire_messages=True,
            ensure_todo_finished=False,
            format_output=True,
        )
    except Exception as exc:
        raise _SupervisorPromptError(exc, "".join(fragments)) from exc
    return "".join(fragments)


class SupervisorAskBridge:
    """Run operations on one supervisor session on one dedicated thread.

    The workflow creates one bridge per implementation stage and always closes
    it (``close`` drains accepted work first). The bridge is runtime-only: it is
    stored in ``Session.custom_data`` and never serialized into ``workflow.json``.
    """

    def __init__(self, default_session: Any) -> None:
        self._default_session = default_session
        # A single worker is deliberate: it overlaps the compaction with the
        # Student's own turn while guaranteeing that compaction and every
        # question touch the default session strictly one after another.
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="supervisor-ask"
        )
        self._lock = threading.Lock()
        self._futures: list[Future[Any]] = []
        self._closed = False
        self._drained = threading.Event()

    @property
    def default_session(self) -> Any:
        """The exact supervisor session every submitted job operates on."""
        return self._default_session

    def submit_compaction(self) -> Future[None]:
        """Queue the review-stage context compaction; returns its future."""
        return self._submit(_compact_default_session, self._default_session)

    def submit_question(self, prompt: str) -> Future[str]:
        """Queue one self-contained question; returns the future answer text."""
        return self._submit(_ask_default_session, self._default_session, prompt)

    def _submit(self, fn: Callable[..., Any], *args: Any) -> Future[Any]:
        with self._lock:
            if self._closed:
                raise RuntimeError("The supervisor ask bridge is already closed.")
            future = self._executor.submit(fn, *args)
            self._futures.append(future)
            return future

    def close(self) -> None:
        """Drain accepted work and shut the worker thread down (idempotent).

        Never raises for a failed job: the orchestration observes the compaction
        future explicitly, and a question's failure belongs to the ``ask`` call
        that submitted it. Retrieving the exceptions here only prevents
        "exception was never retrieved" warnings.
        """
        with self._lock:
            owner = not self._closed
            self._closed = True
            futures, self._futures = self._futures, []
        if not owner:
            # Another thread is already draining; wait until it is done so every
            # caller of ``close`` observes a fully drained bridge.
            self._drained.wait()
            return
        try:
            if futures:
                # ``run_on_event_loop`` gives this thread a persistent loop and,
                # on Windows, a selector socket pair. Unlike the main thread, the
                # executor worker is finite: close that loop after the last job
                # or every workflow leaks it when the worker exits.
                loop_cleanup = self._executor.submit(_close_worker_event_loop)
                futures.append(loop_cleanup)
                loop_cleanup.result()
        finally:
            try:
                self._executor.shutdown(wait=True)
            finally:
                for future in futures:
                    with contextlib.suppress(BaseException):
                        future.exception()
                self._drained.set()


class AskParams(BaseModel):
    """The ``ask`` arguments: exactly one self-contained question."""

    model_config = {"populate_by_name": True}

    prompt: str = Field(
        validation_alias=AliasChoices(
            "prompt",
            "question",
            "query",
            "request",
            "instruction",
            "task",
        ),
        description=(
            "One self-contained question for the supervisor: include the "
            "context, the options you considered and the decision you need."
        ),
    )


class Ask(CallableTool2[AskParams]):
    """Ask the supervisor (the workflow's default session) a question."""

    name: str = "ask"
    description: str = (
        "Ask the supervisor a self-contained question and receive its answer. "
        "Use this when you are uncertain about a requirement, decision, or "
        "assumption instead of guessing; the supervisor owns the request and "
        "sees the answer become part of the session it reviews."
    )
    params: type[AskParams] = AskParams

    def __init__(self, session: Session) -> None:
        super().__init__()
        bridge = session.custom_data.get(BRIDGE_CUSTOM_DATA_KEY)
        if bridge is None:
            # The worker and sub-agent manifests both register `ask`, but only
            # a session the supervisor workflow injected a bridge into gets it.
            raise SkipThisTool()
        self._bridge: SupervisorAskBridge = bridge

    @override
    async def __call__(self, params: AskParams) -> ToolReturnValue:
        if not params.prompt.strip():
            return ToolError(
                message=(
                    "`ask` requires a non-empty `prompt`: state the question "
                    "and the context the supervisor needs to answer it."
                ),
                brief="empty ask prompt",
            )
        try:
            future = self._bridge.submit_question(params.prompt)
        except Exception as exc:
            return ToolError(
                message=f"Cannot ask the supervisor: {_error_text(exc)}",
                brief="supervisor ask unavailable",
            )
        try:
            answer = await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            # A queued question is dropped; a running one is drained by the
            # workflow's bridge shutdown rather than orphaned.
            future.cancel()
            raise
        except Exception as exc:
            partial = getattr(exc, "partial", "")
            message = f"The supervisor question failed: {_error_text(exc)}"
            if partial:
                message += " Partial supervisor text is kept in the output."
            return ToolError(
                message=message,
                brief="supervisor question failed",
                output=partial,
            )
        if not answer.strip():
            return ToolOk(
                output="(the supervisor produced no text output)",
                brief="supervisor answer had no text",
            )
        return ToolOk(output=answer, brief=_brief(answer))