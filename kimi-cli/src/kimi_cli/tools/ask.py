"""The ``ask`` tool: a delegated agent asks its supervisor/main agent one question.

The tool is enabled per session by a runtime-only bridge object injected into
``Session.custom_data`` under :data:`BRIDGE_CUSTOM_DATA_KEY` before the session's
toolset is built; a session without a bridge raises :class:`SkipThisTool`, so an
ordinary session sharing the manifests that register ``ask``
(``agent_worker.json`` and ``agent_subagent.json``) never sees the tool at all.

Two bridges exist:

* :class:`SupervisorAskBridge` — the supervisor workflow
  (``kimix.utils.supervisor``) injects this into the implementation Student's
  session. Its bridge owns **one** worker thread dedicated to the *default*
  (supervisor) session, serializing the review-stage context compaction and
  ``ask`` questions on that thread while the Student's turn keeps running on
  the workflow thread.
* :class:`MainAgentAskBridge` — the ``subagent`` tool injects this into each
  sub-agent session it spawns/resumes (and propagates a parent's existing
  supervisor bridge, so a Student's delegated sub-agent asks the supervisor).
  During a foreground sub-agent run the parent's turn is suspended inside the
  ``subagent`` tool call, so the parent session cannot be prompted through the
  normal entry point (``Session.prompt`` rejects a running session). Instead
  the question is answered from the parent soul as a side question: same
  provider, system prompt and history snapshot, with tools denied and the
  parent context left untouched.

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


def _soul_is_running(soul: Any) -> bool:
    """Whether *soul* is inside an active turn (never raises)."""
    try:
        return bool(soul.is_running())
    except Exception:
        return False


async def _ask_main_agent_side_question(soul: Any, question: str) -> str:
    """Answer *question* from the parent soul without disturbing its turn.

    The parent turn is suspended awaiting the subagent tool call, so its
    session cannot be prompted normally.  The side-question path reuses the
    parent's provider, system prompt and history snapshot with tools denied,
    which is safe while the parent turn is paused and leaves its context
    untouched.
    """
    from kimi_cli.soul.btw import execute_side_question

    response, error = await execute_side_question(soul, question)
    if response is None:
        raise RuntimeError(error or "The main agent produced no text answer.")
    return response


def _ask_parent_session_sync(session: Any, question: str) -> str:
    """Prompt an idle parent session and close the worker thread's loop."""
    try:
        return _ask_default_session(session, question)
    finally:
        with contextlib.suppress(Exception):
            _close_worker_event_loop()


def _promptable_parent_session(session: Any) -> Any:
    """Return an SDK-style promptable session for *session* when one is live.

    The ``subagent`` tool receives the CLI session (``kimi_cli.session.Session``),
    which has no ``prompt()`` method; ``kimix.utils.prompt`` needs the async SDK
    wrapper tracked under the same id.  Existing SDK sessions (and test doubles)
    are returned unchanged.
    """
    if callable(getattr(session, "prompt", None)):
        return session
    session_id = getattr(session, "id", None)
    if session_id:
        try:
            from kimix.utils import _globals as session_globals

            for candidate in list(session_globals._live_sessions):
                try:
                    if str(candidate.id) == str(session_id):
                        return candidate
                except Exception:
                    continue
        except Exception:
            pass
    return session


async def _ask_parent_session(session: Any, question: str) -> str:
    """Run the fallback parent-session prompt off the child's event loop."""
    from kimix.utils.event_loop import run_in_daemon_thread

    prompt_session = _promptable_parent_session(session)
    return await run_in_daemon_thread(_ask_parent_session_sync, prompt_session, question)


class MainAgentAskBridge:
    """Answer a sub-agent's ``ask`` calls from its parent/main agent.

    The ``subagent`` tool installs one bridge per parent session before the
    child session's toolset is built.  While a foreground sub-agent run is in
    progress the parent turn is suspended inside the ``subagent`` tool call,
    so the parent session cannot be prompted through the normal entry point
    (``Session.prompt`` rejects an already-running session and the active
    context must not be mutated concurrently).  When the parent soul is
    available and running, the question is answered as a side question over
    the parent's own provider/system prompt/history snapshot with tools
    denied; otherwise it falls back to a normal prompt of the idle parent
    session (like :class:`SupervisorAskBridge`), which also keeps session-only
    test doubles working.

    The bridge is runtime-only (stored in ``Session.custom_data`` and never
    serialized).  It owns no worker thread in the normal sub-agent path, so it
    needs no shutdown; questions are serialized with an ``asyncio.Lock``.
    """

    def __init__(self, parent_session: Any, parent_soul: Any = None) -> None:
        self._parent_session = parent_session
        self._parent_soul = parent_soul
        self._lock = asyncio.Lock()
        self._closed = False

    @property
    def parent_session(self) -> Any:
        """The exact parent/main session this bridge answers for."""
        return self._parent_session

    @property
    def default_session(self) -> Any:
        """Compatibility alias matching :class:`SupervisorAskBridge`."""
        return self._parent_session

    @property
    def parent_soul(self) -> Any:
        """The owning parent soul when available, else ``None``."""
        return self._parent_soul

    def rebind(self, parent_session: Any, parent_soul: Any = None) -> None:
        """Point this bridge at the parent session/soul that is live now.

        The same child session (and its already-built ``Ask`` tool) can outlive
        a temporary parent soul or an SDK session auto-restart; refreshing the
        shared bridge keeps those calls aimed at the current parent.
        """
        self._parent_session = parent_session
        self._parent_soul = parent_soul

    def submit_question(self, prompt: str) -> asyncio.Future[str]:
        """Queue one self-contained question; returns its answer future."""
        if self._closed:
            raise RuntimeError("The main agent ask bridge is already closed.")
        loop = asyncio.get_running_loop()
        return loop.create_task(self._answer(prompt))

    async def _answer(self, prompt: str) -> str:
        async with self._lock:
            soul = self._parent_soul
            if soul is not None and _soul_is_running(soul):
                return await _ask_main_agent_side_question(soul, prompt)
            return await _ask_parent_session(self._parent_session, prompt)

    def close(self) -> None:
        """Stop accepting questions (idempotent; no owned thread to drain)."""
        self._closed = True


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
    """Ask the supervisor/main agent a question."""

    name: str = "ask"
    description: str = (
        "Ask the supervisor (or, for a subagent, the parent/main agent) a "
        "self-contained question and receive its answer. Use this when you are "
        "uncertain about a requirement, decision, or assumption instead of "
        "guessing; the supervisor/main agent owns the request and the answer "
        "becomes part of your context."
    )
    params: type[AskParams] = AskParams

    def __init__(self, session: Session) -> None:
        super().__init__()
        bridge = session.custom_data.get(BRIDGE_CUSTOM_DATA_KEY)
        if bridge is None:
            # The worker and sub-agent manifests both register `ask`, but only
            # a session whose creator injected a bridge (the supervisor
            # workflow for its Student, or the subagent tool for a child)
            # gets it.
            raise SkipThisTool()
        self._bridge: Any = bridge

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