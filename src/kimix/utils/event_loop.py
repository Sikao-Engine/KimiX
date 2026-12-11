"""One long-lived event loop per thread for the synchronous entry points.

Every synchronous entry point that drives a session — :func:`kimix.utils.prompting.prompt`,
``prompt_plan``, ``fix_error``, ``clear_default_context``, ``create_session``, … —
used to wrap its work in its own :func:`asyncio.run`.  That creates a **fresh**
event loop and then closes it again, while the objects the conversation built
(``Session``, ``KimiSoul``, toolset, chat provider, sub-process servers,
background tasks, …) keep living and are reused by the next conversation.

Anything those objects created during the previous conversation stays bound to a
loop that is already gone, so the next conversation fails with::

    RuntimeError: Event loop is closed

raised through ``src/kimix/utils/prompting.py`` — the outermost frame of the
traceback is ``prompt()`` calling ``asyncio.run``.

This module gives the process a single per-thread event loop that is created on
first use and **never closed between conversations**: every synchronous entry
point runs its coroutine on it (and reuses it when the loop is already there), so
the loop-bound state of a session stays valid for the whole process lifetime.

The loop is *not* a background loop: it is only driven while a synchronous
caller blocks in :func:`run_on_event_loop`, exactly like ``asyncio.run`` — but
without tearing the loop down in between.  Keeping the loop bound to the calling
thread (instead of a shared background thread) preserves the thread affinity
that transports, signal handlers and sub-process watchers rely on.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from kimi_cli.utils.subprocess_cleanup import close_loop_pipe_transports

__all__ = [
    "close_process_event_loop",
    "get_process_event_loop",
    "run_in_daemon_thread",
    "run_on_event_loop",
]

_T = TypeVar("_T")

# How long a Ctrl+C-interrupted task may take to unwind its cancellation
# cascade (session cancel, transport teardown, ``finally`` cleanup) before
# the KeyboardInterrupt is allowed to propagate anyway. A second Ctrl+C
# during the drain aborts it immediately.
_INTERRUPT_DRAIN_TIMEOUT = 5.0

# Guards creation of the (per-thread) loop when several threads race for the
# first time; the loop itself is stored on a ``threading.local``.
_lock = threading.Lock()
_local = threading.local()


def _install_daemon_executor(loop: asyncio.AbstractEventLoop) -> None:
    """Give *loop* a daemon-thread default executor (best effort).

    The loop lives for the whole process, so the executor behind
    ``asyncio.to_thread()`` is no longer shut down after every conversation.
    The stock ``ThreadPoolExecutor`` uses non-daemon worker threads, which can
    delay interpreter shutdown; ``kimi_cli`` already ships a daemon-thread
    variant for exactly this reason.

    Note that ``concurrent.futures.thread._python_exit`` joins daemon workers
    too, so this only keeps *short* jobs from delaying the exit.  Anything that
    can block indefinitely (a user prompt) must use
    :func:`run_in_daemon_thread` instead of ``asyncio.to_thread``.
    """
    try:
        from kimi_cli.utils.executor import DaemonThreadPoolExecutor
    except Exception:  # pragma: no cover - kimi_cli always ships the helper
        return
    try:
        loop.set_default_executor(DaemonThreadPoolExecutor())
    except Exception:  # pragma: no cover - defensive: never fail loop creation
        pass


def _install_reset_noise_filter(loop: asyncio.AbstractEventLoop) -> None:
    """Keep Windows' proactor connection-reset noise off the session loop.

    The LSP-bridge client opens a TCP connection per file-tool call; when the
    peer is gone (the bridge sub-process died, the session is being torn down,
    a keep-alive HTTP connection was dropped), CPython's
    ``_ProactorBasePipeTransport._call_connection_lost`` shuts a dead socket
    down and raises ``ConnectionResetError: [WinError 10054]`` *inside a loop
    callback*, so ``prompt()`` prints an "Exception in callback ..." traceback
    that no caller can catch. ``kimi_cli.utils.asyncio_noise`` demotes exactly
    that callback/exception pair to a debug log.
    """
    try:
        from kimi_cli.utils.asyncio_noise import install_proactor_reset_filter

        install_proactor_reset_filter(loop)
    except Exception:  # pragma: no cover - cleanup noise must never break a loop
        pass


def _new_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    _install_daemon_executor(loop)
    _install_reset_noise_filter(loop)
    return loop


def get_process_event_loop() -> asyncio.AbstractEventLoop:
    """Return this thread's process-lifetime event loop, creating it on demand.

    The loop is (re-)installed as the thread's current loop on every call, so the
    legacy ``asyncio.get_event_loop()`` call sites (wire requests, hook handles)
    see the live loop instead of a closed one or none at all.
    """
    loop: asyncio.AbstractEventLoop | None = getattr(_local, "loop", None)
    if loop is None or loop.is_closed():
        with _lock:
            loop = getattr(_local, "loop", None)
            if loop is None or loop.is_closed():
                loop = _new_loop()
                _local.loop = loop
    asyncio.set_event_loop(loop)
    return loop


def run_on_event_loop(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run *coro* to completion on this thread's process event loop.

    Unlike :func:`asyncio.run` the loop is **not** closed afterwards: the
    coroutine's loop-bound state (locks, events, futures, tasks, transports,
    HTTP clients) stays valid for the next call.

    Must not be called from a coroutine running on the process loop itself (that
    would deadlock); such a call falls back to a private loop in a worker thread,
    which is the legacy behaviour and is only safe for self-contained work.

    Ctrl+C (KeyboardInterrupt) stops the work instead of orphaning it: the
    interrupt is raised in the main thread wherever the interpreter happens
    to be — usually inside the loop's ``select`` — so it escapes
    ``run_until_complete`` *without* unwinding the task, and the
    coroutine's own ``except KeyboardInterrupt`` / ``finally`` blocks (e.g.
    the prompt path's ``session.cancel()``) would never run. The abandoned
    task would stay pending on the process loop and silently resume on the
    next call — a "cancelled" agent turn kept streaming and the session
    reported "already running" forever. The interrupted task is therefore
    cancelled and the loop is re-driven until the cancellation cascade has
    run, and only then is the KeyboardInterrupt re-raised to the caller.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        return _run_in_worker_thread(coro)
    loop = get_process_event_loop()
    task = asyncio.ensure_future(coro, loop=loop)
    try:
        return loop.run_until_complete(task)
    except KeyboardInterrupt:
        _finish_interrupted_task(loop, task)
        raise


def _finish_interrupted_task(loop: asyncio.AbstractEventLoop, task: asyncio.Future[_T]) -> None:
    """Unwind the task a KeyboardInterrupt tore out of ``run_until_complete``.

    Two cases:

    - The interrupt landed *inside* the coroutine: ``Task.__step`` already
      stored it as the task's exception and the task is done. Retrieve the
      exception so asyncio does not log "Task exception was never retrieved"
      when the task is garbage-collected.
    - The interrupt landed in the loop machinery (the common case — the main
      thread was parked in ``select``): the task is still pending. Cancel it
      and drive the loop until the cancellation cascade (session cancel,
      soul teardown, transport close, ``finally`` blocks) has run, bounded by
      ``_INTERRUPT_DRAIN_TIMEOUT`` so a stuck tool cannot hang Ctrl+C. A
      second Ctrl+C during the drain is a KeyboardInterrupt (BaseException),
      escapes the ``except Exception`` guard and force-quits immediately.
    """
    if task.done():
        with contextlib.suppress(asyncio.CancelledError):
            task.exception()
        return
    task.cancel()
    try:
        loop.run_until_complete(asyncio.wait({task}, timeout=_INTERRUPT_DRAIN_TIMEOUT))
    except Exception:
        # The drain must never mask the original KeyboardInterrupt.
        pass
    if task.done() and not task.cancelled():
        # Completed with a real (non-cancel) exception during the drain;
        # retrieve it to keep asyncio's "never retrieved" warning quiet.
        with contextlib.suppress(asyncio.CancelledError):
            task.exception()


def _run_in_worker_thread(coro: Coroutine[Any, Any, _T]) -> _T:
    """Legacy fallback: run *coro* on a private loop in a throw-away thread."""
    result: list[_T] = []
    failure: list[BaseException] = []

    def _target() -> None:
        try:
            result.append(asyncio.run(coro))
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            failure.append(exc)

    thread = threading.Thread(target=_target, name="kimix-event-loop-fallback")
    thread.start()
    thread.join()
    if failure:
        raise failure[0]
    return result[0]


async def run_in_daemon_thread(
    func: Callable[..., _T],
    /,
    *args: Any,
    **kwargs: Any,
) -> _T:
    """Await the blocking *func* on a private **daemon** thread.

    ``asyncio.to_thread`` runs on the loop's default :class:`ThreadPoolExecutor`,
    whose workers are registered in ``concurrent.futures.thread._threads_queues``
    and joined by ``_python_exit`` at interpreter shutdown — ``daemon=True`` on
    the worker does not exempt it, the hook joins every queued thread
    unconditionally.  A blocking *user prompt* therefore wedges the whole process
    on the way out::

        bye.
        Exception ignored on threading shutdown:
        Traceback (most recent call last):
          File ".../concurrent/futures/thread.py", line 31, in _python_exit
            t.join()
        KeyboardInterrupt

    Nothing ever answers that read again — the prompt coroutine was cancelled,
    so the worker stays parked in ``input()``/``Queue.get()`` forever and the
    join never returns.  The CLI then only dies on the *second* Ctrl+C, which
    raises inside ``t.join()`` and leaves the interpreter finalising with a
    half-broken thread list.

    A plain daemon thread is invisible to both ``_python_exit`` and
    ``threading._shutdown``, so an interrupted prompt costs one parked daemon
    thread that dies with the process instead of a hung interpreter.  The
    result is handed back through ``call_soon_threadsafe``; when the awaiting
    task was cancelled (or the loop closed) the value is dropped.

    Raises whatever *func* raised, in the awaiting task.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[_T] = loop.create_future()

    def _deliver(setter: Callable[[Any], None], value: Any) -> None:
        # Runs on the loop thread. The awaiting task may have been cancelled
        # while the worker was still running, so the future can be done.
        if future.done():
            return
        setter(value)

    def _post(setter: Callable[[Any], None], value: Any) -> None:
        try:
            loop.call_soon_threadsafe(_deliver, setter, value)
        except RuntimeError:  # pragma: no cover - loop closed before delivery
            pass

    def _runner() -> None:
        try:
            result = func(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the awaiting task
            _post(future.set_exception, exc)
        else:
            _post(future.set_result, result)

    name = getattr(func, "__name__", "blocking-call")
    threading.Thread(target=_runner, name=f"kimix-blocking-{name}", daemon=True).start()
    return await future


def close_process_event_loop() -> None:
    """Close this thread's process loop (tests / embedding teardown).

    Pending tasks are cancelled and async generators are shut down before the
    loop is closed, so the teardown is quiet.  A new loop is created on the next
    :func:`run_on_event_loop` call.  Never raises.
    """
    loop: asyncio.AbstractEventLoop | None = getattr(_local, "loop", None)
    _local.loop = None
    if loop is None or loop.is_closed():
        return
    try:
        asyncio.set_event_loop(None)
    except Exception:  # pragma: no cover - defensive
        pass
    try:
        if loop.is_running():  # pragma: no cover - defensive
            return
        pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        # A sub-process spawned on this loop may still own pipe transports; they
        # must be released *before* the loop closes, otherwise asyncio's
        # deallocator later raises ``ValueError: I/O operation on closed pipe``.
        close_loop_pipe_transports(loop)
    except Exception:  # pragma: no cover - teardown is best effort
        pass
    finally:
        try:
            loop.close()
        except Exception:  # pragma: no cover - defensive
            pass
