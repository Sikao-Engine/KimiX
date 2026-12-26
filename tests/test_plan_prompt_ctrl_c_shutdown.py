"""Regression: Ctrl+C at the ``/plan`` confirmation must still let the CLI exit.

Background: the plan review loop asks "Do you want to implement the plan?
(y/n)" through ``prompting._ask_user``, which used
``asyncio.to_thread(_input)``.  That runs on the process-lifetime event loop's
default executor, a ``concurrent.futures.ThreadPoolExecutor``.  Its worker sits
in ``input()`` / ``CLIIPCServer.read_input()`` for as long as the user stares at
the question, and Ctrl+C only cancels the *coroutine* — the worker stays parked.
Interpreter shutdown joins every pool worker unconditionally
(``concurrent.futures.thread._python_exit`` → ``t.join()``; the daemon flag does
not exempt a worker), so the observed behaviour was::

    Do you want to implement the plan? (y/n):

    bye.
    <hangs forever>            # first Ctrl+C
    Exception ignored on threading shutdown:
    Traceback (most recent call last):
      File ".../concurrent/futures/thread.py", line 31, in _python_exit
        t.join()
    KeyboardInterrupt          # second Ctrl+C
    Exception ignored in atexit callback
    <function release_all_pipe_transports at 0x...>:
    ...
        File ".../kimi_cli/utils/subprocess_cleanup.py", line 326, in open_pipe_transports
          if not isinstance(obj, transport_type):

The atexit traceback is a second, independent bug: ``open_pipe_transports``
swept ``gc.get_objects()`` with ``isinstance()``, which falls back to the
``__class__`` *attribute* for every non-matching object.  ``openai``'s
``LazyProxy`` defines that attribute as a property that lazy-imports
``openai.resources.realtime`` (dozens of modules), so the sweep ran a multi
second import inside an atexit callback and a late Ctrl+C killed it there.

The fixed contract pinned here:

* the blocking answer is read on a private **daemon** thread, invisible to both
  ``_python_exit`` and ``threading._shutdown``, so an interrupted confirmation
  leaves nothing for the interpreter to join;
* the pipe sweep identifies transports by exact ``type()`` and never runs
  foreign code (that half lives in ``tests/test_subprocess_cleanup.py``);
* The CLI prints "bye!" once and exits quietly.
"""

from __future__ import annotations

import asyncio
import concurrent.futures.thread as cf_thread
import os
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import kimix.base as base
import kimix.utils.prompting as prompt_mod
from kimix.cli_impl import utils as cli_utils

QUESTION = "Do you want to implement the plan? (y/n): "


@pytest.fixture()
def stream(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Silence (and record) the CLI stream used to print the question."""
    stream = MagicMock()
    monkeypatch.setattr(base, "_stream", stream)
    return stream


class _BlockingInput:
    """Stand-in for ``kimix.cli_impl.utils._input`` that never answers alone."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.threads: list[threading.Thread] = []

    def __call__(self, *args: object, **kwargs: object) -> str:
        self.threads.append(threading.current_thread())
        self.started.set()
        self.release.wait(30)
        return "y"

    async def wait_started(self, timeout: float = 10.0) -> None:
        await _wait_until(self.started.is_set, timeout)
        assert self.started.is_set(), "the read never started"


async def _wait_until(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate() and loop.time() <= deadline:
        await asyncio.sleep(0.01)


async def test_ask_user_reads_on_a_daemon_thread(
    monkeypatch: pytest.MonkeyPatch, stream: MagicMock
) -> None:
    """The answer is read off-pool, on a thread the interpreter never joins."""
    blocking = _BlockingInput()
    monkeypatch.setattr(cli_utils, "_input", blocking)
    registered_before = set(cf_thread._threads_queues)
    loop = asyncio.get_running_loop()

    task = asyncio.create_task(prompt_mod._ask_user(QUESTION))
    try:
        await blocking.wait_started()
        assert len(blocking.threads) == 1
        reader = blocking.threads[0]
        # A daemon thread is skipped by threading._shutdown() ...
        assert reader.daemon is True
        # ... and never enters the table concurrent.futures.thread joins at exit.
        assert reader not in cf_thread._threads_queues
        # The loop's default executor was not even created for the read.
        assert getattr(loop, "_default_executor", None) is None
        assert set(cf_thread._threads_queues) == registered_before
        # The question was printed through the CLI stream and flushed first.
        stream.colorful_print_word.assert_called_once()
        assert stream.colorful_print_word.call_args.kwargs.get("flush") is True
    finally:
        blocking.release.set()
    assert await task == "y"


async def test_cancelled_ask_user_leaves_no_thread_to_join(
    monkeypatch: pytest.MonkeyPatch, stream: MagicMock
) -> None:
    """Cancelling the prompt (what Ctrl+C does) must not wedge shutdown."""
    blocking = _BlockingInput()
    monkeypatch.setattr(cli_utils, "_input", blocking)
    registered_before = set(cf_thread._threads_queues)

    task = asyncio.create_task(prompt_mod._ask_user(QUESTION))
    await blocking.wait_started()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The abandoned read is daemon-only: nothing for the interpreter to join.
    assert blocking.threads[0].daemon is True
    assert blocking.threads[0] not in cf_thread._threads_queues
    assert set(cf_thread._threads_queues) == registered_before
    # Answering afterwards must not raise into the cancelled future.
    blocking.release.set()
    await _wait_until(lambda: not blocking.threads[0].is_alive())
    assert not blocking.threads[0].is_alive()


# Exercise the real CLI exit path with a plan question blocked in the reader.
_CTRL_C_SCRIPT = textwrap.dedent(
    """
    import _thread
    import threading
    from unittest.mock import MagicMock, Mock

    import kimix.base as base
    from kimix.cli_impl import core, commands, utils
    import kimix.utils.prompting as prompt_mod
    from kimix.utils.event_loop import get_process_event_loop, run_on_event_loop

    base._stream = MagicMock()
    core._create_default_session = Mock()
    core.get_default_session = Mock()
    core._input = Mock(side_effect=["/plan:demo.md", EOFError()])
    commands._input = Mock(side_effect=["make a plan", "/end"])
    loop = get_process_event_loop()

    def wait_for_answer():
        # Deliver Ctrl+C only once the reader has started. Also wake the
        # event loop on platforms where interrupt_main alone won't wake it.
        loop.call_soon_threadsafe(_thread.interrupt_main)
        threading.Event().wait()

    def plan(*args):
        run_on_event_loop(prompt_mod._ask_user(%r))

    utils._input = wait_for_answer
    commands.prompt_plan = plan
    core._client_cli_loop(Mock())
    core._input.assert_called_once()
    """
    % QUESTION
)


def test_ctrl_c_at_the_plan_question_prints_bye_and_exits(tmp_path: Path) -> None:
    """End-to-end: an interrupted confirmation must not hang interpreter exit."""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(
        [sys.executable, "-c", _CTRL_C_SCRIPT],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.count("bye!") == 1
    # No "Exception ignored on threading shutdown" / "... in atexit callback".
    assert "Exception ignored" not in completed.stderr
    assert "KeyboardInterrupt" not in completed.stderr
