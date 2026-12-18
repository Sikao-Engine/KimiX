"""Cross-instance serialization test for computer_use."""

from __future__ import annotations

import asyncio
import threading

from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval
from kimi_cli.tools.computer_use import ComputerUse, Params


class _Capture:
    snapshot_id = "snap-1"
    window_id = 0
    png_data = None
    elements: list = []

    def summary(self) -> dict:
        return {"ok": True, "action": "capture"}


class _BlockingBackend:
    def __init__(
        self,
        entered: threading.Event,
        release: threading.Event,
        order: list[str],
        label: str,
    ) -> None:
        self.entered = entered
        self.release = release
        self.order = order
        self.label = label

    def capture(self, **kwargs):
        self.entered.set()
        assert self.release.wait(5)
        self.order.append(self.label)
        return _Capture()


async def test_two_computer_use_instances_serialize(
    runtime: Runtime, approval: Approval, session: Session
) -> None:
    entered1 = threading.Event()
    release1 = threading.Event()
    entered2 = threading.Event()
    order: list[str] = []
    backend1 = _BlockingBackend(entered1, release1, order, "one")
    release2 = threading.Event()
    release2.set()
    backend2 = _BlockingBackend(entered2, release2, order, "two")
    tool1 = ComputerUse(runtime, approval, session, backend=backend1)
    tool2 = ComputerUse(runtime, approval, session, backend=backend2)

    task1 = asyncio.create_task(tool1(Params(action="capture", mode="ax")))
    assert await asyncio.to_thread(entered1.wait, 5)
    task2 = asyncio.create_task(tool2(Params(action="capture", mode="ax")))
    await asyncio.sleep(0.05)
    # The second tool instance must not touch the desktop while the first holds
    # the process-wide device lock.
    assert not entered2.is_set()
    release1.set()
    r1, r2 = await asyncio.wait_for(asyncio.gather(task1, task2), timeout=15)
    assert not r1.is_error, r1.message
    assert not r2.is_error, r2.message
    assert entered2.is_set()
    assert order == ["one", "two"]
