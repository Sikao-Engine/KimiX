"""``broadcast`` tool: publish a message to the other agents in this work dir.

The tool itself only *writes*: the message lands in the shared SQLite bus
(:mod:`kimi_cli.tools.broadcast.bus`).  Two things then deliver it:

* every other agent session in **this** process (the root soul and each subagent)
  is woken immediately through the in-process hub
  (:mod:`kimi_cli.tools.broadcast.hub`), so its poller reads the message as soon
  as the publish returns;
* agent sessions in **other** processes wake up on their own poll tick (see
  ``KimiSoul._broadcast_poll_once``).

Either way the reader steers the message into its own context, and never reads
its own publish back.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import anyio
from pydantic import BaseModel, Field

from kimi_cli.soul.agent import Runtime
from kimi_cli.tools.broadcast.bus import (
    MAX_CONTENT_CHARS,
    BroadcastBus,
    BroadcastError,
    remember_local_publish,
)
from kimi_cli.tools.broadcast.hub import notify_local
from kimi_cli.tools.prompt_common import accepts_alias_text
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

__all__ = ["Broadcast", "BroadcastParams"]


class BroadcastParams(BaseModel):
    """Parameters of the ``broadcast`` tool."""

    model_config = {"populate_by_name": True}

    content: str = Field(
        alias="text",  # common LLM variant (mirrors WriteFile / write_plan)
        min_length=1,
        max_length=MAX_CONTENT_CHARS,
        description=(
            "Message to publish to the other agent processes. Keep it self-contained: "
            "recipients only see this text, not your conversation. "
            + accepts_alias_text("content", "text")
        ),
    )


class Broadcast(CallableTool2):
    """Publish one message on the work directory's shared broadcast bus."""

    name: str = "broadcast"
    first_class: ClassVar[bool] = False
    brief_description: ClassVar[str] = "Publish a message to sibling agent sessions."
    description: str = (
                       "Publish a message to the other agent sessions running in this work "
                       "directory, stored in the shared `.kimix_cache/_broadcast.db` bus. Sibling "
                       "sessions (agents, subagents) receive it at once; agents in other "
                       "processes at their next poll (about a second), each as an out-of-band "
                       "steer message in its own context. Use it to share findings, claim files, "
                       "or hand work to a sibling. Your own session does not re-read what you "
                       "published."
                       )
    params: type[BroadcastParams] = BroadcastParams

    def __init__(self, runtime: Runtime):
        super().__init__()
        self._runtime = runtime
        work_dir = Path(str(runtime.session.work_dir))
        self._bus = BroadcastBus(work_dir=work_dir)
        # Identity of the publishing *session* (not the process): the poller of
        # every other session in this process skips it as the sender, and each
        # reader skips its own publishes.  The soul of this same runtime shares
        # the value, so an agent never reads its own message back.
        self._endpoint = runtime.broadcast_endpoint
        self._work_dir = work_dir

    async def __call__(self, params: BroadcastParams) -> ToolReturnValue:
        content = params.content.strip()
        if not content:
            return ToolError(
                output="",
                message="Invalid: broadcast content is empty.",
                brief="invalid content",
            )
        try:
            # SQLite I/O must not block the event loop: a busy database can
            # wait up to the bus timeout, and writers fsync.
            message = await anyio.to_thread.run_sync(self._bus.append, content)
        except BroadcastError as exc:
            return ToolError(
                output="",
                message=f"Failed to broadcast: {exc}",
                brief="broadcast failed",
            )
        remember_local_publish(
            message.time, self._bus.path, publisher=self._endpoint
        )
        # Wake the sibling sessions of *this* process instead of letting them
        # wait for their next poll tick; other processes poll the file.
        woken = notify_local(db_path=self._bus.path, publisher=self._endpoint)
        delivery = (
            f"{woken} sibling session(s) in this process were woken"
            if woken
            else "sibling sessions in this process pick it up on their next poll"
        )
        return ToolOk(
            output=(
                f"Broadcast #{message.time} published ({len(content)} chars) to "
                f"{self._bus.path}; {delivery} and agents in other processes on their "
                f"next poll (about a second)."
            )
        )
