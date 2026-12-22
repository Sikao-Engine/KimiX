"""KV-cache prefix freeze window.

Freezes the rendered ``(system_prompt, tool_declarations)`` pair for the life
of a cache window so mid-session tool additions/hiding/removals or skill
changes never invalidate the provider's KV prefix cache. Mid-window deltas are
queued as compact trailing notices injected at the tail of conversation
history, and the freeze resets cleanly at deliberate boundaries (compaction
swap, ``/clear``, or explicit reset).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import orjson
import xxhash

from kosong.tooling import Tool

PrefixNoticeCategory = Literal[
    "tool_added",
    "tool_removed",
    "tool_hidden",
    "tool_unhidden",
    "skill_changed",
    "system_changed",
]


def _serialize_tool(tool: Tool) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
    }


def hash_system_prompt(system_prompt: str) -> str:
    return xxhash.xxh128_hexdigest(system_prompt.encode("utf-8", errors="replace"))


def hash_tool_schemas(tools: Sequence[Tool]) -> str:
    payload = orjson.dumps(
        [_serialize_tool(t) for t in tools],
        option=orjson.OPT_SORT_KEYS,
    )
    return xxhash.xxh128_hexdigest(payload)


def combine_prefix_hash(prompt_hash: str, tools_hash: str) -> str:
    return xxhash.xxh128_hexdigest(f"{prompt_hash}:{tools_hash}".encode("ascii"))


@dataclass(frozen=True, slots=True)
class PrefixSnapshot:
    """Immutable snapshot of a frozen KV-cache prefix."""

    system_prompt: str
    tools: tuple[Tool, ...]
    prompt_hash: str
    tools_hash: str
    prefix_hash: str
    frozen_at: float
    window_id: int


@dataclass(frozen=True, slots=True)
class PrefixChangeNotice:
    """Compact trailing notice describing a mid-window change."""

    category: PrefixNoticeCategory
    detail: str
    timestamp: float


class PrefixFreezeWindow:
    """Maintain a byte-stable ``(system_prompt, tools)`` prefix across LLM steps.

    - First call to :meth:`get_frozen` snapshots the canonical system prompt
      and tool schemas.
    - Subsequent calls within the same window return the exact frozen snapshot
      even if tools are added/hidden/unhidden or skills change dynamically.
- Mid-window mutations are recorded via :meth:`record_tool_mutation`,
  :meth:`record_skill_change`, or detected automatically on divergence, and
  rendered as trailing notices via :meth:`render_window_notices`.
    - :meth:`reset` starts a fresh window (typically after compaction swap or
      context clear) so accumulated changes take effect in the next frozen prefix.
    """

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = enabled
        self._lock = threading.RLock()
        self._snapshot: PrefixSnapshot | None = None
        self._window_id: int = 0
        self._pending_notices: list[PrefixChangeNotice] = []
        self._seen_notice_keys: set[tuple[str, str]] = set()
        self._last_live_tool_names: frozenset[str] | None = None
        self._last_live_prompt_hash: str | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def is_frozen(self) -> bool:
        with self._lock:
            return self._snapshot is not None

    @property
    def window_id(self) -> int:
        with self._lock:
            return self._window_id

    @property
    def snapshot(self) -> PrefixSnapshot | None:
        with self._lock:
            return self._snapshot

    @property
    def prefix_hash(self) -> str | None:
        with self._lock:
            return self._snapshot.prefix_hash if self._snapshot is not None else None

    def freeze(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
    ) -> PrefixSnapshot:
        """Explicitly capture and freeze the current prefix."""
        with self._lock:
            frozen_tools = tuple(tools)
            p_hash = hash_system_prompt(system_prompt)
            t_hash = hash_tool_schemas(frozen_tools)
            self._window_id += 1
            snap = PrefixSnapshot(
                system_prompt=system_prompt,
                tools=frozen_tools,
                prompt_hash=p_hash,
                tools_hash=t_hash,
                prefix_hash=combine_prefix_hash(p_hash, t_hash),
                frozen_at=time.time(),
                window_id=self._window_id,
            )
            self._snapshot = snap
            self._last_live_tool_names = frozenset(t.name for t in frozen_tools)
            self._last_live_prompt_hash = p_hash
            self._pending_notices.clear()
            self._seen_notice_keys.clear()
            return snap

    def get_frozen(
        self,
        live_system_prompt: str,
        live_tools: Sequence[Tool],
    ) -> tuple[str, list[Tool]]:
        """Return the active prefix for an LLM step.

        When enabled, freezes on the first step and returns byte-identical
        ``(system_prompt, list(tools))`` on every subsequent step until
        :meth:`reset` is called. Any live divergence is queued as a trailing
        notice rather than mutating the cached prefix.
        """
        if not self._enabled:
            return live_system_prompt, list(live_tools)

        with self._lock:
            if self._snapshot is None:
                snap = self.freeze(live_system_prompt, live_tools)
                return snap.system_prompt, list(snap.tools)

            # Detect silent live divergence (e.g. a caller mutated tools/prompt
            # without going through a mutation callback) and record concise notices.
            live_names = frozenset(t.name for t in live_tools)
            prev_names = (
                self._last_live_tool_names
                if self._last_live_tool_names is not None
                else frozenset(t.name for t in self._snapshot.tools)
            )
            if live_names != prev_names:
                for added in sorted(live_names - prev_names):
                    self._queue_notice_locked("tool_added", added)
                for removed in sorted(prev_names - live_names):
                    self._queue_notice_locked("tool_removed", removed)
                self._last_live_tool_names = live_names

            live_p_hash = hash_system_prompt(live_system_prompt)
            if self._last_live_prompt_hash is not None and live_p_hash != self._last_live_prompt_hash:
                self._queue_notice_locked(
                    "system_changed",
                    "System prompt context updated; changes will activate after the next cache-window reset.",
                )
                self._last_live_prompt_hash = live_p_hash

            return self._snapshot.system_prompt, list(self._snapshot.tools)

    def _queue_notice_locked(self, category: PrefixNoticeCategory, detail: str) -> None:
        key = (category, detail)
        if key in self._seen_notice_keys:
            return
        self._seen_notice_keys.add(key)
        self._pending_notices.append(
            PrefixChangeNotice(category=category, detail=detail, timestamp=time.time())
        )

    def record_tool_mutation(
        self,
        event: str,
        tool_name: str,
        detail: str = "",
    ) -> None:
        """Mutation callback compatible with ``KimiToolset.add_mutation_callback``."""
        mapping: dict[str, PrefixNoticeCategory] = {
            "add": "tool_added",
            "tool_added": "tool_added",
            "remove": "tool_removed",
            "tool_removed": "tool_removed",
            "hide": "tool_hidden",
            "tool_hidden": "tool_hidden",
            "unhide": "tool_unhidden",
            "tool_unhidden": "tool_unhidden",
        }
        category = mapping.get(event)
        if category is None or not tool_name:
            return
        with self._lock:
            if self._snapshot is None:
                return
            self._queue_notice_locked(category, tool_name)

    def record_skill_change(self, detail: str) -> None:
        """Queue a trailing notice when available skills change mid-session."""
        if not detail or not detail.strip():
            return
        with self._lock:
            if self._snapshot is None:
                return
            self._queue_notice_locked("skill_changed", detail.strip())

    def has_pending_notices(self) -> bool:
        with self._lock:
            return bool(self._pending_notices)

    def drain_notices(self) -> list[PrefixChangeNotice]:
        """Return and clear all queued mid-window change notices."""
        with self._lock:
            notices = list(self._pending_notices)
            self._pending_notices.clear()
            return notices

    @staticmethod
    def _format_notices(notices: Sequence[PrefixChangeNotice]) -> str:
        lines = [
            "[Prefix-Window Update Notices — active until the next cache-window reset]"
        ]
        for notice in notices:
            if notice.category == "tool_added":
                lines.append(
                    f"- Tool `{notice.detail}` became available mid-window "
                    "(use `tool_search` / `mcp_invoke` if not in the frozen schema prefix)."
                )
            elif notice.category == "tool_removed":
                lines.append(f"- Tool `{notice.detail}` was removed and is no longer available.")
            elif notice.category == "tool_hidden":
                lines.append(f"- Tool `{notice.detail}` is temporarily hidden/unavailable.")
            elif notice.category == "tool_unhidden":
                lines.append(f"- Tool `{notice.detail}` is now available again.")
            elif notice.category == "skill_changed":
                lines.append(f"- Skill catalog updated: {notice.detail}")
            else:
                lines.append(f"- {notice.detail}")
        return "\n".join(lines)

    def format_pending_notices(self) -> str | None:
        """Drain pending notices and format them as a compact trailing notice block."""
        notices = self.drain_notices()
        if not notices:
            return None
        return self._format_notices(notices)

    def render_window_notices(self) -> str | None:
        """Render queued notices without draining them until the window resets."""
        with self._lock:
            if not self._pending_notices:
                return None
            return self._format_notices(list(self._pending_notices))

    def reset(self, *, reason: str = "compaction") -> None:
        """Clear the frozen snapshot so the next LLM step establishes a new prefix window."""
        with self._lock:
            self._snapshot = None
            self._pending_notices.clear()
            self._seen_notice_keys.clear()
            self._last_live_tool_names = None
            self._last_live_prompt_hash = None
