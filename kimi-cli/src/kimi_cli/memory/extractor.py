"""Idle / PostCompact / SessionEnd cross-session memory extractor (MiniMax Code §3.5).

Distills durable cross-session notes (user preferences, standing conventions,
architectural decisions, verified solutions) from conversation history or
compaction summaries into :class:`kimi_cli.memory.store.MemoryStore`.

Design invariants:
- Failure-isolated: extraction never raises into the caller or blocks shutdown.
- Fast deterministic extraction works completely offline with zero LLM latency;
  can run safely in ``PostCompact`` and ``SessionEnd`` hooks.
- Deduplication is guaranteed by :meth:`MemoryStore.save`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import regex as re

from kimi_cli.memory.store import MemoryItem, MemoryKind, MemoryScope, MemoryStore
from kimi_cli.soul.jsonl_search import extract_text_from_content
from kimi_cli.utils.logging import logger
from kosong.message import Message

_MAX_CANDIDATE_CHARS = 280
_PREFERENCE_RE = re.compile(
    r"(?i)\b(?:always use|never use|prefer|do not use|don't use|remember that|my preference|from now on)\b"
    r"|(?:始终使用|不要使用|以后都|记住|偏好)"
)
_DECISION_RE = re.compile(
    r"(?i)\b(?:decided to|decision:|chosen over|we will use|architecture:|convention:|invariant:)\b"
    r"|(?:决定采用|约定|架构决策)"
)
_SOLUTION_RE = re.compile(
    r"(?i)\b(?:root cause|fixed by|solution:|workaround:|resolved by)\b"
    r"|(?:根因|解决方案|修复方式)"
)


class MemoryExtractor:
    """Extract durable cross-session memories from conversation messages or summaries."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        project_key: str = "",
        session_id: str = "",
        max_items_per_run: int = 8,
    ) -> None:
        self._store = store
        self._project_key = project_key
        self._session_id = session_id
        self._max_items_per_run = max_items_per_run
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def extract_from_texts(
        self,
        entries: Sequence[tuple[str, str]],
        *,
        scope: MemoryScope = "project",
    ) -> list[MemoryItem]:
        """Synchronously extract durable memories from ``(role, text)`` pairs.

        Never raises; returns the list of newly saved/updated items.
        """
        saved: list[MemoryItem] = []
        try:
            for role, raw_text in entries:
                if len(saved) >= self._max_items_per_run:
                    break
                if not raw_text or not raw_text.strip():
                    continue
                # Strip fenced code blocks and system-reminder tags
                cleaned_body = re.sub(r"```[\s\S]*?```", "", raw_text)
                cleaned_body = re.sub(
                    r"<system-reminder>[\s\S]*?</system-reminder>", "", cleaned_body
                )
                for raw_line in cleaned_body.splitlines():
                    if len(saved) >= self._max_items_per_run:
                        break
                    line = raw_line.strip().lstrip("-*•# ").strip()
                    if len(line) < 16 or len(line) > _MAX_CANDIDATE_CHARS:
                        continue
                    if line.endswith("?"):
                        continue
                    kind: MemoryKind | None = None
                    importance = 1.0
                    if role == "user" and _PREFERENCE_RE.search(line):
                        kind = "preference"
                        importance = 1.3
                    elif _DECISION_RE.search(line):
                        kind = "decision"
                        importance = 1.2
                    elif _SOLUTION_RE.search(line):
                        kind = "solution"
                        importance = 1.1
                    if kind is None:
                        continue
                    item = self._store.save(
                        line,
                        kind=kind,
                        scope=scope,
                        project_key=self._project_key,
                        tags=[kind, role],
                        source_session_id=self._session_id,
                        importance=importance,
                    )
                    saved.append(item)
        except Exception as exc:  # noqa: BLE001 — failure-isolated
            logger.warning("Memory extraction failed: {err}", err=exc)
        return saved

    def extract_from_messages(
        self,
        messages: Sequence[Message],
        *,
        scope: MemoryScope = "project",
    ) -> list[MemoryItem]:
        pairs: list[tuple[str, str]] = []
        for msg in messages:
            if msg.role not in ("user", "assistant"):
                continue
            text = extract_text_from_content(msg.content)
            if text.strip():
                pairs.append((msg.role, text))
        return self.extract_from_texts(pairs, scope=scope)

    def schedule_background_extraction(
        self,
        messages: Sequence[Message],
        *,
        scope: MemoryScope = "project",
    ) -> asyncio.Task[list[MemoryItem]] | None:
        """Run memory extraction in a worker thread without blocking the event loop."""
        snapshot = list(messages)
        if not snapshot:
            return None

        async def _run() -> list[MemoryItem]:
            return await asyncio.to_thread(
                self.extract_from_messages, snapshot, scope=scope
            )

        task = asyncio.create_task(_run(), name="kimix-memory-extract")
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def flush(self, *, timeout: float = 3.0) -> None:
        """Await any pending background extraction tasks cleanly."""
        if not self._bg_tasks:
            return
        tasks = list(self._bg_tasks)
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=timeout,
            )
        except TimeoutError:
            for t in tasks:
                if not t.done():
                    t.cancel()
