"""On-demand archived history recall and cross-session memory tools (MiniMax Code §3.5).

Exposes two lightweight tools:
- ``recall``: Search compacted/archived session turns via ``HistoryIndex`` BM25
  (AND-first + fractional-OR fallback) or restore an elided Tier-B tool output
  in O(1) via ``prune_ref``. Restored refs are reported back to the soul/pruner
  so restored content is protected from immediate re-pruning.
- ``memory``: Search, save, list, or delete durable cross-session notes in the
  APSW-backed ``MemoryStore``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, Field

from kimi_cli.memory.store import (
    MemoryKind,
    MemoryScope,
    MemoryStore,
    normalize_project_key,
)
from kimi_cli.soul.jsonl_search import make_snippet
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

if TYPE_CHECKING:
    from kimi_cli.soul.agent import Runtime
    from kimi_cli.soul.history_index import HistoryIndex

_MAX_RECALL_CHARS = 12_000


class RecallParams(BaseModel):
    query: str = Field(
        default="",
        description=(
            "Search query over archived/compacted conversation turns (BM25 + CJK + "
            "literal fallback). Required unless `prune_ref` or `turn_id` is supplied."
        ),
    )
    prune_ref: str | None = Field(
        default=None,
        description=(
            "Exact elision reference (e.g. 'prune_3') from a `[context-elided: ...]` "
            "stub to restore the original content in O(1)."
        ),
    )
    turn_id: int | None = Field(
        default=None,
        ge=0,
        description="Optional exact archived turn_id to retrieve verbatim.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum search hits to return (1-20).",
    )
    compacted_only: bool = Field(
        default=False,
        description="When true, search only turns already archived by compaction.",
    )
    full_text: bool = Field(
        default=False,
        description="When true, return full turn text (capped) instead of compact snippets.",
    )


class RecallTool(CallableTool2[RecallParams]):
    name: str = "recall"
    first_class: ClassVar[bool] = False
    description: str = (
        "Search archived/compacted conversation history on demand or restore an "
        "elided tool output by its `prune_ref` (e.g. `prune_3`). Use this after "
        "compaction or context pruning whenever you need exact details from earlier turns."
    )
    params: type[RecallParams] = RecallParams

    def __init__(
        self,
        runtime: Runtime | None = None,
        history_index: HistoryIndex | None = None,
        on_restore_ref: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__()
        self._runtime = runtime
        self._history_index = history_index
        self._on_restore_ref = on_restore_ref

    def _resolve_index(self) -> HistoryIndex | None:
        if self._history_index is not None:
            return self._history_index
        if self._runtime is not None:
            return getattr(self._runtime, "history_index", None)
        return None

    def _notify_restored(self, ref: str) -> None:
        if not ref:
            return
        if self._on_restore_ref is not None:
            try:
                self._on_restore_ref(ref)
            except Exception:  # noqa: BLE001
                pass
        if self._runtime is not None:
            cb = getattr(self._runtime, "on_recall_ref", None)
            if callable(cb):
                try:
                    cb(ref)
                except Exception:  # noqa: BLE001
                    pass

    @staticmethod
    def _cap_text(text: str, limit: int = _MAX_RECALL_CHARS) -> str:
        if len(text) <= limit:
            return text
        return text[:limit].rstrip() + f"\n... [truncated {len(text) - limit} chars]"

    async def __call__(self, params: RecallParams) -> ToolReturnValue:
        index = self._resolve_index()
        if index is None:
            return ToolError(
                output="",
                message="History recall index is not attached to this session.",
                brief="Recall unavailable",
            )

        # 1. Exact O(1) prune_ref restore
        if params.prune_ref:
            ref = params.prune_ref.strip()
            turn = index.get_by_prune_ref(ref)
            if turn is None:
                return ToolError(
                    output="",
                    message=f"No archived elided output found for prune_ref '{ref}'.",
                    brief="Prune ref not found",
                )
            self._notify_restored(ref)
            body = self._cap_text(str(turn.get("text", "")))
            return ToolOk(
                output=f"[recalled: {ref} | role={turn.get('role')} | turn_id={turn.get('turn_id')}]\n{body}",
                brief=f"Restored {ref}",
            )

        # 2. Exact turn_id lookup
        if params.turn_id is not None:
            turn = index.get_turn(params.turn_id)
            if turn is None:
                return ToolError(
                    output="",
                    message=f"No archived turn found with turn_id={params.turn_id}.",
                    brief="Turn not found",
                )
            if isinstance(turn.get("prune_ref"), str) and turn["prune_ref"]:
                self._notify_restored(turn["prune_ref"])
            body = self._cap_text(str(turn.get("text", "")))
            return ToolOk(
                output=(
                    f"[turn_id={turn.get('turn_id')} | role={turn.get('role')} | "
                    f"compacted={bool(turn.get('is_compacted'))}]\n{body}"
                ),
                brief=f"Retrieved turn {params.turn_id}",
            )

        # 3. BM25 / fractional-OR / literal search
        query = params.query.strip()
        if not query:
            return ToolError(
                output="",
                message="Provide `query`, `prune_ref`, or `turn_id` to recall archived history.",
                brief="Missing recall query",
            )

        hits = index.search(
            query,
            top_k=params.top_k,
            allow_or_fallback=True,
            compacted_only=params.compacted_only,
        )
        if not hits:
            return ToolOk(
                output=f"No archived history turns matched query: {query!r}",
                brief="No recall matches",
            )

        lines: list[str] = [f"Found {len(hits)} archived turn(s) for {query!r}:"]
        per_hit_cap = max(600, _MAX_RECALL_CHARS // max(1, len(hits)))
        for hit in hits:
            ref = hit.get("prune_ref")
            if isinstance(ref, str) and ref:
                self._notify_restored(ref)
            ref_tag = f" | ref={ref}" if ref else ""
            compacted_tag = " | compacted" if hit.get("is_compacted") else ""
            header = (
                f"\n--- turn_id={hit['turn_id']} | role={hit['role']}"
                f"{ref_tag}{compacted_tag} | score={hit.get('score', 0.0):.2f} ---"
            )
            text = str(hit.get("text", ""))
            body = (
                self._cap_text(text, per_hit_cap)
                if params.full_text
                else make_snippet(text, query, max_chars=240)
            )
            lines.append(header)
            lines.append(body)
        return ToolOk(
            output="\n".join(lines),
            brief=f"Recalled {len(hits)} turn(s)",
        )


class MemoryParams(BaseModel):
    action: Literal["search", "save", "list", "delete"] = Field(
        default="search",
        description="Operation: 'search' memories, 'save' a durable note, 'list' recent notes, or 'delete' by id.",
    )
    query: str = Field(
        default="",
        description="Search query (used when action='search').",
    )
    content: str = Field(
        default="",
        description="Durable note text to save (used when action='save').",
    )
    kind: MemoryKind = Field(
        default="note",
        description="Memory category: preference, decision, fact, convention, solution, or note.",
    )
    scope: MemoryScope | None = Field(
        default=None,
        description="Memory scope: 'project' (current workspace) or 'global' (all projects). Defaults to 'project' on save, both on search/list.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Optional tags for action='save'.",
    )
    memory_id: str | None = Field(
        default=None,
        description="Memory ID to delete (used when action='delete').",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=25,
        description="Maximum memories to return for search/list.",
    )


class MemoryTool(CallableTool2[MemoryParams]):
    name: str = "memory"
    first_class: ClassVar[bool] = False
    description: str = (
        "Read or write durable cross-session memories (user preferences, project "
        "conventions, architectural decisions, verified solutions) persisted in "
        "the local memory database."
    )
    params: type[MemoryParams] = MemoryParams

    def __init__(
        self,
        runtime: Runtime | None = None,
        store: MemoryStore | None = None,
    ) -> None:
        super().__init__()
        self._runtime = runtime
        self._store = store

    def _resolve_store(self) -> MemoryStore | None:
        if self._store is not None:
            return self._store
        if self._runtime is not None:
            existing = getattr(self._runtime, "memory_store", None)
            if existing is not None:
                return existing
            # Lazy-init default store if runtime didn't attach one yet
            try:
                created = MemoryStore()
                self._runtime.memory_store = created
                return created
            except Exception:  # noqa: BLE001
                return None
        return None

    def _project_key(self) -> str:
        if self._runtime is None:
            return ""
        work_dir = getattr(getattr(self._runtime, "session", None), "work_dir", None)
        return normalize_project_key(str(work_dir) if work_dir is not None else None)

    def _session_id(self) -> str:
        if self._runtime is None:
            return ""
        return str(getattr(getattr(self._runtime, "session", None), "id", "") or "")

    async def __call__(self, params: MemoryParams) -> ToolReturnValue:
        store = self._resolve_store()
        if store is None:
            return ToolError(
                output="",
                message="Cross-session memory store is unavailable.",
                brief="Memory unavailable",
            )

        proj_key = self._project_key()
        if params.action == "save":
            if not params.content.strip():
                return ToolError(
                    output="",
                    message="`content` is required when action='save'.",
                    brief="Missing memory content",
                )
            save_scope: MemoryScope = params.scope or ("project" if proj_key else "global")
            item = store.save(
                params.content,
                kind=params.kind,
                scope=save_scope,
                project_key=proj_key,
                tags=params.tags,
                source_session_id=self._session_id(),
            )
            return ToolOk(
                output=f"Saved memory {item.id} [{item.scope}/{item.kind}]: {item.content}",
                brief=f"Saved memory {item.id}",
            )

        if params.action == "delete":
            if not params.memory_id:
                return ToolError(
                    output="",
                    message="`memory_id` is required when action='delete'.",
                    brief="Missing memory_id",
                )
            deleted = store.delete(params.memory_id.strip())
            if not deleted:
                return ToolError(
                    output="",
                    message=f"Memory '{params.memory_id}' not found.",
                    brief="Memory not found",
                )
            return ToolOk(
                output=f"Deleted memory {params.memory_id}.",
                brief=f"Deleted {params.memory_id}",
            )

        if params.action == "list":
            items = store.list_recent(
                limit=params.top_k,
                project_key=proj_key or None,
                scope=params.scope,
            )
            if not items:
                return ToolOk(output="No saved memories found.", brief="No memories")
            lines = [f"Recent memories ({len(items)}):"]
            for item in items:
                tag_str = f" tags={','.join(item.tags)}" if item.tags else ""
                lines.append(f"- [{item.id}] ({item.scope}/{item.kind}{tag_str}) {item.content}")
            return ToolOk(output="\n".join(lines), brief=f"Listed {len(items)} memories")

        # action == "search"
        if not params.query.strip():
            return ToolError(
                output="",
                message="`query` is required when action='search'.",
                brief="Missing memory query",
            )
        hits = store.search(
            params.query,
            project_key=proj_key or None,
            scope=params.scope,
            top_k=params.top_k,
        )
        if not hits:
            return ToolOk(
                output=f"No memories matched query: {params.query!r}",
                brief="No memory matches",
            )
        lines = [f"Matched {len(hits)} memory note(s) for {params.query!r}:"]
        for item in hits:
            tag_str = f" tags={','.join(item.tags)}" if item.tags else ""
            lines.append(
                f"- [{item.id}] ({item.scope}/{item.kind}{tag_str} | score={item.score:.2f}) {item.content}"
            )
        return ToolOk(output="\n".join(lines), brief=f"Found {len(hits)} memories")


__all__ = ["MemoryParams", "MemoryTool", "RecallParams", "RecallTool"]
