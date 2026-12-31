"""On-demand archived history recall and cross-session memory tools.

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
from pydantic.json_schema import SkipJsonSchema

from kimi_cli.memory.store import (
    MemoryKind,
    MemoryScope,
    MemoryStore,
    normalize_project_key,
)
from kimi_cli.soul.jsonl_search import make_snippet
from kimi_cli.tools.result_dedup_cache import (
    DedupEntry,
    ResultDedupCache,
    bump_session_epoch,
    compute_text_xxh64,
    dedup_enabled,
    format_dedup_pointer,
    get_active_context_info,
    get_result_dedup_cache,
    get_session_epoch,
    make_runtime_scope,
    record_dedup_saved_tokens,
)
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

if TYPE_CHECKING:
    from kimi_cli.soul.agent import Runtime
    from kimi_cli.soul.history_index import HistoryIndex

_MAX_RECALL_CHARS = 12_000
_MEMORY_MIN_DEDUP_TOKENS = 60


def _output_metrics(text: str) -> tuple[int, int, int]:
    """Return ``(lines, bytes_count, tokens)`` for a rendered tool output."""
    lines = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
    bytes_count = len(text.encode("utf-8", errors="replace"))
    try:
        from kimi_cli.utils.tokens import count_tokens

        tokens = int(count_tokens(text))
    except Exception:
        tokens = 0
    return lines, bytes_count, tokens


def _resolve_dedup_env(
    runtime: Any | None,
) -> tuple[ResultDedupCache, Any, str, str | None, int | None] | None:
    """Return ``(cache, session, runtime_scope, turn_id, history_len)`` or None."""
    context_obj, turn_id, current_history_len = get_active_context_info(runtime)
    if context_obj is None or not dedup_enabled(runtime):
        return None
    session = getattr(runtime, "session", None)
    cache = get_result_dedup_cache(session)
    if cache is None:
        return None
    return (
        cache,
        session,
        make_runtime_scope(runtime),
        turn_id,
        current_history_len,
    )


def _record_dedup_output(
    dedup_env: tuple[ResultDedupCache, Any, str, str | None, int | None] | None,
    namespace: str,
    key: tuple[Any, ...],
    output: str,
    *,
    meta: dict[str, Any] | None = None,
) -> DedupEntry | None:
    """Store one successful rendered output in the shared dedup cache."""
    if dedup_env is None:
        return None
    cache, _session, runtime_scope, turn_id, hist_len = dedup_env
    try:
        lines, bytes_count, tokens = _output_metrics(output)
        entry = DedupEntry(
            key=key,
            namespace=namespace,
            runtime_scope=runtime_scope,
            content_xxh64=compute_text_xxh64(output),
            turn=cache.turn_number(turn_id),
            history_len=hist_len or 0,
            lines=lines,
            bytes_count=bytes_count,
            tokens=tokens,
            meta=dict(meta or {}),
        )
        cache.record(entry)
        return entry
    except Exception:
        return None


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
    # Durable content-addressed artifacts (survive process exit).
    artifact_id: str | None = Field(
        default=None,
        description=(
            "Durable artifact id (`art_<16hex>`) to query instead of archived "
            "history. Pair with `artifact_op`."
        ),
    )
    artifact_op: Literal["read_range", "search", "meta"] = Field(
        default="read_range",
        description=(
            "Artifact operation: 'read_range' returns an exact line slice, "
            "'search' regex-searches inside the artifact, 'meta' returns "
            "size/line count/origin metadata."
        ),
    )
    start_line: int = Field(
        default=1,
        ge=1,
        description="1-based first line for artifact_op='read_range'.",
    )
    max_lines: int = Field(
        default=120,
        ge=1,
        le=2000,
        description="Maximum lines returned for artifact_op='read_range'.",
    )
    pattern: str | None = Field(
        default=None,
        description="Regex pattern for artifact_op='search'.",
    )
    force_reread: SkipJsonSchema[bool] = Field(
        default=False,
        description="Bypass recall dedup cache and re-emit full content.",
    )


class RecallTool(CallableTool2[RecallParams]):
    name: str = "recall"
    first_class: ClassVar[bool] = False
    brief_description: ClassVar[str] = "Search archived history and restore pruned output."
    description: str = (
        "Search archived/compacted conversation history on demand or restore an "
        "elided tool output by its `prune_ref` (e.g. `prune_3`). Also query durable "
        "artifacts (`art_...`) via `artifact_id` + `artifact_op` "
        "(read_range/search/meta) across restarts. Use this after compaction, "
        "context pruning, or process restart whenever you need exact details."
    )
    params: type[RecallParams] = RecallParams

    def __init__(
        self,
        runtime: Runtime | None = None,
        history_index: HistoryIndex | None = None,
        on_restore_ref: Callable[[str], None] | None = None,
        artifact_store: Any | None = None,
    ) -> None:
        super().__init__()
        self._runtime = runtime
        self._history_index = history_index
        self._on_restore_ref = on_restore_ref
        self._artifact_store = artifact_store

    def _resolve_artifact_store(self) -> Any | None:
        if self._artifact_store is not None:
            return self._artifact_store
        if self._runtime is not None:
            existing = getattr(self._runtime, "artifact_store", None)
            if existing is not None and hasattr(existing, "get_meta"):
                return existing
            session = getattr(self._runtime, "session", None)
            if session is not None:
                try:
                    from kimi_cli.soul.artifact_store import get_artifact_store

                    return get_artifact_store(session)
                except Exception:  # noqa: BLE001
                    return None
        return None

    @staticmethod
    def _format_artifact_meta(meta: Any, store: Any) -> str:
        try:
            durable_path = str(store.payload_path(meta.artifact_id)).replace("\\", "/")
        except Exception:
            durable_path = ""
        lines = [
            f"artifact_id: {meta.artifact_id}",
            f"kind: {meta.kind}",
            f"byte_size: {meta.byte_size:,}",
            f"line_count: {meta.line_count:,}",
            f"tool_name: {getattr(meta, 'tool_name', None) or '-'}",
            f"command: {getattr(meta, 'command', None) or '-'}",
            f"source_path: {getattr(meta, 'source_path', None) or '-'}",
            f"created_at: {meta.created_at}",
            f"ttl_days: {meta.ttl_days}",
            f"version: {meta.version}",
            f"parent_artifact_id: {getattr(meta, 'parent_artifact_id', None) or '-'}",
        ]
        if durable_path:
            lines.append(f"durable_path: {durable_path}")
        return "\n".join(lines)

    async def _recall_artifact(self, params: RecallParams) -> ToolReturnValue:
        artifact_id = str(params.artifact_id or "").strip()
        store = self._resolve_artifact_store()
        if store is None:
            return ToolError(
                output="",
                message="Durable artifact store is not attached to this session.",
                brief="Artifact store unavailable",
            )
        meta = store.get_meta(artifact_id)
        if meta is None:
            return ToolError(
                output="",
                message=f"Durable artifact '{artifact_id}' was not found.",
                brief="Artifact not found",
            )
        op = params.artifact_op or "read_range"
        start = max(1, int(params.start_line or 1))
        max_lines = max(1, int(params.max_lines or 120))
        pattern = (params.pattern or "").strip()
        force_reread = bool(getattr(params, "force_reread", False))
        dedup_env = _resolve_dedup_env(self._runtime)
        runtime_scope = (
            dedup_env[2] if dedup_env is not None else make_runtime_scope(self._runtime)
        )
        key = (
            runtime_scope,
            "artifact",
            artifact_id,
            op,
            start if op == "read_range" else 0,
            max_lines if op == "read_range" else 0,
            pattern if op == "search" else None,
        )
        if dedup_env is not None and not force_reread:
            cache, session, _, _turn_id, hist_len = dedup_env
            entry = cache.lookup("recall", key, current_history_len=hist_len)
            covered_range: tuple[int, int] | None = None
            if entry is None and op == "read_range":
                entry, covered_range = self._lookup_artifact_cover(
                    cache, runtime_scope, artifact_id, start, max_lines, hist_len
                )
            if entry is not None:
                extra = f", artifact={artifact_id}"
                if covered_range is not None:
                    extra += f", lines {covered_range[0]}-{covered_range[1]}"
                pointer = format_dedup_pointer(
                    "recall", entry, verb="already recalled", extra=extra
                )
                saved = record_dedup_saved_tokens(
                    session,
                    "recall",
                    original_tokens=entry.tokens,
                    pointer_text=pointer,
                )
                return ToolOk(
                    output=pointer,
                    message=(
                        f"Artifact {artifact_id} unchanged since turn {entry.turn} "
                        f"(deduplicated recall; saved ~{saved} tokens)."
                    ),
                    brief=f"Artifact {artifact_id} unchanged (cached)",
                )

        if op == "meta":
            result = ToolOk(
                output=self._cap_text(self._format_artifact_meta(meta, store)),
                brief=f"Artifact metadata {artifact_id}",
            )
            self._record_artifact_entry(
                dedup_env,
                key,
                result,
                artifact_id=artifact_id,
                op=op,
            )
            return result
        if op == "search":
            if not pattern:
                return ToolError(
                    output="",
                    message="`pattern` is required when artifact_op='search'.",
                    brief="Missing search pattern",
                )
            try:
                matches = store.search(
                    artifact_id,
                    pattern,
                    context_lines=2,
                    max_matches=50,
                )
            except ValueError as exc:
                return ToolError(
                    output="",
                    message=str(exc),
                    brief="Invalid search pattern",
                )
            except FileNotFoundError as exc:
                return ToolError(
                    output="",
                    message=str(exc),
                    brief="Artifact not found",
                )
            if not matches:
                result = ToolOk(
                    output=(
                        f"No matches for pattern {pattern!r} in artifact {artifact_id} "
                        f"({meta.line_count:,} lines)."
                    ),
                    brief="No artifact matches",
                )
                self._record_artifact_entry(
                    dedup_env,
                    key,
                    result,
                    artifact_id=artifact_id,
                    op=op,
                )
                return result
            lines = [
                f"[artifact: {artifact_id} | search {pattern!r} | "
                f"{len(matches)} match(es) | {meta.byte_size:,} bytes, "
                f"{meta.line_count:,} lines]"
            ]
            for match in matches:
                lines.append(f"--- line {match.line_no} ---")
                start_line = max(1, match.line_no - len(match.before))
                for offset, text in enumerate(match.before):
                    lines.append(f"  {start_line + offset}: {text}")
                lines.append(f"> {match.line_no}: {match.line}")
                for offset, text in enumerate(match.after):
                    lines.append(f"  {match.line_no + 1 + offset}: {text}")
            result = ToolOk(
                output=self._cap_text("\n".join(lines)),
                brief=f"Found {len(matches)} artifact match(es)",
            )
            self._record_artifact_entry(
                dedup_env,
                key,
                result,
                artifact_id=artifact_id,
                op=op,
            )
            return result

        # op == "read_range" (default)
        if meta.line_count > 0 and start > meta.line_count:
            result = ToolOk(
                output=(
                    f"[artifact: {artifact_id} | lines {start}-{start} of "
                    f"{meta.line_count:,} | {meta.byte_size:,} bytes]\n"
                    f"(start_line {start} is beyond the artifact's last line "
                    f"{meta.line_count})"
                ),
                brief="Artifact range empty",
            )
            self._record_artifact_entry(
                dedup_env,
                key,
                result,
                artifact_id=artifact_id,
                op=op,
                covered_start=start,
                covered_end=start,
                reached_eof=False,
                line_count=meta.line_count,
                covered=False,
            )
            return result
        try:
            body = store.read_range(artifact_id, start_line=start, max_lines=max_lines)
        except FileNotFoundError as exc:
            return ToolError(
                output="",
                message=str(exc),
                brief="Artifact not found",
            )
        returned_lines = len(body.splitlines()) if body else 0
        end_line = start + returned_lines - 1 if returned_lines else start
        header = (
            f"[artifact: {artifact_id} | lines {start}-{end_line} of "
            f"{meta.line_count:,} | {meta.byte_size:,} bytes | {meta.kind}]"
        )
        if body:
            raw_output = header + "\n" + body
            result = ToolOk(
                output=self._cap_text(raw_output),
                brief=f"Recalled {artifact_id} lines {start}-{end_line}",
            )
            capped = len(result.output) < len(raw_output)
            reached_eof = bool(
                not capped and meta.line_count > 0 and end_line >= meta.line_count
            )
            self._record_artifact_entry(
                dedup_env,
                key,
                result,
                artifact_id=artifact_id,
                op=op,
                covered_start=start,
                covered_end=end_line,
                reached_eof=reached_eof,
                line_count=meta.line_count,
                covered=not capped,
            )
            return result
        result = ToolOk(
            output=header + "\n(no content)", brief=f"Recalled {artifact_id}"
        )
        self._record_artifact_entry(
            dedup_env,
            key,
            result,
            artifact_id=artifact_id,
            op=op,
            covered_start=start,
            covered_end=end_line,
            reached_eof=False,
            line_count=meta.line_count,
            covered=False,
        )
        return result

    @staticmethod
    def _record_artifact_entry(
        dedup_env: tuple[ResultDedupCache, Any, str, str | None, int | None] | None,
        key: tuple[Any, ...],
        result: ToolReturnValue,
        *,
        artifact_id: str,
        op: str,
        covered_start: int | None = None,
        covered_end: int | None = None,
        reached_eof: bool = False,
        line_count: int = 0,
        covered: bool = False,
    ) -> None:
        if dedup_env is None or result.is_error or not isinstance(result.output, str):
            return
        cache, _session, runtime_scope, turn_id, hist_len = dedup_env
        try:
            lines, bytes_count, tokens = _output_metrics(result.output)
            entry_meta: dict[str, Any] = {
                "kind": "artifact",
                "artifact_id": artifact_id,
                "op": op,
            }
            if op == "read_range" and covered:
                entry_meta.update(
                    {
                        "covered_start": covered_start,
                        "covered_end": covered_end,
                        "reached_eof": reached_eof,
                        "line_count": line_count,
                    }
                )
            cache.record(
                DedupEntry(
                    key=key,
                    namespace="recall",
                    runtime_scope=runtime_scope,
                    content_xxh64=compute_text_xxh64(result.output),
                    turn=cache.turn_number(turn_id),
                    history_len=hist_len or 0,
                    lines=lines,
                    bytes_count=bytes_count,
                    tokens=tokens,
                    meta=entry_meta,
                )
            )
        except Exception:
            pass

    @staticmethod
    def _lookup_artifact_cover(
        cache: ResultDedupCache,
        runtime_scope: str,
        artifact_id: str,
        start: int,
        max_lines: int,
        current_history_len: int | None,
    ) -> tuple[DedupEntry | None, tuple[int, int] | None]:
        """Return an earlier artifact read_range entry covering ``[start, end]``."""
        required_end = start + max_lines - 1
        for entry in cache.iter_namespace("recall"):
            meta = entry.meta or {}
            if entry.runtime_scope != runtime_scope:
                continue
            if meta.get("kind") != "artifact" or meta.get("artifact_id") != artifact_id:
                continue
            if meta.get("op") != "read_range":
                continue
            if (
                current_history_len is not None
                and entry.history_len > max(0, current_history_len)
            ):
                continue
            raw_start = meta.get("covered_start")
            raw_end = meta.get("covered_end")
            if not isinstance(raw_start, int) or not isinstance(raw_end, int):
                continue
            if raw_start <= start and raw_end >= required_end:
                return entry, (raw_start, raw_end)
            line_count = meta.get("line_count")
            if (
                bool(meta.get("reached_eof"))
                and raw_start <= start
                and isinstance(line_count, int)
                and line_count > 0
                and start <= line_count
                and raw_end >= line_count
            ):
                return entry, (raw_start, raw_end)
        return None, None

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
        # Durable artifact queries work even when no history index
        # is attached (e.g. right after a restart/resume).
        if params.artifact_id:
            return await self._recall_artifact(params)

        index = self._resolve_index()
        if index is None:
            return ToolError(
                output="",
                message="History recall index is not attached to this session.",
                brief="Recall unavailable",
            )

        force_reread = bool(getattr(params, "force_reread", False))
        dedup_env = _resolve_dedup_env(self._runtime)
        runtime_scope = (
            dedup_env[2] if dedup_env is not None else make_runtime_scope(self._runtime)
        )

        # 1. Exact O(1) prune_ref restore
        if params.prune_ref:
            ref = params.prune_ref.strip()
            key = (runtime_scope, "prune_ref", ref)
            if dedup_env is not None and not force_reread:
                cache, session, _, _turn_id, hist_len = dedup_env
                entry = cache.lookup("recall", key, current_history_len=hist_len)
                if entry is not None:
                    # CRITICAL: restored refs must remain protected from
                    # re-pruning even when the content is served from cache.
                    self._notify_restored(ref)
                    pointer = format_dedup_pointer(
                        "recall",
                        entry,
                        verb="already restored",
                        extra=f", ref={ref}",
                    )
                    saved = record_dedup_saved_tokens(
                        session,
                        "recall",
                        original_tokens=entry.tokens,
                        pointer_text=pointer,
                    )
                    return ToolOk(
                        output=pointer,
                        message=(
                            f"Recalled {ref} unchanged since turn {entry.turn} "
                            f"(deduplicated recall; saved ~{saved} tokens)."
                        ),
                        brief=f"Restored {ref} (cached)",
                    )
            turn = index.get_by_prune_ref(ref)
            if turn is None:
                return ToolError(
                    output="",
                    message=f"No archived elided output found for prune_ref '{ref}'.",
                    brief="Prune ref not found",
                )
            self._notify_restored(ref)
            body = self._cap_text(str(turn.get("text", "")))
            output = (
                f"[recalled: {ref} | role={turn.get('role')} | "
                f"turn_id={turn.get('turn_id')}]\n{body}"
            )
            if dedup_env is not None:
                _record_dedup_output(
                    dedup_env,
                    "recall",
                    key,
                    output,
                    meta={"kind": "prune_ref", "ref": ref},
                )
            return ToolOk(
                output=output,
                brief=f"Restored {ref}",
            )

        # 2. Exact turn_id lookup
        if params.turn_id is not None:
            key = (runtime_scope, "turn_id", int(params.turn_id))
            if dedup_env is not None and not force_reread:
                cache, session, _, _turn_id, hist_len = dedup_env
                entry = cache.lookup("recall", key, current_history_len=hist_len)
                if entry is not None:
                    stored_ref = (entry.meta or {}).get("prune_ref")
                    if isinstance(stored_ref, str) and stored_ref:
                        self._notify_restored(stored_ref)
                    pointer = format_dedup_pointer(
                        "recall",
                        entry,
                        verb="already retrieved",
                        extra=f", turn_id={params.turn_id}",
                    )
                    saved = record_dedup_saved_tokens(
                        session,
                        "recall",
                        original_tokens=entry.tokens,
                        pointer_text=pointer,
                    )
                    return ToolOk(
                        output=pointer,
                        message=(
                            f"Archived turn {params.turn_id} unchanged since turn "
                            f"{entry.turn} (deduplicated recall; saved ~{saved} tokens)."
                        ),
                        brief=f"Retrieved turn {params.turn_id} (cached)",
                    )
            turn = index.get_turn(params.turn_id)
            if turn is None:
                return ToolError(
                    output="",
                    message=f"No archived turn found with turn_id={params.turn_id}.",
                    brief="Turn not found",
                )
            prune_ref = (
                turn.get("prune_ref")
                if isinstance(turn.get("prune_ref"), str) and turn["prune_ref"]
                else None
            )
            if prune_ref:
                self._notify_restored(prune_ref)
            body = self._cap_text(str(turn.get("text", "")))
            output = (
                f"[turn_id={turn.get('turn_id')} | role={turn.get('role')} | "
                f"compacted={bool(turn.get('is_compacted'))}]\n{body}"
            )
            if dedup_env is not None:
                _record_dedup_output(
                    dedup_env,
                    "recall",
                    key,
                    output,
                    meta={
                        "kind": "turn_id",
                        "turn_id": int(params.turn_id),
                        "prune_ref": prune_ref,
                    },
                )
            return ToolOk(
                output=output,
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

        key = (
            runtime_scope,
            "query",
            query,
            params.top_k,
            params.compacted_only,
            params.full_text,
        )
        hits = index.search(
            query,
            top_k=params.top_k,
            allow_or_fallback=True,
            compacted_only=params.compacted_only,
        )
        refs: list[str] = []
        if not hits:
            output = f"No archived history turns matched query: {query!r}"
            result = ToolOk(output=output, brief="No recall matches")
        else:
            lines: list[str] = [f"Found {len(hits)} archived turn(s) for {query!r}:"]
            per_hit_cap = max(600, _MAX_RECALL_CHARS // max(1, len(hits)))
            for hit in hits:
                ref = hit.get("prune_ref")
                if isinstance(ref, str) and ref:
                    self._notify_restored(ref)
                    refs.append(ref)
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
            output = "\n".join(lines)
            result = ToolOk(output=output, brief=f"Recalled {len(hits)} turn(s)")

        if dedup_env is not None:
            cache, session, _, _turn_id, hist_len = dedup_env
            output_xxh = compute_text_xxh64(output)
            if not force_reread:
                entry = cache.lookup("recall", key, current_history_len=hist_len)
                if entry is not None and entry.content_xxh64 == output_xxh:
                    stored_refs = (entry.meta or {}).get("refs") or ()
                    if isinstance(stored_refs, (list, tuple)):
                        for stored_ref in stored_refs:
                            if isinstance(stored_ref, str) and stored_ref:
                                self._notify_restored(stored_ref)
                    pointer = format_dedup_pointer(
                        "recall", entry, verb="identical results"
                    )
                    saved = record_dedup_saved_tokens(
                        session,
                        "recall",
                        original_tokens=entry.tokens,
                        pointer_text=pointer,
                    )
                    return ToolOk(
                        output=pointer,
                        message=(
                            f"Recall results for {query!r} unchanged since turn "
                            f"{entry.turn} (deduplicated; saved ~{saved} tokens)."
                        ),
                        brief="Recall results unchanged (cached)",
                    )
            _record_dedup_output(
                dedup_env,
                "recall",
                key,
                output,
                meta={"kind": "query", "query": query, "refs": tuple(refs)},
            )
        return result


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
    force_reread: SkipJsonSchema[bool] = Field(
        default=False,
        description="Bypass memory read dedup cache and re-emit full results.",
    )


class MemoryTool(CallableTool2[MemoryParams]):
    name: str = "memory"
    first_class: ClassVar[bool] = False
    brief_description: ClassVar[str] = "Read or write durable cross-session memories."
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

    def _invalidate_memory_dedup(self) -> None:
        """Bump the memory epoch and drop cached memory reads after a write."""
        try:
            session = getattr(self._runtime, "session", None)
            bump_session_epoch(session, "memory")
            cache = get_result_dedup_cache(session)
            if cache is not None:
                cache.invalidate_namespace("memory")
        except Exception:
            pass

    @staticmethod
    def _maybe_memory_dedup(
        dedup_env: tuple[ResultDedupCache, Any, str, str | None, int | None] | None,
        *,
        action: str,
        proj_key: str,
        normalized_params: tuple[Any, ...],
        result: ToolReturnValue,
        force_reread: bool,
    ) -> ToolReturnValue:
        """Post-execution output-fingerprint dedup for memory search/list."""
        if dedup_env is None or result.is_error or not isinstance(result.output, str):
            return result
        output = result.output
        if not output:
            return result
        _lines, _bytes_count, tokens = _output_metrics(output)
        if tokens < _MEMORY_MIN_DEDUP_TOKENS:
            return result
        cache, session, runtime_scope, _turn_id, hist_len = dedup_env
        memory_epoch = get_session_epoch(session, "memory")
        key = (
            runtime_scope,
            action,
            memory_epoch,
            proj_key,
            normalized_params,
        )
        output_xxh = compute_text_xxh64(output)
        if not force_reread:
            try:
                entry = cache.lookup("memory", key, current_history_len=hist_len)
            except Exception:
                entry = None
            if entry is not None and entry.content_xxh64 == output_xxh:
                pointer = format_dedup_pointer(
                    "memory", entry, verb="unchanged", extra=f", action={action}"
                )
                saved = record_dedup_saved_tokens(
                    session,
                    "memory",
                    original_tokens=entry.tokens or tokens,
                    pointer_text=pointer,
                )
                return ToolOk(
                    output=pointer,
                    message=(
                        f"Memory {action} results unchanged since turn {entry.turn} "
                        f"(deduplicated; saved ~{saved} tokens)."
                    ),
                    brief=f"Memory {action} unchanged (cached)",
                )
        entry = _record_dedup_output(
            dedup_env,
            "memory",
            key,
            output,
            meta={"action": action},
        )
        return result

    async def __call__(self, params: MemoryParams) -> ToolReturnValue:
        store = self._resolve_store()
        if store is None:
            return ToolError(
                output="",
                message="Cross-session memory store is unavailable.",
                brief="Memory unavailable",
            )

        proj_key = self._project_key()
        force_reread = bool(getattr(params, "force_reread", False))
        dedup_env = _resolve_dedup_env(self._runtime)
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
            self._invalidate_memory_dedup()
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
            self._invalidate_memory_dedup()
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
                result = ToolOk(output="No saved memories found.", brief="No memories")
            else:
                lines = [f"Recent memories ({len(items)}):"]
                for item in items:
                    tag_str = f" tags={','.join(item.tags)}" if item.tags else ""
                    lines.append(
                        f"- [{item.id}] ({item.scope}/{item.kind}{tag_str}) {item.content}"
                    )
                result = ToolOk(
                    output="\n".join(lines), brief=f"Listed {len(items)} memories"
                )
            return self._maybe_memory_dedup(
                dedup_env,
                action="list",
                proj_key=proj_key,
                normalized_params=("list", params.scope, params.top_k),
                result=result,
                force_reread=force_reread,
            )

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
            result = ToolOk(
                output=f"No memories matched query: {params.query!r}",
                brief="No memory matches",
            )
        else:
            lines = [f"Matched {len(hits)} memory note(s) for {params.query!r}:"]
            for item in hits:
                tag_str = f" tags={','.join(item.tags)}" if item.tags else ""
                lines.append(
                    f"- [{item.id}] ({item.scope}/{item.kind}{tag_str} | score={item.score:.2f}) {item.content}"
                )
            result = ToolOk(
                output="\n".join(lines), brief=f"Found {len(hits)} memories"
            )
        return self._maybe_memory_dedup(
            dedup_env,
            action="search",
            proj_key=proj_key,
            normalized_params=(
                "search",
                " ".join(params.query.lower().split()),
                params.scope,
                params.top_k,
            ),
            result=result,
            force_reread=force_reread,
        )


__all__ = ["MemoryParams", "MemoryTool", "RecallParams", "RecallTool"]


# Module-scope import so ``typing.get_type_hints`` can resolve the injected
# ``Runtime`` annotation on the recall/memory tool constructors.
from kimi_cli.soul.agent import Runtime  # noqa: E402,F811
from kimi_cli.soul.history_index import HistoryIndex  # noqa: E402,F811
