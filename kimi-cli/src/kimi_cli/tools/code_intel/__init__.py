"""Deferred consolidated code-intelligence tool.

One second-class (``first_class = False``) tool exposes the entire repository
intelligence surface without adding six or eight schemas to the initial
prompt.  ``tool_search`` reveals its schema; calling it before discovery is
rejected by the toolset's second-class gate.

Actions:

* ``repo_map`` — compact token-budgeted semantic repository map.
* ``outline`` — structural outline (signatures + line ranges) of one file.
* ``definition`` — go-to-definition (LSP first, AST/import fallback).
* ``references`` — find-references across the workspace.
* ``hover`` — signature, type annotations and docstring.
* ``diagnostics`` — structured syntax/lint diagnostics (``path:line:col``).
* ``call_graph`` — callers/callees call hierarchy.
* ``dependency_closure`` — dependency/tests closure via ``dep_graph``.
* ``search`` — hybrid BM25 + symbol + git repository search, trimmed with
  the value-per-token context allocator.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar, Literal, override

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from kimi_cli.lsp.client import (
    Diagnostic,
    LspClientManager,
    LspHover,
    LspLocation,
)
from kimi_cli.lsp.fallback import FallbackIntelligence
from kimi_cli.repo.metrics import record_retrieval_result
from kimi_cli.repo.repo_map import render_repo_map
from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.tools.file.outline import (
    extract_outline,
    fallback_message,
    render_outline,
)
from kimi_cli.tools.result_dedup_cache import (
    DedupEntry,
    ResultDedupCache,
    canonical_path_str,
    compute_file_fingerprint,
    compute_text_xxh64,
    dedup_enabled,
    format_dedup_pointer,
    get_active_context_info,
    get_result_dedup_cache,
    get_session_epoch,
    make_runtime_scope,
    record_dedup_saved_tokens,
)
from kimi_cli.utils.logging import logger
from kimi_cli.utils.tokens import count_tokens
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

__all__ = ["CodeIntelParams", "CodeIntelTool"]

_MAX_OUTPUT_CHARS = 24_000


class CodeIntelParams(BaseModel):
    action: Literal[
        "repo_map",
        "outline",
        "definition",
        "references",
        "hover",
        "diagnostics",
        "call_graph",
        "dependency_closure",
        "search",
    ] = Field(
        description=(
            "Repository intelligence operation to run: 'repo_map' (semantic map), "
            "'outline' (file structure/signatures), 'definition', 'references', "
            "'hover' (signature/types/docstring), 'diagnostics', 'call_graph', "
            "'dependency_closure' (dependencies + mapped tests), or 'search'."
        ),
    )
    symbol: str | None = Field(
        default=None,
        description=(
            "Symbol name (e.g. 'ClassName.method' or 'func') for definition / "
            "references / hover / call_graph / dependency_closure."
        ),
    )
    path: str | None = Field(
        default=None,
        description=(
            "File path (absolute or workspace-relative) for outline / diagnostics / "
            "definition / references / hover / call_graph / dependency_closure."
        ),
    )
    line: int | None = Field(
        default=None,
        ge=1,
        description="1-based line number for position-based queries.",
    )
    col: int | None = Field(
        default=None,
        ge=1,
        description="1-based column number for position-based queries.",
    )
    query: str | None = Field(
        default=None,
        description=(
            "Query text for action='search', query-biased 'repo_map', or a "
            "dependency_closure seed when path/symbol are omitted."
        ),
    )
    direction: Literal["both", "callers", "callees"] = Field(
        default="both",
        description="Call graph direction for action='call_graph'.",
    )
    depth: int = Field(
        default=2,
        ge=1,
        le=6,
        description="Traversal depth for call_graph / dependency_closure (1-6).",
    )
    token_budget: int = Field(
        default=1200,
        ge=100,
        le=20000,
        description="Token budget for repo_map / outline / dependency_closure / search output.",
    )
    include_tests: bool = Field(
        default=True,
        description="Include mapped test files for action='dependency_closure'.",
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum results to render for search / references / definition / call_graph.",
    )
    force_reread: SkipJsonSchema[bool] = Field(
        default=False,
        description="Bypass the cross-turn code_intel dedup cache and recompute the result.",
    )


class CodeIntelTool(CallableTool2[CodeIntelParams]):
    """Second-class consolidated code intelligence tool."""

    name: str = "code_intel"
    first_class: ClassVar[bool] = False
    brief_description: ClassVar[str] = "Query repository map, outlines, definitions and references."
    description: str = (
        "Code intelligence over the workspace — interface-first: inspect signatures, "
        "outlines, definitions and dependency closure BEFORE reading whole files. "
        "Actions: repo_map (compact semantic repository map), outline (file signatures "
        "with line ranges), definition (go-to-definition, LSP or AST fallback), "
        "references (find-references), hover (signature/type annotations/docstring), "
        "diagnostics (path:line:col errors), call_graph (callers/callees), "
        "dependency_closure (imports/callers/tests within a token budget), and search "
        "(hybrid lexical+symbol repository search). Prefer this over dumping large files."
    )
    params: type[CodeIntelParams] = CodeIntelParams

    def __init__(
        self,
        runtime: Runtime | None = None,
        session: Session | None = None,
        *,
        enable_lsp: bool = True,
        lsp_manager: LspClientManager | None = None,
    ) -> None:
        super().__init__()
        self._runtime = runtime
        self._session = session if session is not None else getattr(runtime, "session", None)
        self._enable_lsp = enable_lsp
        self._lsp_manager = lsp_manager
        self._fallback_by_dir: dict[str, FallbackIntelligence] = {}
        self._last_ok_files: list[str] = []

    # ── environment helpers ──────────────────────────────────────────────

    def _work_dir(self) -> Path:
        if self._session is not None:
            wd = getattr(self._session, "work_dir", None)
            if wd is not None:
                return Path(str(wd)).resolve()
        if self._runtime is not None:
            args = getattr(self._runtime, "builtin_args", None)
            wd = getattr(args, "KIMI_WORK_DIR", None) if args is not None else None
            if wd is not None:
                return Path(str(wd)).resolve()
        return Path.cwd().resolve()

    def _resolve_path(self, raw: str | Path) -> Path:
        p = Path(str(raw))
        if not p.is_absolute():
            p = self._work_dir() / p
        try:
            return p.resolve()
        except OSError:
            return p

    def _display_path(self, raw: str | Path) -> str:
        try:
            resolved = self._resolve_path(raw)
            rel = resolved.relative_to(self._work_dir())
            return rel.as_posix()
        except (ValueError, OSError):
            return str(raw).replace("\\", "/")

    def _fallback(self) -> FallbackIntelligence:
        key = str(self._work_dir())
        fb = self._fallback_by_dir.get(key)
        if fb is None:
            fb = FallbackIntelligence(self._work_dir())
            self._fallback_by_dir[key] = fb
        return fb

    def _get_lsp_manager(self) -> LspClientManager | None:
        if not self._enable_lsp:
            return None
        if self._lsp_manager is None:
            self._lsp_manager = LspClientManager(self._work_dir())
        return self._lsp_manager

    def _record(self, output: str, files: list[str] | None = None) -> None:
        try:
            record_retrieval_result(
                self._session,
                "code_intel",
                output=output,
                files_retrieved=files or (),
            )
        except Exception:
            pass

    def _ok(self, output: str, brief: str, *, files: list[str] | None = None) -> ToolOk:
        if len(output) > _MAX_OUTPUT_CHARS:
            output = (
                output[: _MAX_OUTPUT_CHARS - 80].rstrip()
                + f"\n... [truncated {len(output) - _MAX_OUTPUT_CHARS} chars]"
            )
        self._record(output, files)
        self._last_ok_files = list(files or ())
        return ToolOk(output=output, brief=brief)

    def _error(self, message: str, brief: str = "code_intel error") -> ToolError:
        return ToolError(output="", message=message, brief=brief)

    # ── dispatcher ───────────────────────────────────────────────────────

    def _lsp_ready_tag(self, canonical_path: str | None) -> str:
        """Return a backend tag distinguishing live LSP results from fallback.

        The tag is part of the diagnostics/hover cache key so a fallback result
        cached while no LSP server was live is never served after a server warms
        up (and a live-server result is not served after it dies, which would
        lose diagnostics).  Any exception degrades to the conservative
        ``fallback`` tag.
        """
        if not self._enable_lsp:
            return "fallback"
        lsp = self._lsp_manager
        if lsp is None:
            return "fallback"
        try:
            clients = getattr(lsp, "_clients", None)
            if not isinstance(clients, dict) or not clients:
                return "fallback"
            if canonical_path:
                from kimi_cli.lsp.client import detect_language

                language = detect_language(canonical_path)
                if language:
                    client = clients.get(language)
                    if client is not None and getattr(client, "running", False):
                        return "lsp"
                    return "fallback"
            if any(getattr(client, "running", False) for client in clients.values()):
                return "lsp"
        except Exception:
            return "fallback"
        return "fallback"

    async def _build_dedup_key(
        self, params: CodeIntelParams, runtime_scope: str, session: Session | None
    ) -> tuple[tuple[object, ...] | None, str | None]:
        """Build the action-partitioned dedup key for *params*.

        * ``outline`` — single-file pure static: keyed on the file fingerprint
          (mtime_ns, size, content hash) plus token budget; survives unrelated
          workspace mutations.
        * ``diagnostics`` / ``hover`` — cross-file / semantic: keyed on the
          target file, workspace epoch and live-LSP backend tag.
        * everything else — workspace-level: keyed on the workspace epoch and
          the normalized parameter tuple.
        """
        action = params.action
        canonical: str | None = None
        if params.path:
            try:
                canonical = canonical_path_str(self._resolve_path(params.path))
            except Exception:
                canonical = canonical_path_str(params.path)
        symbol = (params.symbol or "").strip() or None
        query = (params.query or "").strip() or None
        if action == "outline":
            if not canonical or not params.path:
                return None, None
            fp = await asyncio.to_thread(compute_file_fingerprint, canonical)
            if fp is None:
                return None, None
            mtime_ns, size, digest = fp
            key = (
                runtime_scope,
                "outline",
                canonical,
                mtime_ns,
                size,
                digest,
                int(params.token_budget),
            )
            return key, canonical
        if action in ("diagnostics", "hover"):
            ws_epoch = get_session_epoch(session, "workspace")
            lsp_tag = self._lsp_ready_tag(canonical)
            key = (
                runtime_scope,
                action,
                canonical or "",
                ws_epoch,
                params.line,
                params.col,
                symbol,
                int(params.token_budget),
                lsp_tag,
            )
            return key, canonical
        ws_epoch = get_session_epoch(session, "workspace")
        normalized_params = (
            canonical,
            symbol,
            params.line,
            params.col,
            query,
            params.direction,
            int(params.depth),
            int(params.token_budget),
            bool(params.include_tests),
            int(params.limit),
        )
        key = (runtime_scope, action, ws_epoch, normalized_params)
        return key, None

    @override
    async def __call__(self, params: CodeIntelParams) -> ToolReturnValue:
        action = params.action
        handler = getattr(self, f"_action_{action}", None)
        if handler is None:
            return self._error(f"Unknown code_intel action: {action!r}", "Invalid action")
        session = (
            self._session
            if self._session is not None
            else getattr(self._runtime, "session", None)
        )
        runtime_scope = make_runtime_scope(self._runtime)
        context_obj, turn_id, current_history_len = get_active_context_info(
            self._runtime
        )
        cache: ResultDedupCache | None = None
        dedup_key: tuple[object, ...] | None = None
        canonical_path: str | None = None
        turn_no = 0
        if context_obj is not None and dedup_enabled(self._runtime):
            try:
                cache = get_result_dedup_cache(session)
                if cache is not None:
                    turn_no = cache.turn_number(turn_id)
                    dedup_key, canonical_path = await self._build_dedup_key(
                        params, runtime_scope, session
                    )
            except Exception:
                cache = None
                dedup_key = None
                canonical_path = None
        if cache is not None and dedup_key is not None and not params.force_reread:
            try:
                entry = cache.lookup(
                    "code_intel", dedup_key, current_history_len=current_history_len
                )
            except Exception:
                entry = None
            if entry is not None:
                pointer = format_dedup_pointer(
                    f"code_intel:{action}", entry, verb="unchanged"
                )
                files = entry.meta.get("files") if isinstance(entry.meta, dict) else None
                record_dedup_saved_tokens(
                    session,
                    "code_intel",
                    original_tokens=entry.tokens,
                    pointer_text=pointer,
                    files_retrieved=files or (),
                )
                return ToolOk(
                    output=pointer,
                    message=pointer,
                    brief=f"{action} unchanged (cached)",
                )
        self._last_ok_files = []
        try:
            result: ToolReturnValue = await handler(params)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("code_intel action failed", action=action, exc_info=True)
            return self._error(
                f"code_intel action {action!r} failed: {type(exc).__name__}: {exc}",
                f"code_intel {action} failed",
            )
        if cache is not None and dedup_key is not None and isinstance(result, ToolOk):
            try:
                output_text = (
                    result.output if isinstance(result.output, str) else str(result.output)
                )
                lines_count = output_text.count("\n") + (
                    1 if output_text and not output_text.endswith("\n") else 0
                )
                files = list(self._last_ok_files)
                if not files and canonical_path:
                    files = [canonical_path]
                cache.record(
                    DedupEntry(
                        key=dedup_key,
                        namespace="code_intel",
                        runtime_scope=runtime_scope,
                        content_xxh64=compute_text_xxh64(output_text),
                        turn=turn_no,
                        history_len=current_history_len or 0,
                        lines=lines_count,
                        bytes_count=len(output_text.encode("utf-8", errors="replace")),
                        tokens=count_tokens(output_text),
                        truncated="[truncated" in output_text,
                        canonical_path=canonical_path,
                        meta={"action": action, "files": files},
                    )
                )
            except Exception:
                pass
        return result

    # ── repo_map ─────────────────────────────────────────────────────────

    async def _action_repo_map(self, params: CodeIntelParams) -> ToolReturnValue:
        work_dir = self._work_dir()
        query = (params.query or "").strip() or None
        budget = max(200, min(int(params.token_budget), 20_000))
        try:
            text = await asyncio.to_thread(
                render_repo_map, work_dir, max_tokens=budget, query=query
            )
        except Exception as exc:
            return self._error(f"Failed to build repository map: {exc}", "Repo map failed")
        if not text.strip():
            return self._ok("Repository map is empty (no indexable files).", "Empty repo map")
        files: list[str] = []
        for line in text.splitlines():
            if line.startswith("- "):
                parts = line.split()
                if len(parts) > 1:
                    files.append(parts[1])
        brief = f"Repo map ({len(files)} files)"
        return self._ok(text, brief, files=files)

    # ── outline ──────────────────────────────────────────────────────────

    async def _action_outline(self, params: CodeIntelParams) -> ToolReturnValue:
        if not params.path:
            return self._error(
                "`path` is required for action='outline' (file to outline).",
                "Missing path",
            )
        path = self._resolve_path(params.path)
        if not path.is_file():
            return self._error(f"File not found: {params.path}", "File not found")
        display = self._display_path(path)
        budget = max(100, int(params.token_budget))

        def _work() -> tuple[str, bool, str]:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                return "", False, str(exc)
            outline = extract_outline(text, display)
            if not outline.supported:
                return fallback_message(display), False, ""
            rendered = render_outline(outline, display_path=display, max_tokens=budget)
            return rendered, True, "" if outline.parsed else "unparsed"

        rendered, supported, note = await asyncio.to_thread(_work)
        if not rendered:
            return self._error(f"Cannot read file {params.path}: {note}", "Outline failed")
        if not supported:
            return self._ok(rendered, "Outline unsupported")
        if note == "unparsed":
            rendered += "\nNote: file failed to parse; outline may be incomplete."
        return self._ok(rendered, f"Outline of {display}", files=[display])

    # ── definition ───────────────────────────────────────────────────────

    async def _action_definition(self, params: CodeIntelParams) -> ToolReturnValue:
        symbol = (params.symbol or "").strip() or None
        if not params.path and not symbol:
            return self._error(
                "Provide `symbol` or `path` (+ `line`/`col`) for action='definition'.",
                "Missing definition target",
            )
        path = self._resolve_path(params.path) if params.path else None
        locations: list[LspLocation] = []
        lsp = self._get_lsp_manager()
        if (
            lsp is not None
            and path is not None
            and path.is_file()
            and params.line is not None
            and params.col is not None
        ):
            try:
                result = await lsp.definition(path, params.line, params.col)
            except Exception:
                result = None
            if result:
                locations = result
        if not locations:
            fb = self._fallback()
            try:
                if path is not None and path.is_file():
                    locations = await fb.adefinition(
                        path, params.line, params.col, symbol=symbol
                    )
                else:
                    locations = await fb.adefinition(symbol=symbol)
            except Exception:
                locations = []
        target_desc = symbol or (
            f"{self._display_path(path)}:{params.line}:{params.col}"
            if path is not None
            else "?"
        )
        if not locations:
            return self._ok(
                f"No definition found for {target_desc}.",
                "No definition",
            )
        lines = [f"Definition for `{target_desc}` ({len(locations)}):"]
        seen: set[tuple[str, int, int]] = set()
        files: list[str] = []
        for loc in locations[: max(1, params.limit * 2)]:
            key = (loc.path, loc.line, loc.col)
            if key in seen:
                continue
            seen.add(key)
            display = self._display_path(loc.path)
            if display not in files:
                files.append(display)
            kind = f" {loc.kind}" if loc.kind else ""
            name = f" {loc.symbol}" if loc.symbol else ""
            lines.append(f"{display}:{loc.line}:{loc.col}{kind}{name}".rstrip())
        return self._ok("\n".join(lines), f"Found {len(seen)} definition(s)", files=files)

    # ── references ───────────────────────────────────────────────────────

    async def _action_references(self, params: CodeIntelParams) -> ToolReturnValue:
        symbol = (params.symbol or "").strip() or None
        if not symbol and not (params.path and params.line is not None):
            return self._error(
                "Provide `symbol` or `path` + `line` (+ `col`) for action='references'.",
                "Missing references target",
            )
        path = self._resolve_path(params.path) if params.path else None
        limit = max(1, min(int(params.limit) * 5, 200))
        locations: list[LspLocation] = []
        lsp = self._get_lsp_manager()
        if (
            lsp is not None
            and path is not None
            and path.is_file()
            and params.line is not None
            and params.col is not None
        ):
            try:
                result = await lsp.references(path, params.line, params.col)
            except Exception:
                result = None
            if result:
                locations = result
        if not locations:
            fb = self._fallback()
            try:
                if symbol:
                    locations = await fb.areferences(
                        symbol,
                        path=path,
                        line=params.line,
                        col=params.col,
                        limit=limit,
                    )
                elif path is not None and params.line is not None:
                    locations = await fb.areferences(
                        path=path,
                        line=params.line,
                        col=params.col,
                        limit=limit,
                    )
            except Exception:
                locations = []
        label = symbol or (
            f"{self._display_path(path)}:{params.line}:{params.col}"
            if path is not None
            else "?"
        )
        if not locations:
            return self._ok(f"No references found for `{label}`.", "No references")
        lines = [f"References to `{label}` ({len(locations)}):"]
        files: list[str] = []
        for loc in locations[:limit]:
            display = self._display_path(loc.path)
            if display not in files:
                files.append(display)
            kind = f" {loc.kind}" if loc.kind else ""
            lines.append(f"{display}:{loc.line}:{loc.col}{kind}".rstrip())
        return self._ok("\n".join(lines), f"Found {len(locations)} reference(s)", files=files)

    # ── hover ────────────────────────────────────────────────────────────

    async def _action_hover(self, params: CodeIntelParams) -> ToolReturnValue:
        symbol = (params.symbol or "").strip() or None
        if not params.path and not symbol:
            return self._error(
                "Provide `symbol` or `path` (+ `line`/`col`) for action='hover'.",
                "Missing hover target",
            )
        path = self._resolve_path(params.path) if params.path else None
        hover: LspHover | None = None
        lsp = self._get_lsp_manager()
        if (
            lsp is not None
            and path is not None
            and path.is_file()
            and params.line is not None
            and params.col is not None
        ):
            try:
                hover = await lsp.hover(path, params.line, params.col)
            except Exception:
                hover = None
        if hover is None:
            fb = self._fallback()
            try:
                if path is not None and path.is_file():
                    hover = await fb.ahover(
                        path, params.line, params.col, symbol=symbol
                    )
                else:
                    hover = await fb.ahover(symbol=symbol)
            except Exception:
                hover = None
        if hover is None:
            target = symbol or (
                f"{self._display_path(path)}:{params.line}:{params.col}"
                if path is not None
                else "?"
            )
            return self._ok(f"No hover information found for `{target}`.", "No hover")
        display = self._display_path(hover.path) if hover.path else ""
        header = (
            f"{display}:{hover.line}:{hover.col} {hover.symbol}".strip()
            if hover.path
            else (hover.symbol or "")
        )
        output = f"{header}\n{hover.contents}".strip()
        files = [display] if display else []
        return self._ok(output, f"Hover for {hover.symbol or symbol or 'symbol'}", files=files)

    # ── diagnostics ──────────────────────────────────────────────────────

    async def _action_diagnostics(self, params: CodeIntelParams) -> ToolReturnValue:
        targets: list[Path] = []
        if params.path:
            path = self._resolve_path(params.path)
            if not path.is_file():
                return self._error(f"File not found: {params.path}", "File not found")
            targets = [path]
        elif params.symbol:
            fb = self._fallback()
            try:
                locations = await fb.adefinition(symbol=params.symbol.strip())
            except Exception:
                locations = []
            seen_paths: set[str] = set()
            for loc in locations[:3]:
                candidate = Path(loc.path)
                if candidate.is_file() and str(candidate) not in seen_paths:
                    seen_paths.add(str(candidate))
                    targets.append(candidate)
            if not targets:
                return self._error(
                    f"Cannot resolve `{params.symbol}` to a file for diagnostics.",
                    "Diagnostics target not found",
                )
        else:
            return self._error(
                "`path` is required for action='diagnostics'.",
                "Missing path",
            )

        diagnostics: list[Diagnostic] = []
        files: list[str] = []
        fb = self._fallback()
        lsp = self._get_lsp_manager()
        for target in targets:
            display = self._display_path(target)
            files.append(display)
            diags: list[Diagnostic] | None = None
            if lsp is not None and target.suffix.lower() not in (".txt", ".md"):
                try:
                    diags = await lsp.diagnostics(target)
                except Exception:
                    diags = None
            if diags is None:
                try:
                    diags = await fb.adiagnostics(target)
                except Exception:
                    diags = []
            diagnostics.extend(diags)
        if not diagnostics:
            joined = ", ".join(files)
            return self._ok(f"No diagnostics ({joined}) — clean.", "Clean", files=files)
        lines = [f"Diagnostics ({len(diagnostics)}):"]
        for diag in diagnostics[:100]:
            display = self._display_path(diag.path)
            code = f" [{diag.code}]" if diag.code else ""
            lines.append(
                f"{display}:{diag.line}:{diag.col}:{code} [{diag.severity}] {diag.message}"
            )
        return self._ok("\n".join(lines), f"{len(diagnostics)} diagnostic(s)", files=files)

    # ── call_graph ───────────────────────────────────────────────────────

    async def _action_call_graph(self, params: CodeIntelParams) -> ToolReturnValue:
        symbol = (params.symbol or "").strip() or None
        if not symbol and not (params.path and params.line is not None):
            return self._error(
                "Provide `symbol` or `path` + `line` for action='call_graph'.",
                "Missing call graph target",
            )
        path = self._resolve_path(params.path) if params.path else None
        graph: dict[str, Any] | None = None
        lsp = self._get_lsp_manager()
        if (
            lsp is not None
            and path is not None
            and path.is_file()
            and params.line is not None
            and params.col is not None
        ):
            try:
                graph = await lsp.call_graph(
                    path,
                    params.line,
                    params.col,
                    direction=params.direction,
                    depth=params.depth,
                )
            except Exception:
                graph = None
        if graph is None:
            fb = self._fallback()
            try:
                if path is not None:
                    graph = await fb.acall_graph(
                        symbol,
                        direction=params.direction,
                        depth=params.depth,
                        path=path,
                        line=params.line,
                        col=params.col,
                    )
                else:
                    graph = await fb.acall_graph(
                        symbol,
                        direction=params.direction,
                        depth=params.depth,
                    )
            except Exception:
                graph = None
        if not isinstance(graph, dict):
            return self._error("Call graph query failed.", "Call graph failed")
        target_name = graph.get("symbol") or symbol or params.path or "?"
        lines = [
            f"Call graph for `{target_name}` "
            f"(direction={params.direction}, depth={params.depth}):"
        ]
        files: list[str] = []
        definition = graph.get("definition")
        if isinstance(definition, dict) and definition.get("path"):
            dpath = self._display_path(definition["path"])
            if dpath not in files:
                files.append(dpath)
            lines.append(
                f"Definition: {dpath}:{definition.get('line', 1)}:{definition.get('col', 1)}"
            )
        if graph.get("found") is False:
            lines.append("(symbol not found in parsed AST functions)")
        limit = max(1, int(params.limit))

        def _render_entries(label: str, entries: Any) -> None:
            items = entries if isinstance(entries, list) else []
            lines.append(f"{label} ({len(items)}):")
            if not items:
                lines.append("  (none)")
                return
            for entry in items[:limit]:
                if not isinstance(entry, dict):
                    continue
                epath = str(entry.get("path") or "")
                if epath:
                    display = self._display_path(epath)
                    if display not in files:
                        files.append(display)
                else:
                    display = "?"
                unresolved = " (unresolved)" if entry.get("resolved") is False else ""
                site = entry.get("call_site")
                site_text = ""
                if isinstance(site, dict) and site.get("path"):
                    site_display = self._display_path(str(site["path"]))
                    site_text = f" @ {site_display}:{site.get('line', 1)}:{site.get('col', 1)}"
                lines.append(
                    f"- {entry.get('symbol', '?')} "
                    f"({display}:{entry.get('line', 1)}:{entry.get('col', 1)}, "
                    f"hop={entry.get('hop', 1)}){unresolved}{site_text}"
                )

        if params.direction in ("both", "callers"):
            _render_entries("Callers", graph.get("callers"))
        if params.direction in ("both", "callees"):
            _render_entries("Callees", graph.get("callees"))
        return self._ok(
            "\n".join(lines),
            f"Call graph for {target_name}",
            files=files,
        )

    # ── dependency_closure ───────────────────────────────────────────────

    async def _action_dependency_closure(self, params: CodeIntelParams) -> ToolReturnValue:
        seeds: list[str] = []
        path_part = (params.path or "").strip()
        symbol_part = (params.symbol or "").strip()
        if path_part and symbol_part:
            seeds.append(f"{path_part}::{symbol_part}")
        elif path_part:
            seeds.append(path_part)
        elif symbol_part:
            seeds.append(symbol_part)
        elif (params.query or "").strip():
            seeds.append(params.query.strip())
        if not seeds:
            return self._error(
                "Provide `path`, `symbol`, or `query` as dependency_closure seed(s).",
                "Missing dependency seed",
            )
        from kimi_cli.repo.dep_graph import aexpand_dependency_closure

        try:
            spans = await aexpand_dependency_closure(
                seeds,
                work_dir=str(self._work_dir()),
                depth=params.depth,
                token_budget=max(100, int(params.token_budget)),
                include_tests=params.include_tests,
            )
        except Exception as exc:
            return self._error(
                f"Dependency closure failed: {type(exc).__name__}: {exc}",
                "Dependency closure failed",
            )
        if not spans:
            return self._ok(
                f"No dependency-closure spans found for seed(s): {', '.join(seeds)}.",
                "Empty dependency closure",
            )
        lines = [
            f"Dependency closure for {', '.join(seeds)} "
            f"(depth={params.depth}, tests={'included' if params.include_tests else 'excluded'}, "
            f"{len(spans)} span(s)):"
        ]
        files: list[str] = []
        for span in spans:
            label = span.rel_path + (f"::{span.symbol}" if span.symbol else "")
            if span.rel_path not in files:
                files.append(span.rel_path)
            lines.append(
                f"## {label} L{span.start_line}-L{span.end_line} "
                f"(score={span.score:.2f}, hop={span.hop}, {span.edge_kind})"
            )
            if span.text:
                lines.append(span.text)
        output = "\n".join(lines)
        char_cap = max(2000, min(_MAX_OUTPUT_CHARS, int(params.token_budget) * 4))
        if len(output) > char_cap:
            output = output[:char_cap].rstrip() + "\n... [truncated to token budget]"
        return self._ok(output, f"{len(spans)} closure span(s)", files=files)

    # ── search ───────────────────────────────────────────────────────────

    async def _action_search(self, params: CodeIntelParams) -> ToolReturnValue:
        query = (params.query or params.symbol or "").strip()
        if not query:
            return self._error(
                "`query` is required for action='search'.",
                "Missing search query",
            )
        from kimi_cli.repo.context_allocator import Candidate, allocate_context
        from kimi_cli.repo.hybrid_search import hybrid_search

        try:
            results = await hybrid_search(
                self._work_dir(),
                query,
                limit=max(int(params.limit) * 2, 10),
            )
        except Exception as exc:
            return self._error(
                f"Hybrid search failed: {type(exc).__name__}: {exc}",
                "Search failed",
            )
        if not results:
            return self._ok(
                f"No repository search results for {query!r}.",
                "No search matches",
            )
        candidates: list[Candidate] = []
        for index, result in enumerate(results):
            snippet = result.text or ""
            if not snippet:
                snippet = f"{result.rel_path}:{result.start_line}-{result.end_line}"
            symbol_tag = f"::{result.symbol}" if result.symbol else ""
            header = (
                f"{result.rel_path}{symbol_tag} L{result.start_line}-L{result.end_line} "
                f"(score={result.score:.3f})"
            )
            full_text = f"{header}\n{snippet}"
            token_cost = result.token_cost or max(1, count_tokens(full_text))
            candidates.append(
                Candidate(
                    id=f"{index}:{result.rel_path}:{result.start_line}:{result.end_line}",
                    relevance_score=max(0.0001, float(result.score)),
                    token_cost=token_cost,
                    full_text=full_text,
                    metadata={
                        "rel_path": result.rel_path,
                        "symbol": result.symbol or "",
                        "start_line": result.start_line,
                        "end_line": result.end_line,
                        "score": float(result.score),
                    },
                )
            )
        budget = max(100, int(params.token_budget))
        allocated = allocate_context(candidates, budget, dedup_threshold=0.95)
        if not allocated:
            allocated = []
        if not allocated:
            # Even the smallest hit exceeds the budget: try a downgraded single
            # snippet so search never silently returns nothing.
            first = candidates[0]
            short = first.full_text[: max(200, budget * 4)]
            self._record(short, [str(first.metadata.get("rel_path", ""))])
            self._last_ok_files = [str(first.metadata.get("rel_path", ""))]
            return ToolOk(
                output=f"Search results for {query!r} (trimmed to budget):\n{short}",
                brief="Search result (trimmed)",
            )
        lines = [f"Search results for {query!r} ({len(allocated)} allocated):"]
        files: list[str] = []
        for item in allocated:
            rel = str(item.metadata.get("rel_path", ""))
            if rel and rel not in files:
                files.append(rel)
            lines.append(item.text)
        return self._ok("\n\n".join(lines), f"{len(allocated)} search hit(s)", files=files)
