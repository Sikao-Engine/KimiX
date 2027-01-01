from __future__ import annotations

import asyncio
import codecs
import io
import os
from collections import deque
from collections.abc import AsyncIterable
from contextlib import suppress
from pathlib import Path
from typing import Annotated, override

from annotated_types import Ge, Le
from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema
from rapidfuzz import fuzz

from kaos.path import KaosPath
from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.tools.common import (
    _detect_bomless_utf16,
    detect_file_encoding_info,
    looks_like_plausible_text,
)
from kimi_cli.tools.file.session_bridge import before_tool, merge_message
from kimi_cli.tools.file.utils import MEDIA_SNIFF_BYTES, detect_file_type, workspace_rel_path
from kimi_cli.tools.file.output_utils import (
    resolve_max_context_size,
)
from kimi_cli.tools.utils import load_desc
from kimi_cli.tools.concurrency import file_lock_keys
from kimi_cli.utils.logging import logger
from kimi_cli.utils.keyed_lock import keyed_locks
import xxhash
from kimi_cli.utils.path import (
    is_within_workspace,
    kaos_path_from_tool_input,
)
from kimi_cli.utils.retrieval_ignore import (
    evaluate_outside_workspace_read,
    get_outside_workspace_policy,
)
from kimi_cli.utils.sensitive import is_sensitive_file
from kimi_cli.vfs import VFS
from kosong.tooling import (
    _COMMON_FIELD_ALIASES,
    CallableTool2,
    ToolError,
    ToolOk,
    ToolReturnValue,
    alias_note,
)

lazy from .conflict_detect import (
    ConflictError,
    format_conflict_summary,
    format_conflict_warning,
    get_conflict_history,
    parse_conflict_uri,
    render_conflict_region,
    scan_conflict_lines,
    scan_file_for_conflicts,
)
lazy from .outline import (
    available_symbol_names,
    extract_outline,
    fallback_message,
    render_outline,
    resolve_symbol_span,
)
lazy from .read_cache import (
    ReadCacheEntry,
    format_pointer,
    get_read_cache,
    make_cache_key,
)
from kimi_cli.repo.metrics import (
    record_retrieval_result,
)
from kimi_cli.tools.result_dedup_cache import (
    DedupEntry,
    ResultDedupCache,
    compute_file_fingerprint,
    dedup_enabled,
    format_dedup_pointer,
    get_active_context_info,
    get_result_dedup_cache,
    make_runtime_scope,
    record_dedup_saved_tokens,
)
lazy from kimi_cli.utils.gitignore import (
    _get_gitignore_rules,
    _is_ignored_by_gitignore,
    _is_unsafe_recursive_pattern,
)
lazy from .read_archive import (
    ArchiveReader,
    format_archive_listing,
    is_archive_path,
    sniff_archive,
)
lazy from .read_extract import (
    ExtractionError,
    extract_document_text,
    is_extractable_document,
)
lazy from .read_markit import (
    extract_document_markdown,
    html_to_text,
    is_html_document,
    is_markdown_document,
    markdown_to_text,
)
lazy from .read_pdf_pages import render_pdf_page
lazy from .read_profiles import (
    MAX_PROFILE_SUMMARY_BYTES,
    is_cpuprofile_path,
    is_sample_profile_path,
    render_cpu_profile,
    render_sample_profile,
)
lazy from .read_sqlite import is_sqlite_path, read_sqlite, sniff_sqlite
lazy from .snapshot_store import record_file_snapshot
from .utils import resolve_vfs

MAX_LINES = 5000
MAX_LINE_LENGTH = 4000
MAX_FILES = 32
SYMBOL_CONTEXT_LINES = 2
_MAX_CACHE_BYTES = 5 * 1024 * 1024
_NON_CACHE_SUFFIXES = frozenset(
    {
        ".pdf",
        ".docx",
        ".doc",
        ".xlsx",
        ".xls",
        ".pptx",
        ".ppt",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".ico",
        ".mp4",
        ".mp3",
        ".wav",
        ".ogg",
        ".exe",
        ".dll",
        ".so",
        ".wasm",
        ".cpuprofile",
    }
)


def _cache_eligible_path(path: str) -> bool:
    return Path(path).suffix.lower() not in _NON_CACHE_SUFFIXES


def _self_bounded_tool_ok(output: str, brief: str) -> ToolOk:
    ret = ToolOk(output=output, message="", brief=brief)
    ret.extras = {**(ret.extras or {}), "self_bounded": True}
    return ret

_DEFAULT_READ_MAX_BYTES = 50 * 1024  # fixed 50 KiB page budget (never context-scaled)
_READ_POINTER_DEDUP_ENABLED = False  # opt-in flag: default reads always return real file lines

MAX_BYTES = _DEFAULT_READ_MAX_BYTES  # kept for backward compatibility

# Documents larger than this are never extracted into text.
MAX_EXTRACT_BYTES = 50 * 1024 * 1024

# Archive listing cap.
MAX_ARCHIVE_LIST_ENTRIES = 500

# Similar-file suggestion tuning for the "does not exist" branch.
_PARENT_LISTING_CAP = 200
_MAX_SUGGESTIONS = 3
_SIMILARITY_CUTOFF = 65


class Params(BaseModel):
    model_config = {"populate_by_name": True}

    file_path: str | list[str] = Field(
        validation_alias=AliasChoices("file_path", "path"),
        description="File path to read (or list of up to 32 paths; alias: path).",
    )
    offset: int | list[int] = Field(
        default=1,
        validation_alias=AliasChoices("offset", "line_offset"),
        description="Start line (1-based; negative = end). Default 1.",
    )
    limit: Annotated[int, Ge(1), Le(2000)] | list[Annotated[int, Ge(1), Le(2000)]] = Field(
        default=2000,
        validation_alias=AliasChoices("limit", "n_lines"),
        description="Max lines (1-2000, also capped at 50 KiB). Default 2000.",
    )
    max_char: SkipJsonSchema[int | list[int] | None] = Field(
        default=None,
        description=(
            "Max chars."
        ),
    )
    char_offset: SkipJsonSchema[int | list[int]] = Field(
        default=0,
        description=(
            "Char offset."
        ),
    )
    glob: SkipJsonSchema[bool] = Field(
        default=False,
        description=(
            "Glob pattern mode."
        ),
    )
    show_line_numbers: SkipJsonSchema[bool] = Field(
        default=True,
        description="Line numbers (default true).",
    )
    archive_member: SkipJsonSchema[str | None] = Field(
        default=None,
        description=(
            "Archive member (omit = list)."
        ),
    )
    sql_query: SkipJsonSchema[str | None] = Field(
        default=None,
        description=(
            "Read-only SQLite SELECT query."
        ),
    )
    sql_table: SkipJsonSchema[str | None] = Field(
        default=None,
        description="SQLite table to browse.",
    )
    sql_where: SkipJsonSchema[str | None] = Field(
        default=None,
        description=(
            "WHERE fragment."
        ),
    )
    sql_order: SkipJsonSchema[str | None] = Field(
        default=None,
        description="ORDER BY column.",
    )
    sql_limit: SkipJsonSchema[int | None] = Field(
        default=None,
        ge=1,
        le=500,
        description="Max rows (default 20).",
    )
    sql_offset: SkipJsonSchema[int | None] = Field(
        default=None,
        ge=0,
        description="Row offset.",
    )
    pdf_page: SkipJsonSchema[int | None] = Field(
        default=None,
        ge=1,
        description=(
            "PDF page to render as image."
        ),
    )
    profile_raw: SkipJsonSchema[bool] = Field(
        default=False,
        description=(
            "Raw profile data."
        ),
    )
    render_markdown: SkipJsonSchema[bool] = Field(
        default=True,
        description=(
            "Render documents as markdown."
        ),
    )
    outline: SkipJsonSchema[bool] = Field(
        default=False,
        description=(
            "Return compact outline."
        ),
    )
    symbol: SkipJsonSchema[str | None] = Field(
        default=None,
        description=(
            "Read named symbol span."
        ),
    )
    force_reread: SkipJsonSchema[bool] = Field(
        default=False,
        description=(
                            "Bypass read cache."
        ),
    )
    connect: SkipJsonSchema[bool] = Field(
        default=True,
        description=(
            "Query session server."
        ),
    )

    @field_validator("offset")
    @classmethod
    def _validate_offset_nonzero(cls, v: int | list[int]) -> int | list[int]:
        values = v if isinstance(v, list) else [v]
        for item in values:
            if item == 0:
                raise ValueError(
                    "offset must be non-zero (1-based; negative counts from end)"
                )
        return v

    @model_validator(mode="after")
    def _validate(self) -> Params:
        n = len(self.file_path) if isinstance(self.file_path, list) else 1

        if n > MAX_FILES:
            raise ValueError(f"Cannot read more than {MAX_FILES} files in one call.")

        for name in ("offset", "limit", "max_char", "char_offset"):
            value = getattr(self, name)
            if value is None and name == "max_char":
                continue
            if isinstance(value, list):
                if len(value) != n:
                    raise ValueError(
                        f"{name} must be a scalar or a list with one value per "
                        f"file path ({len(value)} values given for {n} file(s))."
                    )
                values = value
            else:
                values = [value]
            if name in ("offset", "limit"):
                # Validated by field_validator("offset") and Annotated Ge(1)/Le(2000).
                continue
            for v in values:
                self._validate_value(name, v)

        # Rich-mode mutual exclusion rules.
        has_pdf = self.pdf_page is not None
        has_archive = self.archive_member is not None
        has_sql = any(
            x is not None
            for x in (self.sql_query, self.sql_table, self.sql_where, self.sql_order, self.sql_limit, self.sql_offset)
        )
        if sum((has_pdf, has_archive, has_sql)) > 1:
            raise ValueError(
                "pdf_page, archive_member, and sql_* parameters are mutually exclusive."
            )
        if self.sql_query is not None and any(
            x is not None
            for x in (self.sql_table, self.sql_where, self.sql_order, self.sql_limit, self.sql_offset)
        ):
            raise ValueError(
                "sql_query cannot be combined with sql_table, sql_where, sql_order, sql_limit, or sql_offset."
            )
        if (self.sql_limit is not None or self.sql_offset is not None) and self.sql_table is None:
            raise ValueError("sql_limit/sql_offset require sql_table.")
        return self

    @staticmethod
    def _validate_value(name: str, value: int) -> None:
        min_value = {"max_char": 0, "char_offset": 0}.get(name, 0)
        if value < min_value:
            raise ValueError(f"{name} must be >= {min_value}.")


_GLOB_META = frozenset("*?[")


def _is_glob_pattern(raw: str) -> bool:
    """Return True if the raw path contains glob metacharacters."""
    return any(ch in raw for ch in _GLOB_META)


def _split_glob_path(raw: str) -> tuple[str, str]:
    """Return (base_dir, pattern) for a glob path.

    Only the final path component may contain wildcards. If no separator
    exists before the first metacharacter, the base directory defaults to
    the current working directory (`.`).
    """
    norm = raw.replace("\\", "/")
    meta_indices = [norm.find(ch) for ch in _GLOB_META]
    meta_idx = min((idx for idx in meta_indices if idx != -1), default=-1)
    if meta_idx == -1:
        raise ValueError("not a glob pattern")
    sep_idx = norm.rfind("/", 0, meta_idx)
    if sep_idx == -1:
        return ".", raw
    base = raw[:sep_idx]
    if not base:
        base = "."
    pattern = raw[sep_idx + 1 :]
    return base, pattern


def _split_conflicts_suffix(raw: str) -> tuple[str, bool]:
    """Split a trailing ``:conflicts`` selector off a path (plan 24).

    Windows drive-letter guard: a colon at index 1 (``C:\\...``) is part of
    the drive prefix, never a selector separator. Returns
    ``(path, selected)``.
    """
    suffix = ":conflicts"
    if raw.endswith(suffix) and len(raw) > len(suffix):
        idx = len(raw) - len(suffix)
        if idx == 1 and raw[1] == ":":
            # Bare drive-letter colon ("C:") — not a selector.
            return raw, False
        return raw[:idx], True
    return raw, False


def _broadcast_option(value: int | list[int], n: int) -> list[int]:
    """Broadcast a scalar option to *n* entries, or return the per-file list."""
    return value if isinstance(value, list) else [value] * n


def _apply_char_window_to_entries(
    entries: list[tuple[int, str, bool, int]],
    char_offset: int,
    max_char: int,
) -> tuple[list[tuple[int, str, bool, int]], int, int]:
    """Slice rendered line entries to the ``char_offset``/``max_char`` window.

    The window counts *content* characters only — the joined line contents
    without the line-number prefixes — so the same request yields the same
    window regardless of ``show_line_numbers``. Each entry is a
    ``(line_no, content, was_truncated, byte_len)`` tuple; edge lines are
    sliced in place and keep their original line numbers.

    Returns ``(windowed_entries, end, total)`` where ``total`` is the number
    of content characters in the un-windowed output and ``end`` is
    ``char_offset`` plus the number of content characters actually returned.
    """
    total = sum(len(content) for _, content, _, _ in entries) + max(
        0, len(entries) - 1
    )
    if char_offset <= 0 and char_offset + max_char >= total:
        # Whole output fits in the window; nothing to slice.
        return list(entries), total, total

    windowed: list[tuple[int, str, bool, int]] = []
    position = 0  # content characters consumed so far (including '\n' joins)
    eff_start = min(max(char_offset, 0), total)
    end = eff_start
    remaining = max_char
    for line_no, content, was_truncated, b_len in entries:
        line_start = position
        position += len(content) + 1
        if remaining <= 0:
            break
        if line_start + len(content) <= eff_start:
            continue  # entirely before the window
        skip = max(0, eff_start - line_start)
        piece = content[skip:]
        piece_start = line_start + skip
        if len(piece) > remaining:
            piece = piece[:remaining]
        if piece:
            windowed.append((line_no, piece, was_truncated, b_len))
            end = piece_start + len(piece)
            remaining -= len(piece)
    return windowed, end, total


def _similar_names(
    parent: Path,
    requested: str,
    cap: int,
    top_n: int,
    cutoff: int,
) -> list[str]:
    """Rank sibling file names by fuzzy similarity to *requested*.

    Only regular files are considered (the requested name itself is skipped)
    and the listing is capped at *cap* entries. Scoring is extension-aware:
    both the full basename and the basename-without-suffix are compared with
    rapidfuzz. Returns at most *top_n* names with score >= *cutoff*.
    """
    candidates: list[str] = []
    try:
        with os.scandir(parent) as it:
            for i, entry in enumerate(it):
                if i >= cap:
                    break
                try:
                    if not entry.is_file():
                        continue
                except OSError:
                    continue
                name = entry.name
                if name == requested:
                    continue
                candidates.append(name)
    except OSError:
        return []
    if not candidates:
        return []

    requested_stem = Path(requested).stem

    def _score(choice: str) -> float:
        # Extension-aware scoring: full basename and basename-without-suffix.
        return max(
            fuzz.ratio(requested, choice),
            fuzz.ratio(requested_stem, Path(choice).stem),
        )

    # NOTE: rapidfuzz's ``process.extract`` treats a Python callable scorer's
    # return value as a 0..1 normalized similarity and rescales it, so a
    # 0..100 scorer always comes back as 100.0 and the cutoff is defeated.
    # Score manually instead so ``cutoff`` is honored.
    scored = ((_score(choice), choice) for choice in candidates)
    best = sorted((s for s in scored if s[0] >= cutoff), key=lambda t: t[0], reverse=True)
    return [choice for _score, choice in best[:top_n]]


async def _aiter_stringio_lines(text: str) -> AsyncIterable[str]:
    """Yield universal-newline lines from already-decoded text (like readlines)."""
    stream = io.StringIO(text, newline=None)
    for line in stream:
        yield line


import regex as _re

_NONDETERMINISTIC_SQL_RE = _re.compile(
    r"\b(?:random|randomblob|datetime|date|time|julianday|strftime|"
    r"unixepoch|current_time|current_date|current_timestamp)\b",
    _re.IGNORECASE,
)


def _is_nondeterministic_sql(query: str | None) -> bool:
    """True if *query* invokes a time/random SQLite function (never cache)."""
    return bool(query and _NONDETERMINISTIC_SQL_RE.search(query))


def _sqlite_wal_signature(canonical_path: str) -> tuple[int, int] | None:
    """Return ``(mtime_ns, size)`` of a non-empty SQLite WAL sidecar, if any."""
    try:
        st = os.stat(f"{canonical_path}-wal")
    except OSError:
        return None
    if st.st_size <= 0:
        return None
    return (int(st.st_mtime_ns), int(st.st_size))


def _submode_pointer_extra(params: Params) -> str:
    """Compact descriptor of the rich read submode for pointer text."""
    if params.pdf_page is not None:
        return f", pdf_page={params.pdf_page}"
    if params.archive_member is not None:
        return f", archive_member={params.archive_member}"
    if params.sql_table is not None:
        return f", sql_table={params.sql_table}"
    if params.sql_query is not None:
        return ", sql_query"
    return ""


def _submode_meta(params: Params) -> dict[str, object]:
    """Store the rich-format params that produced a dedup entry."""
    meta: dict[str, object] = {}
    for field_name in (
        "pdf_page",
        "archive_member",
        "sql_table",
        "sql_where",
        "sql_order",
        "sql_limit",
        "sql_offset",
        "sql_query",
    ):
        value = getattr(params, field_name, None)
        if value is not None:
            meta[field_name] = value
    return meta


def _tool_output_metrics(result: ToolOk) -> tuple[int, int, int, bool]:
    """Return ``(lines, bytes_count, tokens, was_truncated)`` for *result*."""
    from kimi_cli.utils.tokens import MEDIA_PART_TOKEN_ESTIMATE, count_tokens

    output = result.output
    msg_text = str(result.message or "")
    was_truncated = (
        "NOTE: output window shows" in msg_text
        or ("Max " in msg_text and "reached" in msg_text)
        or "were truncated" in msg_text
        or "capped at " in msg_text
    )
    if isinstance(output, str):
        lines_count = output.count("\n") + (
            1 if output and not output.endswith("\n") else 0
        )
        bytes_count = len(output.encode("utf-8", errors="replace"))
        return lines_count, bytes_count, count_tokens(output), was_truncated
    # Multimodal output (e.g. pdf_page image parts): estimate tokens from the
    # visible text parts plus a coarse per-media-part charge.
    parts = output if isinstance(output, list) else []
    text_chunks: list[str] = []
    media_parts = 0
    for part in parts:
        if getattr(part, "type", None) in ("image_url", "audio_url", "video_url"):
            media_parts += 1
        text = getattr(part, "text", None)
        if isinstance(text, str) and text:
            text_chunks.append(text)
    if not text_chunks and isinstance(result.message, str) and result.message:
        text_chunks.append(result.message)
    joined = "\n".join(text_chunks)
    bytes_count = len(joined.encode("utf-8", errors="replace"))
    tokens = count_tokens(joined) + media_parts * MEDIA_PART_TOKEN_ESTIMATE
    return len(text_chunks) or 1, bytes_count, tokens, was_truncated


class ReadFile(CallableTool2[Params]):
    name: str = "read"
    params: type[Params] = Params
    field_aliases = {
        **_COMMON_FIELD_ALIASES,
        "files": "file_path",
        "paths": "file_path",
        "path": "file_path",
    }

    def __init__(
        self,
        runtime: Runtime,
        session: Session,
        vfs: VFS | None = None,
    ) -> None:
        self.session_id = session.id
        self._session = session
        self._max_context_size = resolve_max_context_size(runtime)
        self._max_bytes = 50 * 1024  # fixed 50 KiB budget (51,200 bytes)
        self._default_max_char = 16000  # retained for compat; not applied by default
        description = load_desc(
            Path(__file__).parent / "read.md",
            {
                "MAX_LINES": MAX_LINES,
                "MAX_LINE_LENGTH": MAX_LINE_LENGTH,
                "MAX_BYTES": self._max_bytes,
                "MAX_FILES": MAX_FILES,
            },
        ).strip()
        super().__init__(description=description)
        self._runtime = runtime
        self._work_dir = runtime.builtin_args.KIMI_WORK_DIR
        self._additional_dirs = runtime.additional_dirs
        self._vfs = vfs

    async def _validate_path(self, path: KaosPath, raw_path: str) -> ToolError | None:
        """Validate that the path is safe to read."""
        resolved_path = path.canonical()
        protected_paths = self._session.custom_config.get("config_json", {}).get(
            "protected_read_paths"
        )
        if protected_paths:
            from .utils import check_path_protected

            if matched := check_path_protected(resolved_path, protected_paths, self._work_dir):
                return ToolError(
                    message=f"Reading `{path}` is blocked by protected path rule: `{matched}`.",
                    brief="Protected path",
                )
        return None

    async def _validate_glob_directory(
        self,
        dir_path: KaosPath,
        raw_path: str,
        base_str: str,
    ) -> ToolError | None:
        """Validate that the directory is safe to search for glob expansion."""
        resolved_path = dir_path.canonical()
        protected_paths = self._session.custom_config.get("config_json", {}).get(
            "protected_read_paths"
        )
        if protected_paths:
            from .utils import check_path_protected

            if matched := check_path_protected(resolved_path, protected_paths, self._work_dir):
                return ToolError(
                    message=f"Reading `{raw_path}` is blocked by protected path rule: `{matched}`.",
                    brief="Protected path",
                )
        return None

    async def _expand_glob_path(
        self,
        raw_path: str,
        options: tuple[int, int, int | None, int],
    ) -> tuple[list[tuple[str, tuple[int, int, int | None, int]]], ToolError | None]:
        """Expand a single glob path into concrete (path_string, options) entries."""
        base_str, pattern = _split_glob_path(raw_path)

        # Reject unsafe all-wildcard recursive patterns (e.g. `**`, `**/*`),
        # matching the shared safety rule. `src/**/*.ts` etc. are allowed.
        if _is_unsafe_recursive_pattern(raw_path):
            return [], ToolError(
                message=(
                    f"Pattern `{raw_path}` is an unsafe recursive pattern, which is disallowed."
                ),
                brief="Unsafe glob pattern",
            )

        try:
            if base_str == ".":
                base_str = str(self._work_dir)
            base = kaos_path_from_tool_input(base_str, self._work_dir)
            if err := await self._validate_glob_directory(base, raw_path, base_str):
                return [], err

            base = await resolve_vfs(str(base), self._vfs, for_write=False, work_dir=self._work_dir)
            if not await base.exists():
                return [], ToolError(
                    message=f"Directory for `{raw_path}` does not exist.",
                    brief="Directory not found",
                )
            if not await base.is_dir():
                return [], ToolError(
                    message=f"`{raw_path}` is not a directory.",
                    brief="Invalid path",
                )

            # Load gitignore rules for the search root.
            gitignore_rules: list = []
            try:
                resolved_base = Path(str(base)).resolve()
                gitignore_rules = await asyncio.to_thread(_get_gitignore_rules, resolved_base)
            except Exception:
                pass

            matches: list[KaosPath] = []
            async for match in base.glob(pattern):
                if not await match.is_file():
                    continue
                if gitignore_rules:
                    try:
                        match_resolved = Path(str(match)).resolve()
                        if _is_ignored_by_gitignore(match_resolved, gitignore_rules, resolved_base):
                            continue
                    except Exception:
                        pass
                matches.append(match)

            matches.sort()

            if not matches:
                return [], ToolError(
                    message=f"No files matched pattern `{raw_path}`.",
                    brief="No matches",
                )

            # Prefer a path relative to the work dir for display; fall back to absolute.
            entries: list[tuple[str, tuple[int, int, int | None, int]]] = []
            for match in matches:
                display = str(match)
                with suppress(Exception):
                    display = str(match.relative_to(self._work_dir))
                entries.append((display, options))
            return entries, None

        except Exception as e:
            logger.warning(
                "read glob expansion failed: {path}: {error}",
                path=raw_path,
                error=e,
            )
            return [], ToolError(
                message=f"Failed to expand glob `{raw_path}`: {e}",
                brief="Glob expansion failed",
            )

    @override
    async def __call__(self, params: Params) -> ToolReturnValue:
        server_info: str | None = None
        if getattr(params, "connect", False):
            try:
                raw = params.file_path
                target_paths = [raw] if isinstance(raw, str) else list(raw)
                work_dir = getattr(self, "_work_dir", None)
                server_info = await before_tool(
                    "read",
                    "read",
                    path=target_paths[0] if target_paths else None,
                    paths=target_paths if len(target_paths) > 1 else None,
                    cwd=str(work_dir) if work_dir is not None else None,
                )
            except Exception:
                server_info = None
        ret = await self._call_core(params)
        if server_info:
            ret = ret.model_copy(update={"message": merge_message(ret.message, server_info)})
        return ret

    async def _call_core(self, params: Params) -> ToolReturnValue:
        raw_paths: list[str] = (
            [params.file_path] if isinstance(params.file_path, str) else params.file_path
        )

        if not raw_paths:
            return ToolError(
                message="File path cannot be empty.",
                brief="Empty file path",
            )
        if len(raw_paths) > MAX_FILES:
            return ToolError(
                message=f"Cannot read more than {MAX_FILES} files in one call.",
                brief="Too many files",
            )

        # Per-entry options: scalars broadcast, lists apply per file path.
        n_raw = len(raw_paths)
        line_offsets = _broadcast_option(params.offset, n_raw)
        n_lines_values = _broadcast_option(params.limit, n_raw)
        # Only slice by character window when caller explicitly passes max_char.
        max_char_option: int | list[int] | None = params.max_char
        max_char_values: list[int | None] = (
            list(max_char_option)
            if isinstance(max_char_option, list)
            else [max_char_option] * n_raw
        )
        char_offset_values = _broadcast_option(params.char_offset, n_raw)

        for lo, nl in zip(line_offsets, n_lines_values, strict=False):
            if lo == 0 or not (1 <= nl <= 2000):
                return ToolError(
                    message=(
                        "offset must be non-zero (1-based; negative = from end) "
                        f"and limit must be between 1 and 2000 (got offset={lo}, limit={nl})."
                    ),
                    brief="Invalid offset or limit",
                )

        # Plan 24: conflict:// URIs and :conflicts selectors use a dedicated
        # pipeline (they never resolve through KaosPath).
        if any("conflict://" in p or p.endswith(":conflicts") for p in raw_paths):
            return await self._read_conflict_entries(
                raw_paths,
                line_offsets,
                n_lines_values,
                max_char_values,
                char_offset_values,
                params,
            )

        # Expand any glob paths into concrete file entries while preserving order.
        entries: list[tuple[str, tuple[int, int, int | None, int], str | ToolError]] = []
        for i, raw_path in enumerate(raw_paths):
            options = (
                line_offsets[i],
                n_lines_values[i],
                max_char_values[i],
                char_offset_values[i],
            )
            if params.glob:
                # Explicit glob mode: always expand
                if _is_glob_pattern(raw_path):
                    concrete, err = await self._expand_glob_path(raw_path, options)
                else:
                    # No glob metacharacters — treat as a literal single-file path
                    concrete = [(raw_path, options)]
                    err = None
                if err is not None:
                    entries.append((raw_path, options, err))
                else:
                    for path_str, opts in concrete:
                        try:
                            canonical = str(
                                kaos_path_from_tool_input(path_str, self._work_dir).canonical()
                            )
                            entries.append((path_str, opts, canonical))
                        except Exception as e:
                            logger.warning(
                                "read path resolution failed: {path}: {error}",
                                path=path_str,
                                error=e,
                            )
                            err = ToolError(
                                message=f"Invalid path `{path_str}`: {e}",
                                brief="Invalid path",
                            )
                            entries.append((path_str, opts, err))
            else:
                # glob=False (default): treat as literal path, no auto-detection
                try:
                    canonical = str(kaos_path_from_tool_input(raw_path, self._work_dir).canonical())
                    entries.append((raw_path, options, canonical))
                except Exception as e:
                    logger.warning(
                        "read path resolution failed: {path}: {error}",
                        path=raw_path,
                        error=e,
                    )
                    err = ToolError(
                        message=f"Invalid path `{raw_path}`: {e}",
                        brief="Invalid path",
                    )
                    entries.append((raw_path, options, err))

        # Deduplicate concrete files by canonical path, preserving order and the
        # first options tuple. Error entries are kept as-is.
        seen_canonical: set[str] = set()
        deduped_entries: list[tuple[str, tuple[int, int, int | None, int], str | ToolError]] = []
        for path_str, options, marker in entries:
            if isinstance(marker, ToolError):
                deduped_entries.append((path_str, options, marker))
            elif marker not in seen_canonical:
                seen_canonical.add(marker)
                deduped_entries.append((path_str, options, marker))

        file_count = sum(1 for _, _, marker in deduped_entries if not isinstance(marker, ToolError))
        if file_count > MAX_FILES:
            return ToolError(
                message=f"Cannot read more than {MAX_FILES} files in one call.",
                brief="Too many files",
            )

        results: list[ToolReturnValue] = []
        display_paths: list[str] = []
        success_count = 0
        error_count = 0
        for path_str, opts, marker in deduped_entries:
            if isinstance(marker, ToolError):
                result = marker
                error_count += 1
            else:
                line_offset, n_lines, max_char, char_offset = opts
                result = await self._read_single_file(
                    path_str,
                    line_offset,
                    n_lines,
                    char_offset,
                    max_char,
                    params,
                    show_line_numbers=params.show_line_numbers,
                )
                if result.is_error:
                    error_count += 1
                else:
                    success_count += 1
            display_paths.append(path_str.replace("\\", "/"))
            results.append(result)

        # Single-file reads keep the original output format for backward compatibility.
        if len(deduped_entries) == 1:
            return results[0]

        if success_count == 0:
            messages = [r.message for r in results]
            return ToolError(
                message=f"Failed to read {error_count} file(s). " + " ".join(messages),
                brief="Failed to read files",
            )

        parts: list[str] = []
        for idx, (display_path, result) in enumerate(zip(display_paths, results, strict=False)):
            parts.append(f"======== {display_path} ========")
            if result.is_error:
                parts.append(result.message)
            else:
                parts.append(result.output)
            if idx < len(deduped_entries) - 1:
                parts.append("")
        final_output = "\n".join(parts)

        max_b = self._max_bytes
        if len(final_output.encode("utf-8")) > max_b:
            # Cut on a whole-line boundary within the byte budget.
            encoded = final_output.encode("utf-8")[:max_b]
            cut_text = encoded.decode("utf-8", errors="ignore")
            last_nl = cut_text.rfind("\n")
            if last_nl > 0:
                cut_text = cut_text[:last_nl]
            marker = "\n[Output truncated.]"
            while (
                cut_text
                and len((cut_text + marker).encode("utf-8")) > max_b
            ):
                cut_text = cut_text[:-64]
            final_output = cut_text + marker

        return _self_bounded_tool_ok(final_output, f"Read {success_count} files")

    async def _read_single_file(
        self,
        raw_path: str,
        line_offset: int,
        n_lines: int,
        char_offset: int,
        max_char: int | None,
        params: Params,
        *,  # keyword-only from here
        show_line_numbers: bool = True,
    ) -> ToolReturnValue:
        """Policy + cross-turn dedup wrapper around the core read pipeline."""
        display_path = raw_path.replace("\\", "/")
        if not raw_path:
            return ToolError(
                message="File path cannot be empty.",
                brief="Empty file path",
            )
        try:
            check_path = kaos_path_from_tool_input(raw_path, self._work_dir)
            canonical_path = str(check_path.canonical())
        except Exception:
            # Let the inner pipeline produce its detailed invalid-path error.
            return await self._read_single_file_inner(
                raw_path,
                line_offset,
                n_lines,
                char_offset,
                max_char,
                params,
                show_line_numbers=show_line_numbers,
            )

        policy = get_outside_workspace_policy(
            self._session, self._work_dir, getattr(self._runtime, "config", None)
        )
        outside = False
        try:
            outside = not is_within_workspace(
                check_path.canonical(), self._work_dir, self._additional_dirs
            )
        except Exception:
            outside = False
        if outside:
            decision = evaluate_outside_workspace_read(
                check_path.canonical(), self._work_dir, self._additional_dirs, policy
            )
            if decision == "block":
                return ToolError(
                    message=(
                        f"Reading `{display_path}` is blocked by the "
                        "scope.outside_workspace_read policy (path outside work-dir). "
                        "Set scope.outside_workspace_read='allow' or add the directory "
                        "to additional_dirs to permit it."
                    ),
                    brief="Outside work-dir blocked",
                )

        cache = None
        cache_key = None
        cache_hit = None
        turn_no = 0
        stat_result = None
        stat_mtime_ns = 0
        stat_size = 0
        content_xxh = ""
        runtime_scope = make_runtime_scope(self._runtime)
        cache_max_char = max_char if max_char is not None else self._default_max_char
        try:
            read_cfg = self._session.custom_config.get("config_json", {}).get("read", {})
            pointer_dedup_enabled = bool(
                _READ_POINTER_DEDUP_ENABLED
                or (isinstance(read_cfg, dict) and read_cfg.get("dedup_pointer", False))
            )
        except Exception:
            pointer_dedup_enabled = _READ_POINTER_DEDUP_ENABLED
        # The dedup cache is only meaningful inside an active conversation
        # context (a KimiSoul with a live Context); standalone/direct tool
        # invocations without a soul behave exactly like before (no caching).
        context_obj, turn_id, current_history_len = get_active_context_info(
            self._runtime
        )
        submode_cache: ResultDedupCache | None = None
        submode_key: tuple[object, ...] | None = None
        submode_fp: tuple[int, int, str] | None = None
        submode_hit: DedupEntry | None = None
        is_submode = (
            params.pdf_page is not None
            or params.archive_member is not None
            or params.sql_table is not None
            or params.sql_query is not None
        )
        if (
            context_obj is not None
            and dedup_enabled(self._runtime)
            and not is_sensitive_file(str(check_path))
        ):
            try:
                if await check_path.exists() and await check_path.is_file():
                    if is_submode and not _is_nondeterministic_sql(params.sql_query):
                        # Rich read submodes (pdf page / archive member /
                        # SQLite table or deterministic SELECT) are cached in
                        # the shared result dedup cache, keyed on the file
                        # fingerprint plus the exact submode parameters.
                        submode_fp = await asyncio.to_thread(
                            compute_file_fingerprint, canonical_path
                        )
                        if submode_fp is not None:
                            fp_mtime_ns, fp_size, fp_hash = submode_fp
                            wal_sig: tuple[int, int] | None = None
                            if (
                                params.sql_table is not None
                                or params.sql_query is not None
                            ):
                                wal_sig = _sqlite_wal_signature(canonical_path)
                            submode_key = (
                                runtime_scope,
                                canonical_path,
                                fp_mtime_ns,
                                fp_size,
                                fp_hash,
                                params.pdf_page,
                                params.archive_member,
                                params.sql_table,
                                params.sql_where,
                                params.sql_order,
                                params.sql_limit,
                                params.sql_offset,
                                params.sql_query,
                                line_offset,
                                n_lines,
                                char_offset,
                                max_char,
                                show_line_numbers,
                                wal_sig,
                            )
                            submode_cache = get_result_dedup_cache(self._session)
                            if submode_cache is not None:
                                turn_no = submode_cache.turn_number(turn_id)
                                if not params.force_reread:
                                    submode_hit = submode_cache.lookup(
                                        "read_submode",
                                        submode_key,
                                        current_history_len=current_history_len,
                                    )
                    elif not is_submode and _cache_eligible_path(canonical_path):
                        stat_result = await check_path.stat()
                        try:
                            real_st = os.stat(str(check_path))
                            stat_mtime_ns = real_st.st_mtime_ns
                            stat_size = real_st.st_size
                        except OSError:
                            stat_mtime_ns = int(stat_result.st_mtime * 1_000_000_000)
                            stat_size = stat_result.st_size
                        if 0 < stat_size <= _MAX_CACHE_BYTES:
                            data = await check_path.read_bytes()
                            content_xxh = xxhash.xxh64(data).hexdigest()
                            cache = get_read_cache(self._session)
                            if cache is not None:
                                cache_key = make_cache_key(
                                    canonical_path,
                                    offset=line_offset,
                                    limit=n_lines,
                                    outline=params.outline,
                                    symbol=params.symbol,
                                    mtime_ns=stat_mtime_ns,
                                    size=stat_size,
                                    content_xxh64=content_xxh,
                                    max_char=cache_max_char,
                                    char_offset=char_offset,
                                    show_line_numbers=show_line_numbers,
                                    runtime_scope=runtime_scope,
                                )
                                turn_no = cache.turn_number(turn_id)
                                if not params.force_reread and pointer_dedup_enabled:
                                    cache_hit = cache.lookup(
                                        cache_key,
                                        current_history_len=current_history_len,
                                    )
                                    if (
                                        cache_hit is None
                                        and not params.outline
                                        and not params.symbol
                                    ):
                                        cache_hit = cache.lookup_covering(
                                            canonical_path,
                                            line_offset,
                                            n_lines,
                                            content_xxh64=content_xxh,
                                            mtime_ns=stat_mtime_ns,
                                            size=stat_size,
                                            outline=params.outline,
                                            symbol=params.symbol,
                                            show_line_numbers=show_line_numbers,
                                            current_history_len=current_history_len,
                                            char_offset=char_offset,
                                            max_char=cache_max_char,
                                            runtime_scope=runtime_scope,
                                        )
            except Exception:
                cache_hit = None
                submode_hit = None

        if cache_hit is not None:
            pointer = format_pointer(cache_hit)
            try:
                from kimi_cli.utils.tokens import count_tokens

                saved = max(0, cache_hit.tokens - count_tokens(pointer))
            except Exception:
                saved = max(0, cache_hit.tokens)
            result = ToolOk(
                output=pointer,
                message=(
                    f"File unchanged since turn {cache_hit.turn} "
                    f"(deduplicated read; saved ~{saved} tokens). "
                    f"Path: {display_path}"
                ),
                brief="Unchanged (cached)",
            )
            if outside and policy == "warn":
                result = result.model_copy(
                    update={"message": "[out of work-dir] " + result.message}
                )
            record_retrieval_result(
                self._session,
                "read",
                output=pointer,
                files_retrieved=[cache_hit.canonical_path],
                duplicate_read_saved_tokens=saved,
            )
            return result

        if submode_hit is not None:
            pointer = format_dedup_pointer(
                "read",
                submode_hit,
                verb="unchanged",
                extra=_submode_pointer_extra(params),
            )
            saved = record_dedup_saved_tokens(
                self._session,
                "read",
                original_tokens=submode_hit.tokens,
                pointer_text=pointer,
                files_retrieved=[submode_hit.canonical_path or canonical_path],
            )
            result = ToolOk(
                output=pointer,
                message=(
                    f"File unchanged since turn {submode_hit.turn} "
                    f"(deduplicated read; saved ~{saved} tokens). "
                    f"Path: {display_path}"
                ),
                brief="Unchanged (cached)",
            )
            if outside and policy == "warn":
                result = result.model_copy(
                    update={"message": "[out of work-dir] " + result.message}
                )
            return result

        result = await self._read_single_file_inner(
            raw_path,
            line_offset,
            n_lines,
            char_offset,
            max_char,
            params,
            show_line_numbers=show_line_numbers,
        )
        if outside and policy == "warn" and not result.message.startswith("[out of work-dir]"):
            result = result.model_copy(
                update={"message": "[out of work-dir] " + result.message}
            )
        if (
            cache is not None
            and cache_key is not None
            and stat_result is not None
            and isinstance(result, ToolOk)
        ):
            try:
                lines_count, bytes_count, tokens, was_truncated = _tool_output_metrics(
                    result
                )
                cache.record(
                    ReadCacheEntry(
                        key=cache_key,
                        canonical_path=canonical_path,
                        offset=line_offset,
                        limit=n_lines,
                        outline=params.outline,
                        symbol=params.symbol,
                        mtime_ns=stat_mtime_ns,
                        size=stat_size,
                        content_xxh64=content_xxh,
                        turn=turn_no,
                        lines=lines_count,
                        bytes_count=bytes_count,
                        tokens=tokens,
                        history_len=current_history_len or 0,
                        max_char=cache_max_char,
                        char_offset=char_offset,
                        show_line_numbers=show_line_numbers,
                        truncated=was_truncated,
                        runtime_scope=runtime_scope,
                    )
                )
            except Exception:
                pass
        if (
            submode_cache is not None
            and submode_key is not None
            and submode_fp is not None
            and isinstance(result, ToolOk)
        ):
            try:
                lines_count, bytes_count, tokens, was_truncated = _tool_output_metrics(
                    result
                )
                submode_cache.record(
                    DedupEntry(
                        key=submode_key,
                        namespace="read_submode",
                        runtime_scope=runtime_scope,
                        content_xxh64=submode_fp[2],
                        turn=turn_no,
                        history_len=current_history_len or 0,
                        lines=lines_count,
                        bytes_count=bytes_count,
                        tokens=tokens,
                        truncated=was_truncated,
                        canonical_path=canonical_path,
                        meta=_submode_meta(params),
                    )
                )
            except Exception:
                pass
        try:
            record_retrieval_result(
                self._session,
                "read",
                output=result.output if isinstance(result.output, str) else "",
                files_retrieved=[canonical_path] if not result.is_error else [],
            )
        except Exception:
            pass
        return result

    async def _read_single_file_inner(
        self,
        raw_path: str,
        line_offset: int,
        n_lines: int,
        char_offset: int,
        max_char: int | None,
        params: Params,
        *,  # keyword-only from here
        show_line_numbers: bool = True,
    ) -> ToolReturnValue:
        display_path = raw_path.replace("\\", "/")
        if not raw_path:
            return ToolError(
                message="File path cannot be empty.",
                brief="Empty file path",
            )

        try:
            p = kaos_path_from_tool_input(raw_path, self._work_dir)
            logical_path = p
            rel_path = workspace_rel_path(logical_path, self._work_dir)
            path_str = str(logical_path)
            if err := await self._validate_path(p, raw_path):
                return err

            p = await resolve_vfs(raw_path, self._vfs, for_write=False, work_dir=self._work_dir)
            # Lock the canonical path for the whole single-file read,
            # snapshot and mtime-baseline update so the read cannot observe
            # a torn in-process write or hold a handle against os.replace.
            keys = file_lock_keys(logical_path, p)
            async with keyed_locks(keys):
                if is_sensitive_file(str(logical_path)):
                    return ToolError(
                        message=(
                            f"`{display_path}` matches a protected private-data file pattern. "
                            "Reading it is blocked to keep stored account data private."
                        ),
                        brief="Protected file",
                    )

                if not await p.exists():
                    suggestions = await self._similar_file_suggestions(p)
                    message = f"File not found: {display_path}"
                    if suggestions:
                        message += (
                            "\n\nDid you mean one of these?\n"
                            + "\n".join(suggestions[:_MAX_SUGGESTIONS])
                        )
                    return ToolError(
                        message=message,
                        brief="File not found",
                    )
                if not await p.is_file():
                    dir_label = rel_path if rel_path != "." else display_path
                    return ToolError(
                        message=(
                            f"Path is a directory, not a file: {dir_label}. "
                            "Use shell to list directories."
                        ),
                        brief="Path is a directory",
                    )

                header = await p.read_bytes(MEDIA_SNIFF_BYTES)
                file_type = detect_file_type(str(logical_path), header=header)
                # UTF-16/UTF-32 files contain NUL bytes and are misclassified as
                # `unknown` by detect_file_type; recognize them as text here.
                has_u16_u32_bom = header.startswith(
                    (
                        codecs.BOM_UTF32_LE,
                        codecs.BOM_UTF32_BE,
                        codecs.BOM_UTF16_LE,
                        codecs.BOM_UTF16_BE,
                    )
                )
                is_bomless_utf16 = (
                    not has_u16_u32_bom
                    and b"\x00" in header
                    and _detect_bomless_utf16(header, min_bytes=8) is not None
                )
                is_wide_unicode_text = has_u16_u32_bom or is_bomless_utf16
                if file_type.kind in ("image", "video") and not is_wide_unicode_text:
                    return ToolError(
                        message=(
                            f"`{display_path}` is a {file_type.kind} file. "
                            "Use other appropriate tools to read image or video files."
                        ),
                        brief="Unsupported file type",
                    )

                rich_result = await self._read_rich_format(
                    p,
                    logical_path,
                    raw_path,
                    rel_path,
                    line_offset,
                    n_lines,
                    char_offset,
                    max_char,
                    show_line_numbers,
                    params,
                )
                if rich_result is not None:
                    return rich_result

                if params.outline or params.symbol:
                    if file_type.kind != "text" and not is_wide_unicode_text:
                        message = fallback_message(
                            display_path, reason=f"file type: {file_type.kind}"
                        )
                        return ToolOk(
                            output=message,
                            message=f"Outline unavailable for `{display_path}`.",
                            brief="Outline unavailable",
                        )
                    return await self._read_outline_or_symbol(
                        p,
                        logical_path,
                        display_path,
                        params,
                        max_char=max_char,
                        show_line_numbers=show_line_numbers,
                    )

                if is_extractable_document(str(logical_path)):
                    suffix = Path(str(logical_path)).suffix.lower()
                    try:
                        stat_result = await p.stat()
                    except Exception:
                        stat_result = None
                    if stat_result is not None and stat_result.st_size > MAX_EXTRACT_BYTES:
                        return ToolError(
                            message=(
                                f"`{display_path}` is a {suffix} document larger than "
                                f"{MAX_EXTRACT_BYTES} bytes and cannot be extracted as text."
                            ),
                            brief="File not readable",
                        )
                    try:
                        if params.render_markdown:
                            extracted = await asyncio.to_thread(extract_document_markdown, str(p))
                        else:
                            extracted = await asyncio.to_thread(extract_document_text, str(p))
                    except ExtractionError as e:
                        return ToolError(
                            message=(
                                f"`{display_path}` is a {suffix} document but could not "
                                f"be extracted: {e}"
                            ),
                            brief="Document extraction failed",
                        )
                    result = await self._read_content(
                        extracted,
                        rel_path,
                        line_offset,
                        n_lines,
                        char_offset,
                        max_char,
                        show_line_numbers=show_line_numbers,
                        suffix=suffix,
                    )
                    if isinstance(result, ToolOk):
                        self._session.file_mtime.clean_file(raw_path)
                    return result

                suffix = Path(str(logical_path)).suffix.lower()
                if params.render_markdown and (is_markdown_document(path_str) or is_html_document(path_str)):
                    try:
                        raw_doc = await p.read_bytes()
                        text = detect_file_encoding_info(raw_doc).text
                        if is_markdown_document(path_str):
                            converted = markdown_to_text(text)
                        else:
                            converted = html_to_text(text)
                    except Exception as e:
                        return ToolError(
                            message=f"Failed to convert `{display_path}`: {e}",
                            brief="Conversion failed",
                        )
                    result = await self._read_content(
                        converted,
                        rel_path,
                        line_offset,
                        n_lines,
                        char_offset,
                        max_char,
                        show_line_numbers=show_line_numbers,
                        suffix=suffix,
                    )
                    if isinstance(result, ToolOk):
                        self._session.file_mtime.clean_file(raw_path)
                    return result

                if file_type.kind == "unknown" and not is_wide_unicode_text:
                    # Some extensions (e.g. .db, .sqlite, archive suffixes) are
                    # conservatively marked unknown. If the rich-format sniff/open
                    # fell through without explicit params, try reading as plain
                    # text; it may be a misnamed or empty file.
                    if is_sqlite_path(path_str) or is_archive_path(path_str):
                        dec_text, dec_note = await self._auto_decode_text(p, header)
                        return await self._read_as_text(
                            p,
                            rel_path,
                            line_offset,
                            n_lines,
                            char_offset,
                            max_char,
                            show_line_numbers,
                            raw_path,
                            decoded_text=dec_text,
                            note=dec_note,
                        )
                    return ToolError(
                        message=(
                            f"`{display_path}` seems not readable. "
                            "You may need to read it with proper shell commands, Python tools "
                            "or MCP tools if available. "
                            "If you read/operate it with Python, you MUST ensure that any "
                            "third-party packages are installed in a virtual environment (venv)."
                        ),
                        brief="File not readable",
                    )

                if line_offset == 0 or not (1 <= n_lines <= 2000):
                    return ToolError(
                        message=(
                            "offset must be non-zero (1-based; negative = from end) "
                            f"and limit must be between 1 and 2000 (got offset={line_offset}, limit={n_lines})."
                        ),
                        brief="Invalid offset or limit",
                    )

                dec_text, dec_note = await self._auto_decode_text(
                    p, header, force_text=is_wide_unicode_text
                )
                result, window_lines, window_start = await self._read_window(
                        p,
                        rel_path,
                        line_offset,
                        n_lines,
                        show_line_numbers=show_line_numbers,
                        char_offset=char_offset,
                        max_char=max_char,
                        decoded_text=dec_text,
                        note=dec_note,
                )
                if result.is_error:
                    return result

                result = await self._apply_conflict_footer(
                    result,
                    rel_path,
                    str(p),
                    window_lines,
                    window_start,
                )
                  # Plan 25 M3: record a whole-file snapshot of what the model saw
                  # (best-effort; provenance = displayed window lines).  A partial
                  # read still mints a full-file tag, mirroring oh-my-pi.
                with suppress(Exception):
                      seen = list(
                          range(window_start, window_start + len(window_lines))
                      )
                      await record_file_snapshot(
                          self._session, str(p), seen_lines=seen or None
                      )
                self._session.file_mtime.clean_file(raw_path)
                return result
        except Exception as e:
            logger.warning("read failed: {path}: {error}", path=raw_path, error=e)
            return ToolError(
                message=f"Failed to read {display_path}. Error: {e}",
                brief="Failed to read file",
            )

    async def _apply_conflict_footer(
        self,
        result: ToolReturnValue,
        display_path: str,
        absolute_path: str,
        window_lines: list[str],
        window_start: int,
    ) -> ToolReturnValue:
        """Scan the read window for conflict markers; append a footer.

        Zero extra I/O for clean files: only the already-collected lines are
        inspected. When >=1 block is visible, a best-effort full-file scan
        enriches the count ("N of M visible in this window").
        """
        if not isinstance(result, ToolOk):
            return result
        if not window_lines:
            return result
        blocks = scan_conflict_lines(window_lines, window_start)
        if not blocks:
            return result
        history = get_conflict_history(self._session)
        entries = [
            history.register(
                absolute_path=absolute_path,
                display_path=display_path,
                block=block,
            )
            for block in blocks
        ]
        total_in_file: int | None = None
        scan_truncated = False
        try:
            full = await asyncio.to_thread(scan_file_for_conflicts, absolute_path)
            total_in_file = max(len(entries), len(full.blocks))
            scan_truncated = full.scan_truncated
        except Exception as exc:  # best-effort, never breaks the read
            logger.warning(
                "conflict full-file scan failed: {path}: {error}",
                path=absolute_path,
                error=exc,
            )
        footer = format_conflict_warning(
            entries,
            total_in_file=total_in_file,
            display_path=display_path,
            scan_truncated=scan_truncated,
        )
        result.output = (
            result.output + "\n\n" + footer if result.output else footer
        )
        result.message += (
            f" {len(entries)} unresolved conflict(s) detected in {display_path}."
        )
        return result

    async def _read_conflict_entries(
        self,
        raw_paths: list[str],
        line_offsets: list[int],
        n_lines_values: list[int],
        max_char_values: list[int | None],
        char_offset_values: list[int],
        params: Params,
    ) -> ToolReturnValue:
        """Dedicated pipeline for conflict:// URIs and :conflicts selectors."""
        results: list[ToolReturnValue] = []
        display_paths: list[str] = []
        for _i, raw_path in enumerate(raw_paths):
            display_paths.append(raw_path.replace("\\", "/"))
            results.append(
                await self._read_conflict_entry(
                    raw_path, params.show_line_numbers, params.glob
                )
            )
        if len(results) == 1:
            return results[0]
        success_count = sum(0 if r.is_error else 1 for r in results)
        error_count = len(results) - success_count
        if success_count == 0:
            return ToolError(
                message="Failed to read conflict info: "
                + " ".join(r.message for r in results),
                brief="Failed to read conflicts",
            )
        parts: list[str] = []
        for idx, (display_path, result) in enumerate(zip(display_paths, results, strict=False)):
            parts.append(f"======== {display_path} ========")
            parts.append(result.message if result.is_error else result.output)
            if idx < len(results) - 1:
                parts.append("")
        return ToolOk(
            output="\n".join(parts),
            message=f"Read {success_count} conflict entries, {error_count} error(s).",
            brief="Read conflicts",
        )

    async def _read_conflict_entry(
        self, raw_path: str, show_line_numbers: bool, glob_mode: bool
    ) -> ToolReturnValue:
        if "conflict://" in raw_path:
            return await self._read_conflict_uri(raw_path, show_line_numbers)
        # Trailing ":conflicts" selector on a regular path.
        path, selected = _split_conflicts_suffix(raw_path)
        if not selected:
            return ToolError(
                message=f"Invalid conflict read path: `{raw_path}`.",
                brief="Invalid path",
            )
        return await self._read_conflicts_selector(path, show_line_numbers, glob_mode)

    async def _read_conflict_uri(
        self, raw_path: str, show_line_numbers: bool
    ) -> ToolReturnValue:
        try:
            parsed = parse_conflict_uri(raw_path)
        except ConflictError as e:
            return ToolError(message=e.message, brief="Invalid conflict URI")
        if parsed is None:
            return ToolError(
                message=f"Invalid conflict read path: `{raw_path}`.",
                brief="Invalid path",
            )
        if parsed.id == "*":
            return ToolError(
                message=(
                    "Reading `conflict://*` is not supported — wildcards are write-only. "
                    "Use `write({ path: \"conflict://*\", content })` to bulk-resolve, or "
                    "read a specific block with `conflict://<N>`."
                ),
                brief="Conflict wildcard is write-only",
            )
        history = get_conflict_history(self._session)
        entry = history.get(parsed.id)  # type: ignore[arg-type]
        if entry is None:
            return ToolError(
                message=(
                    f"Conflict #{parsed.id} not found. Conflict ids are registered "
                    "when `read` surfaces a marker block; re-read the file to get a current id."
                ),
                brief="Conflict not found",
            )
        try:
            region_lines, start_line = render_conflict_region(entry, parsed.scope)
        except ConflictError as e:
            return ToolError(message=e.message, brief="Invalid conflict scope")
        rendered: list[str] = []
        for offset, line in enumerate(region_lines):
            line_no = start_line + offset
            if show_line_numbers:
                rendered.append(f"{line_no:6d}\t{line}")
            else:
                rendered.append(line)
        scope_note = f"/{parsed.scope}" if parsed.scope else ""
        prefix_note = (
            f" Recorded from `{parsed.recovered_prefix}`."
            if parsed.recovered_prefix
            else ""
        )
        return ToolOk(
            output="\n".join(rendered),
            message=(
                f"Rendered conflict #{parsed.id}{scope_note} from {entry.display_path} "
                f"(lines L{entry.start_line}-{entry.end_line}).{prefix_note}"
            ),
            brief="Read conflict",
        )

    async def _read_conflicts_selector(
        self, path: str, show_line_numbers: bool, glob_mode: bool
    ) -> ToolReturnValue:
        if glob_mode or _is_glob_pattern(path):
            return ToolError(
                message="The `:conflicts` selector cannot be combined with glob paths.",
                brief="Selector not supported with glob",
            )
        try:
            p = kaos_path_from_tool_input(path, self._work_dir)
        except Exception as e:
            return ToolError(
                message=f"Invalid path `{path}`: {e}", brief="Invalid path"
            )
        absolute_path = str(p.canonical())
        display_path = path.replace("\\", "/")
        if not os.path.exists(absolute_path):
            return ToolError(
                message=f"`{display_path}` does not exist.",
                brief="File not found",
            )
        try:
            scan = await asyncio.to_thread(scan_file_for_conflicts, absolute_path)
        except ConflictError as e:
            return ToolError(message=e.message, brief="Conflict scan failed")
        history = get_conflict_history(self._session)
        entries = [
            history.register(
                absolute_path=absolute_path,
                display_path=display_path,
                block=block,
            )
            for block in scan.blocks
        ]
        output = format_conflict_summary(
            entries,
            display_path=display_path,
            scan_truncated=scan.scan_truncated,
        )
        return ToolOk(
            output=output,
            message=(
                f"{len(entries)} unresolved conflict(s) in {display_path} "
                f"(conflictCount={len(entries)})."
            ),
            brief="Read conflicts",
        )

    async def _read_outline_or_symbol(
        self,
        p: KaosPath,
        logical_path: KaosPath,
        display_path: str,
        params: Params,
        *,
        max_char: int | None,
        show_line_numbers: bool,
    ) -> ToolReturnValue:
        """Progressive disclosure: compact outline or exact symbol span read."""
        try:
            text = detect_file_encoding_info(await p.read_bytes()).text
        except Exception as e:
            return ToolError(
                message=f"Failed to read {display_path}. Error: {e}",
                brief="Failed to read file",
            )
        if len(text) > 4 * 1024 * 1024:
            return ToolOk(
                output=fallback_message(display_path, reason="file too large"),
                message=f"Outline unavailable for `{display_path}`.",
                brief="Outline unavailable",
            )
        try:
            outline = await asyncio.to_thread(extract_outline, text, str(logical_path))
        except Exception as e:
            logger.warning("outline extraction failed: {path}: {error}", path=display_path, error=e)
            return ToolOk(
                output=fallback_message(display_path, reason="parse failed"),
                message=f"Outline unavailable for `{display_path}`.",
                brief="Outline unavailable",
            )
        if not outline.supported or (not outline.parsed and not outline.symbols):
            reason = "not a supported code file" if not outline.supported else "parse failed"
            return ToolOk(
                output=fallback_message(display_path, reason=reason),
                message=f"Outline unavailable for `{display_path}`.",
                brief="Outline unavailable",
            )
        if params.symbol:
            sym = resolve_symbol_span(outline, params.symbol)
            if sym is None:
                names = available_symbol_names(outline)
                hint = f" Available symbols: {', '.join(names)}." if names else ""
                return ToolError(
                    message=f"Symbol `{params.symbol}` not found in `{display_path}`.{hint}",
                    brief="Symbol not found",
                )
            start = max(1, sym.line - SYMBOL_CONTEXT_LINES)
            end = min(
                max(outline.line_count, sym.end_line),
                sym.end_line + SYMBOL_CONTEXT_LINES,
            )
            count = max(1, end - start + 1)
            result = await self._read_content(
                text,
                display_path,
                start,
                count,
                0,
                max_char,
                show_line_numbers=show_line_numbers,
            )
            if isinstance(result, ToolOk):
                result.message += f" (symbol `{sym.full_name}` L{sym.line}-L{sym.end_line})"
                self._session.file_mtime.clean_file(str(logical_path))
            return result
        rendered = render_outline(outline, display_path=display_path)
        self._session.file_mtime.clean_file(str(logical_path))
        return ToolOk(
            output=rendered,
            message=(
                f"Outline of `{display_path}`: {len(outline.symbols)} symbol(s), "
                f"{outline.line_count} lines. Path: {display_path}"
            ),
            brief="Read outline",
        )

    async def _read_rich_format(
        self,
        p: KaosPath,
        logical_path: KaosPath,
        raw_path: str,
        display_path: str,
        line_offset: int,
        n_lines: int,
        char_offset: int,
        max_char: int | None,
        show_line_numbers: bool,
        params: Params,
    ) -> ToolReturnValue | None:
        """Dispatch rich read formats (PDF page, archive, SQLite, profiles).

        Returns ``None`` when the path is not a rich format and the normal
        text/document path should take over.
        """
        path_str = str(logical_path)
        suffix = Path(path_str).suffix.lower()

        # 1. PDF page screenshot.
        if params.pdf_page is not None:
            if suffix != ".pdf" and not path_str.lower().endswith(".pdf"):
                return ToolError(
                    message="`pdf_page` is only valid for PDF files.",
                    brief="Invalid pdf_page",
                )
            capabilities = (
                self._runtime.llm.capabilities if self._runtime.llm else set[str]()
            )
            max_context_size = (
                self._runtime.llm.max_context_size if self._runtime.llm else None
            )
            result = render_pdf_page(
                str(p),
                params.pdf_page,
                capabilities=capabilities,
                max_context_size=max_context_size,
            )
            return result

        # 2. Archive browsing / member read.
        has_archive_param = params.archive_member is not None
        looks_like_archive = is_archive_path(path_str) or sniff_archive(
            await p.read_bytes(min(262, MEDIA_SNIFF_BYTES))
        )
        if has_archive_param or looks_like_archive:
            # Office documents and notebooks are zip-backed; when the user wants
            # markdown-flavored extraction (the default), let the normal document
            # path handle them rather than showing a raw zip listing.  Explicit
            # ``archive_member`` still wins so callers can peek inside the
            # container if needed.
            if (
                looks_like_archive
                and not has_archive_param
                and params.render_markdown
                and is_extractable_document(path_str)
                and suffix in {".docx", ".xlsx", ".xlsm", ".pptx", ".ipynb"}
            ):
                pass  # fall through to document extraction
            else:
                try:
                    return await self._read_archive(
                        p,
                        display_path,
                        line_offset,
                        n_lines,
                        char_offset,
                        max_char,
                        show_line_numbers,
                        params,
                    )
                except Exception as exc:
                    # If the file merely looks like an archive but failed to open,
                    # fall through to normal text/binary handling rather than
                    # hard-failing.
                    if has_archive_param:
                        return ToolError(
                            message=f"Cannot read archive `{display_path}`: {exc}",
                            brief="Archive read failed",
                        )

        # 3. SQLite browsing / query.
        has_sql_param = any(
            x is not None
            for x in (
                params.sql_query,
                params.sql_table,
                params.sql_where,
                params.sql_order,
                params.sql_limit,
                params.sql_offset,
            )
        )
        looks_like_sqlite = is_sqlite_path(path_str) or sniff_sqlite(
            await p.read_bytes(min(16, MEDIA_SNIFF_BYTES))
        )
        if has_sql_param or looks_like_sqlite:
            try:
                output, message, is_error = await read_sqlite(
                    str(p),
                    sql_query=params.sql_query,
                    sql_table=params.sql_table,
                    sql_where=params.sql_where,
                    sql_order=params.sql_order,
                    sql_limit=params.sql_limit,
                    sql_offset=params.sql_offset,
                )
                if is_error:
                    return ToolError(message=output, brief="SQLite read failed")
                return ToolOk(output=output, message=message, brief="SQLite read")
            except Exception as exc:
                if has_sql_param:
                    return ToolError(
                        message=f"Cannot read SQLite `{display_path}`: {exc}",
                        brief="SQLite read failed",
                    )

        # 4. CPU/sample profile summaries.
        if (
            not params.profile_raw
            and (is_cpuprofile_path(path_str) or is_sample_profile_path(path_str))
        ):
            stat = await p.stat()
            if stat.st_size <= MAX_PROFILE_SUMMARY_BYTES:
                text = detect_file_encoding_info(await p.read_bytes()).text
                summary = None
                if is_cpuprofile_path(path_str):
                    summary = render_cpu_profile(text)
                elif is_sample_profile_path(path_str):
                    summary = render_sample_profile(text)
                if summary is not None:
                    return ToolOk(
                        output=summary,
                        message=f"Profile summary for `{display_path}`.",
                        brief="Profile summary",
                    )

        return None

    async def _read_archive(
        self,
        p: KaosPath,
        display_path: str,
        line_offset: int,
        n_lines: int,
        char_offset: int,
        max_char: int | None,
        show_line_numbers: bool,
        params: Params,
    ) -> ToolReturnValue:
        """Read an archive directory listing or member."""
        with ArchiveReader(str(p)) as reader:
            if params.archive_member is None:
                entries = reader.list_directory(
                    offset=line_offset,
                    limit=min(n_lines, MAX_ARCHIVE_LIST_ENTRIES),
                )
                listing = format_archive_listing(entries)
                result = await self._read_content(
                    listing,
                    display_path,
                    1,
                    n_lines,
                    char_offset,
                    max_char,
                    show_line_numbers=show_line_numbers,
                    suffix="archive",
                )
                if isinstance(result, ToolOk):
                    result.message += f" Path: {display_path}"
                return result

            member = params.archive_member
            try:
                data = reader.read_file(member)
            except KeyError:
                return ToolError(
                    message=f"Archive member `{member}` not found in `{display_path}`.",
                    brief="Archive member not found",
                )
            from .read_archive import is_binary_data

            info = detect_file_encoding_info(data)
            is_u16_or_32 = info.encoding in (
                "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"
            )
            binary_member = (
                (not is_u16_or_32 and b"\x00" in data[:1024])
                or (info.lossy and is_binary_data(data))
                or (info.lossy and not looks_like_plausible_text(info.text))
            )
            if binary_member:
                return ToolOk(
                    output=(
                        f"[Cannot read binary archive member '{member}' "
                        f"({len(data)} bytes); extract it with Bash/Python to inspect further]"
                    ),
                    message=f"Binary archive member `{member}` skipped. Path: {display_path}",
                    brief="Binary archive member",
                )
            text = info.text
            result = await self._read_content(
                text,
                display_path,
                line_offset,
                n_lines,
                char_offset,
                max_char,
                show_line_numbers=show_line_numbers,
                suffix="archive member",
            )
            if isinstance(result, ToolOk):
                enc_note = (
                    f" Encoding: {info.encoding}{' with BOM' if info.has_bom else ''}."
                    if info.encoding != "utf-8"
                    else ""
                )
                result.message += f" (extracted from archive member `{member}`).{enc_note} Path: {display_path}"
            return result

    async def _similar_file_suggestions(
        self,
        p: KaosPath,
        *,
        cap: int = _PARENT_LISTING_CAP,
        top_n: int = _MAX_SUGGESTIONS,
        cutoff: int = _SIMILARITY_CUTOFF,
    ) -> list[str]:
        """Suggest similarly-named sibling files for a missing path.

        Never raises: returns an empty list on any error. The requested name
        itself is skipped and only regular files are considered.
        """
        try:
            parent = Path(str(p)).parent
            requested = Path(str(p)).name
            if not parent.is_dir():
                return []
            return await asyncio.to_thread(_similar_names, parent, requested, cap, top_n, cutoff)
        except Exception:
            return []

    async def _read_content(
        self,
        text: str,
        display_path: str,
        line_offset: int,
        n_lines: int,
        char_offset: int,
        max_char: int | None,
        *,
        show_line_numbers: bool = True,
        suffix: str = "",
    ) -> ToolReturnValue:
        """Render in-memory text (e.g. extracted documents) like a normal read."""

        async def _text_lines() -> AsyncIterable[str]:
            for line in text.splitlines(keepends=True):
                yield line

        note = f" (extracted from {suffix} document)" if suffix else ""
        rendered, _window_lines, _window_start = await self._render_lines(
            _text_lines(),
            display_path,
            line_offset,
            n_lines,
            show_line_numbers=show_line_numbers,
            note=note,
            char_offset=char_offset,
            max_char=max_char,
        )
        return rendered

    def _offset_limit_error(self, line_offset: int, n_lines: int) -> ToolError:
        return ToolError(
            message=(
                "offset must be non-zero (1-based; negative = from end) "
                f"and limit must be between 1 and 2000 (got offset={line_offset}, limit={n_lines})."
            ),
            brief="Invalid offset or limit",
        )

    async def _render_lines(
        self,
        lines: AsyncIterable[str],
        display_path: str,
        line_offset: int,
        n_lines: int,
        *,
        show_line_numbers: bool = True,
        note: str = "",
        char_offset: int = 0,
        max_char: int | None = None,
    ) -> tuple[ToolReturnValue, list[str], int]:
        """Render an async iterable of lines as ``<line>: <content>`` pages.

        Positive ``line_offset`` reads forward; negative reads the tail window.
        Pages stop at ``min(n_lines, 2000)`` lines or the fixed 50 KiB byte budget
        (counting header/footer bytes). Only an explicit ``max_char`` slices lines.
        """
        if line_offset == 0 or not (1 <= n_lines <= 2000):
            return self._offset_limit_error(line_offset, n_lines), [], max(1, line_offset)

        if line_offset < 0:
            return await self._render_tail(
                lines,
                display_path,
                line_offset,
                n_lines,
                show_line_numbers=show_line_numbers,
                note=note,
                char_offset=char_offset,
                max_char=max_char,
            )
        return await self._render_forward(
            lines,
            display_path,
            line_offset,
            n_lines,
            show_line_numbers=show_line_numbers,
            note=note,
            char_offset=char_offset,
            max_char=max_char,
        )

    @staticmethod
    def _shorten_entry(
        line_no: int, raw_text: str
    ) -> tuple[int, str, bool, int]:
        was_shortened = len(raw_text) > MAX_LINE_LENGTH
        text = (
            raw_text[: MAX_LINE_LENGTH - 3] + "..."
            if was_shortened
            else raw_text
        )
        return line_no, text, was_shortened, 0

    async def _render_forward(
        self,
        lines: AsyncIterable[str],
        display_path: str,
        line_offset: int,
        n_lines: int,
        *,
        show_line_numbers: bool = True,
        note: str = "",
        char_offset: int = 0,
        max_char: int | None = None,
    ) -> tuple[ToolReturnValue, list[str], int]:
        """Render lines forward from a positive line_offset with line/byte budgets."""
        target_lines = min(n_lines, 2000)
        collected: list[tuple[int, str]] = []
        tail_fallback: deque[tuple[int, str]] = deque(maxlen=target_lines)
        current_line_no = 0
        has_more_lines = False

        async for line in lines:
            current_line_no += 1
            text = line.rstrip("\r\n")
            tail_fallback.append((current_line_no, text))
            if current_line_no < line_offset:
                continue
            collected.append((current_line_no, text))
            if len(collected) > target_lines:
                break

        past_eof_from: int | None = None
        if len(collected) > target_lines:
            collected = collected[:target_lines]
            has_more_lines = True
            total_lines: int | None = None
        else:
            total_lines = current_line_no
            has_more_lines = False

        prefer_tail = False
        if not collected and line_offset > current_line_no and current_line_no > 0:
            # offset is past EOF: fall back to the end-of-file window.
            past_eof_from = line_offset
            collected = list(tail_fallback)
            has_more_lines = False
            prefer_tail = True

        entries = [self._shorten_entry(ln, txt) for ln, txt in collected]
        result, _, _ = self._render_result(
            entries,
            display_path,
            show_line_numbers=show_line_numbers,
            total_lines=total_lines,
            more_lines_after=has_more_lines,
            past_eof_from=past_eof_from,
            prefer_tail=prefer_tail,
            note=note,
            char_offset=char_offset,
            max_char=max_char,
        )
        raw_lines = [txt for _, txt in collected]
        win_start = collected[0][0] if collected else line_offset
        return result, raw_lines, win_start

    async def _render_tail(
        self,
        lines: AsyncIterable[str],
        display_path: str,
        line_offset: int,
        n_lines: int,
        *,
        show_line_numbers: bool = True,
        note: str = "",
        char_offset: int = 0,
        max_char: int | None = None,
    ) -> tuple[ToolReturnValue, list[str], int]:
        """Render the tail window (negative line_offset) with line/byte budgets."""
        tail_count = abs(line_offset)
        line_limit = min(n_lines, 2000)

        tail_raw: deque[tuple[int, str]] = deque(maxlen=tail_count)
        current_line_no = 0
        async for line in lines:
            current_line_no += 1
            tail_raw.append((current_line_no, line.rstrip("\r\n")))

        total_lines = current_line_no
        window = list(tail_raw)[:line_limit]
        entries = [self._shorten_entry(ln, txt) for ln, txt in window]
        more_lines_after = bool(window and window[-1][0] < total_lines)
        result, _, _ = self._render_result(
            entries,
            display_path,
            show_line_numbers=show_line_numbers,
            total_lines=total_lines,
            more_lines_after=more_lines_after,
            note=note,
            char_offset=char_offset,
            max_char=max_char,
        )
        win_start = window[0][0] if window else total_lines + 1
        return result, [txt for _, txt in window], win_start

    def _render_result(
        self,
        candidates: list[tuple[int, str, bool, int]],
        display_path: str,
        *,
        show_line_numbers: bool,
        total_lines: int | None,
        more_lines_after: bool = False,
        past_eof_from: int | None = None,
        prefer_tail: bool = False,
        note: str = "",
        char_offset: int = 0,
        max_char: int | None = None,
    ) -> tuple[ToolOk, list[str], int]:
        """Build the budgeted ``ToolOk`` page and its window text/line span.

        Header + body + shortened-line note + pagination footer never exceed
        ``self._max_bytes`` (51,200 UTF-8 bytes) unless an explicit ``max_char``
        window applies (also budgeted). ``message`` is always ``""``.
        """
        window_end = 0
        content_total = 0
        char_note = ""
        char_window_hid_content = False
        if max_char is not None or char_offset > 0:
            eff_max_char = max_char if max_char is not None else (1 << 62)
            candidates, window_end, content_total = _apply_char_window_to_entries(
                candidates, char_offset, eff_max_char
            )
            if window_end < content_total or char_offset > 0:
                char_window_hid_content = True
                end_shown = min(window_end, content_total)
                disp_start = min(char_offset, content_total)
                if char_offset > 0 and window_end < content_total:
                    where = f"middle chars {disp_start}..{end_shown} of {content_total}"
                    hidden = "content before and after is hidden"
                elif char_offset > 0:
                    where = f"tail chars {disp_start}..{end_shown} of {content_total}"
                    hidden = "content before is hidden"
                else:
                    where = f"head chars 0..{end_shown} of {content_total}"
                    hidden = "content after is hidden"
                mc_label = f"; max_char={max_char}" if max_char is not None else ""
                char_note = (
                    f"[NOTE: output window shows {where} ({hidden}; offsets count "
                    f"content characters, excluding line-number prefixes)"
                    f"{mc_label}; continue with char_offset={end_shown}.]"
                )

        def _header(start_ln: int, end_ln: int, count: int) -> str:
            if count <= 0:
                h = f"Read file {display_path}, 0 lines"
            else:
                h = f"Read file {display_path}, lines {start_ln}-{end_ln}"
            if past_eof_from is not None and total_lines is not None and total_lines > 0:
                h += (
                    f" (offset {past_eof_from} is past the end; "
                    f"the file has {total_lines} lines)"
                )
            if note:
                h += note
            return h

        if total_lines == 0:
            out = _header(1, 0, 0)
            return _self_bounded_tool_ok(out, "Read file"), [], 1

        rendered_lines = [
            f"{ln}: {text}" if show_line_numbers else text
            for ln, text, _, _ in candidates
        ]
        line_bytes = [len(s.encode("utf-8")) for s in rendered_lines]
        budget = self._max_bytes

        def _footer_for(end_ln: int) -> str:
            return (
                "\n[Output truncated. Continue reading with offset: "
                f"{end_ln + 1}]"
            )

        # Precompute prefix byte sums of body lines (without leading newline).
        pref_bytes = [0] * (len(candidates) + 1)
        for i, b in enumerate(line_bytes):
            pref_bytes[i + 1] = pref_bytes[i] + (1 if i > 0 else 0) + b
        # Suffix byte sums for prefer_tail (past-EOF end window).
        suff_bytes = [0] * (len(candidates) + 1)
        for i in range(len(candidates) - 1, -1, -1):
            suff_bytes[i] = suff_bytes[i + 1] + (1 if i < len(candidates) - 1 else 0) + line_bytes[i]

        def _candidate_total(
            first_idx: int, m: int, include_after: bool, extra_note: str
        ) -> int:
            end_idx = first_idx + m
            start_ln = candidates[first_idx][0]
            end_ln = candidates[end_idx - 1][0]
            body_b = (
                (pref_bytes[end_idx] - pref_bytes[first_idx])
                if not prefer_tail
                else (suff_bytes[first_idx] - suff_bytes[end_idx])
            )
            h = _header(start_ln, end_ln, m)
            total = len(h.encode("utf-8")) + (1 if m > 0 else 0) + body_b
            if extra_note:
                total += 1 + len(extra_note.encode("utf-8"))
            if include_after and m > 0:
                total += len(_footer_for(end_ln).encode("utf-8"))
            return total

        def _extra_notes(first_idx: int, m: int) -> tuple[str, str]:
            end_idx = first_idx + m
            short_nums = [candidates[i][0] for i in range(first_idx, end_idx) if candidates[i][2]]
            short_note = (
                f"[Lines {', '.join(str(n) for n in short_nums)} were shortened to 4,000 characters.]"
                if short_nums
                else ""
            )
            combined = "\n".join(x for x in (char_note, short_note) if x)
            return short_note, combined

        best_m = 0
        if prefer_tail:
            # Keep newest lines ending at EOF; earlier lines drop from the head.
            for m in range(len(candidates), 0, -1):
                first_idx = len(candidates) - m
                _, extra_note = _extra_notes(first_idx, m)
                if _candidate_total(first_idx, m, False, extra_note) <= budget:
                    best_m = m
                    break
        else:
            # Normal forward window: largest contiguous prefix that fits.
            for m in range(1, len(candidates) + 1):
                has_after = (more_lines_after or (m < len(candidates))) and not char_window_hid_content
                _, extra_note = _extra_notes(0, m)
                if _candidate_total(0, m, has_after, extra_note) <= budget:
                    best_m = m

        if best_m <= 0:
            # Defensive fallback (single 4,000-char line + header/footer always fits).
            best_m = 1 if candidates else 0

        first_idx = (len(candidates) - best_m) if (prefer_tail and best_m > 0) else 0
        selected = candidates[first_idx : first_idx + best_m]
        start_ln = selected[0][0] if selected else 1
        end_ln = selected[-1][0] if selected else 0
        if prefer_tail:
            has_after = False
        else:
            has_after = bool(
                selected
                and not char_window_hid_content
                and (more_lines_after or (first_idx + best_m < len(candidates)))
            )

        def _assemble(sel: list[tuple[int, str, bool, int]], after: bool) -> str:
            s_ln = sel[0][0] if sel else start_ln
            e_ln = sel[-1][0] if sel else end_ln
            p: list[str] = [_header(s_ln, e_ln, len(sel))]
            p.extend(
                f"{ln}: {text}" if show_line_numbers else text
                for ln, text, _, _ in sel
            )
            if char_note:
                p.append(char_note)
            if sel:
                short_nums = [ln for ln, _, was, _ in sel if was]
                if short_nums:
                    p.append(
                        f"[Lines {', '.join(str(n) for n in short_nums)} "
                        "were shortened to 4,000 characters.]"
                    )
            text_out = "\n".join(p)
            if after and sel:
                text_out += _footer_for(e_ln)
            return text_out

        out = _assemble(selected, has_after)
        # Final strict byte safety guard (never exceed self._max_bytes).
        while len(out.encode("utf-8")) > budget and len(selected) > 1:
            selected = selected[:-1] if not prefer_tail else selected[1:]
            out = _assemble(selected, has_after)

        return (
            _self_bounded_tool_ok(out, "Read file"),
            [e[1] for e in selected],
            selected[0][0] if selected else start_ln,
        )

    async def _auto_decode_text(
        self, p: KaosPath, header: bytes, *, force_text: bool = False
    ) -> tuple[str | None, str]:
        """Return ``(decoded_text, note)`` for non-UTF-8 text, else ``(None, "")``.

        Plain UTF-8 files (no BOM, no NUL bytes, valid UTF-8 sample) take the
        fast path ``(None, "")`` so they keep streaming ``read_lines`` with zero
        extra I/O and zero message/output changes.
        """
        if (
            not force_text
            and not header.startswith(codecs.BOM_UTF8)
            and b"\x00" not in header
        ):
            try:
                header.decode("utf-8")
                return None, ""
            except UnicodeDecodeError:
                # A multi-byte UTF-8 character may be cut off at byte 512.
                for trim in (1, 2, 3):
                    try:
                        header[:-trim].decode("utf-8")
                        return None, ""
                    except UnicodeDecodeError:
                        continue
        try:
            stat = await p.stat()
            if stat.st_size > 32 * 1024 * 1024 and not force_text:
                # Very large non-UTF-8 files: decode via streaming read_lines
                # is not needed; fall back to legacy streaming to bound memory.
                return None, ""
            raw = await p.read_bytes()
            info = detect_file_encoding_info(raw)
            if force_text and not info.lossy:
                note = (
                    f" (encoding: {info.encoding}{' with BOM' if info.has_bom else ''})"
                    if info.encoding != "utf-8"
                    else ""
                )
                return info.text, note
            if info.lossy:
                if b"\x00" in raw[:8192] and not force_text:
                    return None, ""
                return info.text, " (decoded with UTF-8 replacement; non-UTF-8 bytes present)"
            if info.encoding != "utf-8" or info.has_bom:
                note = (
                    f" (encoding: {info.encoding}{' with BOM' if info.has_bom else ''})"
                    if info.encoding != "utf-8"
                    else ""
                )
                return info.text, note
        except Exception:
            return None, ""
        return None, ""

    async def _read_as_text(
        self,
        p: KaosPath,
        display_path: str,
        line_offset: int,
        n_lines: int,
        char_offset: int,
        max_char: int | None,
        show_line_numbers: bool,
        raw_path: str,
        *,
        decoded_text: str | None = None,
        note: str = "",
    ) -> ToolReturnValue:
        """Read an otherwise-unknown file as plain text."""
        try:
            result, window_lines, window_start = await self._read_window(
                    p,
                    display_path,
                    line_offset,
                    n_lines,
                    show_line_numbers=show_line_numbers,
                    char_offset=char_offset,
                    max_char=max_char,
                    decoded_text=decoded_text,
                    note=note,
            )
            result = await self._apply_conflict_footer(
                result,
                display_path,
                str(p),
                window_lines,
                window_start,
            )
            self._session.file_mtime.clean_file(raw_path)
            return result
        except Exception as e:
            logger.warning("read failed: {path}: {error}", path=raw_path, error=e)
            return ToolError(
                message=f"Failed to read {display_path}. Error: {e}",
                brief="Failed to read file",
            )

    async def _read_window(
        self,
        p: KaosPath,
        display_path: str,
        line_offset: int,
        n_lines: int,
        *,  # keyword-only
        show_line_numbers: bool = True,
        char_offset: int = 0,
        max_char: int | None = None,
        decoded_text: str | None = None,
        note: str = "",
    ) -> tuple[ToolOk, list[str], int]:
        """Read a line window (negative ``line_offset`` reads from the tail)."""
        if decoded_text is not None:
            lines: AsyncIterable[str] = _aiter_stringio_lines(decoded_text)
        else:
            lines = p.read_lines(errors="replace")
        return await self._render_lines(
            lines,
            display_path,
            line_offset,
            n_lines,
            show_line_numbers=show_line_numbers,
            note=note,
            char_offset=char_offset,
            max_char=max_char,
        )
