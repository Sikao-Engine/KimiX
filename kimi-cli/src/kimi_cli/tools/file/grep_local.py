"""
The local version of the Grep tool using ripgrep.
Be cautious that `KaosPath` is not used in this implementation.

Search targets are NOT restricted to the workspace: grep is read-only, so any
readable path (absolute, or a relative path that resolves outside the work
directory) is searched as given instead of failing with
``Path outside workspace``.

The native (``kimix_native`` / ``runtime_py``) grep kernel is intentionally
NOT used here: this tool always spawns the ripgrep binary (optionally wrapped
by rtk for output dedup).  The pure-Python ``backup_grep`` path is the only
fallback, and it is reached only when ripgrep cannot be resolved (or when the
session has a dirty VFS).
"""

import asyncio
import concurrent.futures
import contextlib
import fnmatch
import heapq
import os
import platform
import shlex
import tempfile
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, override

import regex as re
from pydantic import AliasChoices, BaseModel, Field, field_validator
from pydantic.json_schema import SkipJsonSchema

from kimi_cli._ripgrep_common import (
    RG_VERSION,
    _detect_rg_target,
    _extract_rg_archive,
    _rg_archive_name,
    _rg_binary_name,
    _rg_download_url,
)
from kimi_cli._rtk_common import _rtk_binary_name
from kimi_cli.install import _RTK_DOWNLOAD_LOCK, _download_and_install_rtk
from kimi_cli.share import get_share_dir
from kimi_cli.soul.agent import Runtime
from kimi_cli.tools.file.grep_archive import (
    materialize_archive_members,
    parse_archive_path_candidates,
)
from kimi_cli.tools.file.grep_output import should_group
from kimi_cli.tools.file.grep_recorder import record_grep_files
from kimi_cli.tools.file.grep_selectors import (
    GrepPathSpec,
    LineRange,
    expand_path_entries,
    is_line_in_ranges,
    selector_line_ranges,
    split_path_and_sel,
)
from kimi_cli.tools.common import (
    SmartStreamDecoder,
    detect_file_encoding_info,
    looks_like_plausible_text,
)
from kimi_cli.tools.file.output_utils import (
    dedup_lines,
    parse_rtk_rg_output,
)
from kimi_cli.tools.result_dedup_cache import (
    DedupEntry,
    canonical_path_str,
    compute_file_fingerprint,
    compute_text_xxh64,
    dedup_enabled,
    format_dedup_pointer,
    get_active_context_info,
    get_result_dedup_cache,
    make_runtime_scope,
    record_dedup_saved_tokens,
)
from kimi_cli.utils.logging import logger
from kimi_cli.utils.path import (
    local_path_for_cwd,
    normalize_user_path,
)
from kimi_cli.tools.file.utils import workspace_rel_path
from kimi_cli.utils.retrieval_ignore import (
    evaluate_outside_workspace_read,
    get_outside_workspace_policy,
    glob_exclude_patterns,
    ignore_reason,
)
from kimi_cli.utils.sensitive import is_sensitive_file, sensitive_file_warning
from kimi_cli.utils.subprocess_cleanup import close_pipe_transports
from kimi_cli.vfs import VFS
from kosong.tooling import (
    FIELD_ALIASES_FILE,
    FIELD_ALIASES_GENERAL,
    FIELD_ALIASES_WEB,
    CallableTool2,
    ToolError,
    ToolOk,
    ToolReturnValue,
    alias_note,
)

# Output mode map — only canonical values accepted
_OUTPUT_MODE_MAP: dict[str, Literal["files_with_matches", "count_matches", "content"]] = {
    "files_with_matches": "files_with_matches",
    "count_matches": "count_matches",
    "content": "content",
}

# Matches a regex ``\n`` escape (odd number of backslashes before ``n``).
# Even backslashes, e.g. ``\\n``, mean a literal backslash+n search.
_REGEX_NEWLINE_ESCAPE_RE = re.compile(r"(?<!\\)(?:\\\\)*\\n")


def _pattern_has_regex_newline(pattern: str) -> bool:
    """Return True when a search regex tries to match a newline.

    The tool normally runs in line-oriented mode, so newline regexes cannot
    match across lines.  Detect both a literal newline already decoded into
    the pattern and a regex ``\n`` escape (odd number of backslashes before
    ``n``).  Even backslashes, e.g. ``\\n``, mean a literal backslash+n
    search and should stay line-oriented.
    """
    return "\n" in pattern or bool(_REGEX_NEWLINE_ESCAPE_RE.search(pattern))


def _multiline_pattern(pattern: str) -> str:
    """Rewrite newline constructs in *pattern* so they also match CRLF.

    ripgrep's ``--multiline`` mode matches raw file bytes, so on CRLF files
    (the Windows default) a multi-line pattern written with ``\n`` silently
    finds nothing.  Rewriting newlines to ``\\r?\\n`` (optional carriage
    return) makes the same pattern match both LF and CRLF files.  Only
    called when multiline mode is active.
    """
    if "\n" not in pattern and not _REGEX_NEWLINE_ESCAPE_RE.search(pattern):
        return pattern
    # Normalize explicit CRLF in the pattern, then rewrite real newlines and
    # regex ``\n`` escapes to ``\r?\n``.  Lambdas keep the replacement text
    # literal (re.sub would otherwise interpret ``\r``/``\n`` escapes).
    p = pattern.replace("\r\n", "\n")
    p = _REGEX_NEWLINE_ESCAPE_RE.sub(lambda _m: r"\r?\n", p)
    return p.replace("\n", r"\r?\n")


def _rtk_wrapper_enabled(config_json: dict[str, Any] | None = None) -> bool:
    """Whether rtk may wrap rg for grep. Default False (rtk folds 25 lines/file)."""
    env = os.environ.get("KIMI_GREP_RTK", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    cfg = config_json if isinstance(config_json, dict) else {}
    grep_cfg = cfg.get("grep") if isinstance(cfg.get("grep"), dict) else {}
    return bool(grep_cfg.get("rtk", False) or cfg.get("grep_rtk", False))


def _self_bounded_grep_ok(output: str, brief: str) -> ToolOk:
    ret = ToolOk(output=output, message="", brief=brief)
    ret.extras = {**(ret.extras or {}), "self_bounded": True}
    return ret


def _rg_error_message(
    stderr_str: str, params: Params, path_label: str, returncode: int | None = None
) -> str:
    """Classify an rg failure (exit code > 1) into a clean error message."""
    raw = (stderr_str or "").strip()
    lower_raw = raw.lower()

    def _first_line(text: str) -> str:
        for ln in text.splitlines():
            s = ln.strip()
            if s:
                if s.startswith("rg: "):
                    s = s[4:]
                return s[:400]
        return f"ripgrep exited with code {returncode}" if returncode is not None else "ripgrep failed"

    if "regex parse error" in lower_raw:
        core = None
        m = re.search(r"^error:\s*(.+)$", raw, re.MULTILINE)
        if m:
            core = m.group(1).strip()
        if not core:
            core = _first_line(raw)
        return f"Invalid regex pattern: {core}"

    if params.include is not None and "glob" in lower_raw and (
        "parsing glob" in lower_raw or "invalid" in lower_raw or "error" in lower_raw
    ):
        reason = None
        mg = re.search(r"error parsing glob.*?:\s*(.+)", raw)
        if mg:
            reason = mg.group(1).strip()
        if not reason:
            reason = _first_line(raw)
        return f"Invalid glob in include {params.include}: {reason}"

    return f"Unable to search {path_label}: {_first_line(raw)}"


class Params(BaseModel):
    model_config = {"populate_by_name": True}

    pattern: str = Field(..., min_length=1, description="Ripgrep regex pattern (non-empty).")
    path: str | list[str] = Field(default=".", description='File/dir to search (str or list). Default ".".')
    grouped: SkipJsonSchema[bool | None] = Field(
        default=None,
    )
    record: SkipJsonSchema[bool] = Field(default=False)
    force_reread: SkipJsonSchema[bool] = Field(
        default=False,
        description=("Bypass grep result dedup cache."),
    )
    include: str | None = Field(
        default=None,
        validation_alias=AliasChoices("include", "glob"),
        description='Filename glob filter, e.g. "*.py" (alias: glob).',
    )
    output_mode: Literal["files_with_matches", "count_matches", "content"] = Field(
        default="content",
        description="'content' (default), 'files_with_matches', or 'count_matches'.",
    )

    @field_validator("output_mode", mode="before")
    @classmethod
    def _validate_output_mode(cls, v: str) -> str:
        normalized = v.strip().lower().replace("-", "_")
        canonical = _OUTPUT_MODE_MAP.get(normalized)
        if canonical is None:
            raise ValueError(
                f"Invalid output_mode '{v}'. Must be 'files_with_matches', "
                "'count_matches', or 'content'."
            )
        return canonical

    before_context: SkipJsonSchema[int | None] = Field(
        default=None,
        alias="-B",
        description="Lines before match."
    )
    after_context: SkipJsonSchema[int | None] = Field(
        default=None,
        alias="-A",
        description="Lines after match."
    )
    context: int | None = Field(
        default=None,
        validation_alias=AliasChoices("context", "-C"),
        description="Lines around match (alias: -C).",
    )
    line_number: SkipJsonSchema[bool] = Field(
        default=True,
        validation_alias=AliasChoices("line_number", "-n"),
    )
    ignore_case: bool = Field(
        default=False,
        validation_alias=AliasChoices("ignore_case", "-i"),
        description="Case-insensitive search (alias: -i). Default false.",
    )
    type: SkipJsonSchema[str | None] = None
    head_limit: int | None = Field(
        default=500,
        ge=0,
        description="Max results (0 = unlimited). Default 500.",
    )
    offset: SkipJsonSchema[int] = Field(
        description="Skip first N results.",
        default=0,
        ge=0,
    )
    multiline: SkipJsonSchema[bool] = Field(
        description="Multiline regex mode.",
        default=False,
    )
    include_ignored: SkipJsonSchema[bool] = Field(
        description="Include ignored files.",
        default=False,
    )
    timeout: SkipJsonSchema[int] = Field(
        description="Timeout seconds.",
        default=60,
        ge=1,
    )
    deduplicate_output: SkipJsonSchema[bool] = Field(
        default=False,
        validation_alias=AliasChoices("deduplicate_output", "token_kill"),  # backward compat
    )
    max_output_lines: SkipJsonSchema[int] = Field(
        default=500,
        alias="fold",
        ge=0,
        description=(
            "Max output lines (0 = unlimited)."
        ),
    )


RG_MAX_BUFFER = 20_000_000  # 20MB stdout/stderr buffer limit
RG_KILL_GRACE = 5  # seconds: SIGTERM -> SIGKILL
MAX_BYTES = 50 * 1024  # single hard budget: 50 KiB (51,200 bytes)
MAX_GREP_LINE_CHARS = 2000  # per-line display cap so giant minified lines never blow up
_G1_FOOTER_PREFIX = "(Results are truncated: showing first "
_G1_FOOTER_SUFFIX = " results. Consider using a more specific path or pattern.)"
_RG_HEAD_LIMIT_MARGIN = 1000  # extra matches for content-mode --max-count
RG_RANGE_FETCH_CAP = 200_000  # per-file fetch cap when line ranges are used
_RG_DOWNLOAD_LOCK = asyncio.Lock()
_RG_CMD = "rg"
_GREP_MIN_DEDUP_TOKENS = 80
_GREP_PENDING_RECORDS: ContextVar[list[tuple[list[str], str]] | None] = ContextVar(
    "grep_pending_records", default=None
)

# rg content-line grammar with explicit match/context delimiter semantics:
#   match:   "path:LN:text"   context: "path-LN-text"   separator: "--"
_RG_CONTENT_LINE_RE = re.compile(r"^(.*?)([:\-])(\d+)\2(.*)$", re.DOTALL)


def parse_content_line(line: str) -> tuple[str, int, str, bool] | None:
    """Parse one rg content-mode line.

    Returns ``(path, line_no, text, is_match)`` or ``None`` for separators
    (``--``) and anything that does not parse. Match lines use ``:`` as the
    delimiter (``path:LN:text``); context lines use ``-`` (``path-LN-text``).
    """
    if line == "--":
        return None
    m = _RG_CONTENT_LINE_RE.match(line)
    if m is None:
        return None
    path, sep, line_no, text = m.group(1), m.group(2), m.group(3), m.group(4)
    if not path:
        return None
    return path, int(line_no), text, sep == ":"


def _env_with_shared_bin_path(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of environment with the shared ``bin`` directory first on PATH.

    The shared ``bin`` directory contains ``rg`` and ``rtk``.  Prepending it
    (and removing any duplicate entry elsewhere in PATH) guarantees that our
    binaries win over any globally-installed copies (``rg`` / ``rg.exe``).

    Args:
        env: Optional base environment dict. If None, ``os.environ`` is used.

    Returns:
        A new dict with ``PATH`` updated so the shared ``bin`` directory is first.
    """
    bin_dir = str(get_share_dir() / "bin")
    result = os.environ.copy() if env is None else env.copy()

    current_path = result.get("PATH", "")
    path_sep = os.pathsep
    entries = [e for e in current_path.split(path_sep) if e and e != bin_dir]
    result["PATH"] = path_sep.join([bin_dir] + entries)

    return result


def _find_existing_rtk(bin_name: str) -> Path | None:
    """Find rtk binary in the share bin directory only.

    Unlike ``kimi_cli.install._find_existing_rtk`` this intentionally ignores
    the bundled deps directory and the global PATH so that subprocess calls
    never rely on global resolution; the spawned argv always uses the
    absolute path of the binary Kimi manages in ``share/bin``.
    """
    share_bin = get_share_dir() / "bin" / bin_name
    if share_bin.is_file():
        return share_bin

    return None


async def _ensure_rtk_path() -> str:
    bin_name = _rtk_binary_name()
    existing = _find_existing_rtk(bin_name)
    if existing:
        return str(existing)

    async with _RTK_DOWNLOAD_LOCK:
        existing = _find_existing_rtk(bin_name)
        if existing:
            return str(existing)

        downloaded = await _download_and_install_rtk(bin_name)
        return str(downloaded)


def _find_existing_rg(bin_name: str) -> Path | None:
    """Find rg binary in the share bin directory only.

    The global PATH rg is intentionally ignored because it can be broken or
    incompatible; Kimi always uses the binary it manages in ``share/bin``.
    """
    share_bin = get_share_dir() / "bin" / bin_name
    if share_bin.is_file():
        return share_bin

    return None


async def _download_and_install_rg(bin_name: str) -> Path:
    import aiohttp

    from kimi_cli.utils.aiohttp import new_client_session

    target = _detect_rg_target()
    filename = _rg_archive_name(RG_VERSION, target)
    url = _rg_download_url(RG_VERSION, target)
    logger.info("Downloading ripgrep from {url}", url=url)

    share_bin_dir = get_share_dir() / "bin"
    share_bin_dir.mkdir(parents=True, exist_ok=True)
    destination = share_bin_dir / bin_name

    download_timeout = aiohttp.ClientTimeout(total=600, sock_read=60, sock_connect=15)
    async with new_client_session(timeout=download_timeout) as session:
        with tempfile.TemporaryDirectory(prefix="kimi-rg-") as tmpdir:
            archive_path = Path(tmpdir) / filename

            try:
                async with session.get(url) as resp:
                    resp.raise_for_status()
                    with open(archive_path, "wb") as fh:
                        async for chunk in resp.content.iter_chunked(1024 * 64):
                            if chunk:
                                fh.write(chunk)
            except (aiohttp.ClientError, TimeoutError) as exc:
                raise RuntimeError("Failed to download ripgrep binary") from exc

            _extract_rg_archive(archive_path, destination, target, bin_name)

    logger.info("Installed ripgrep to {destination}", destination=destination)
    return destination


async def _ensure_rg_path() -> str:
    bin_name = _rg_binary_name()
    existing = _find_existing_rg(bin_name)
    if existing:
        return str(existing)

    async with _RG_DOWNLOAD_LOCK:
        existing = _find_existing_rg(bin_name)
        if existing:
            return str(existing)

        downloaded = await _download_and_install_rg(bin_name)
        return str(downloaded)


def _build_rg_args(
    rg_cmd: str,
    params: Params,
    *,
    single_threaded: bool = False,
    resolved_path: str | None = None,
    rtk_path: str | None = None,
    max_count_override: int | None = None,
    path_input: str | None = None,
    exclude_globs: list[str] | None = None,
) -> list[str]:
    """Build ripgrep command-line arguments from Params.

    ``rg_cmd`` is the bare executable name (``rg``).  Callers must ensure the
    shared ``bin`` directory is first on ``PATH`` (see
    ``_env_with_shared_bin_path``) so this resolves to the binary Kimi manages
    even if another ``rg`` / ``rg.exe`` exists globally.

    When ``rtk_path`` is set, the returned argv is prefixed with the absolute
    rtk path so rtk wraps rg (``[<abs rtk>, rg, ...]``) and deduplicates its
    output. rtk dispatches on the wrapped executable's stem, matching the
    proven pattern in ``kimi_cli.tools.file.run``.
    """
    args: list[str] = [rg_cmd]

    # Fixed args
    args.append("--no-config")  # avoid user config adding slow options
    if params.output_mode != "content":
        args.extend(["--max-columns", "500"])
    args.append("--hidden")
    if params.include_ignored:
        args.append("--no-ignore")
    for vcs_dir in (".git", ".svn", ".hg", ".bzr", ".jj", ".sl"):
        args.extend(["--glob", f"!{vcs_dir}"])
    # Unified generated-code / ignore policy: generated
    # files, lockfiles, minified bundles, config excludes and native ignored
    # names are excluded unless include_ignored=True.
    if not params.include_ignored and exclude_globs:
        for pattern in exclude_globs:
            args.extend(["--glob", f"!{pattern}"])

    if single_threaded:
        args.extend(["-j", "1"])

    # Search options
    if params.ignore_case:
        args.append("--ignore-case")
    use_multiline = params.multiline or _pattern_has_regex_newline(params.pattern)
    if use_multiline:
        args.extend(["--multiline", "--multiline-dotall"])

    # Content display options (only for content mode)
    if params.output_mode == "content":
        if params.before_context is not None:
            args.extend(["--before-context", str(params.before_context)])
        if params.after_context is not None:
            args.extend(["--after-context", str(params.after_context)])
        if params.context is not None:
            args.extend(["--context", str(params.context)])
        # Line numbers are always shown (canonical contract); line_number is hidden.
        args.append("--line-number")
        # Stop ripgrep early once we have enough matches for the requested
        # page. A generous margin is included so that sensitive-file
        # filtering still leaves enough results in the common case.
        # NB: when rtk wraps rg (content mode, deduplicate_output=True) it
        # caps per-file output at 25 lines anyway, so this margin is
        # pointless there — kept as-is for the plain-rg path (harmless).
        if max_count_override:
            # Ranged selectors widen the fetch budget so in-range hits are
            # not starved by out-of-range matches preceding them.
            args.extend(["--max-count", str(max_count_override)])
        elif params.head_limit:
            max_count = (params.offset or 0) + params.head_limit + _RG_HEAD_LIMIT_MARGIN
            args.extend(["--max-count", str(max_count)])

    # File filtering options
    if params.include:
        args.extend(["--glob", params.include])
    if params.type:
        args.extend(["--type", params.type])

    # Output mode
    if params.output_mode == "files_with_matches":
        args.append("--files-with-matches")
    elif params.output_mode == "count_matches":
        args.append("--count-matches")

    # Separate pattern from flags to avoid ambiguity (e.g. pattern starting with -)
    args.append("--")
    args.append(_multiline_pattern(params.pattern) if use_multiline else params.pattern)
    # Use the resolved path when available so ripgrep's output matches the
    # search_base used for prefix stripping (fixes Windows short/long path
    # mismatches with tempfile directories).
    if resolved_path:
        args.append(resolved_path)
    else:
        fallback = path_input if path_input is not None else (
            params.path if isinstance(params.path, str) else (
                params.path[0] if params.path else "."
            )
        )
        args.append(os.path.expanduser(normalize_user_path(fallback)))

    if rtk_path is not None:
        args = [rtk_path, *args]

    return args


def _format_cmd(
    params: Params,
    *,
    rg_cmd: str = _RG_CMD,
    rtk_path: str | None = None,
    path_input: str | None = None,
) -> str:
    """Format the equivalent ripgrep command string for display."""
    args = _build_rg_args(rg_cmd, params, rtk_path=rtk_path, path_input=path_input)
    if rtk_path is not None and args and args[0] == rtk_path:
        args[0] = "rtk"
    return shlex.join(args)


async def _read_stream(
    stream: asyncio.StreamReader,
    buffer: bytearray,
    limit: int,
    truncated_flag: list[bool] | None = None,
) -> bool:
    """Incrementally read from stream into buffer, up to limit bytes.

    After hitting the limit, continues draining the pipe (discarding data)
    so the child process doesn't block on a full pipe buffer.

    Returns True if output was truncated (exceeded limit).
    """
    truncated = False
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        if len(buffer) < limit:
            needed = limit - len(buffer)
            buffer.extend(chunk[:needed])
            if len(chunk) > needed:
                truncated = True
                if truncated_flag is not None:
                    truncated_flag[0] = True
        else:
            truncated = True
            if truncated_flag is not None:
                truncated_flag[0] = True
    return truncated


async def _kill_process(process: asyncio.subprocess.Process) -> None:
    """Two-phase kill: SIGTERM -> grace period -> SIGKILL."""
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=RG_KILL_GRACE)
    except TimeoutError:
        process.kill()
        await process.wait()
    close_pipe_transports(process)


def _is_eagain(stderr: str) -> bool:
    return "os error 11" in stderr or "Resource temporarily unavailable" in stderr


# Windows reserved DOS device names (case-insensitive, with or without extension).
_WINDOWS_RESERVED_NAMES = {"con", "prn", "aux", "nul"} | {
    f"com{i}" for i in range(1, 10)
} | {
    f"lpt{i}" for i in range(1, 10)
}


def _is_windows_reserved_name(path: str) -> bool:
    """Check if any path component is a Windows reserved DOS device name."""
    if platform.system() != "Windows":
        return False
    normalized = os.path.normpath(path)
    for part in normalized.split(os.sep):
        if not part:
            continue
        stem = part.split(".")[0].lower()
        if stem in _WINDOWS_RESERVED_NAMES:
            return True
    return False


_RG_LINE_RE = re.compile(r"^(.*?)([:\-])(\d+)\2")


@lru_cache(maxsize=1024)
def _is_sensitive_cached(path: str) -> bool:
    """Cached wrapper for is_sensitive_file to avoid redundant checks."""
    return is_sensitive_file(path)


def _join_with_byte_limit(lines: list[str], max_bytes: int = MAX_BYTES) -> tuple[str, bool]:
    """Join lines with newlines, stopping when byte limit is reached.

    Returns (output, was_truncated).
    """
    result_lines: list[str] = []
    n_bytes = 0
    for line in lines:
        line_bytes = len(line.encode("utf-8"))
        separator_bytes = 1 if result_lines else 0
        result_lines.append(line)
        n_bytes += separator_bytes + line_bytes
        if n_bytes >= max_bytes:
            return "\n".join(result_lines), True
    return "\n".join(result_lines), False


def _strip_path_prefix(lines: list[str], search_base: str) -> list[str]:
    """Strip search_base prefix from each line to produce relative paths."""
    # Normalize to forward slashes so Windows paths from ripgrep (which may
    # preserve the drive-letter slash from the input path while using
    # backslashes elsewhere) still match search_base from os.path.abspath.
    prefix = search_base.replace("\\", "/").rstrip("/")
    prefix_slash = prefix + "/"
    result: list[str] = []
    for line in lines:
        if line.replace("\\", "/").startswith(prefix_slash):
            result.append(line[len(prefix_slash):])
        else:
            result.append(line)
    return result


def _rtk_fold_note(
    meta: dict[str, Any], *, original_path: str | None = None
) -> str | None:
    """Build a human-readable summary of rtk's fold markers.

    rtk folds long content-mode output and records what it hid in protocol
    lines; this turns that metadata into a message fragment the model can
    act on (e.g. ``tail -n +26 <log>`` to page through the full output).

    When ``original_path`` is provided, it is surfaced as a fallback the model
    can read to see the full, unfiltered rtk output.

    Returns ``None`` when no fold markers were present.
    """
    parts: list[str] = []
    for entry in meta.get("folded_files") or []:
        parts.append(f"{entry['count']} more lines in {entry['path']}")
    skipped = meta.get("skipped_files")
    if skipped:
        parts.append(f"{skipped} more files")
    if not parts:
        return None

    note = "rtk folded output: " + "; ".join(parts) + "."
    log: str | None = None
    folded = meta.get("folded_files") or []
    if folded and folded[-1].get("log"):
        last = folded[-1]
        log = last["log"]
        if last.get("start_line") is not None:
            log = f"tail -n +{last['start_line']} {last['log']}"
    elif meta.get("skipped_log"):
        log = meta["skipped_log"]
    if log:
        note += f" Full log: {log}"
        if original_path:
            # Backtick-quote the path: the result message is sentence-terminated
            # (".") by ToolResultBuilder, and on POSIX a bare trailing "." would
            # read as part of the filename.
            note += f" Original output: `{original_path.replace(chr(92), '/')}`"
        return note


# Minimal type-to-extension mapping for common file types.
_TYPE_MAP: dict[str, list[str]] = {
    "py": [".py"],
    "js": [".js", ".jsx", ".mjs", ".cjs"],
    "ts": [".ts", ".tsx", ".mts", ".cts"],
    "rs": [".rs"],
    "go": [".go"],
    "java": [".java"],
    "cpp": [".cpp", ".cc", ".cxx", ".hpp", ".h", ".hh", ".hxx"],
    "c": [".c", ".h"],
    "md": [".md", ".markdown"],
    "json": [".json"],
    "yaml": [".yaml", ".yml"],
    "xml": [".xml"],
    "html": [".html", ".htm", ".xhtml"],
    "css": [".css", ".scss", ".sass", ".less"],
    "sh": [".sh", ".bash", ".zsh", ".fish"],
    "sql": [".sql"],
    "lua": [".lua"],
    "vim": [".vim"],
    "docker": ["Dockerfile"],
    "make": ["Makefile", ".mk"],
    "ruby": [".rb"],
    "php": [".php"],
    "cs": [".cs"],
}

# Directories skipped unconditionally (VCS) or when include_ignored=False.
_VCS_DIRS = {".git", ".svn", ".hg", ".bzr", ".jj", ".sl"}

_IGNORED_DIRS = {
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    ".tox",
    ".pytest_cache",
    ".mypy_cache",
    ".egg-info",
    ".idea",
    ".vscode",
    "target",
    "out",
    ".next",
    ".nuxt",
}

_MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB


def _is_binary(data: bytes) -> bool:
    return b"\x00" in data


def _should_skip_dir(dirname: str, include_ignored: bool) -> bool:
    if dirname in _VCS_DIRS:
        return True
    return not include_ignored and dirname in _IGNORED_DIRS


def _matches_type(file_path: Path, type_name: str | None) -> bool:
    if type_name is None:
        return True
    extensions = _TYPE_MAP.get(type_name)
    if extensions is None:
        return False
    name = file_path.name
    return any(name.endswith(ext) for ext in extensions)


def _matches_glob(file_path: Path, pattern: str | None) -> bool:
    if pattern is None:
        return True
    return fnmatch.fnmatch(file_path.name, pattern)


def _safe_getmtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except (OSError, ValueError):
        return 0.0


async def _safe_getmtime_async(path: str) -> float:
    try:
        return await asyncio.to_thread(os.path.getmtime, path)
    except (OSError, ValueError):
        return 0.0


@lru_cache(maxsize=128)
def _compile_regex_cached(pattern: str, flags: int) -> re.Pattern[str]:
    return re.compile(pattern, flags)


def _read_file_text(file_path: Path, vfs: VFS | None = None) -> str | None:
    """Read a file in a single pass: binary read, text-aware binary check, decode.

    BOM UTF-16/UTF-32 and BOM-less UTF-16 files contain NUL bytes on disk but
    are text; genuine binary files are still skipped.  Non-UTF-8 encodings
    (GBK/local ANSI, BOM UTF-8) are decoded cleanly via ``detect_file_encoding_info``.
    """
    if vfs is not None:
        with contextlib.suppress(ValueError):
            file_path = vfs.translate_path(file_path)
    try:
        with open(file_path, "rb") as f:
            data = f.read()
        if not data:
            return ""
        info = detect_file_encoding_info(data)
        is_utf16_or_utf32 = info.encoding in (
            "utf-16-le",
            "utf-16-be",
            "utf-32-le",
            "utf-32-be",
        )
        if not is_utf16_or_utf32 and _is_binary(data):
            return None
        if info.lossy and not looks_like_plausible_text(info.text):
            return None
        return info.text
    except (OSError, UnicodeDecodeError):
        return None


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged: list[list[int]] = [list(sorted_intervals[0])]
    for start, end in sorted_intervals[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(m[0], m[1]) for m in merged]


@dataclass
class _GrepCtx:
    """Per-call selector/archive context threaded through post-processing."""

    prefix_base: str
    prefix_base_is_file: bool
    grouped: bool
    ranges: dict[str, list[LineRange]] = field(default_factory=dict)
    display_map: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


_BARE_CONTENT_RE = re.compile(r"^(\d+)([:\-])")


def _reattach_single_file_prefix(lines: list[str], prefix: str) -> list[str]:
    """Re-attach the file path when rg searches a single file.

    Bare rg omits the path prefix for single-file targets (``2:text`` instead
    of ``path:2:text``); the line-stream pipeline needs full ``path:LN:text``
    lines for range filtering, grouping, and the recorder.
    """
    if not prefix:
        return lines
    out: list[str] = []
    for line in lines:
        m = _BARE_CONTENT_RE.match(line)
        if m is not None:
            sep = m.group(2)
            out.append(f"{prefix}{sep}{line}")
        else:
            out.append(line)
    return out


def _plain_ctx(search_path: Path) -> _GrepCtx:
    """Context for legacy (selector-free) searches: byte-identical pipeline."""
    return _GrepCtx(
        prefix_base=str(search_path),
        prefix_base_is_file=search_path.is_file(),
        grouped=False,
    )


def _glob_chars(s: str) -> bool:
    return any(ch in s for ch in "*?[")


async def _resolve_selector_specs(
    entries: list[str],
    work_dir,
    scratch_dir: Path | None,
) -> tuple[_GrepCtx | None, list[str], list[GrepPathSpec], ToolError | None]:
    """Resolve path entries (possibly with selectors/archives) to search targets.

    Returns ``(ctx, resolved_paths, specs, error)``; ``ctx`` is None on error.
    ``resolved_paths[i]`` corresponds to ``specs[i]`` (scratch path for
    materialized archive members, absolute resolved path otherwise).

    Paths outside the workspace are allowed: grep is read-only, so a search
    target is never rejected for living outside the work directory (matching
    like the other read-only tools).
    """
    cwd = local_path_for_cwd(work_dir)
    specs: list[GrepPathSpec] = []
    for entry in entries:
        path_part, sel = split_path_and_sel(entry)
        try:
            ranges = selector_line_ranges(sel)
        except ValueError as exc:
            return None, [], [], ToolError(
                message=f"Invalid line-range selector `{entry}`: {exc}",
                brief="Invalid selector",
            )
        has_ranges = ranges is not None
        has_archive = bool(parse_archive_path_candidates(path_part))
        if has_ranges or has_archive:
            if _glob_chars(path_part):
                return None, [], [], ToolError(
                    message=(
                        "Line-range selector/archive member requires a single "
                        f"file, not a glob: `{entry}`."
                    ),
                    brief="Selector requires a file",
                )
            if not has_archive:
                probe = Path(
                    cwd / Path(normalize_user_path(path_part)).expanduser()
                )
                if probe.is_dir():
                    return None, [], [], ToolError(
                        message=(
                            "Line-range selector requires a single file, not a "
                            f"directory: `{entry}`."
                        ),
                        brief="Selector requires a file",
                    )
        specs.append(GrepPathSpec(original=entry, clean=path_part, ranges=ranges))

    notes: list[str] = []
    display_map: dict[str, str] = {}
    if any(parse_archive_path_candidates(s.clean) for s in specs):
        if scratch_dir is None:
            return None, [], [], ToolError(
                message="Internal error: archive search without scratch dir.",
                brief="Archive search error",
            )
        specs, display_map, unreadable = await materialize_archive_members(
            specs, cwd, scratch_dir
        )
        notes.extend(unreadable)
        if not specs:
            entries_str = ", ".join(f"`{e}`" for e in entries)
            detail = "; ".join(unreadable) if unreadable else "no readable members"
            return None, [], [], ToolError(
                message=(
                    f"Cannot search archive member(s): {entries_str} \u2014 read the "
                    f"member with `read <archive>:<member>`. Details: {detail}"
                ),
                brief="Unreadable archive members",
            )

    resolved: list[str] = []
    for spec in specs:
        raw = spec.clean
        if raw in display_map:  # already a scratch path
            resolved.append(raw)
            continue
        p = (cwd / Path(normalize_user_path(raw)).expanduser()).resolve()
        resolved.append(str(p))
    ctx = _GrepCtx(
        prefix_base=str(cwd),
        prefix_base_is_file=False,
        grouped=False,
        display_map=display_map,
        notes=notes,
    )
    return ctx, resolved, specs, None


def _strip_key_for(path_arg: str, prefix_base: str) -> str:
    """Exactly mirror ``_strip_path_prefix`` for one path → display key."""
    norm = path_arg.replace("\\", "/")
    pb = prefix_base.replace("\\", "/").rstrip("/")
    if pb and norm.startswith(pb + "/"):
        return norm[len(pb) + 1 :]
    return norm


def _build_ranges_map(
    ctx: _GrepCtx,
    resolved: list[str],
    specs: list[GrepPathSpec],
    *,
    absolute_keys: bool,
) -> None:
    """Populate ``ctx.ranges`` keyed to how paths appear in the output stream.

    ``absolute_keys=False`` keys on the post-strip display path (the
    ripgrep pipeline); ``absolute_keys=True`` keys on the absolute path
    (backup pipeline, before prefix stripping). Archive scratch entries are
    keyed on their ``archive:member`` display form in both cases.
    """
    for spec, path_arg in zip(specs, resolved, strict=True):
        if not spec.ranges:
            continue
        if path_arg in ctx.display_map:
            ctx.ranges[ctx.display_map[path_arg]] = list(spec.ranges)
        elif absolute_keys:
            ctx.ranges[path_arg] = list(spec.ranges)
        else:
            ctx.ranges[_strip_key_for(path_arg, ctx.prefix_base)] = list(spec.ranges)


def _remap_display(lines: list[str], display_map: dict[str, str]) -> list[str]:
    """Rewrite scratch-path prefixes to their original archive:member form."""
    if not display_map:
        return lines
    pairs = [
        (scratch.replace("\\", "/"), display)
        for scratch, display in display_map.items()
    ]
    out: list[str] = []
    for line in lines:
        norm = line.replace("\\", "/")
        for scratch_fwd, display in pairs:
            if norm.startswith(scratch_fwd):
                out.append(display + norm[len(scratch_fwd):])
                break
        else:
            out.append(line)
    return out


def _normalize_slashes_content(lines: list[str], output_mode: str) -> list[str]:
    """Normalize backslashes to forward slashes in the path prefix of rich
    output lines so range keys / display keys match on Windows."""
    if os.sep != "\\":
        return lines
    out: list[str] = []
    for line in lines:
        parsed = parse_content_line(line)
        if parsed is not None:
            path, line_no, text, is_match = parsed
            sep = ":" if is_match else "-"
            out.append(f"{path.replace(chr(92), '/')}{sep}{line_no}{sep}{text}")
        elif output_mode != "content":
            out.append(line.replace("\\", "/"))
        else:
            out.append(line)
    return out


def _range_filter_lines(
    lines: list[str], ranges_map: dict[str, list[LineRange]]
) -> list[str]:
    """Drop content matches/context outside the per-file ranges; prune orphan `--`."""
    if not ranges_map:
        return lines
    kept: list[str] = []
    for line in lines:
        parsed = parse_content_line(line)
        if parsed is None:
            kept.append(line)
            continue
        path, line_no, _text, _is_match = parsed
        spec_ranges = ranges_map.get(path)
        if spec_ranges is not None and not is_line_in_ranges(line_no, spec_ranges):
            continue
        kept.append(line)
    swept: list[str] = []
    for line in kept:
        if line == "--" and (not swept or swept[-1] == "--"):
            continue
        swept.append(line)
    while swept and swept[-1] == "--":
        swept.pop()
    return swept


def _collect_record_files(lines: list[str], output_mode: str) -> list[str]:
    """Distinct file paths (in stream order) from a post-strip output stream."""
    seen: dict[str, None] = {}
    if output_mode == "content":
        for line in lines:
            parsed = parse_content_line(line)
            if parsed is not None:
                seen[parsed[0]] = None
    else:
        for line in lines:
            idx = line.rfind(":") if output_mode == "count_matches" else -1
            seen[line[:idx] if idx > 0 else line] = None
    return list(seen)


def _text_in_ranges(text: str, ranges: list[LineRange]) -> str:
    """Extract the text of the in-range lines only (backup range windows)."""
    lines = text.split("\n")
    kept = [ln for i, ln in enumerate(lines, 1) if is_line_in_ranges(i, ranges)]
    return "\n".join(kept)


def _entries_are_rich(entries: list[str]) -> bool:
    """True when any entry needs the rich pipeline (selector/archive/multi)."""
    if len(entries) != 1:
        return True
    path_part, sel = split_path_and_sel(entries[0])
    if sel is not None:
        return True
    return bool(parse_archive_path_candidates(path_part))


class Grep(CallableTool2[Params]):
    name: str = "grep"
    description: str = (
        "Search file contents with a ripgrep regular expression. By default returns "
        "matching lines with line numbers grouped by file; 'No matches found' is a "
        "normal empty result, not an error. Narrow with path or include (a filename "
        "glob like '*.py'). Escape metacharacters for literal text; patterns containing "
        "\\n match across lines (CRLF included)."
    )
    params: type[Params] = Params
    field_aliases = {
        **FIELD_ALIASES_GENERAL,
        **FIELD_ALIASES_FILE,
        **FIELD_ALIASES_WEB,
        "paths": "path",
        "glob": "include",
        "filter": "include",
        "file_pattern": "include",
        "-B": "before_context",
        "-A": "after_context",
        "-C": "context",
        "-n": "line_number",
        "-i": "ignore_case",
    }

    def __init__(self, runtime: Runtime, vfs: VFS | None = None) -> None:
        super().__init__(self.name, self.description, self.params)
        self._runtime = runtime
        self._work_dir = runtime.builtin_args.KIMI_WORK_DIR
        # NOTE: ``runtime.additional_dirs`` is only consulted by the
        # outside-workspace policy helper below.
        self._additional_dirs = runtime.additional_dirs
        self._session = getattr(runtime, "session", None)
        self._vfs = vfs

        bin_name = _rg_binary_name()
        existing = _find_existing_rg(bin_name)
        self._rg_path: str | None = str(existing) if existing else None
        self._rg_path_task: asyncio.Task[str] | None = None
        if self._rg_path is None:
            with contextlib.suppress(RuntimeError):
                self._rg_path_task = asyncio.create_task(_ensure_rg_path())

        # rtk is opt-in only (it silently folds per-file output to 25 lines).
        self._rtk_path: str | None = None
        self._rtk_path_task: asyncio.Task[str] | None = None
        if self._rtk_enabled():
            existing_rtk = _find_existing_rtk(_rtk_binary_name())
            self._rtk_path = str(existing_rtk) if existing_rtk else None

    def _rtk_enabled(self) -> bool:
        try:
            return _rtk_wrapper_enabled(self._config_json())
        except Exception:
            return _rtk_wrapper_enabled(None)

    async def _resolve_rtk_path(self) -> str | None:
        """Resolve the absolute rtk binary path when explicitly opted in.

        rtk is never resolved or downloaded by default; only an explicit env
        (``KIMI_GREP_RTK=1``) or config opt-in (``grep.rtk: true``) enables it.
        """
        if not self._rtk_enabled():
            return None
        if self._rtk_path is not None:
            return self._rtk_path
        if self._rtk_path_task is None:
            existing = _find_existing_rtk(_rtk_binary_name())
            if existing is not None:
                self._rtk_path = str(existing)
                return self._rtk_path
            try:
                self._rtk_path_task = asyncio.create_task(_ensure_rtk_path())
            except RuntimeError:
                return None
        try:
            rtk_path = await self._rtk_path_task
        except Exception as e:
            logger.warning(
                "Failed to ensure rtk binary, falling back to plain rg: {error}", error=e
            )
            return None
        self._rtk_path = rtk_path
        return rtk_path

    def _config_json(self) -> dict[str, Any]:
        if self._session is None:
            return {}
        try:
            raw = self._session.custom_config.get("config_json")
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _exclude_globs(self, params: Params) -> list[str]:
        if params.include_ignored:
            return []
        try:
            return glob_exclude_patterns(self._work_dir, self._config_json())
        except Exception:
            return []

    def _outside_entry(self, entry: str, policy: str) -> str | None:
        """Return 'warn'/'block' when *entry* is an outside path."""
        if policy == "allow":
            return None
        path_part, _sel = split_path_and_sel(entry)
        try:
            resolved = (
                local_path_for_cwd(self._work_dir)
                / Path(normalize_user_path(path_part)).expanduser()
            ).resolve()
        except Exception:
            return None
        return evaluate_outside_workspace_read(
            resolved, self._work_dir, self._additional_dirs, policy
        )

    @staticmethod
    def _request_params_key(params: Params) -> tuple[Any, ...]:
        """Return the path-independent normalized request tuple for dedup keys."""
        return (
            params.pattern,
            params.include,
            params.type,
            params.output_mode,
            params.before_context,
            params.after_context,
            params.context,
            params.line_number,
            params.ignore_case,
            params.head_limit,
            params.offset,
            params.multiline,
            params.include_ignored,
            params.grouped,
            params.deduplicate_output,
            params.max_output_lines,
        )

    def _canonical_request_paths(self, params: Params) -> tuple[str, ...]:
        entries = expand_path_entries(params.path) or ["."]
        cwd = local_path_for_cwd(self._work_dir)
        out: list[str] = []
        for entry in entries:
            path_part, sel = split_path_and_sel(entry)
            try:
                resolved = (
                    cwd / Path(normalize_user_path(path_part)).expanduser()
                ).resolve()
                canon = canonical_path_str(resolved)
            except Exception:
                canon = str(path_part)
            if sel:
                canon = f"{canon}:{sel}"
            out.append(canon)
        return tuple(out)

    async def _single_file_fingerprint(
        self, params: Params
    ) -> tuple[str, tuple[int, int, str]] | None:
        """Stage-2 eligibility: one plain existing regular file, fingerprinted."""
        entries = expand_path_entries(params.path) or ["."]
        if len(entries) != 1 or _entries_are_rich(entries):
            return None
        path_part, sel = split_path_and_sel(entries[0])
        if sel is not None or parse_archive_path_candidates(path_part):
            return None
        if self._vfs is not None:
            try:
                if self._vfs.virtual_root.exists() and any(
                    p.is_file() for p in self._vfs.virtual_root.rglob("*")
                ):
                    return None
            except Exception:
                return None
        try:
            search_path = (
                local_path_for_cwd(self._work_dir)
                / Path(normalize_user_path(path_part)).expanduser()
            ).resolve()
            if not search_path.is_file() or is_sensitive_file(str(search_path)):
                return None
        except Exception:
            return None
        fp = await asyncio.to_thread(compute_file_fingerprint, search_path)
        if fp is None:
            return None
        return canonical_path_str(search_path), fp

    def _apply_dedup(
        self,
        params: Params,
        ret: ToolReturnValue,
        *,
        dedup_cache: Any,
        session: Any,
        runtime_scope: str,
        turn_id: str | None,
        current_history_len: int | None,
        force_reread: bool,
        single_file_fp: tuple[str, tuple[int, int, str]] | None,
        single_file_key: tuple[Any, ...] | None,
    ) -> tuple[ToolReturnValue, bool]:
        """Stage-1 output-fingerprint dedup plus Stage-2 entry recording."""
        if ret.is_error or not isinstance(ret.output, str) or not ret.output:
            return ret, False
        output_text = ret.output
        try:
            from kimi_cli.utils.tokens import count_tokens

            tokens = int(count_tokens(output_text))
        except Exception:
            tokens = 0
        # Tiny results (no matches / a handful of lines) are cheaper inline
        # than a pointer; leave them untouched.
        if tokens < _GREP_MIN_DEDUP_TOKENS:
            return ret, False
        output_xxh = compute_text_xxh64(output_text)
        canonical_paths = self._canonical_request_paths(params)
        request_key = (
            runtime_scope,
            params.pattern,
            canonical_paths,
            params.include,
            params.type,
            params.output_mode,
            params.before_context,
            params.after_context,
            params.context,
            params.line_number,
            params.ignore_case,
            params.head_limit,
            params.offset,
            params.multiline,
            params.include_ignored,
            params.grouped,
            params.deduplicate_output,
            params.max_output_lines,
        )
        if not force_reread:
            entry = dedup_cache.lookup(
                "grep",
                request_key,
                current_history_len=current_history_len,
            )
            if entry is not None and entry.content_xxh64 == output_xxh:
                prefix = (
                    "[out of work-dir] "
                    if ret.message.startswith("[out of work-dir]")
                    else ""
                )
                pointer = format_dedup_pointer(
                    "grep", entry, verb="identical output"
                )
                saved = record_dedup_saved_tokens(
                    session,
                    "grep",
                    original_tokens=entry.tokens or tokens,
                    pointer_text=pointer,
                    files_retrieved=canonical_paths,
                )
                pointer_ret = ToolOk(
                    output=pointer,
                    message=(
                        f"{prefix}Grep output identical since turn {entry.turn} "
                        f"(deduplicated; saved ~{saved} tokens)."
                    ),
                    brief=ret.brief or "Grep output unchanged (cached)",
                )
                return pointer_ret, True

        # Miss or force_reread: record/refresh both the request entry (Stage 1)
        # and the single-file fingerprint entry (Stage 2) when eligible.
        lines_count = output_text.count("\n") + (
            1 if output_text and not output_text.endswith("\n") else 0
        )
        bytes_count = len(output_text.encode("utf-8", errors="replace"))
        turn_no = dedup_cache.turn_number(turn_id)
        canonical_path_value = (
            single_file_fp[0] if single_file_fp is not None else None
        )
        if single_file_key is not None and single_file_fp is not None:
            dedup_cache.record(
                DedupEntry(
                    key=single_file_key,
                    namespace="grep",
                    runtime_scope=runtime_scope,
                    content_xxh64=output_xxh,
                    turn=turn_no,
                    history_len=current_history_len or 0,
                    lines=lines_count,
                    bytes_count=bytes_count,
                    tokens=tokens,
                    canonical_path=canonical_path_value,
                    meta={
                        "pattern": params.pattern,
                        "file_fingerprint": single_file_fp[1],
                    },
                )
            )
        dedup_cache.record(
            DedupEntry(
                key=request_key,
                namespace="grep",
                runtime_scope=runtime_scope,
                content_xxh64=output_xxh,
                turn=turn_no,
                history_len=current_history_len or 0,
                lines=lines_count,
                bytes_count=bytes_count,
                tokens=tokens,
                canonical_path=canonical_path_value,
                meta={"pattern": params.pattern},
            )
        )
        return ret, False

    @override
    async def __call__(self, params: Params, *, _retry: bool = False) -> ToolReturnValue:
        entries = expand_path_entries(params.path) or ["."]
        policy = get_outside_workspace_policy(
            self._session,
            self._work_dir,
            getattr(self._runtime, "config", None),
        )
        outside_decisions = [self._outside_entry(entry, policy) for entry in entries]
        if any(d == "block" for d in outside_decisions):
            return ToolError(
                message=(
                    f"Search path is blocked by the scope.outside_workspace_read policy "
                    f"(path outside work-dir): `{params.path}`. Set "
                    "scope.outside_workspace_read='allow' or add the directory to "
                    "additional_dirs to permit it."
                ),
                brief="Outside work-dir blocked",
            )
        session = self._session or getattr(self._runtime, "session", None)
        runtime_scope = make_runtime_scope(self._runtime)
        force_reread = bool(getattr(params, "force_reread", False))
        context_obj, turn_id, current_history_len = get_active_context_info(
            self._runtime
        )
        dedup_cache = (
            get_result_dedup_cache(session)
            if not _retry
            and context_obj is not None
            and dedup_enabled(self._runtime)
            else None
        )
        single_file_fp: tuple[str, tuple[int, int, str]] | None = None
        single_file_key: tuple[Any, ...] | None = None
        if dedup_cache is not None:
            try:
                single_file_fp = await self._single_file_fingerprint(params)
            except Exception:
                single_file_fp = None
            if single_file_fp is not None:
                canonical_path, fp = single_file_fp
                single_file_key = (
                    runtime_scope,
                    "__grep_file__",
                    canonical_path,
                    fp[0],
                    fp[1],
                    fp[2],
                    self._request_params_key(params),
                )
                if not force_reread:
                    hit = dedup_cache.lookup(
                        "grep",
                        single_file_key,
                        current_history_len=current_history_len,
                    )
                    if hit is not None:
                        pointer = format_dedup_pointer(
                            "grep", hit, verb="identical output"
                        )
                        saved = record_dedup_saved_tokens(
                            session,
                            "grep",
                            original_tokens=hit.tokens,
                            pointer_text=pointer,
                            files_retrieved=[canonical_path],
                        )
                        hit_ret = ToolOk(
                            output=pointer,
                            message=(
                                f"Grep output identical since turn {hit.turn} "
                                f"(deduplicated; saved ~{saved} tokens)."
                            ),
                            brief="Grep output unchanged (cached)",
                        )
                        if policy == "warn" and any(
                            d == "warn" for d in outside_decisions
                        ):
                            hit_ret = hit_ret.model_copy(
                                update={
                                    "message": "[out of work-dir] "
                                    + hit_ret.message
                                }
                            )
                        return hit_ret

        pending_records: list[tuple[list[str], str]] = []
        collector_token = None
        if dedup_cache is not None:
            collector_token = _GREP_PENDING_RECORDS.set(pending_records)
        try:
            ret = await self._call_inner(params, _retry=_retry)
        finally:
            if collector_token is not None:
                _GREP_PENDING_RECORDS.reset(collector_token)
        if policy == "warn" and any(d == "warn" for d in outside_decisions):
            if not ret.message.startswith("[out of work-dir]"):
                ret = ret.model_copy(
                    update={"message": "[out of work-dir] " + ret.message}
                )
        dedup_hit = False
        if dedup_cache is not None:
            try:
                ret, dedup_hit = self._apply_dedup(
                    params,
                    ret,
                    dedup_cache=dedup_cache,
                    session=session,
                    runtime_scope=runtime_scope,
                    turn_id=turn_id,
                    current_history_len=current_history_len,
                    force_reread=force_reread,
                    single_file_fp=single_file_fp,
                    single_file_key=single_file_key,
                )
            except Exception:
                dedup_hit = False
        if dedup_hit:
            pending_records.clear()
            return ret
        for record_files, record_cwd in pending_records:
            try:
                record_grep_files(session, record_files, cwd=record_cwd)
            except Exception:
                pass
        try:
            from kimi_cli.repo.metrics import record_retrieval_result

            files: list[str] = []
            if not ret.is_error and isinstance(ret.output, str):
                base = local_path_for_cwd(self._work_dir)
                for line in ret.output.splitlines():
                    if not line.strip():
                        continue
                    path_token: str | None = None
                    if params.output_mode == "content":
                        parsed = parse_content_line(line)
                        if parsed is not None:
                            path_token = parsed[0]
                    elif params.output_mode == "count_matches":
                        idx = line.rfind(":")
                        path_token = line[:idx] if idx > 0 else line
                    else:
                        path_token = line.strip()
                    if not path_token:
                        continue
                    try:
                        candidate = Path(path_token)
                        if not candidate.is_absolute():
                            candidate = base / candidate
                        files.append(str(candidate))
                    except Exception:
                        files.append(path_token)
                files = list(dict.fromkeys(files))
            record_retrieval_result(
                session,
                "grep",
                output=ret.output if isinstance(ret.output, str) else "",
                files_retrieved=files,
            )
        except Exception:
            pass
        return ret

    async def _call_inner(self, params: Params, *, _retry: bool = False) -> ToolReturnValue:
        has_dirty = (
            self._vfs is not None
            and self._vfs.virtual_root.exists()
            and any(p.is_file() for p in self._vfs.virtual_root.rglob("*"))
        )
        if has_dirty:
            return await self.backup_grep(params)

        # Selector/archive/multi-entry searches route through the rich
        # pipeline; a single plain entry keeps the legacy path.
        entries = expand_path_entries(params.path) or ["."]

        rg_path = self._rg_path
        if rg_path is None:
            if self._rg_path_task is not None:
                try:
                    rg_path = await self._rg_path_task
                    self._rg_path = rg_path
                except Exception as e:
                    logger.warning("Failed to ensure ripgrep binary: {error}", error=e)
                    return await self.backup_grep(params)
            else:
                return await self.backup_grep(params)

        # rtk is disabled by default; only explicit env/config opt-in plus
        # deduplicate_output=True ever wraps rg.
        rtk_path: str | None = None
        if params.deduplicate_output and self._rtk_enabled():
            rtk_path = await self._resolve_rtk_path()

        if _entries_are_rich(entries):
            return await self._rich_call(params, entries, rtk_path, _retry=_retry)
        path_input = entries[0]

        try:
            message = ""

            # Resolve search path against the session work directory.
            search_path = (
                local_path_for_cwd(self._work_dir)
                / Path(normalize_user_path(path_input)).expanduser()
            ).resolve()

            # Windows reserved device names (NUL, CON, etc.) cause os error 1.
            if _is_windows_reserved_name(str(search_path)):
                return ToolError(
                    message=(
                        f"`{path_input}` is a reserved device name on Windows "
                        f"and cannot be searched."
                    ),
                    brief=f"Reserved device name | {_format_cmd(params, rtk_path=rtk_path, path_input=path_input)}",
                )

            # Paths outside the workspace are allowed: grep is read-only, so a
            # search target is never rejected for living outside the work
            # directory (the other read-only tools share this policy).
            logger.debug("Grep search path: {path}", path=str(search_path))

            if not search_path.exists():
                return ToolError(
                    message=f"Unable to search {path_input}: path does not exist",
                    brief="Path not found",
                )

            logger.debug("Using ripgrep binary: {rg_bin}", rg_bin=rg_path)
            if rtk_path is not None:
                logger.debug("Wrapping rg with rtk binary: {rtk_bin}", rtk_bin=rtk_path)
            args = _build_rg_args(
                _RG_CMD,
                params,
                single_threaded=_retry,
                resolved_path=str(search_path),
                rtk_path=rtk_path,
                exclude_globs=self._exclude_globs(params),
            )

            output, stderr_str, returncode, timed_out, buffer_truncated = (
                await self._run_rg_subprocess(args, params.timeout)
            )

            # Drop last incomplete line if buffer was truncated
            if buffer_truncated:
                last_nl = output.rfind("\n")
                output = output[:last_nl] if last_nl >= 0 else ""
                message = "Output exceeded buffer limit. Some results omitted."

            # Timeout: return partial results if available, otherwise error
            if timed_out:
                if not output.strip():
                    return ToolError(
                        message=(
                            f"Grep timed out after {params.timeout}s. "
                            "Try a more specific path or pattern."
                        ),
                        brief=f"Grep timed out | {_format_cmd(params, rtk_path=rtk_path, path_input=path_input)}",
                    )
                message = (
                    f"{message} Grep timed out after {params.timeout}s. "
                    "Partial results returned."
                    if message
                    else f"Grep timed out after {params.timeout}s. Partial results returned."
                )

            # rg exit codes: 0=matches found, 1=no matches, 2+=error
            if not timed_out and returncode not in (0, 1):
                # EAGAIN: retry once with single-threaded mode
                if not _retry and _is_eagain(stderr_str):
                    logger.warning("rg EAGAIN error, retrying with -j 1")
                    return await self._call_inner(params, _retry=True)
                return ToolError(
                    message=_rg_error_message(stderr_str, params, path_input, returncode),
                    brief="Grep failed",
                )

            ctx = _plain_ctx(search_path)
            ctx.grouped = bool(params.grouped) if params.grouped is not None else False

            # --- Post-processing pipeline ---
            # The rg subprocess is bounded by params.timeout above; the
            # post-processing (rtk parsing, sensitive filtering, pagination and
            # micro-compression) can also be expensive on pathological inputs,
            # so it gets its own timeout instead of hanging the tool call.
            try:
                return await asyncio.wait_for(
                    self._postprocess(
                        params=params,
                        output=output,
                        timed_out=timed_out,
                        buffer_truncated=buffer_truncated,
                        rtk_path=rtk_path,
                        message=message,
                        ctx=ctx,
                    ),
                    timeout=params.timeout,
                )
            except TimeoutError:
                return ToolError(
                    message=(
                        f"Grep post-processing timed out after {params.timeout}s. "
                        "Try a more specific path or pattern."
                    ),
                    brief=(
                        f"Grep post-processing timed out | "
                        f"{_format_cmd(params, rtk_path=rtk_path, path_input=path_input)}"
                    ),
                )

        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(
                "Grep failed: pattern={pattern}, path={path}: {error}",
                pattern=params.pattern,
                path=path_input,
                error=e,
            )
            return ToolError(
                message=f"Failed to grep. Error: {str(e)}",
                brief=f"Failed to grep | {_format_cmd(params, rtk_path=rtk_path, path_input=path_input)}",
            )

    async def _run_rg_subprocess(
        self, args: list[str], timeout: int
    ) -> tuple[str, str, int | None, bool, bool]:
        """Run rg (optionally rtk-wrapped) and collect bounded output.

        Returns ``(output, stderr_str, returncode, timed_out, buffer_truncated)``.
        """
        process = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self._work_dir),
            env=_env_with_shared_bin_path(),
        )

        stdout_buf = bytearray()
        stderr_buf = bytearray()
        timed_out = False
        stdout_truncated_flag: list[bool] = [False]

        try:
            assert process.stdout is not None
            assert process.stderr is not None
            await asyncio.wait_for(
                asyncio.gather(
                    _read_stream(
                        process.stdout, stdout_buf, RG_MAX_BUFFER, stdout_truncated_flag
                    ),
                    _read_stream(process.stderr, stderr_buf, RG_MAX_BUFFER),
                ),
                timeout=timeout,
            )
            await process.wait()
        except asyncio.CancelledError:
            await _kill_process(process)
            raise
        except TimeoutError:
            await _kill_process(process)
            timed_out = True
        finally:
            # Release the stdout/stderr pipe transports deterministically: a
            # timed-out or cancelled rg (or a wrapper such as ``rtk``) can leave
            # the read ends open, and a transport that outlives its event loop
            # later trips the GC deallocator with
            # ``ValueError: I/O operation on closed pipe``.
            close_pipe_transports(process)

        output = SmartStreamDecoder().decode(bytes(stdout_buf), final=True)
        stderr_str = SmartStreamDecoder().decode(bytes(stderr_buf), final=True)
        return (
            output,
            stderr_str,
            process.returncode,
            timed_out,
            stdout_truncated_flag[0],
        )

    async def _rich_call(
        self,
        params: Params,
        entries: list[str],
        rtk_path: str | None,
        *,
        _retry: bool = False,
    ) -> ToolReturnValue:
        """ripgrep fan-out pipeline for selector/archive/multi-entry searches."""
        has_archive = any(
            parse_archive_path_candidates(split_path_and_sel(e)[0]) for e in entries
        )
        tmp_dir: tempfile.TemporaryDirectory | None = None
        try:
            scratch_dir: Path | None = None
            if has_archive:
                tmp_dir = tempfile.TemporaryDirectory(prefix="kimi-grep-")
                scratch_dir = Path(tmp_dir.name)

            ctx, resolved, specs, err = await _resolve_selector_specs(
                entries, self._work_dir, scratch_dir
            )
            if err is not None or ctx is None:
                return err if err is not None else ToolError(
                    message="Failed to resolve search paths.",
                    brief="Failed to resolve paths",
                )

            ranged = [s for s in specs if s.ranges]
            if ranged and params.output_mode != "content":
                return ToolError(
                    message=(
                        "Line-range selector requires output_mode='content' "
                        "(files_with_matches/count_matches have no per-line stream)."
                    ),
                    brief="Selector requires content mode",
                )

            max_count_override: int | None = None
            if ranged:
                max_end = max(
                    (r.end_line or 1) for s in ranged for r in (s.ranges or [])
                )
                base = (params.offset or 0) + (params.head_limit or 0) + _RG_HEAD_LIMIT_MARGIN
                max_count_override = min(RG_RANGE_FETCH_CAP, max(base, max_end))

            _build_ranges_map(ctx, resolved, specs, absolute_keys=False)
            # rtk's near-duplicate folding would silently drop in-range lines
            # of repetitive files BEFORE range filtering can keep them — run ranged
            # searches through plain rg.
            effective_rtk = None if ranged else rtk_path
            # The displayed command must match the argv actually used.
            brief_cmd = _format_cmd(params, rtk_path=effective_rtk, path_input=entries[0])
            ctx.grouped = (
                params.output_mode == "content"
                and should_group(params, has_rich_entries=True)
            )

            # Fan out one rg invocation per resolved target and concatenate.
            outputs: list[str] = []
            message = ""
            timed_out_any = False
            buffer_truncated_any = False
            for path_arg in resolved:
                args = _build_rg_args(
                    _RG_CMD,
                    params,
                    single_threaded=_retry,
                    resolved_path=path_arg,
                    rtk_path=effective_rtk,
                    max_count_override=max_count_override,
                    exclude_globs=self._exclude_globs(params),
                )
                output, stderr_str, returncode, timed_out, buffer_truncated = (
                    await self._run_rg_subprocess(args, params.timeout)
                )
                if buffer_truncated:
                    last_nl = output.rfind("\n")
                    output = output[:last_nl] if last_nl >= 0 else ""
                    buffer_truncated_any = True
                    message = (
                        f"{message} Output exceeded buffer limit. Some results omitted."
                        if message
                        else "Output exceeded buffer limit. Some results omitted."
                    )
                if timed_out:
                    timed_out_any = True
                    if not output.strip():
                        return ToolError(
                            message=(
                                f"Grep timed out after {params.timeout}s. "
                                "Try a more specific path or pattern."
                            ),
                            brief=f"Grep timed out | {brief_cmd}",
                        )
                if not timed_out and returncode not in (0, 1):
                    if not _retry and _is_eagain(stderr_str):
                        logger.warning("rg EAGAIN error, retrying with -j 1")
                        return await self._rich_call(
                            params, entries, rtk_path, _retry=True
                        )
                    return ToolError(
                        message=_rg_error_message(
                            stderr_str, params, str(params.path), returncode
                        ),
                        brief="Grep failed",
                    )
                if output.strip():
                    # Bare rg omits the path prefix for single-file targets;
                    # re-attach this target's display key so the shared
                    # line-stream pipeline sees full `path:LN:text` lines.
                    display_key = ctx.display_map.get(
                        path_arg, _strip_key_for(path_arg, ctx.prefix_base)
                    )
                    reattached = _reattach_single_file_prefix(
                        output.splitlines(), display_key
                    )
                    outputs.append("\n".join(reattached))

            if timed_out_any:
                timeout_msg = (
                    f"Grep timed out after {params.timeout}s. Partial results returned."
                )
                message = f"{message} {timeout_msg}" if message else timeout_msg

            combined = "\n".join(outputs)
            try:
                return await asyncio.wait_for(
                    self._postprocess(
                        params=params,
                        output=combined,
                        timed_out=timed_out_any,
                        buffer_truncated=buffer_truncated_any,
                        # effective_rtk, not the requested one: ``_postprocess``
                        # uses it both for the displayed brief and for the
                        # "rtk did not run → local dedup" gate.
                        rtk_path=effective_rtk,
                        message=message,
                        ctx=ctx,
                    ),
                    timeout=params.timeout,
                )
            except TimeoutError:
                return ToolError(
                    message=(
                        f"Grep post-processing timed out after {params.timeout}s. "
                        "Try a more specific path or pattern."
                    ),
                    brief=f"Grep post-processing timed out | {brief_cmd}",
                )
        finally:
            if tmp_dir is not None:
                with contextlib.suppress(OSError):
                    tmp_dir.cleanup()

    async def _postprocess(
        self,
        *,
        params: Params,
        output: str,
        timed_out: bool,
        buffer_truncated: bool,
        rtk_path: str | None,
        message: str,
        ctx: _GrepCtx | None = None,
        search_path: Path | None = None,
    ) -> ToolReturnValue:
        """Filter, group (G1 for content) and budget output into one clean string."""
        if ctx is None:
            ctx = _plain_ctx(search_path if search_path is not None else Path("."))

        lines = output.splitlines()
        if lines and lines[-1] == "":
            lines.pop()

        is_plain_single = (
            ctx.prefix_base_is_file and not ctx.display_map and not ctx.ranges
        )
        if is_plain_single and params.output_mode == "content":
            # Bare rg omits filename on single-file content searches; re-attach.
            lines = _reattach_single_file_prefix(lines, str(ctx.prefix_base))
        elif is_plain_single and params.output_mode == "count_matches":
            lines = [
                f"{ctx.prefix_base}:{ln}" if ln.strip() and ":" not in ln else ln
                for ln in lines
            ]

        files_truncated_early = False

        # rtk protocol stripping (only relevant when rtk was explicitly enabled).
        rtk_meta: dict[str, Any] = {}
        rtk_fold_note_text = ""
        if params.output_mode == "content":
            lines, rtk_meta = parse_rtk_rg_output(lines)
            if rtk_meta.get("total_matches") is not None and rtk_path is not None:
                rtk_fold_note_text = (
                    f"Found {rtk_meta['total_matches']} matches in "
                    f"{rtk_meta['total_files']} files."
                )
                fn = _rtk_fold_note(rtk_meta)
                if fn:
                    rtk_fold_note_text = f"{rtk_fold_note_text} {fn}"

        # Step 1: mtime sorting (files_with_matches only, skip on timeout)
        if not timed_out and params.output_mode == "files_with_matches":
            lines = [ln for ln in lines if ln.strip()]
            mtimes = await asyncio.gather(*[_safe_getmtime_async(p) for p in lines])
            k = params.offset + (params.head_limit or 0)
            if params.head_limit and k and len(lines) > k:
                lines = [
                    p for _, p in heapq.nlargest(
                        k, zip(mtimes, lines, strict=True), key=lambda x: x[0]
                    )
                ]
                files_truncated_early = True
            else:
                lines = [
                    p for _, p in sorted(
                        zip(mtimes, lines, strict=True), key=lambda x: x[0], reverse=True
                    )
                ]

        # Step 2: shorten paths relative to search_base (and remap rich keys).
        search_base = ctx.prefix_base
        if ctx.prefix_base_is_file:
            search_base = str(Path(ctx.prefix_base).parent)
        lines = _strip_path_prefix(lines, search_base)

        is_rich = bool(ctx.display_map) or bool(ctx.ranges)
        if is_rich:
            lines = _normalize_slashes_content(lines, params.output_mode)
            lines = _remap_display(lines, ctx.display_map)

        # Step 3: filter sensitive files from output.
        filtered_paths: list[str] = []
        kept_lines: list[str] = []
        sensitive_path_set: set[str] = set()
        for line in lines:
            if params.output_mode == "content":
                if line == "--":
                    kept_lines.append(line)
                    continue
                m = _RG_LINE_RE.match(line)
                file_path = m.group(1) if m else line
            elif params.output_mode == "count_matches":
                idx = line.rfind(":")
                file_path = line[:idx] if idx > 0 else line
            else:
                file_path = line
            if file_path and _is_sensitive_cached(file_path):
                if file_path not in sensitive_path_set:
                    sensitive_path_set.add(file_path)
                    filtered_paths.append(file_path)
            else:
                kept_lines.append(line)

        note_parts: list[str] = []
        if message.strip():
            note_parts.append(message.strip())
        if filtered_paths:
            note_parts.append(sensitive_file_warning(filtered_paths))

        lines = kept_lines

        # Line-range post-filter (rich searches).
        if ctx.ranges and params.output_mode == "content":
            lines = _range_filter_lines(lines, ctx.ranges)

        # File recorder: side effect only when explicitly requested (record=True).
        # Never emit a `Recorded ...` note into model-facing text.
        if params.record and lines:
            record_files = _collect_record_files(lines, params.output_mode)
            if record_files:
                record_cwd = str(local_path_for_cwd(self._work_dir))
                collector = _GREP_PENDING_RECORDS.get()
                if collector is not None:
                    collector.append((record_files, record_cwd))
                else:
                    session = self._session or getattr(self._runtime, "session", None)
                    if session is not None:
                        record_grep_files(
                            session,
                            record_files,
                            cwd=record_cwd,
                        )

        if ctx.notes:
            note_parts.append(
                "Skipped archive entries (text members only): "
                + "; ".join(ctx.notes) + "."
            )
        if rtk_fold_note_text:
            note_parts.append(rtk_fold_note_text)

        # Optional local dedup only when explicitly opted in (default False).
        if (
            params.output_mode == "content"
            and params.deduplicate_output
            and rtk_path is None
            and params.grouped is False
        ):
            lines, _ = dedup_lines(lines)

        note_text = "\n".join(p for p in note_parts if p and p.strip())
        extra_trunc = bool(
            buffer_truncated
            or files_truncated_early
            or rtk_meta.get("folded_files")
            or rtk_meta.get("skipped_files")
        )
        return self._render_clean_grep(
            params=params,
            lines=lines,
            output_mode=params.output_mode,
            search_base=search_base,
            is_rich=is_rich,
            extra_truncated=extra_trunc,
            note_text=note_text,
            brief=_format_cmd(params, rtk_path=rtk_path),
        )

    def _display_path_for_grep(
        self, p: str, search_base: str, is_rich: bool, cache: dict[str, str]
    ) -> str:
        if p in cache:
            return cache[p]
        res = p.replace("\\", "/")
        try:
            cand = Path(p)
            if not cand.is_absolute():
                cand = Path(search_base) / cand
            if cand.exists():
                res = workspace_rel_path(cand.resolve(), self._work_dir)
        except Exception:
            pass
        cache[p] = res
        return res

    def _render_clean_grep(
        self,
        *,
        params: Params,
        lines: list[str],
        output_mode: str,
        search_base: str,
        is_rich: bool = False,
        extra_truncated: bool = False,
        note_text: str = "",
        brief: str = "",
    ) -> ToolReturnValue:
        """Single clean renderer: G1 groups, head_limit, 50 KiB budget, footer."""
        budget = MAX_BYTES
        path_cache: dict[str, str] = {}
        note_b = len(note_text.encode("utf-8")) if note_text else 0
        note_extra_b = (2 + note_b) if note_text else 0

        def _footer(shown: int) -> str:
            return (
                _G1_FOOTER_PREFIX + str(shown) + _G1_FOOTER_SUFFIX
            )

        if output_mode != "content":
            items: list[str] = []
            for ln in lines:
                if not ln.strip() or ln == "--":
                    continue
                if output_mode == "count_matches":
                    idx = ln.rfind(":")
                    if idx > 0:
                        dp = self._display_path_for_grep(
                            ln[:idx], search_base, is_rich, path_cache
                        )
                        items.append(f"{dp}:{ln[idx + 1:]}")
                    else:
                        items.append(ln)
                else:
                    dp = self._display_path_for_grep(
                        ln.strip(), search_base, is_rich, path_cache
                    )
                    items.append(dp)

            if params.offset > 0:
                items = items[params.offset:]
            truncated_by_limit = False
            if params.head_limit and len(items) > params.head_limit:
                items = items[: params.head_limit]
                truncated_by_limit = True
            extra_trunc = extra_truncated or truncated_by_limit
            # Re-pack with extra_trunc passed via closure override:
            return self._pack_plain_with_limit(items, extra_trunc, note_text, brief, budget, _footer)

        # content mode: parse into flat (disp_path, line_no, text, is_match) in order.
        flat: list[tuple[str, int, str, bool]] = []
        for ln in lines:
            if ln == "--" or not ln.strip():
                continue
            parsed = parse_content_line(ln)
            if parsed is None:
                continue
            p, line_no, text, is_match = parsed
            clean_text = text.rstrip("\r\n")
            if len(clean_text) > MAX_GREP_LINE_CHARS:
                clean_text = clean_text[: MAX_GREP_LINE_CHARS - 3] + "..."
            dp = self._display_path_for_grep(p, search_base, is_rich, path_cache)
            flat.append((dp, line_no, clean_text, is_match))

        # Hidden offset (match-based) compat; never mentioned in footer.
        if params.offset > 0:
            skipped = 0
            idx = 0
            while idx < len(flat):
                if flat[idx][3]:
                    if skipped >= params.offset:
                        break
                    skipped += 1
                idx += 1
            # Drop orphan leading context lines belonging to skipped matches.
            while idx < len(flat) and not flat[idx][3]:
                idx += 1
            flat = flat[idx:]

        truncated_by_limit = False
        limit = params.head_limit or 0
        if limit:
            m_count = 0
            cut_pos = len(flat)
            for i, item in enumerate(flat):
                if item[3]:
                    m_count += 1
                    if m_count > limit:
                        cut_pos = i
                        truncated_by_limit = True
                        break
            flat = flat[:cut_pos]

        if not any(item[3] for item in flat):
            out = "No matches found"
            if note_text:
                out = f"{out}\n\n{note_text}"
            return _self_bounded_grep_ok(out, "No matches found")

        extra_trunc = bool(extra_truncated or truncated_by_limit)

        if params.grouped is False:
            # Explicit flat override: `<rel_path>:<line>: <text>` lines.
            flat_lines = [f"{dp}:{lno}: {txt}" for dp, lno, txt, _ in flat]
            out = self._pack_plain_with_limit(
                flat_lines, extra_trunc, note_text, brief, budget, _footer
            )
            return out

        # G1 grouped rendering: `Found <shown> matches`, `<path>:`, `  Line N: ...`.
        groups: dict[str, list[tuple[int, str, bool]]] = {}
        for dp, line_no, text, is_m in flat:
            groups.setdefault(dp, []).append((line_no, text, is_m))

        def _fmt_line(item: tuple[int, str, bool]) -> str:
            lno, txt, is_m = item
            return f"  Line {lno}: {txt}" if is_m else f"  {lno}- {txt}"

        group_keys = list(groups.keys())
        # Precompute per-group line strings, byte lengths, prefix sums and match prefix sums.
        g_info: list[tuple[str, list[str], list[int], list[int], list[int]]] = []
        for dp in group_keys:
            items = groups[dp]
            rendered = [_fmt_line(it) for it in items]
            lb = [len(s.encode("utf-8")) for s in rendered]
            pb = [0] * (len(items) + 1)
            pm = [0] * (len(items) + 1)
            for i, it in enumerate(items):
                pb[i + 1] = pb[i] + (1 if i > 0 else 0) + lb[i]
                pm[i + 1] = pm[i] + (1 if it[2] else 0)
            g_info.append((dp, rendered, pb, pm, lb))

        chosen_lines: list[str] = []
        chosen_b = 0  # byte length of "\n".join(chosen_lines)
        chosen_matches = 0
        stopped_early = False

        for gi, (dp, rendered, pb, pm, _lb) in enumerate(g_info):
            header_b = len(dp.encode("utf-8")) + 1  # f"{dp}:"

            def _seg_joined_b(j: int, has_prev: bool) -> int:
                body_b = (1 + pb[j]) if j > 0 else 0
                return header_b + body_b + (1 if has_prev else 0)

            best_j = 0
            for j in range(1, len(rendered) + 1):
                has_prev = bool(chosen_lines)
                seg_joined_b = _seg_joined_b(j, has_prev)
                cand_body_b = (chosen_b + 1 + seg_joined_b) if has_prev else seg_joined_b
                shown_m = chosen_matches + pm[j]
                header_str = f"Found {shown_m} matches"
                header_b_total = len(header_str) + 2  # header + "\n\n"
                more_after = (
                    j < len(rendered)
                    or any(g_info[k][1] for k in range(gi + 1, len(g_info)))
                    or extra_trunc
                )
                total_b = header_b_total + cand_body_b + note_extra_b
                if more_after:
                    total_b += 2 + len(_footer(shown_m))
                if total_b <= budget:
                    best_j = j

            if best_j == 0:
                stopped_early = True
                break

            has_prev = bool(chosen_lines)
            seg_joined_b = _seg_joined_b(best_j, has_prev)
            chosen_b = (chosen_b + 1 + seg_joined_b) if has_prev else seg_joined_b
            if has_prev:
                chosen_lines.append("")
            chosen_lines.append(f"{dp}:")
            chosen_lines.extend(rendered[:best_j])
            chosen_matches += pm[best_j]
            if best_j < len(rendered):
                stopped_early = True
                break

        will_trunc_final = extra_trunc or stopped_early

        if chosen_matches <= 0:
            out = "No matches found"
            if note_text:
                out = f"{out}\n\n{note_text}"
            return _self_bounded_grep_ok(out, "No matches found")

        header_final = f"Found {chosen_matches} matches"
        parts = [f"{header_final}\n\n" + "\n".join(chosen_lines)]
        if note_text:
            parts.append(note_text)
        if will_trunc_final:
            parts.append(_footer(chosen_matches))
        out = "\n\n".join(parts)
        return _self_bounded_grep_ok(out, brief or "Grep")

    @staticmethod
    def _pack_plain_with_limit(
        items: list[str],
        extra_trunc: bool,
        note_text: str,
        brief: str,
        budget: int,
        footer_fn,
    ) -> ToolReturnValue:
        if not items:
            out = "No matches found"
            if note_text:
                out = f"{out}\n\n{note_text}"
            return _self_bounded_grep_ok(out, "No matches found")

        lb = [len(s.encode("utf-8")) for s in items]
        psum = [0] * (len(items) + 1)
        for i, b in enumerate(lb):
            psum[i + 1] = psum[i] + (1 if i > 0 else 0) + b
        note_extra_b = (2 + len(note_text.encode("utf-8"))) if note_text else 0

        best_k = 0
        for k in range(1, len(items) + 1):
            will_trunc = extra_trunc or (k < len(items))
            total_b = psum[k] + note_extra_b + ((2 + len(footer_fn(k))) if will_trunc else 0)
            if total_b <= budget:
                best_k = k

        shown = best_k
        if shown <= 0:
            reserve = note_extra_b + 2 + len(footer_fn(1))
            allow = max(0, budget - reserve - 10)
            body = items[0].encode("utf-8")[:allow].decode("utf-8", errors="ignore") + "..."
            shown = 1
        else:
            body = "\n".join(items[:shown])

        parts = [body]
        if note_text:
            parts.append(note_text)
        if extra_trunc or (shown < len(items)):
            parts.append(footer_fn(shown))
        out = "\n\n".join(parts)
        return _self_bounded_grep_ok(out, brief or "Grep")

    async def backup_grep(self, params: Params) -> ToolReturnValue:
        """Pure-Python fallback (no ripgrep/rtk, or dirty VFS).

        Bounded by ``params.timeout`` so a huge tree can't hang the tool
        call indefinitely.
        """
        try:
            return await asyncio.wait_for(
                self._backup_grep_impl(params), timeout=params.timeout
            )
        except TimeoutError:
            return ToolError(
                message=(
                    f"Grep (fallback) timed out after {params.timeout}s. "
                    "Try a more specific path or pattern."
                ),
                brief=f"Grep fallback timed out | {_format_cmd(params)}",
            )

    async def _backup_grep_impl(self, params: Params) -> ToolReturnValue:
        try:
            if not params.pattern:
                return ToolError(
                    message="Pattern cannot be empty.",
                    brief=f"Empty pattern | {_format_cmd(params)}",
                )

            flags = re.MULTILINE
            if params.ignore_case:
                flags |= re.IGNORECASE
            use_multiline = params.multiline or _pattern_has_regex_newline(params.pattern)
            if use_multiline:
                flags |= re.DOTALL
            pattern = _multiline_pattern(params.pattern) if use_multiline else params.pattern

            try:
                regex = _compile_regex_cached(pattern, flags)
            except re.error as e:
                return ToolError(
                    message=f"Invalid regex pattern: {e}",
                    brief=f"Invalid pattern | {_format_cmd(params)}",
                )

            search_path: Path | None = None
            entries = expand_path_entries(params.path) or ["."]
            rich = _entries_are_rich(entries)
            entry_display = entries[0] if entries else "."

            display_map: dict[str, str] = {}
            rich_notes: list[str] = []
            grouped = False
            file_ranges: dict[Path, list[LineRange] | None] = {}
            prefix_base: str | None = None
            tmp_dir: tempfile.TemporaryDirectory | None = None

            if not rich:
                search_path = (
                    local_path_for_cwd(self._work_dir)
                    / Path(normalize_user_path(entry_display)).expanduser()
                ).resolve()

                # Windows reserved device names (NUL, CON, etc.) cause os error 1.
                if _is_windows_reserved_name(str(search_path)):
                    display_path = entry_display.replace("\\", "/")
                    return ToolError(
                        message=(
                            f"`{display_path}` is a reserved device name on Windows "
                            f"and cannot be searched."
                        ),
                        brief=f"Reserved device name | {_format_cmd(params)}",
                    )

                # Paths outside the workspace are allowed (read-only search).
                logger.debug("Grep search path: {path}", path=str(search_path))

                # Translate search path through VFS for I/O
                if self._vfs is not None:
                    with contextlib.suppress(ValueError):
                        search_path = self._vfs.translate_path(search_path)

                if not search_path.exists():
                    display_path = entry_display.replace("\\", "/")
                    return ToolError(
                        message=f"`{display_path}` does not exist.",
                        brief=f"Path not found | {_format_cmd(params)}",
                    )

                files = self._collect_files(search_path, params)
                prefix_base = str(search_path)
                grouped = (
                    params.output_mode == "content" and params.grouped is True
                )
            else:
                has_archive = any(
                    parse_archive_path_candidates(split_path_and_sel(e)[0])
                    for e in entries
                )
                if has_archive:
                    tmp_dir = tempfile.TemporaryDirectory(prefix="kimi-grep-")
                ctx, resolved, specs, err = await _resolve_selector_specs(
                    entries,
                    self._work_dir,
                    Path(tmp_dir.name) if tmp_dir is not None else None,
                )
                if err is not None or ctx is None:
                    if tmp_dir is not None:
                        tmp_dir.cleanup()
                    return err if err is not None else ToolError(
                        message="Failed to resolve search paths.",
                        brief="Failed to resolve paths",
                    )
                # The backup scanner implements ranges for ALL output modes
                # (files/count scan the in-range window directly).
                display_map = ctx.display_map
                rich_notes = list(ctx.notes)
                _build_ranges_map(ctx, resolved, specs, absolute_keys=True)
                cwd = local_path_for_cwd(self._work_dir)
                files = []
                for path_arg in resolved:
                    p = Path(path_arg)
                    if self._vfs is not None:
                        with contextlib.suppress(ValueError):
                            p = self._vfs.translate_path(p)
                    if not p.exists():
                        if tmp_dir is not None:
                            tmp_dir.cleanup()
                        return ToolError(
                            message=f"`{p}` does not exist.",
                            brief=f"Path not found | {_format_cmd(params)}",
                        )
                    for f in self._collect_files(p, params):
                        files.append(f)
                        file_ranges[f] = ctx.ranges.get(path_arg)
                prefix_base = str(cwd)
                grouped = (
                    params.output_mode == "content"
                    and should_group(params, has_rich_entries=True)
                )

            try:
                return await self._backup_grep_search(
                    params,
                    regex=regex,
                    files=files,
                    file_ranges=file_ranges,
                    display_map=display_map,
                    rich_notes=rich_notes,
                    grouped=grouped,
                    prefix_base=prefix_base or str(local_path_for_cwd(self._work_dir)),
                    legacy_search_path=search_path,
                )
            finally:
                if tmp_dir is not None:
                    with contextlib.suppress(OSError):
                        tmp_dir.cleanup()
        except Exception as e:
            logger.warning(
                "Grep backup failed: pattern={pattern}, path={path}: {error}",
                pattern=params.pattern,
                path=params.path,
                error=e,
            )
            return ToolError(
                message=f"Failed to grep. Error: {str(e)}",
                brief=f"Failed to grep | {_format_cmd(params)}",
            )

    async def _backup_grep_search(
        self,
        params: Params,
        *,
        regex,
        files: list[Path],
        file_ranges: dict[Path, list[LineRange] | None],
        display_map: dict[str, str],
        rich_notes: list[str],
        grouped: bool,
        prefix_base: str,
        legacy_search_path: Path | None,
    ) -> ToolReturnValue:
        try:
            output_mode = params.output_mode

            loop = asyncio.get_running_loop()
            max_workers = min(32, (os.cpu_count() or 1) + 4)

            def _process_one(file_path: Path) -> list[str]:
                text = _read_file_text(file_path, self._vfs)
                if text is None:
                    return []

                ranges = file_ranges.get(file_path)

                if output_mode == "files_with_matches":
                    window = _text_in_ranges(text, ranges) if ranges else text
                    if regex.search(window):
                        return [str(file_path)]
                    return []

                if output_mode == "count_matches":
                    window = _text_in_ranges(text, ranges) if ranges else text
                    count = len(list(regex.finditer(window)))
                    if count > 0:
                        return [f"{file_path}:{count}"]
                    return []

                return self._search_content_single(
                    file_path, text, regex, params, ranges=ranges
                )

            executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
            try:
                futures = [
                    loop.run_in_executor(executor, _process_one, f) for f in files
                ]
                results = await asyncio.gather(*futures)
            finally:
                executor.shutdown(wait=False, cancel_futures=True)
            raw_lines = [line for r in results for line in r]

            # Filter sensitive files from output.
            kept_lines: list[str] = []
            filtered_paths: list[str] = []
            sensitive_path_set: set[str] = set()
            for line in raw_lines:
                file_path = self._extract_path(line, output_mode)
                if file_path and _is_sensitive_cached(file_path):
                    if file_path not in sensitive_path_set:
                        sensitive_path_set.add(file_path)
                        filtered_paths.append(file_path)
                else:
                    kept_lines.append(line)

            note_parts: list[str] = []
            if filtered_paths:
                note_parts.append(sensitive_file_warning(filtered_paths))

            lines = kept_lines
            files_truncated_early = False

            if output_mode == "files_with_matches":
                lines_with_mtime = [(p, _safe_getmtime(p)) for p in lines]
                lines_with_mtime.sort(key=lambda x: x[1], reverse=True)
                lines = [p for p, _ in lines_with_mtime]

            if output_mode == "content" and params.deduplicate_output and params.grouped is False:
                lines, _ = dedup_lines(lines)

            # Strip search-base prefix for relative paths.
            if legacy_search_path is not None:
                search_base = str(legacy_search_path)
                if legacy_search_path.is_file():
                    search_base = str(legacy_search_path.parent)
            else:
                search_base = prefix_base
            lines = _strip_path_prefix(lines, search_base)

            if display_map:
                lines = _normalize_slashes_content(lines, output_mode)
                lines = _remap_display(lines, display_map)

            # File recorder side effect only when explicitly enabled.
            if params.record and lines:
                record_files = _collect_record_files(lines, output_mode)
                if record_files:
                    record_cwd = str(local_path_for_cwd(self._work_dir))
                    collector = _GREP_PENDING_RECORDS.get()
                    if collector is not None:
                        collector.append((record_files, record_cwd))
                    elif self._runtime is not None and getattr(self._runtime, "session", None) is not None:
                        record_grep_files(self._runtime.session, record_files, cwd=record_cwd)

            if rich_notes:
                note_parts.append(
                    "Skipped archive entries (text members only): "
                    + "; ".join(rich_notes) + "."
                )
            note_text = "\n".join(note_parts)
            is_rich = bool(display_map) or bool(file_ranges)
            return self._render_clean_grep(
                params=params,
                lines=lines,
                output_mode=output_mode,
                search_base=search_base,
                is_rich=is_rich,
                extra_truncated=files_truncated_early,
                note_text=note_text,
                brief=_format_cmd(params),
            )

        except Exception as e:
            logger.warning(
                "Grep backup failed: pattern={pattern}, path={path}: {error}",
                pattern=params.pattern,
                path=params.path,
                error=e,
            )
            return ToolError(
                message=f"Unable to search {params.path}: {str(e)[:300]}",
                brief="Grep failed",
            )

    def _collect_files(self, search_path: Path, params: Params) -> list[Path]:
        files: list[Path] = []
        config_json = self._config_json()
        if search_path.is_file():
            if self._is_valid_file(search_path, params):
                files.append(search_path)
        else:
            # Sort entries so the pure-Python fallback yields the same order on
            # every filesystem (Windows NTFS returns sorted names, POSIX ext4
            # returns hash order) — offset/head_limit pagination depends on it.
            walk_root = search_path.resolve()
            for root, dirs, filenames in os.walk(search_path):
                kept_dirs: list[str] = []
                for d in sorted(dirs):
                    if _should_skip_dir(d, params.include_ignored):
                        continue
                    if not params.include_ignored:
                        try:
                            if ignore_reason(
                                Path(root) / d,
                                root=walk_root,
                                is_dir=True,
                                config=config_json,
                            ) is not None:
                                continue
                        except Exception:
                            pass
                    kept_dirs.append(d)
                dirs[:] = kept_dirs
                for filename in sorted(filenames):
                    file_path = Path(root) / filename
                    if not params.include_ignored:
                        try:
                            if ignore_reason(
                                file_path,
                                root=walk_root,
                                is_dir=False,
                                config=config_json,
                            ) is not None:
                                continue
                        except Exception:
                            pass
                    if self._is_valid_file(file_path, params):
                        files.append(file_path)
        return files

    def _is_valid_file(self, file_path: Path, params: Params) -> bool:
        if not file_path.is_file():
            return False
        try:
            if file_path.stat().st_size > _MAX_FILE_SIZE:
                return False
        except OSError:
            return False
        if not _matches_glob(file_path, params.include):
            return False
        return _matches_type(file_path, params.type)

    def _search_content_single(
        self,
        file_path: Path,
        content: str,
        regex: re.Pattern[str],
        params: Params,
        *,
        ranges: list[LineRange] | None = None,
    ) -> list[str]:
        before = params.before_context or 0
        after = params.after_context or 0
        if params.context is not None:
            before = after = params.context

        if not content:
            return []

        lines = content.splitlines()
        match_line_nums: set[int] = set()

        use_multiline = params.multiline or _pattern_has_regex_newline(params.pattern)
        if use_multiline:
            for m in regex.finditer(content):
                start_line = content.count("\n", 0, m.start()) + 1
                end_line = content.count("\n", 0, m.end()) + 1
                for ln in range(start_line, end_line + 1):
                    match_line_nums.add(ln)
        else:
            for i, line in enumerate(lines, 1):
                if regex.search(line):
                    match_line_nums.add(i)

        # Line-range selector: only in-range lines are matches.
        if ranges is not None:
            match_line_nums = {
                ln for ln in match_line_nums if is_line_in_ranges(ln, ranges)
            }

        if not match_line_nums:
            return []

        intervals = [(ln - before, ln + after) for ln in match_line_nums]
        merged = _merge_intervals(intervals)

        results: list[str] = []
        for i, (start, end) in enumerate(merged):
            if i > 0:
                results.append("--")
            for ln in range(max(1, start), min(len(lines), end) + 1):
                # Context clamping: a ranged search never leaks out-of-range
                # content — context outside the windows is dropped.
                if ranges is not None and not is_line_in_ranges(ln, ranges):
                    continue
                text = lines[ln - 1]
                if ln in match_line_nums:
                    results.append(f"{file_path}:{ln}:{text}")
                else:
                    results.append(f"{file_path}-{ln}-{text}")

        return results

    def _extract_path(self, line: str, output_mode: str) -> str | None:
        if output_mode == "files_with_matches":
            return line
        if output_mode == "count_matches":
            idx = line.rfind(":")
            return line[:idx] if idx > 0 else line
        # content mode
        if line == "--":
            return None
        # rg grammar first: a Windows ABSOLUTE path contains a drive colon,
        # which the first-separator heuristic below mis-parses as "C" (the
        # backup filters sensitive files BEFORE the prefix strip, so the
        # line still carries the absolute path -- without this the .env
        # content lines of a Windows search leaked through the filter).
        parsed = parse_content_line(line)
        if parsed is not None:
            return parsed[0]
        for i, ch in enumerate(line):
            if ch in (":", "-"):
                return line[:i]
        return line
