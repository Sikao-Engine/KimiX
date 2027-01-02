from __future__ import annotations

from contextlib import suppress
import asyncio
import contextlib
import importlib
import inspect
import orjson
import os
import regex as re
import sys
import threading
import time
import types
import typing
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Callable, Literal, overload

from pydantic import AliasChoices, BaseModel
from rapidfuzz import fuzz, process

from kosong.tooling import (
    CallableTool,
    CallableTool2,
    HandleResult,
    TOOL_NAME_REDIRECTS,
    Tool,
    ToolError,
    ToolOk,
    Toolset,
    _parameters_schema,
    normalize_tool_name,
    require_second_class_brief,
    resolve_tool_by_arguments,
    resolve_tool_name,
)
from kosong.tooling.error import (
    ToolNotFoundError,
    ToolParseError,
    ToolRuntimeError,
    ToolValidateError,
)
from kosong.tooling.mcp import convert_mcp_content
from kosong.utils.typing import JsonType

from kimi_cli import logger
from kimi_cli.config import cli_goal_mode
from kimi_cli.exception import InvalidToolError, MCPRuntimeError
from kimi_cli.soul.arg_key_repair import normalize_arg_keys_stage_a
from kimi_cli.soul.context_budget import context_reserve, safety_margin_for_window
from kimi_cli.soul.tool_concurrency import classify_tool_admission
from kimi_cli.soul.tool_name_repair import resolve_tool_name_v2
from kimi_cli.hooks.engine import HookEngine
from kimi_cli.native_loader import get_compat as _native_get_compat
from kimi_cli.tools import RETIRED_TODO_TOOL_NAMES
from kimi_cli.safety_check import sanitize_for_tokenizer
from kimi_cli.tools import SkipThisTool, resolve_tool_class
from kimi_cli.tools.file.micro_compress import (
    MicroCompressConfig,
    compress as _mc_compress_str,
    looks_like_readfile_output as _looks_like_readfile_output,
)
from kimi_cli.tools.file.output_utils import FoldPreview, fold_text_preview
from kimi_cli.tools.prompt_common import MAX_TIMEOUT_SECONDS
from kimi_cli.tools.utils import repair_json_schema_arguments, repair_tool_arguments
from kimi_cli.utils.keyed_lock import keyed_lock
from kimi_cli.wire.types import (
    AudioURLPart,
    ContentPart,
    ImageURLPart,
    LLMToolSchema,
    MCPServerSnapshot,
    MCPStatusSnapshot,
    TextPart,
    ThinkPart,
    ToolCall,
    ToolCallRequest,
    ToolResult,
    ToolReturnValue,
    VideoURLPart,
)

# Pure-Python reference implementation of canonical JSON sorting (shim-owned).
_COMPAT_CODEC = None


def _compat_codec():
    global _COMPAT_CODEC
    if _COMPAT_CODEC is None:
        _COMPAT_CODEC = _native_get_compat("codec")
    return _COMPAT_CODEC

if TYPE_CHECKING:
    import mcp
    from fastmcp.client.client import CallToolResult
    from fastmcp.mcp_config import MCPConfig

    from kimi_cli.mcp.client import MCPClient
    from kimi_cli.soul.agent import Runtime

current_tool_call = ContextVar[ToolCall | None]("current_tool_call", default=None)

_current_session_id: ContextVar[str] = ContextVar("_current_session_id", default="")
print_tool_func = print


_DEFAULT_TOOL_OUTPUT_MAX_BYTES = 128 << 10  # 128 KiB fallback when context size is unknown
_CLEAN_TEXT_TOOLS = frozenset({"read", "edit", "write", "grep", "bash", "pwsh"})
"""Tools whose text output must stay byte-verbatim (no NFC/repeat dedupe or micro-compression)."""
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_TOOL_OUTPUT_BYTES_PER_TOKEN = 4  # conservative UTF-8 bytes/token estimate
_TOOL_OUTPUT_CONTEXT_FRACTION = 0.5  # budget derived from total context size

# ── Oversized-output dumps ─────────────────────────────────────────────────
# When a tool output exceeds the per-call byte budget, the full output is
# written to a temp file inside the *session* directory
# (``<work dir>/.kimix_cache/<session id>/tool_output``) and the tool returns a
# pointer message instead of a silently truncated blob.  The model can then
# ``read``/``grep`` the file to recover the content it lost.
_OUTPUT_DUMP_SUBDIR = "tool_output"
"""Sub-directory of the session directory holding oversized-output dumps."""

_OUTPUT_DUMP_MAX_FILES = 20
"""Number of dump files kept per session; older ones are pruned best-effort."""

_OUTPUT_DUMP_MAX_BYTES = 32 << 20
"""Hard ceiling for a single dump file (32 MiB), to bound disk usage."""

_output_dump_seq = 0
"""Monotonic counter used to name dump files (one sequence per process)."""
_OUTPUT_DUMP_LOCK = threading.Lock()


_READ_ONLY_BLOCKED_TOOLS: frozenset[str] = frozenset({
    "bash",
    "pwsh",
    "Run",
    "python",
    "edit",
    "write",
    "apply_patch",
    "ApplyPatch",
    "subagent",
    "interrupt_agent",
    "workflow",
    "job_output",
    "computer_use",
    "browser_use",
    "HashEdit",
    "mcp_invoke",
})
"""Tools that are forbidden when read_only=True."""

_READ_ONLY_ALLOWED_WRITES: frozenset[str] = frozenset(
    {"write_plan", "edit_plan", "WritePlan", "EditPlan"}
)

# High similarity threshold for auto-correcting a mistyped tool name.
# Only matches at or above this cutoff will be automatically redirected
# to the real tool (with a warning appended to the output).
_AUTO_CORRECT_CUTOFF = 0.75

# Sentinel: a dependency may legitimately be registered with a falsy value
# (e.g. ``{VFS: None}``), so ``dict.get`` cannot express "not registered".
_MISSING_DEPENDENCY = object()


def _lookup_dependency(annotation: Any, dependencies: dict[type[Any], Any]) -> Any:
    """Return the registered dependency for *annotation* or ``_MISSING_DEPENDENCY``.

    ``in`` / ``[]`` can raise ``TypeError`` for unhashable annotations (e.g. a
    weird typing construct or an evaluated annotation returning a list); those can
    never be dependency keys, so they simply count as "not registered".
    """
    try:
        return dependencies[annotation]
    except (KeyError, TypeError):
        return _MISSING_DEPENDENCY


def _resolve_string_annotation(
    annotation: str,
    module_globals: dict[str, Any],
    dep_localns: dict[str, type[Any]],
) -> Any:
    """Best-effort evaluation of one stringified ``__init__`` annotation.

    ``typing.get_type_hints`` resolves the whole signature at once and gives up
    entirely when a *single* parameter references an unresolvable name (e.g. a
    ``TYPE_CHECKING``-only type). Resolving per parameter keeps the injectable
    ones (``"Runtime | None"``, ``"Optional[Runtime]"``) working, and lets an
    ``"Any"`` parameter be recognized as non-injectable instead of raising
    ``NameError``-driven fallbacks.
    """
    namespace: dict[str, Any] = {
        **vars(typing),
        **module_globals,
        **dep_localns,
    }
    namespace.setdefault("None", None)
    try:
        return eval(annotation, namespace)  # noqa: S307 - annotations are source code, not user input
    except Exception:
        return annotation


def _unwrap_optional(annotation: Any) -> Any:
    """Return ``X`` for ``Optional[X]`` / ``X | None`` annotations, else *annotation*."""
    origin = typing.get_origin(annotation)
    # ``Annotated[X, ...]`` carries the dependency in its first argument.
    if origin is typing.Annotated:
        annotated_args = typing.get_args(annotation)
        if annotated_args:
            annotation = annotated_args[0]
            origin = typing.get_origin(annotation)
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


@dataclass(slots=True)
class OversizedOutputDump:
    """Where an oversized tool output was persisted (either field may be empty)."""

    display_path: str | None
    artifact_marker: str = ""


def _fold_text_preview_bytes(text: str, max_bytes: int) -> FoldPreview:
    """Fold *text* to a char budget whose UTF-8 encoding fits *max_bytes*.

    ``fold_text_preview`` works in characters while the toolset budget is in
    UTF-8 bytes.  Start from a char budget equal to the byte budget (ASCII
    fast path) and scale down when multi-byte characters expand past it.
    """
    budget = max(1, max_bytes)
    preview = fold_text_preview(text, budget)
    for _ in range(4):
        size = len(preview.text.encode("utf-8"))
        if size <= max_bytes:
            return preview
        budget = max(32, int(budget * max_bytes / max(1, size)) - 8)
        preview = fold_text_preview(text, budget)
    encoded = preview.text.encode("utf-8")
    if len(encoded) > max_bytes:
        cut = encoded[:max_bytes].decode("utf-8", errors="ignore")
        return FoldPreview(
            text=cut,
            original_chars=preview.original_chars,
            original_lines=preview.original_lines,
            head_chars=len(cut),
            tail_chars=0,
            truncated=True,
        )
    return preview


def _part_byte_size(part: ContentPart) -> int:
    """Return text byte size for output budget checks; media has its own budget."""
    if isinstance(part, TextPart):
        return len(part.text.encode("utf-8"))
    if isinstance(part, ThinkPart):
        return len(part.think.encode("utf-8"))
    if isinstance(part, (ImageURLPart, AudioURLPart, VideoURLPart)):
        # Media parts carry base64 data URLs; their own compression budget applies.
        return 0
    return 0

def _truncate_content_parts(parts: list[ContentPart], max_bytes: int) -> list[ContentPart]:
    """Return a prefix of ``parts`` whose total byte size does not exceed ``max_bytes``."""
    truncated: list[ContentPart] = []
    used = 0
    for part in parts:
        size = _part_byte_size(part)
        if used + size <= max_bytes:
            truncated.append(part)
            used += size
            continue
        room = max_bytes - used
        if room <= 0:
            break
        if isinstance(part, TextPart):
            piece = part.text.encode("utf-8")[:room].decode("utf-8", errors="ignore")
            if piece:
                truncated.append(TextPart(text=piece))
        elif isinstance(part, ThinkPart):
            piece = part.think.encode("utf-8")[:room].decode("utf-8", errors="ignore")
            if piece:
                truncated.append(ThinkPart(think=piece))
        break
    return truncated


def _output_to_dump_text(output: str | ContentPart | list[ContentPart]) -> str:
    """Flatten a tool output into plain text for dumping to a file.

    Text/Think parts are written verbatim; media parts keep their (possibly
    base64) URL so nothing is lost, preceded by a short marker line.
    """
    if isinstance(output, str):
        return output
    parts = output if isinstance(output, list) else [output]
    chunks: list[str] = []
    for index, part in enumerate(parts):
        if isinstance(part, TextPart):
            chunks.append(part.text)
        elif isinstance(part, ThinkPart):
            chunks.append(f"[think #{index}]\n{part.think}")
        elif isinstance(part, ImageURLPart):
            chunks.append(f"[image #{index}] {part.image_url.url}")
        elif isinstance(part, AudioURLPart):
            chunks.append(f"[audio #{index}] {part.audio_url.url}")
        elif isinstance(part, VideoURLPart):
            chunks.append(f"[video #{index}] {part.video_url.url}")
        else:
            chunks.append(str(part))
    return "\n".join(chunks)


def _store_output_artifact(
    session: Any,
    output: str | ContentPart | list[ContentPart],
    tool_name: str,
) -> str:
    """Persist an oversized output into the durable ArtifactStore (guarded).

    Returns the ``[artifact: ...]`` reference marker or ``""`` on any failure.
    """
    try:
        from kimi_cli.soul.artifact_store import (
            format_artifact_reference,
            get_artifact_store,
        )

        store = get_artifact_store(session)
        if store is None:
            return ""
        text = _output_to_dump_text(output)
        artifact_id = store.store_text(text, kind="tool_output", tool_name=tool_name)
        if not artifact_id:
            return ""
        meta = store.get_meta(artifact_id)
        if meta is None:
            return ""
        return format_artifact_reference(meta)
    except Exception:  # noqa: BLE001 — artifact storage must never break a tool call
        return ""


def _output_dump_dir(runtime: Runtime | None) -> Path | None:
    """Resolve the dump directory for the current session.

    That is ``<session dir>/tool_output``, where the session directory itself
    lives in the work directory's ``.kimix_cache`` (see ``Session.dir``).
    Returns ``None`` when no session is available (toolsets built without a
    runtime, e.g. in unit tests) or the directory cannot be created, in which
    case callers fall back to inline truncation.
    """
    session = getattr(runtime, "session", None)
    if session is None:
        return None
    try:
        session_dir = Path(str(session.dir))
        dump_dir = session_dir / _OUTPUT_DUMP_SUBDIR
        dump_dir.mkdir(parents=True, exist_ok=True)
    except Exception:  # no usable session dir: the caller truncates inline
        return None
    return dump_dir


def _write_output_dump(
    dump_dir: Path, output: str | ContentPart | list[ContentPart], tool_name: str
) -> Path | None:
    """Write the full oversized *output* into *dump_dir*. Returns the file path.

    The file name is ``<seq>-<pid>-<tool name>.txt`` (monotonic sequence per
    process, PID to avoid cross-process clashes).  Content beyond
    ``_OUTPUT_DUMP_MAX_BYTES`` is dropped with a trailing marker.  Old dumps are
    pruned so a session directory never accumulates hundreds of files.
    Best-effort: returns ``None`` on any I/O failure so the caller can fall back
    to truncation instead of losing the tool call.
    """
    global _output_dump_seq

    text = _output_to_dump_text(output)
    encoded = text.encode("utf-8", errors="replace")
    cut = len(encoded) > _OUTPUT_DUMP_MAX_BYTES
    if cut:
        encoded = encoded[:_OUTPUT_DUMP_MAX_BYTES] + (
            f"\n\n[dump cut at {_OUTPUT_DUMP_MAX_BYTES} bytes; "
            "the remainder was discarded]\n".encode()
        )

    slug = re.sub(r"[^A-Za-z0-9_.-]", "_", tool_name)[:40] or "tool"
    path: Path | None = None
    try:
        with _OUTPUT_DUMP_LOCK:
            for _ in range(100):
                _output_dump_seq += 1
                candidate = (
                    dump_dir / f"{_output_dump_seq:04d}-{os.getpid()}-{slug}.txt"
                )
                if not candidate.exists():
                    path = candidate
                    break
            if path is None:
                return None
            path.write_bytes(encoded)
    except OSError as exc:
        logger.warning(
            "Failed to dump oversized output of tool {tool_name}: {error}",
            tool_name=tool_name,
            error=exc,
        )
        return None
    if cut:
        logger.info(
            "Oversized output of tool {tool_name} cut at {limit} bytes when dumping to {path}",
            tool_name=tool_name,
            limit=_OUTPUT_DUMP_MAX_BYTES,
            path=path,
        )
    _prune_output_dumps(dump_dir, keep=path)
    return path


def _prune_output_dumps(dump_dir: Path, keep: Path | None = None) -> None:
    """Keep only the newest ``_OUTPUT_DUMP_MAX_FILES`` dumps (best-effort)."""
    try:
        files = [p for p in dump_dir.glob("*.txt") if p.is_file() and p != keep]
        if len(files) < _OUTPUT_DUMP_MAX_FILES:
            return
        files.sort(key=lambda p: (p.stat().st_mtime, p.name))
        for stale in files[: len(files) - _OUTPUT_DUMP_MAX_FILES + 1]:
            with contextlib.suppress(OSError):
                stale.unlink()
    except OSError:
        pass


def _display_dump_path(path: Path, work_dir: object | None = None) -> str:
    """Short, forward-slashed display form of *path*.

    Preferred relative form is against the session work dir (how the model's
    read tool resolves relative paths), then cwd, then absolute.
    """
    relative = None
    bases: list[Path] = []
    if work_dir is not None:
        with suppress(Exception):
            bases.append(Path(str(work_dir)).resolve())
    with suppress(Exception):
        bases.append(Path.cwd().resolve())
    for base in bases:
        try:
            relative = path.resolve().relative_to(base)
            break
        except Exception:
            continue
    if relative is None:
        return str(path).replace("\\", "/")
    return str(relative).replace("\\", "/")


# ── Layer 1 belt-and-suspenders micro-compression ──────

# TextParts below this size are not worth the compression pipeline.
_MICRO_COMPRESS_MIN_TEXT = 2_000

def _looks_like_readfile_text(text: str) -> bool:
    """True when *text* is ReadFile-style (every substantial line is ``N\t…``)."""
    return _looks_like_readfile_output(text)


def _prefilter_tool_result_text(text: str, tool_name: str) -> str:
    """Apply KimiX's stricter prefilter to arbitrary process output.

    ``kimi-cli-x`` can also be installed without the outer ``kimix`` package;
    in that configuration the existing general sanitizer remains the fallback.
    The import is local to avoid a ``kimix.utils`` / ``KimiToolset`` import
    cycle during application startup.
    """
    try:
        from kimix.utils.prompt_str import prefilter_tool_result
    except ModuleNotFoundError as exc:
        if exc.name and (exc.name == "kimix" or exc.name.startswith("kimix.")):
            return text
        raise
    return prefilter_tool_result(text, tool_name=tool_name)


def _strip_invalid_surrogates(text: str) -> str:
    """Strip only invalid/lone UTF-16 surrogates, leaving everything else verbatim.

    Unlike ``sanitize_for_tokenizer`` this does no NFC normalization, no
    whitespace trimming, no noncharacter/control stripping and no
    ``max_repeat=100`` repeat collapsing (120 ``=`` characters stay 120).
    """
    return _SURROGATE_RE.sub("", text)


def _sanitize_tool_output_text(text: str) -> str:
    """Sanitize tool-output text without eating the first line's padding.

    ``sanitize_for_tokenizer`` strips leading/trailing whitespace of the
    whole blob.  For column-aligned output (e.g. ReadFile's
    ``{line_no:6d}\t`` rows, ``" 11\t…\n 12\t…"``) that removes the padding of
    the FIRST row only — continuation rows keep theirs — so a ranged read
    renders misaligned.  Re-attach the original leading horizontal whitespace
    after sanitizing; trailing whitespace stays stripped.
    """
    lead = text[: len(text) - len(text.lstrip(" \t"))]
    sanitized = sanitize_for_tokenizer(text)
    if lead and sanitized and not sanitized.startswith((" ", "\t")):
        sanitized = lead + sanitized
    return sanitized


def _micro_compress_parts(parts: list[ContentPart]) -> list[ContentPart]:
    """Belt-and-suspenders micro-compression for tools that do not integrate
    Layer 0 directly.

    Rewrites ``TextPart``(s) whose text exceeds :data:`_MICRO_COMPRESS_MIN_TEXT`
    characters.  ``<system>`` metadata parts and non-text parts are preserved
    untouched.  ReadFile-style (line-numbered) text is treated as ``code`` so
    indentation and the destructive whitespace/prefix stages stay disabled.

    Idempotent — re-running on already-compressed text is a no-op.
    """
    result: list[ContentPart] = []
    for part in parts:
        if isinstance(part, TextPart) and len(part.text) >= _MICRO_COMPRESS_MIN_TEXT:
            text = part.text
            if text.strip().startswith("<system>"):
                result.append(part)
                continue
            kind = "code" if _looks_like_readfile_text(text) else "log"
            compressed = _mc_compress_str(
                text, kind=kind, config=MicroCompressConfig()
            )
            if len(compressed) < len(text):
                result.append(TextPart(text=compressed))
                continue
        result.append(part)
    return result


def set_session_id(sid: str) -> None:
    _current_session_id.set(sid)


def get_session_id() -> str:
    return _current_session_id.get()


def _get_session_id() -> str:
    return _current_session_id.get()


def get_current_tool_call_or_none() -> ToolCall | None:
    """
    Get the current tool call or None.
    Expect to be not None when called from a `__call__` method of a tool.
    """
    return current_tool_call.get()


type ToolType = CallableTool | CallableTool2[Any]
type ToolCallKey = tuple[str, str]


if TYPE_CHECKING:

    def type_check(kimi_toolset: KimiToolset):
        _: Toolset = kimi_toolset


def _collect_candidates(
    tool_name: str,
    valid_names: Iterable[str],
    redirects: dict[str, str] | None = None,
) -> list[str]:
    """
    Collect candidate real tool names for a hallucinated tool name, ordered by confidence:

    1. Redirect map match (highest confidence — human-curated).
    2. ``normalize_tool_name`` exact match (case/separator fold).
    3. Fuzzy string match candidates (from ``fuzzy_match_tool_name``).

    Deduplicates while preserving priority order.
    """
    from kosong.tooling import fuzzy_match_tool_name

    seen: set[str] = set()
    result: list[str] = []

    norm_name = normalize_tool_name(tool_name)

    # 1. Redirect map (pre-normalized keys)
    if redirects:
        redirected = redirects.get(norm_name)
        if redirected is not None and redirected in valid_names:
            if redirected not in seen:
                result.append(redirected)
                seen.add(redirected)

    # 2. normalize_tool_name exact match against valid names
    for name in valid_names:
        if normalize_tool_name(name) == norm_name and name not in seen:
            result.append(name)
            seen.add(name)

    # 3. Fuzzy matches
    fuzzy = fuzzy_match_tool_name(tool_name, valid_names, n=5, cutoff=0.5)
    for name in fuzzy:
        if name not in seen:
            result.append(name)
            seen.add(name)

    return result


# ── Pre-computed platform-aware normalized redirect map ──
# Built once at module load time instead of on every unknown-tool call
# in ``KimiToolset.handle()``.  ``sys.platform`` is immutable for the
# lifetime of the process, so the result is deterministic.
def _build_platform_redirects() -> dict[str, str]:
    """Build the platform-aware normalized redirect map."""
    _redirects = dict(TOOL_NAME_REDIRECTS)

    # Todo tree tool: common LLM variants, plus the retired names of the two
    # tools that were merged into `todo_list`. The retired names are built from
    # parts so that no removed tool name appears in this source while sessions
    # recorded before the merge still resolve.
    _redirects.update({
        "SubTodo": "todo_list",
        "TodoChild": "todo_list",
        "TodoAdd": "todo_list",
        "AddSubTodo": "todo_list",
        "TodoDetail": "todo_list",
        "TodoEdit": "todo_list",
        "SubTask": "todo_list",
        "AddTask": "todo_list",
        "TaskDetail": "todo_list",
        "TaskSub": "todo_list",
        "TodoTree": "todo_list",
        "TodoStack": "todo_list",
        "TodoHierarchy": "todo_list",
        "TodoPlan": "todo_list",
        "TaskList": "todo_list",
        "UpdateTodo": "todo_list",
        "SetTodo": "todo_list",
        "TodoListSub": "todo_list",
        **{_legacy: "todo_list" for _legacy in RETIRED_TODO_TOOL_NAMES},
        # Legacy tool-name redirects (old names -> report canonical names).
        "ReadFile": "read",
        "OpenFile": "read",
        "ViewFile": "read",
        "CatFile": "read",
        "ShowFile": "read",
        "FileRead": "read",
        "ReadText": "read",
        "ReadCode": "read",
        "ReadFiles": "read",
        "Open": "read",
        "View": "read",
        "Cat": "read",
        "WriteFile": "write",
        "CreateFile": "write",
        "NewFile": "write",
        "SaveFile": "write",
        "FileWrite": "write",
        "WriteText": "write",
        "Save": "write",
        "Create": "write",
        "EditFile": "edit",
        "ModifyFile": "edit",
        "PatchFile": "edit",
        "ReplaceFile": "edit",
        "UpdateFile": "edit",
        "FileEdit": "edit",
        "Patch": "edit",
        "Modify": "edit",
        "Grep": "grep",
        "SearchCode": "grep",
        "SearchText": "grep",
        "FindText": "grep",
        "GrepFiles": "grep",
        "CodeSearch": "grep",
        "Rg": "grep",
        "Ripgrep": "grep",
        "ReadMediaFile": "read_image",
        "ReadImage": "read_image",
        "ViewImage": "read_image",
        "ImageRead": "read_image",
        "ReadMedia": "read_image",
        "ViewMedia": "read_image",
        "ReadPicture": "read_image",
        "ShowImage": "read_image",
        "SearchWeb": "web_search",
        "WebSearch": "web_search",
        "SearchInternet": "web_search",
        "InternetSearch": "web_search",
        "WebQuery": "web_search",
        "Google": "web_search",
        "Bing": "web_search",
        "FetchURL": "fetch_url",
        "FetchUrl": "fetch_url",
        "WebFetch": "fetch_url",
        "UrlFetch": "fetch_url",
        "HttpFetch": "fetch_url",
        "FetchPage": "fetch_url",
        "PageFetch": "fetch_url",
        "WebExtract": "web_extract",
        "ExtractWeb": "web_extract",
        "UrlExtract": "web_extract",
        "ExtractUrl": "web_extract",
        "ExtractUrls": "web_extract",
        "PageExtract": "web_extract",
        "ExtractPage": "web_extract",
        "FetchContent": "web_extract",
        "ReadUrls": "web_extract",
        "ReadURLs": "web_extract",
        "WebFetchContent": "web_extract",
        "Agent": "subagent",
        "SubAgent": "subagent",
        "SpawnAgent": "subagent",
        "LaunchAgent": "subagent",
        "RunAgent": "subagent",
        "AgentTool": "subagent",
        "CreateAgent": "subagent",
        "Delegate": "subagent",
            "AskUser": "AskUserQuestion",
        "AskQuestion": "AskUserQuestion",
        "QuestionUser": "AskUserQuestion",
        "UserQuestion": "AskUserQuestion",
        "PromptUser": "AskUserQuestion",
        "GetUserInput": "AskUserQuestion",
        "AgentList": "list_agents",
        "ListAgents": "list_agents",
        "ListAgent": "list_agents",
        "Agents": "list_agents",
        "AgentClose": "interrupt_agent",
        "InterruptAgent": "interrupt_agent",
        "CloseAgent": "interrupt_agent",
        "StopAgent": "interrupt_agent",
        "KillAgent": "interrupt_agent",
        "TaskOutput": "job_output",
        "JobOutput": "job_output",
        "GetJobOutput": "job_output",
        "ReadJobOutput": "job_output",
        "BackgroundOutput": "job_output",
        "TodoList": "todo_list",
        "Todo": "todo_list",
        "Todos": "todo_list",
        # Plan file tools (kimi_cli.tools.note): the tools were renamed from the
        # CamelCase class names to snake_case tool names (mirroring
        # read/write/edit).  Redirect every plausible LLM spelling - the old
        # class names, snake/kebab/camel variants and common synonyms - to the
        # canonical snake_case names.  ``normalize_tool_name`` folds case and
        # separators, so ``write_plan`` / ``WRITE_PLAN`` / ``WritePlan`` all
        # share one key here.
        "WritePlan": "write_plan",
        "ReadPlan": "read_plan",
        "EditPlan": "edit_plan",
        "PlanWrite": "write_plan",
        "PlanRead": "read_plan",
        "PlanEdit": "edit_plan",
        "WritePlanFile": "write_plan",
        "ReadPlanFile": "read_plan",
        "EditPlanFile": "edit_plan",
        "SavePlan": "write_plan",
        "CreatePlan": "write_plan",
        "NewPlan": "write_plan",
        "StorePlan": "write_plan",
        "OverwritePlan": "write_plan",
        "ViewPlan": "read_plan",
        "OpenPlan": "read_plan",
        "ShowPlan": "read_plan",
        "PlanView": "read_plan",
        "UpdatePlan": "edit_plan",
        "ModifyPlan": "edit_plan",
        "PatchPlan": "edit_plan",
        "RevisePlan": "edit_plan",
        "PlanUpdate": "edit_plan",
        "PlanPatch": "edit_plan",
        "PlanModify": "edit_plan",
        "PlanEditor": "edit_plan",
        "AgentSwarm": "workflow",
        "Swarm": "workflow",
        "MultiAgent": "workflow",
        "AgentGroup": "workflow",
        "RunWorkflow": "workflow",
        "Python": "python",
        "Py": "python",
        "RunPython": "python",
        "PythonCode": "python",
        "ExecPython": "python",
        "RunPy": "python",
        "PyRun": "python",
    })

    if sys.platform == "win32":
        # Windows: redirect all shell names to pwsh.
        _redirects.update({
            "bash": "pwsh",
            "Shell": "pwsh",
            "Terminal": "pwsh",
            "Cmd": "pwsh",
            "Command": "pwsh",
            "Run": "pwsh",
            "Execute": "pwsh",
            "Exec": "pwsh",
            "RunCommand": "pwsh",
            "RunShell": "pwsh",
            "ShellRun": "pwsh",
            "Sh": "pwsh",
            "Zsh": "pwsh",
            "ShellCommand": "pwsh",
            "BashCommand": "pwsh",
            "Powershell": "pwsh",
            "PowerShell": "pwsh",
            "Pwsh": "pwsh",
            "PS": "pwsh",
        })
    else:
        # POSIX (Linux/macOS): PowerShell references and generic shells → bash
        _redirects.update({
            "Powershell": "bash",
            "PowerShell": "bash",
            "Pwsh": "bash",
            "PS": "bash",
            "Shell": "bash",
            "Terminal": "bash",
            "Cmd": "bash",
            "Command": "bash",
            "Run": "bash",
            "Execute": "bash",
            "Exec": "bash",
            "RunCommand": "bash",
            "RunShell": "bash",
            "ShellRun": "bash",
            "Sh": "bash",
            "Zsh": "bash",
            "ShellCommand": "bash",
            "BashCommand": "bash",
        })

    return {
        normalize_tool_name(k): v
        for k, v in _redirects.items()
        if k != v  # skip self-mapping entries (handled by exact match)
    }


_PLATFORM_REDIRECTS_NORM: dict[str, str] = _build_platform_redirects()


# ── Common argument-format hallucination repairs ──
# LLMs sometimes double-wrap the argument object (e.g. {"arguments": {...}})
# or serialize the entire object as a string.  These helpers recover those
# shapes before the arguments are validated against the tool schema.


def _unwrap_nested_arguments(arguments: JsonType) -> JsonType:
    """Unwrap arguments nested inside {"arguments": ...} or {"args": ...}."""
    if not isinstance(arguments, dict):
        return arguments
    keys = set(arguments.keys())
    if keys <= {"arguments", "args"} and len(arguments) == 1:
        inner = next(iter(arguments.values()))
        if isinstance(inner, (dict, list, str)):
            return inner
    return arguments


def _parse_stringified_arguments(arguments: JsonType) -> JsonType:
    """Parse a stringified JSON object/array that the LLM put in the arguments field."""
    if not isinstance(arguments, str):
        return arguments
    stripped = arguments.strip()
    if not stripped or stripped[0] not in ("{", "["):
        return arguments
    try:
        parsed = orjson.loads(stripped)
    except orjson.JSONDecodeError:
        try:
            from kosong.utils.jsonx import loads_relaxed

            parsed = loads_relaxed(stripped)
        except Exception:
            return arguments
    return parsed if isinstance(parsed, (dict, list)) else arguments


def _repair_argument_format(arguments: JsonType) -> JsonType:
    """Apply argument-format anti-hallucination repairs.

    Kept as a public/back-compat helper; the live tool path uses
    ``_parse_stringified_arguments`` plus schema-aware ``_maybe_unwrap_nested_arguments``
    so a legitimate sole ``arguments``/``args`` schema is not corrupted.
    """
    arguments = _unwrap_nested_arguments(arguments)
    arguments = _parse_stringified_arguments(arguments)
    arguments = _unwrap_nested_arguments(arguments)
    return arguments


def _declared_tool_argument_names(tool: object) -> set[str]:
    """Names accepted by a tool's schema (best effort)."""
    names: set[str] = set()
    params = getattr(tool, "params", None)
    fields = getattr(params, "model_fields", None)
    if isinstance(fields, dict):
        names.update(str(name) for name in fields)
    for schema_holder in (tool, getattr(tool, "base", None)):
        parameters = getattr(schema_holder, "parameters", None)
        if isinstance(parameters, dict):
            properties = parameters.get("properties")
            if isinstance(properties, dict):
                names.update(str(name) for name in properties)
    return names


def _maybe_unwrap_nested_arguments(arguments: JsonType, tool: object) -> JsonType:
    if not isinstance(arguments, dict):
        return arguments
    keys = set(arguments)
    if not (keys <= {"arguments", "args"} and len(arguments) == 1):
        return arguments
    # A tool whose schema legitimately declares `arguments`/`args` must not be
    # unwrapped (common in MCP/plugin wrappers).
    if keys & _declared_tool_argument_names(tool):
        return arguments
    return _unwrap_nested_arguments(arguments)

# ── Todo tool argument fuzzy repair ────────────────────────────────────
# LLM backends frequently shape todo arguments in natural-language style
# instead of the declared JSON schema, e.g. a single `{"task": "..."}`
# where `todos`/`title` is expected, or a bare-string todo list.  These
# repairs are scoped to the canonical todo tools and only rewrite keys when
# the schema-preferred key is absent, so well-formed calls pass through
# untouched.  Field-name synonyms inside nested items are handled by the
# per-tool `field_aliases` (see kimi_cli/tools/todo/__init__.py); this
# layer handles the top-level shape that the flat alias map cannot express.

_TODO_ITEM_TITLE_KEYS: frozenset[str] = frozenset({"task", "todo", "item", "name"})
# Any key that carries a list of items: the canonical one plus the retired
# batch/lookup spellings the model still reaches for.
_TODO_BATCH_KEYS: frozenset[str] = frozenset(
    {
        "todos",
        "items",
        "list",
        "tasks",
        "entries",
        "updates",
        "edits",
        "changes",
        "operations",
        "actions",
        "modifications",
        "batch",
    }
)


def _looks_like_json_text(value: str) -> bool:
    """True when a string starts with a JSON object/array opener."""
    stripped = value.strip()
    return bool(stripped) and stripped[0] in ("{", "[")


def _wrap_todo_item(value: Any) -> Any:
    """Wrap a bare todo value into a schema-valid item dict.

    A bare string becomes ``{"title": <value>}``. ``status`` is deliberately
    *not* injected: with one item shape shared by writes and edits, a forced
    ``pending`` would reset an existing item's status on a name-only edit; the
    model supplies the default for creations instead. JSON strings are left
    untouched so the existing JSON-string repair can parse them.
    """
    if isinstance(value, str) and not _looks_like_json_text(value):
        return {"title": value}
    return value


def _repair_todo_list_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Fuzzy-repair the top-level argument shape of the single todo tool.

    The item list may arrive under any retired batch key, as a bare string, as a
    single object, or as a list of bare strings; a single item may also arrive as
    a singular ``task``/``todo``/``item``/``name`` key. Everything is folded onto
    ``todos=[...]`` with ``title`` keys. The retired top-level single-edit form
    (``title=..., status=...``) is left to the params model itself, which folds
    it into one merge item without mutating the caller's dict.
    """
    batch_key = next((key for key in _TODO_BATCH_KEYS if key in arguments), None)
    if batch_key is not None:
        value: Any = arguments[batch_key]
        if isinstance(value, str) and not _looks_like_json_text(value):
            value = [{"title": value}]
        elif isinstance(value, list):
            value = [_wrap_todo_item(item) for item in value]
        elif isinstance(value, dict):
            value = [_wrap_todo_item(value)]
        if batch_key != "todos":
            del arguments[batch_key]
        arguments["todos"] = value
        return arguments

    for key in _TODO_ITEM_TITLE_KEYS:
        if key not in arguments:
            continue
        raw = arguments.pop(key)
        item: dict[str, Any] = {"title": raw} if isinstance(raw, str) else dict(raw)
        for extra in ("status", "rename_to", "complete", "parent"):
            if extra in arguments and extra not in item:
                item[extra] = arguments.pop(extra)
        arguments["todos"] = [item]
        return arguments
    return arguments


def _repair_todo_arguments(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Apply todo-tool-specific fuzzy argument repairs.

    Scoped to the single todo tool and to the retired names of the tools it
    replaced (a session recorded before the merge still calls them). Only
    rewrites keys when the schema-preferred key is absent; returns the input
    unchanged otherwise.
    """
    if not isinstance(arguments, dict) or not arguments:
        return arguments
    if tool_name == "todo_list" or tool_name in RETIRED_TODO_TOOL_NAMES:
        return _repair_todo_list_arguments(arguments)
    return arguments


# ── Repeat / cycle detection ────────────────────────────────────────────────
# Three independent ladders.  Each one is keyed on the exact
# ``(tool name, canonical arguments)`` pair wherever a repeat is implied, so
# reusing a tool with *different* arguments is tracked separately from an
# identical replay.
#
#   1. adjacent streak — the same call repeated back to back
#      (remind at 5 / 10 / 15, stop at 20);
#   2. different args  — one tool called many times with distinct arguments
#      (remind at 35 / 45 / 55, stop at 70);
#   3. per-key cycle   — one exact call reappearing across the turn inside a
#      cycle of at most ``_MAX_CYCLE_LENGTH`` calls (remind at 3, stop at 6).
#      A cycle of 6+ calls keeps the per-key counter at zero.
#
# A non-empty thinking block between two tool calls clears every counter (see
# ``KimiToolset.reset_loop_detectors``), so nothing is ever detected across a
# reasoned step.

# 1. Adjacent identical calls.
_STREAK_REMINDER_AT = 5
_STREAK_REMINDER_2_AT = 10
_STREAK_REMINDER_3_AT = 15
_STREAK_FORCE_STOP = 20

# 2. One tool called with different arguments: distinct work, but grinding.
_DIFF_ARGS_REMINDER_AT = 35
_DIFF_ARGS_REMINDER_2_AT = 45
_DIFF_ARGS_REMINDER_3_AT = 55
_DIFF_ARGS_FORCE_STOP = 70

# 3. The same exact call reappearing inside a short cycle.
_MAX_CYCLE_LENGTH = 5
"""A cycle longer than this (6+ calls) keeps every per-key counter at zero."""
_CYCLE_REMINDER_AT = 3
_CYCLE_FORCE_STOP = 6

# 4. Identical failing tool results (same call key + same normalized error
# signature) repeating across steps. A reasoning (thinking) block does NOT
# reset this ladder: thinking between identical failures is not progress.
_IDENTICAL_FAILURE_WARN_AT = 3
_IDENTICAL_FAILURE_STOP_AT = 5


def _make_identical_failure_warning(tool_name: str, count: int) -> str:
    return (
        "\n\n<system-reminder>\n"
        f"Repeated identical failure: '{tool_name}' failed {count} times in a row "
        "with the same error (reasoning does not change a failing result). "
        "Change the approach or inputs instead of retrying the same call; "
        f"the turn is stopped at {_IDENTICAL_FAILURE_STOP_AT} identical failures.\n"
        "</system-reminder>"
    )


def _make_identical_failure_stop_text(tool_name: str, count: int) -> str:
    return (
        "\n\n<system-reminder>\n"
        f"Repeated identical failure loop detected: '{tool_name}' failed {count} "
        "times with the same error. Stop all tool calls. Return a text-only "
        "summary of what is failing and what is needed next.\n"
        "</system-reminder>"
    )


def _normalize_failure_signature(return_value: Any) -> str:
    """Normalize a failing tool result to a stable comparison signature."""
    message = getattr(return_value, "message", "") or ""
    brief = getattr(return_value, "brief", "") or ""
    output = getattr(return_value, "output", "")
    if not isinstance(output, str):
        try:
            output = " ".join(
                str(getattr(part, "text", ""))
                for part in output
                if getattr(part, "text", None)
            )
        except Exception:
            output = str(output)
    # Loop/dedup reminders injected by handle() are not part of the failure
    # itself: strip them so repeated steps keep comparing the same signature.
    output = re.sub(
        r"\n\n<system-(?:reminder|warning)>.*?</system-(?:reminder|warning)>",
        "",
        output,
        flags=re.DOTALL,
    )
    raw = f"{brief}\n{message}\n{output[:400]}"
    normalized = re.sub(r"\s+", " ", raw).strip().lower()
    # Collapse volatile numbers (line/column/offset/timing) so the same failure
    # at a shifted line still counts as the same identical failure.
    normalized = re.sub(r"\d+", "#", normalized)
    return normalized[:500]

_STREAK_REMINDER_TEXT = (
    "\n\n<system-reminder>\n"
    "Stop repeating the same tool call with identical parameters. "
    "Try a different method or finish."
    "\n</system-reminder>"
)


def _make_streak_reminder_2(tool_name: str, streak: int, canonical_args: str) -> str:
    return (
        "\n\n<system-reminder>\n"
        "Repeated identical call:\n"
        f"- tool: {tool_name}\n"
        f"- repeated_times: {streak}\n"
        f"- arguments: {canonical_args}\n"
        "Stop repeating. Choose a different action or finish."
        "\n</system-reminder>"
    )


def _make_streak_reminder_3(tool_name: str, streak: int) -> str:
    return (
        "\n\n<system-reminder>\n"
        f"Repeated-call loop: '{tool_name}' called {streak} times in a row with "
        "identical parameters. "
        f"The turn is stopped at {_STREAK_FORCE_STOP} repetitions. "
        "Stop all tool calls and finish."
        "\n</system-reminder>"
    )


def _make_streak_stop_text(tool_name: str, streak: int) -> str:
    return (
        "\n\n<system-reminder>\n"
        f"Repeated-call loop detected: '{tool_name}' called {streak} times in a row "
        "with identical parameters. Stop all tool calls. "
        "Return a text-only summary of the problem and what is needed next."
        "\n</system-reminder>"
    )


_DIFF_ARGS_REMINDER_TEXT = (
    "\n\n<system-reminder>\n"
    "Same tool called repeatedly with different args. Change approach or finish."
    "\n</system-reminder>"
)


def _make_diff_args_reminder_2(tool_name: str, call_count: int) -> str:
    return (
        "\n\n<system-reminder>\n"
        f"'{tool_name}' called {call_count} times with different args. "
        "Stop or finish."
        "\n</system-reminder>"
    )


def _make_diff_args_reminder_3(tool_name: str, call_count: int) -> str:
    return (
        "\n\n<system-reminder>\n"
        f"'{tool_name}' called {call_count} times. Stop now. "
        "Change approach or finish."
        "\n</system-reminder>"
    )


def _make_diff_args_stop_text(tool_name: str, call_count: int) -> str:
    return (
        "\n\n<system-reminder>\n"
        f"'{tool_name}' called {call_count} times this turn with different "
        "arguments. Stop all tool calls and summarize what is left."
        "\n</system-reminder>"
    )


def _make_cycle_reminder_text(tool_name: str, cycle_count: int) -> str:
    return (
        "\n\n<system-reminder>\n"
        f"'{tool_name}' has already run {cycle_count} times this turn with "
        "identical arguments. Use the existing result or change approach; "
        f"the turn is stopped at {_CYCLE_FORCE_STOP} repetitions."
        "\n</system-reminder>"
    )


def _make_cycle_stop_text(tool_name: str, cycle_count: int) -> str:
    return (
        "\n\n<system-reminder>\n"
        f"Repeated-call loop detected: '{tool_name}' already ran {cycle_count} times "
        "this turn with identical arguments. Stop all tool calls. "
        "Return a text-only summary of the problem and what is needed next."
        "\n</system-reminder>"
    )


def _adjacent_streak(history: Sequence[ToolCallKey]) -> int:
    """Length of the identical-call run ending at the last call (``>= 1``)."""
    if not history:
        return 0
    last = history[-1]
    streak = 0
    for call_key in reversed(history):
        if call_key != last:
            break
        streak += 1
        if streak > _STREAK_FORCE_STOP:
            # Past the force-stop threshold the exact length no longer matters.
            break
    return streak


def _cycle_occurrences(history: Sequence[ToolCallKey], call_key: ToolCallKey) -> int:
    """Occurrences of *call_key* in a tight run ending at the last call.

    Only occurrences separated by at most ``_MAX_CYCLE_LENGTH`` calls are
    counted: a call repeating after 6+ other calls is a wide tool rotation, not
    a cycle, so its per-key counter stays at zero.  The scan is bounded by the
    window needed for ``_CYCLE_FORCE_STOP`` tight occurrences (a few dozen
    entries), never by the length of the turn.
    """
    window = _MAX_CYCLE_LENGTH * (_CYCLE_FORCE_STOP - 1) + 1
    stop = max(-1, len(history) - 1 - window)
    count = 0
    previous: int | None = None
    for index in range(len(history) - 1, stop, -1):
        if history[index] != call_key:
            continue
        if previous is not None and previous - index > _MAX_CYCLE_LENGTH:
            break
        count += 1
        previous = index
        if count > _CYCLE_FORCE_STOP:
            # Past the force-stop threshold the exact count no longer matters.
            break
    return count


def _has_reasoning_parts(parts: Iterable[ContentPart]) -> bool:
    """True when the assistant content carries any non-empty thinking block.

    A model that emits a reasoning block between tool calls is making
    progress, so the infinity-loop detectors must not treat its identical or
    cycling tool calls as a loop.  Empty ``ThinkPart``(s) (e.g. a provider
    placeholder that carried no actual reasoning) do not count.
    """
    return any(
        isinstance(part, ThinkPart) and bool(part.think)
        for part in parts
    )


# Soft nudge for very long turns.  Instead of force-stopping the session, we
# remind the model how many tools it has called so it can decide to finish.
# It counts *calls* across all tools (not repetitions of one call), so it stays
# silent through work the ladders above already bound.
_TURN_TOTAL_REMINDER_START = 200
_TURN_TOTAL_REMINDER_INTERVAL = 100


def _make_turn_total_reminder(total_calls: int) -> str:
    return (
        "\n\n<system-reminder>\n"
        f"This turn has made {total_calls} tool calls. "
        "Finish, or make sure every further call is needed."
        "\n</system-reminder>"
    )


# Tools whose identical repeated calls are legitimate *actions*, not a reasoning
# loop: clicking the same GUI control twice is a real user action (a toggle, an
# increment, a retry of a rejected submit), so ``browser_use``/``computer_use``
# traffic interleaves identical calls by design.  Counting those as an
# interleaved cycle injected "This tool call already ran earlier this turn" into
# receipts that were ``ok:true`` and had in fact executed (observed live in a
# browser_use corpus run, where it contradicted the run's own evidence).  The
# action tools are therefore exempt from the per-key cycle ladder; the adjacent
# streak and different-args ladders still bound a genuinely stuck GUI loop.
_ACTION_TOOL_NAMES: frozenset[str] = frozenset({"browser_use", "computer_use"})


def _is_action_tool(tool_name: str) -> bool:
    """True for tools whose repeated identical calls are side effects, not loops."""
    leaf = tool_name.replace(":", ".").rsplit(".", 1)[-1]
    return leaf in _ACTION_TOOL_NAMES


def _sort_json_value(value: object) -> object:
    """Recursively sort JSON values for canonical serialization (shim-owned)."""
    return _compat_codec()._sort_json_value(value)


def _canonical_tool_arguments(arguments: Any) -> str:
    try:
        return orjson.dumps(
            _sort_json_value(arguments),
        ).decode("utf-8")
    except (TypeError, ValueError):
        return str(arguments)


def _canonical_tool_arguments_text(arguments: str) -> str:
    try:
        return _canonical_tool_arguments(orjson.loads(arguments))
    except orjson.JSONDecodeError:
        return arguments


def _normalize_call_key(tool_name: str, arguments: str) -> ToolCallKey:
    return (tool_name, _canonical_tool_arguments_text(arguments))


def _append_reminder_to_return_value(
    return_value: Any, reminder_text: str
) -> Any:
    """Append dedup reminder text to a ToolReturnValue output."""
    from kosong.tooling import ToolReturnValue

    if not isinstance(return_value, ToolReturnValue):
        return return_value

    output = return_value.output

    if isinstance(output, str):
        new_output = output + reminder_text
    else:
        new_output = list(output)
        if new_output and isinstance(new_output[-1], TextPart):
            new_output[-1] = TextPart(text=new_output[-1].text + reminder_text)
        else:
            new_output.append(TextPart(text=reminder_text))

    return return_value.model_copy(update={"output": new_output})


def _format_repair_system_warning(notes: list[str]) -> str | None:
    """Combine name/arg repair notes into ONE model-visible <system-warning> block (or None)."""
    uniq = list(dict.fromkeys(n for n in notes if n))
    if not uniq:
        return None
    if len(uniq) == 1:
        body = uniq[0]
        return f"\n\n<system-warning>\n{body}\n</system-warning>"
    items = "\n".join(f"- {n}" for n in uniq)
    return f"\n\n<system-warning>\nRepair notes for this call:\n{items}\n</system-warning>"


def _append_text_preserving_exit_code(rv: Any, suffix_text: str) -> Any:
    """Append suffix text to a ToolReturnValue without breaking trailing `Exit code: N` line."""
    if not suffix_text or not isinstance(rv, ToolReturnValue):
        return rv
    output = rv.output
    if isinstance(output, str):
        m = re.search(r"(?:^|\n)(Exit code: -?\d+)\s*$", output)
        if m:
            body = output[: m.start()].rstrip("\n")
            exit_line = m.group(1)
            if body:
                merged = f"{body}{suffix_text}\n{exit_line}"
            else:
                merged = f"{suffix_text.lstrip()}\n{exit_line}"
        else:
            merged = output + suffix_text
        return rv.model_copy(update={"output": merged})
    # Non-str (list of parts): reuse existing helper's last-TextPart append semantics.
    return _append_reminder_to_return_value(rv, suffix_text)


# ── Unsupported tool-call argument detection ────────────────────────────────
# When a tool call carries argument keys the called tool does not support,
# pydantic already ignores them (extra="ignore") or kosong's argument repair
# strips them (extra="forbid") — the call succeeds and the key silently
# vanishes. The helpers below *detect* such keys so handle() can append a
# <system-warning> naming them to the tool result and log a server-side
# warning. Detection NEVER mutates the arguments dict: several params models
# consume undeclared top-level keys in mode="before" validators (every such
# key known today is listed in _LEGACY_ARGUMENT_KEYS below), and plugin models
# may declare their own shadow keys via the ``accepted_extra_arguments`` class
# attribute. A false negative (a legacy key sent to an unrelated tool ⇒ no
# warning) is harmless; false positives are what the allowlist exists to
# prevent.
#
# To declare shadow keys on a plugin params model without editing the toolset:
#     class MyParams(BaseModel):
#         model_config = ConfigDict(extra="ignore")
#         accepted_extra_arguments: ClassVar[tuple[str, ...]] = ("shadow_key",)
_UNSUPPORTED_ARGS_MAX_LISTED = 5

# Documented legacy-shape argument keys consumed by mode="before" validators
# or by the toolset's todo argument repair, but NOT declared as pydantic fields
# or aliases. Each entry names its consumer so the list stays auditable.
_LEGACY_ARGUMENT_KEYS: frozenset[str] = frozenset(
    {
        # normalize_mode_validator (tools/prompt_common.py) — BashParams,
        # PowershellParams, py.Params: legacy boolean flags
        # ``interactive=True`` -> mode="interactive" and
        # ``run_in_background=True`` -> mode="send".  ``mode`` is the only
        # declared switch; the booleans are accepted input shapes only.
        "interactive",
        "run_in_background",
        # PowershellParams._normalize_mode — legacy millisecond timeout.
        "timeoutMs",
        # TaskOutputParams._normalize_legacy (also a declared alias; timeout_ms -> timeout).
        "timeout_ms",
        # TaskOutputParams._normalize_legacy — deprecated boolean alias of
        # action='kill' (the `kill` field was removed from the schema).
        "kill",
        # EditParams._normalize_single_edit — single-edit shorthand.
        "old_string",
        "new_string",
        "replace_all",
        # todo Params._translate_legacy_shape — retired single-item edit keys
        # (_TITLE_KEYS / _EDIT_FIELD_KEYS; "parent" is a declared scope alias).
        "title",
        "content",
        "task",
        "todo",
        "item",
        "name",
        "status",
        "rename_to",
        "complete",
        # _repair_todo_list_arguments — retired batch-list keys not already
        # covered by the todos field's declared AliasChoices.
        "entries",
        "modifications",
        "batch",
    }
)


def _declared_extra_argument_keys(params_model: Any) -> set[str]:
    """Shadow keys a model opts into via ``accepted_extra_arguments`` (never raises)."""
    try:
        declared = getattr(params_model, "accepted_extra_arguments", ())
    except Exception:
        return set()
    if isinstance(declared, str):
        return {declared}
    try:
        return {key for key in declared if isinstance(key, str)}
    except Exception:
        return set()


def _field_alias_keys(field_info: Any) -> set[str]:
    """The alias / validation_alias names (incl. AliasChoices members) of one field."""
    keys: set[str] = set()
    for attr in ("alias", "validation_alias"):
        value = getattr(field_info, attr, None)
        if isinstance(value, str):
            keys.add(value)
        elif isinstance(value, AliasChoices):
            keys.update(choice for choice in value.choices if isinstance(choice, str))
    return keys


def _extra_mode_is_allow(params_model: Any) -> bool:
    """True when the model opts into extras (extra="allow") — fully exempt."""
    try:
        config = getattr(params_model, "model_config", None)
        if not isinstance(config, dict):
            return False
        # cast keeps the narrowed ``dict[Unknown, Unknown]`` from tripping
        # strict-mode unknown-type reports on ``.get``.
        return typing.cast(Any, config).get("extra") == "allow"
    except Exception:
        return False


@lru_cache(maxsize=256)
def _supported_argument_keys(params_model: type[BaseModel]) -> frozenset[str]:
    """Every accepted top-level argument key: field names + declared aliases
    + the legacy-shape allowlist + model-declared ``accepted_extra_arguments``.

    Cached per model class (same pattern as kosong's cached schema helpers);
    params models are static classes.
    """
    try:
        fields: dict[str, Any] = dict(params_model.model_fields)
        supported: set[str] = set(fields.keys())
        for field_info in fields.values():
            supported.update(_field_alias_keys(field_info))
        supported.update(_LEGACY_ARGUMENT_KEYS)
        supported.update(_declared_extra_argument_keys(params_model))
        return frozenset(supported)
    except Exception:
        return frozenset(_LEGACY_ARGUMENT_KEYS)


@lru_cache(maxsize=256)
def _visible_argument_keys(params_model: type[BaseModel]) -> frozenset[str] | None:
    """Wire-visible argument names from cached JSON schema properties (excludes SkipJsonSchema internals)."""
    try:
        if isinstance(params_model, type) and issubclass(params_model, BaseModel):
            schema = _parameters_schema(params_model)
            props = schema.get("properties") if isinstance(schema, dict) else None
            if isinstance(props, dict):
                return frozenset(k for k in props if isinstance(k, str))
    except Exception:
        pass
    return None


def _unsupported_argument_keys(params_model: Any, arguments: Any) -> list[str]:
    """Argument keys the model does not support, sorted; [] when exempt.

    Pure detection over the already-parsed dict — no re-validation, no repair
    re-run, no copies, O(#keys) set lookups. Fully defensive so it can never
    raise out of handle() (the Toolset contract forbids non-CancelledError).
    """
    try:
        if not isinstance(params_model, type) or not issubclass(params_model, BaseModel):
            return []
        if not isinstance(arguments, dict) or not arguments:
            return []
        # cast keeps the narrowed ``dict[Unknown, Unknown]`` from tripping
        # strict-mode unknown-type reports on iteration.
        arguments_map = typing.cast(dict[Any, Any], arguments)
        if _extra_mode_is_allow(params_model):
            return []
        supported = _supported_argument_keys(params_model)
        return sorted(key for key in arguments_map if isinstance(key, str) and key not in supported)
    except Exception:
        return []


_UNSUPPORTED_ARG_SUGGEST_CUTOFF = 75


def _suggest_argument_key(unsupported_key: str, supported_keys: Iterable[str]) -> str | None:
    """Fuzzy ``did you mean`` hint for a single unsupported key (rapidfuzz).

    Suggests only from the model's real fields/aliases, never from the legacy
    allowlist, so a hint always names a key the tool actually accepts.
    """
    candidates = sorted(key for key in supported_keys if key not in _LEGACY_ARGUMENT_KEYS)
    if not candidates:
        return None
    best = process.extractOne(unsupported_key, candidates, scorer=fuzz.ratio)
    if best and best[1] >= _UNSUPPORTED_ARG_SUGGEST_CUTOFF:
        return best[0]
    return None


def _preferred_wire_key_for_field(fname: str, fi: Any, visible: set[str] | frozenset[str]) -> str:
    cands: list[str] = []
    va = getattr(fi, "validation_alias", None)
    if isinstance(va, str):
        cands.append(va)
    elif isinstance(va, AliasChoices):
        cands.extend(c for c in va.choices if isinstance(c, str))
    if isinstance(fi.alias, str):
        cands.append(fi.alias)
    cands.append(fname)
    for c in cands:
        if c in visible:
            return c
    return cands[0]


def _suggest_wire_argument_key(
    params_model: Any,
    unsupported_key: str,
    visible: set[str] | frozenset[str],
) -> str | None:
    """Suggest a wire-visible parameter key, matching Python field names/aliases too.

    Only wire-visible targets are eligible so SkipJsonSchema hidden fields are
    never advertised via `did you mean`.
    """
    if not isinstance(params_model, type) or not issubclass(params_model, BaseModel):
        return None
    if not visible:
        return None
    pairs: dict[str, set[str]] = {}
    for fname, fi in params_model.model_fields.items():
        wk = _preferred_wire_key_for_field(fname, fi, visible)
        if wk not in visible:
            continue
        srcs: list[str] = [fname]
        if isinstance(fi.alias, str):
            srcs.append(fi.alias)
        srcs.extend(sorted(_field_alias_keys(fi)))
        for src in srcs:
            if isinstance(src, str):
                pairs.setdefault(src, set()).add(wk)
    for wk in visible:
        pairs.setdefault(wk, set()).add(wk)
    if not pairs:
        return None
    best = process.extractOne(unsupported_key, sorted(pairs.keys()), scorer=fuzz.ratio)
    if not best or best[1] < _UNSUPPORTED_ARG_SUGGEST_CUTOFF:
        return None
    return sorted(pairs[best[0]])[0]


def _make_unsupported_args_warning(
    tool_name: str, params_model: Any, unsupported_keys: list[str]
) -> str:
    """The <system-warning> text naming the ignored argument keys and the
    accepted parameters, with a fuzzy did-you-mean hint for a single key."""
    listed = unsupported_keys[:_UNSUPPORTED_ARGS_MAX_LISTED]
    names = ", ".join(f"`{key}`" for key in listed)
    if len(unsupported_keys) > _UNSUPPORTED_ARGS_MAX_LISTED:
        names += f", … and {len(unsupported_keys) - _UNSUPPORTED_ARGS_MAX_LISTED} more"
    is_model = isinstance(params_model, type) and issubclass(params_model, BaseModel)
    vis = _visible_argument_keys(params_model) if is_model else None
    accepted = (
        sorted(vis)
        if vis is not None
        else sorted(_supported_argument_keys(params_model) - _LEGACY_ARGUMENT_KEYS)
    )
    accepted_text = ", ".join(f"`{key}`" for key in accepted) or "(none)"
    verb = "was" if len(unsupported_keys) == 1 else "were"
    suggestion = ""
    if len(unsupported_keys) == 1:
        hit = (
            _suggest_wire_argument_key(params_model, unsupported_keys[0], vis)
            if is_model and vis is not None
            else _suggest_argument_key(unsupported_keys[0], accepted)
        )
        if hit is not None:
            suggestion = f" did you mean `{hit}`?"
    return (
        f"\n\n<system-warning>\n"
        f"Ignored unsupported argument(s) for tool `{tool_name}`: {names}.\n"
        f"Unsupported argument(s) {verb} ignored; accepted parameters: {accepted_text}."
        f"{suggestion}\n"
        f"</system-warning>"
    )


ToolSource = Literal["builtin", "plugin", "mcp", "wire_external"]

_MCP_SEGMENT_RE = re.compile(r"[^A-Za-z0-9_-]+")


def is_first_class_tool(tool: ToolType) -> bool:
    """Return the tool's `first_class` declaration (default ``True``).

    A tool that declares ``first_class = False`` is *second class*: its schema is
    withheld from the initial tool list and only becomes directly callable after
    a ``tool_search`` result mentioned it.
    """
    return bool(getattr(tool, "first_class", True))


def _sanitize_mcp_segment(value: str, fallback: str = "item") -> str:
    """Sanitize an MCP server or tool name segment to ``[A-Za-z0-9_-]``."""
    cleaned = _MCP_SEGMENT_RE.sub("_", value.strip()).strip("_")
    return cleaned or fallback


def format_mcp_tool_name(server_name: str, tool_name: str) -> str:
    """Build deterministic namespaced MCP tool name ``mcp__<server>__<tool>``."""
    return f"mcp__{_sanitize_mcp_segment(server_name, 'server')}__{_sanitize_mcp_segment(tool_name, 'tool')}"


@dataclass(frozen=True, slots=True)
class PendingMCPDiscovery:
    """A verbatim MCP ``tools/list`` discovery parked until a wire is available."""

    server_name: str
    tools: list[LLMToolSchema]
    enabled_names: list[str]
    collisions: list[str]


class KimiToolset:
    def __init__(
        self,
        runtime: Runtime | None = None,
        context_token_provider: Callable[[], int] | None = None,
    ) -> None:
        self._runtime = runtime
        self._context_token_provider = context_token_provider
        self._inflight_tool_calls = 0

        self._tool_dict: dict[str, ToolType] = {}
        self._tool_sources: dict[str, ToolSource] = {}
        self._tool_server: dict[str, str] = {}
        self._mcp_bare_aliases: dict[str, list[str]] = {}
        self._hidden_tools: set[str] = set()
        self._deferred_tools: set[str] = set()
        # Tools registered with ``first_class = False`` (flag-driven, permanent).
        self._second_class_tools: set[str] = set()
        # Second-class tools a ``tool_search`` result already revealed (gate opens).
        self._activated_tools: set[str] = set()
        self._syncing_search_tools: bool = False
        self._tool_search_index_cache: Any = None
        self._tool_search_version: int = 0
        self._tool_search_cached_version: int = -1
        # In-flight off-loop index build shared by concurrent ``tool_search``
        # calls (see ``aget_tool_search_index``).
        self._tool_search_index_pending: asyncio.Task[Any] | None = None
        self._tool_search_pending_version: int | None = None
        self._auto_registered_search_tools: set[str] = set()
        self._mutation_callbacks: list[Callable[[str, str, str], None]] = []
        self._mcp_servers: dict[str, MCPServerInfo] = {}
        self._pending_mcp_discoveries: list[PendingMCPDiscovery] = []
        self._mcp_loading_task: asyncio.Task[None] | None = None
        self._deferred_mcp_load: tuple[list[MCPConfig], Runtime] | None = None
        self._hook_engine: HookEngine = HookEngine()

        # Deduplication state
        self._previous_step_calls: list[ToolCallKey] = []
        self._current_step_calls: list[ToolCallKey] = []
        self._current_step_tasks: dict[ToolCallKey, asyncio.Task[ToolResult]] = {}
        self._seen_call_keys: set[ToolCallKey] = set()
        self._step_closed: bool = False
        self._dedup_triggered: bool = False
        self._force_stop_turn: bool = False
        self._force_stop_reason: str | None = None
        self._force_stop_key: ToolCallKey | None = None
        self._turn_total_calls: int = 0

        # Ordered log of the exact calls executed this turn.  It is the only
        # input of the repeat/cycle ladders: the adjacent streak, the per-tool
        # call count and the per-key cycle occurrences are all derived from it.
        # Cleared by a new turn, a retried/rewound step and (only while the
        # step made observable progress) by reasoning-aware step outcomes
        # (``record_step_outcomes``).
        self._turn_call_history: list[ToolCallKey] = []
        # Calls executed per tool this turn (different-args ladder).
        self._tool_call_counts: dict[str, int] = {}
        # Whitespace-normalized shell command counts (advisory repeat nudge).
        self._normalized_shell_counts: dict[str, int] = {}
        self._turn_id: str = ""
        self._step_no: int = 0
        # Per-step tool_call_id -> canonical call key / tool name, used by
        # ``record_step_outcomes`` to attribute results to their call.
        self._step_call_key_by_id: dict[str, ToolCallKey] = {}
        self._step_tool_name_by_id: dict[str, str] = {}
        # Identical-failure ladder: (call_key, combined error signature) and
        # how many consecutive steps reproduced it. Never reset by reasoning.
        self._failure_signature_state: tuple[ToolCallKey, str] | None = None
        self._failure_signature_count: int = 0

    def _hook_cwd(self) -> str:
        """Return the cwd to report in lifecycle hook events."""
        if self._runtime is not None:
            return str(self._runtime.session.work_dir)
        return str(Path.cwd())

    def set_hook_engine(self, engine: HookEngine) -> None:
        self._hook_engine = engine

    def set_context_token_provider(self, provider: Callable[[], int] | None) -> None:
        """Set a callback that returns the current context token count."""
        self._context_token_provider = provider

    def _context_reserve_tokens(self, max_context_size: int) -> int:
        """Tokens this session must keep free (compaction reserve policy).

        Mirrors :func:`kimi_cli.soul.context_budget.context_reserve` using the
        live configuration, so tool output and the compaction trigger share one
        policy instead of two competing ones.  Prefers the provider's live
        output cap (same source of truth as ``KimiSoul._effective_max_output_tokens``)
        and falls back to the configured value.
        """
        config = getattr(self._runtime, "config", None)
        if config is None:
            return safety_margin_for_window(max_context_size)
        loop_control = getattr(config, "loop_control", None)
        max_tokens: int | None = None
        llm = getattr(self._runtime, "llm", None)
        if llm is not None:
            try:
                from kimi_cli.llm import effective_max_output_tokens

                provider = getattr(llm, "chat_provider", None)
                live = (
                    effective_max_output_tokens(provider)
                    if provider is not None
                    else None
                )
                model_cap = getattr(
                    getattr(llm, "model_config", None), "max_tokens", None
                )
                caps = [
                    value
                    for value in (live, model_cap)
                    if isinstance(value, int)
                    and not isinstance(value, bool)
                    and value > 0
                ]
                if caps:
                    max_tokens = min(caps)
            except Exception:  # noqa: BLE001 — reserve calc must never break tools
                max_tokens = None
        if max_tokens is None:
            max_tokens = getattr(config, "max_tokens", None)
        return context_reserve(
            max_context_size,
            reserved_context_size=int(
                getattr(loop_control, "reserved_context_size", 0) or 0
            ),
            max_tokens=max_tokens,
        )

    def _estimate_tool_output_byte_budget(
        self,
        max_context_size: int,
        current_tokens: int,
    ) -> int:
        """Estimate the per-tool output budget in bytes.

        The budget is the more restrictive of:
        - a fraction of the model's total context size, and
        - what still fits after the compaction reserve (output budget, safety
          margin and free-space floors).

        Both terms scale with ``max_context_size`` — there is no fixed byte
        ceiling once the window size is known. When multiple tool calls run
        concurrently, each call gets an equal share so their combined output
        still fits inside the budget.

        Bounding the result by ``remaining - reserve`` is what keeps a single
        tool result from invalidating the compaction guard: the reserve never
        depends on the current usage, so it cannot shrink as the context fills.
        """
        inflight = max(1, self._inflight_tool_calls)
        total_budget_bytes = (
            int(
                max_context_size
                * _TOOL_OUTPUT_BYTES_PER_TOKEN
                * _TOOL_OUTPUT_CONTEXT_FRACTION
            )
            // inflight
        )
        remaining_tokens = max(
            0,
            max_context_size
            - current_tokens
            - self._context_reserve_tokens(max_context_size),
        )
        remaining_budget_bytes = (remaining_tokens * _TOOL_OUTPUT_BYTES_PER_TOKEN) // inflight
        budget = max(
            0,
            min(total_budget_bytes, remaining_budget_bytes),
        )
        ceiling = self._tool_output_byte_ceiling()
        if ceiling is not None:
            budget = min(budget, ceiling)
        return budget

    def _tool_output_byte_ceiling(self) -> int | None:
        """Configured absolute ceiling for one inline tool result (bytes).

        ``loop_control.tool_output_max_bytes`` pins it (workers set 32 KiB):
        the window-derived budget grows to megabytes on a 1M-context model, and
        a single huge grep dump then exceeds the compaction threshold by itself
        (T30: a 131,072-byte grep output ≈ 34K tokens at a 30K threshold →
        compaction right after compaction).
        """
        config = getattr(self._runtime, "config", None)
        if config is None:
            return None
        loop_control = getattr(config, "loop_control", None)
        raw = getattr(loop_control, "tool_output_max_bytes", 0)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        value = int(raw)
        return value if value > 0 else None

    def estimate_tool_output_token_budget(
        self,
        max_context_size: int,
        current_tokens: int,
    ) -> int:
        """Estimate the per-tool output budget in tokens.

        This value is used both for truncating individual tool results and for
        reserving headroom in the context window.
        """
        return (
            self._estimate_tool_output_byte_budget(max_context_size, current_tokens)
            // _TOOL_OUTPUT_BYTES_PER_TOKEN
        )

    def _get_max_output_bytes(self) -> int:
        """Return the per-tool output byte budget.

        Falls back to `_DEFAULT_TOOL_OUTPUT_MAX_BYTES` (128 KiB) when no
        positive context window size is available from the runtime/LLM.
        """
        llm = getattr(self._runtime, "llm", None)
        max_context = getattr(llm, "max_context_size", None)
        if not isinstance(max_context, int) or max_context <= 0:
            budget = _DEFAULT_TOOL_OUTPUT_MAX_BYTES
        else:
            current_tokens = 0
            if self._context_token_provider is not None:
                current_tokens = self._context_token_provider()
            budget = self._estimate_tool_output_byte_budget(max_context, current_tokens)
        ceiling = self._tool_output_byte_ceiling()
        if ceiling is not None:
            budget = min(budget, ceiling)
        return budget

    async def _dump_oversized_output_info(
        self, output: str | ContentPart | list[ContentPart], tool_name: str
    ) -> OversizedOutputDump:
        """Persist the full output to the session dump and artifact independently."""
        display_path: str | None = None
        dump_dir = _output_dump_dir(self._runtime)
        if dump_dir is not None:
            try:
                path = await asyncio.to_thread(
                    _write_output_dump, dump_dir, output, tool_name
                )
            except Exception:  # dumping must never break the tool call
                logger.warning(
                    "Failed to dump oversized output of tool {tool_name}",
                    tool_name=tool_name,
                )
                path = None
            if path is not None:
                work_dir = getattr(
                    getattr(self._runtime, "session", None), "work_dir", None
                )
                display_path = _display_dump_path(path, work_dir)
        artifact_marker = ""
        session = getattr(self._runtime, "session", None)
        if session is not None:
            try:
                artifact_marker = await asyncio.to_thread(
                    _store_output_artifact, session, output, tool_name
                )
            except Exception:  # artifact storage is best-effort
                artifact_marker = ""
        return OversizedOutputDump(
            display_path=display_path,
            artifact_marker=artifact_marker,
        )

    def add_mutation_callback(self, callback: Callable[[str, str, str], None]) -> None:
        """Register a listener invoked as ``callback(kind, tool_name, detail)`` on mutations."""
        if callback not in self._mutation_callbacks:
            self._mutation_callbacks.append(callback)

    def remove_mutation_callback(self, callback: Callable[[str, str, str], None]) -> None:
        """Unregister a previously registered mutation listener."""
        with contextlib.suppress(ValueError):
            self._mutation_callbacks.remove(callback)

    def _notify_mutation(self, kind: str, tool_name: str, detail: str = "") -> None:
        self._tool_search_version += 1
        for cb in list(self._mutation_callbacks):
            try:
                cb(kind, tool_name, detail)
            except Exception:
                logger.debug("Toolset mutation callback failed", exc_info=True)

    @staticmethod
    def _infer_tool_source(tool: ToolType) -> ToolSource:
        if isinstance(tool, MCPTool):
            return "mcp"
        if isinstance(tool, WireExternalTool):
            return "wire_external"
        if type(tool).__name__ == "PluginTool":
            return "plugin"
        return "builtin"

    def add(
        self,
        tool: ToolType,
        *,
        source: ToolSource | None = None,
        server_name: str | None = None,
    ) -> None:
        resolved_source = source or self._infer_tool_source(tool)
        self._tool_dict[tool.name] = tool
        self._tool_sources[tool.name] = resolved_source
        if server_name is not None:
            self._tool_server[tool.name] = server_name
        elif isinstance(tool, MCPTool):
            self._tool_server[tool.name] = tool.server_name
        elif resolved_source == "plugin":
            plugin_dir = getattr(tool, "_plugin_dir", None)
            if isinstance(plugin_dir, Path):
                self._tool_server[tool.name] = f"plugin:{plugin_dir.name}"
            else:
                self._tool_server[tool.name] = "plugin"
        if isinstance(tool, MCPTool):
            bare = tool.raw_tool_name
            aliases = self._mcp_bare_aliases.setdefault(bare, [])
            if tool.name not in aliases:
                aliases.append(tool.name)
        second_class = not is_first_class_tool(tool)
        if second_class:
            require_second_class_brief(tool)
            self._second_class_tools.add(tool.name)
        else:
            self._second_class_tools.discard(tool.name)
            self._activated_tools.discard(tool.name)
        self._notify_mutation("tool_added", tool.name, resolved_source)
        if second_class:
            # Registering a second-class tool makes it discoverable, so the
            # ``tool_search`` pointer must exist.  Only this branch syncs, which
            # keeps ``add()`` O(1) for the hundreds of MCP tools loaded in the
            # background.
            self._sync_search_tool_registration()

    @property
    def tool_sources(self) -> dict[str, ToolSource]:
        return dict(self._tool_sources)

    @property
    def tool_servers(self) -> dict[str, str]:
        return dict(self._tool_server)

    def get_tool_source(self, tool_name: str) -> ToolSource:
        return self._tool_sources.get(tool_name, "builtin")

    def get_tool_server(self, tool_name: str) -> str | None:
        return self._tool_server.get(tool_name)

    def resolve_mcp_alias(self, name: str) -> str | None:
        """Resolve an unambiguous bare MCP tool name to its registered namespaced name."""
        if name in self._tool_dict:
            return name
        aliases = self._mcp_bare_aliases.get(name)
        if aliases and len(aliases) == 1 and aliases[0] in self._tool_dict:
            return aliases[0]
        return None

    def hide(self, tool_name: str) -> bool:
        """Hide a tool from the LLM tool list. Returns True if the tool exists."""
        if tool_name in self._tool_dict:
            was_hidden = tool_name in self._hidden_tools
            self._hidden_tools.add(tool_name)
            if not was_hidden:
                self._notify_mutation("tool_hidden", tool_name)
            return True
        return False

    def unhide(self, tool_name: str) -> None:
        """Restore a hidden tool to the LLM tool list."""
        was_hidden = tool_name in self._hidden_tools
        self._hidden_tools.discard(tool_name)
        if was_hidden and tool_name in self._tool_dict:
            self._notify_mutation("tool_unhidden", tool_name)

    # ── second-class (deferred builtin) tools ────────────────────────────────

    def is_second_class(self, tool_name: str) -> bool:
        """Whether *tool_name* was registered with ``first_class = False``."""
        return tool_name in self._second_class_tools

    @property
    def second_class_tools(self) -> frozenset[str]:
        """Names of the registered second-class tools (flag-driven, permanent)."""
        return frozenset(self._second_class_tools)

    def is_activated(self, tool_name: str) -> bool:
        """Whether a ``tool_search`` result already revealed *tool_name*."""
        return tool_name in self._activated_tools

    @property
    def activated_tools(self) -> frozenset[str]:
        """Names of the second-class tools revealed by ``tool_search`` this window."""
        return frozenset(self._activated_tools)

    def activate(self, tool_names: Iterable[str]) -> list[str]:
        """Open the call gate for *tool_names*; return the newly activated ones.

        Unknown, hidden, first-class and already-active names are ignored: only
        registered, visible second-class tools can be activated, so a hidden tool
        stays both unindexed and uncallable.
        """
        newly: list[str] = []
        for raw_name in tool_names:
            name = self.resolve_mcp_alias(raw_name) or raw_name
            if name not in self._second_class_tools:
                continue
            if name in self._hidden_tools or name not in self._tool_dict:
                continue
            if name in self._activated_tools:
                continue
            self._activated_tools.add(name)
            newly.append(name)
        return newly

    def reset_activation(self) -> None:
        """Forget every activation (``/clear`` drops the search results too)."""
        self._activated_tools.clear()

    def mark_second_class(self, tool_names: Iterable[str]) -> list[str]:
        """Manifest-level override: demote already-loaded tools to second class."""
        marked: list[str] = []
        for raw in tool_names:
            name = str(raw or "").strip()
            if not name:
                continue
            if name not in self._tool_dict and ":" in name:
                try:
                    from kimi_cli.tools import resolve_tool_class

                    module_name, _, attr = name.rpartition(":")
                    import importlib

                    module = importlib.import_module(module_name)
                    cls = resolve_tool_class(module, attr)
                    name = str(getattr(cls, "name", "") or name)
                except Exception:
                    pass
            if name not in self._tool_dict:
                continue
            if name in self._second_class_tools:
                continue
            require_second_class_brief(self._tool_dict[name])
            self._second_class_tools.add(name)
            self._activated_tools.discard(name)
            marked.append(name)
        if marked:
            self._sync_search_tool_registration()
            for name in marked:
                self._notify_mutation("tool_added", name, self.get_tool_source(name))
        return marked

    def mark_first_class(self, tool_names: Iterable[str]) -> list[str]:
        """Promote already-loaded second-class tools back to first-class.

        Used at session startup (before prefix freeze) to guarantee the primary
        shell is inline and callable without ``tool_search``.  Returns the names
        that were actually promoted from ``_second_class_tools``.
        """
        promoted: list[str] = []
        for raw in tool_names:
            name = str(raw or "").strip()
            if not name:
                continue
            if name not in self._tool_dict and ":" in name:
                try:
                    from kimi_cli.tools import resolve_tool_class

                    module_name, _, attr = name.rpartition(":")
                    import importlib

                    module = importlib.import_module(module_name)
                    cls = resolve_tool_class(module, attr)
                    name = str(getattr(cls, "name", "") or name)
                except Exception:
                    pass
            if name not in self._tool_dict:
                continue
            if name in self._second_class_tools:
                self._second_class_tools.discard(name)
                self._activated_tools.discard(name)
                promoted.append(name)
        if promoted:
            self._sync_search_tool_registration()
            for name in promoted:
                self._notify_mutation("tool_added", name, self.get_tool_source(name))
        return promoted

    def _sync_search_tool_registration(self) -> None:
        """Keep ``tool_search`` registered/visible *iff* something is searchable.

        Toolset-driven by construction: it looks only at the loaded tools, never at
        an agent manifest file and never at a prompt unit.  ``tool_search`` is
        needed when a second-class tool is loaded *or* when extension deferral
        withheld MCP/plugin schemas.  The tool's own description is refreshed from
        the live second-class set, which is the only channel guaranteed to reach
        every host (including the ones that render no
        ``<deferred-tools-catalog>``).
        """
        if self._syncing_search_tools:
            return
        self._syncing_search_tools = True
        try:
            needs = bool(self._second_class_tools) or bool(self._deferred_tools)
            existing = self._tool_dict.get("tool_search")
            if needs and existing is None:
                # Local import: ``kimi_cli.tools.tool_search`` imports this module.
                from kimi_cli.tools.tool_search import ToolSearchTool

                existing = ToolSearchTool(self)
                self.add(existing, source="builtin")
                self._auto_registered_search_tools.add("tool_search")
            if existing is not None:
                if needs:
                    self.unhide("tool_search")
                elif "tool_search" in self._auto_registered_search_tools:
                    self.hide("tool_search")
                refresh = getattr(existing, "refresh_description", None)
                if callable(refresh):
                    changed = bool(
                        refresh(
                            second_class=sorted(self._second_class_tools),
                            include_mcp_hint=self.find("mcp_invoke") is not None,
                        )
                    )
                    if changed:
                        # The index caches the rendered tool descriptions.
                        self._tool_search_version += 1
        finally:
            self._syncing_search_tools = False

    def _second_class_rejection(self, tool_name: str) -> ToolError | None:
        """Return the pre-``tool_search`` rejection for a second-class tool, if any.

        ``None`` means the call may proceed (first class, or already activated).
        """
        if tool_name not in self._second_class_tools:
            return None
        if tool_name in self._activated_tools:
            return None
        return ToolError(
            output="",
            message=(
                f"Tool `{tool_name}` is a second-class tool and is not loaded in this "
                "session yet; no tool logic was executed. Call `tool_search` with `exact_name` "
                f'first to unlock it and get its schema — e.g. `tool_search({{"exact_name": "{tool_name}"}})` — '
                f"then call `{tool_name}` directly."
            ),
            brief="Call tool_search first",
        )

    @overload
    def find(self, tool_name_or_type: str) -> ToolType | None: ...
    @overload
    def find[T: ToolType](self, tool_name_or_type: type[T]) -> T | None: ...
    def find(self, tool_name_or_type: str | type[ToolType]) -> ToolType | None:
        if isinstance(tool_name_or_type, str):
            tool = self._tool_dict.get(tool_name_or_type)
            if tool is not None:
                return tool
            resolved = self.resolve_mcp_alias(tool_name_or_type)
            return self._tool_dict.get(resolved) if resolved is not None else None
        else:
            for tool in self._tool_dict.values():
                if isinstance(tool, tool_name_or_type):
                    return tool
        return None

    def all_registered_tools(self) -> list[ToolType]:
        """Return all registered tool instances.

        Ignores both flags: hidden tools and deferred/second-class tools are
        included, because name resolution, indexing and display still need them.
        """
        return list(self._tool_dict.values())

    def is_hidden(self, tool_name: str) -> bool:
        return tool_name in self._hidden_tools

    def is_deferred(self, tool_name: str) -> bool:
        """Whether *tool_name* is withheld from the initial tool list.

        Union of threshold-driven extension deferral and flag-driven second-class
        withholding, so every consumer (index, catalog, PTC, prefix freeze) needs
        only this one predicate.
        """
        return tool_name in self._deferred_tools or tool_name in self._second_class_tools

    @property
    def deferred_tools(self) -> frozenset[str]:
        """Extension-deferred ∪ second-class tool names."""
        return frozenset(self._deferred_tools | self._second_class_tools)

    @property
    def extension_deferred_tools(self) -> frozenset[str]:
        """MCP/plugin extension tools deferred via threshold deferral (excludes builtin second-class)."""
        return frozenset(self._deferred_tools)

    @property
    def tools(self) -> list[Tool]:
        return [
            tool.base
            for tool in self._tool_dict.values()
            if tool.name not in self._hidden_tools and not self.is_deferred(tool.name)
        ]

    @property
    def sorted_tools(self) -> list[Tool]:
        """Deterministically sorted inline tool declarations for prefix-cache stability."""
        return sorted(self.tools, key=lambda t: t.name)

    def extension_tools(self) -> list[ToolType]:
        """Return non-hidden extension tools (``mcp`` and ``plugin``)."""
        return [
            tool
            for tool in self._tool_dict.values()
            if tool.name not in self._hidden_tools
            and self._tool_sources.get(tool.name) in ("mcp", "plugin")
        ]

    def should_defer_extensions(
        self,
        max_context_size: int = 128_000,
        *,
        count_threshold: int = 64,
        token_cap: int = 27_500,
        window_ratio: float = 0.15,
        force: bool = False,
    ) -> bool:
        """Return True if extension (MCP/plugin) tool schemas should be deferred."""
        ext = self.extension_tools()
        if not ext:
            return False
        if force:
            return True
        if len(ext) > count_threshold:
            return True
        from kimi_cli.utils.tokens import count_tool_tokens

        token_limit = min(token_cap, int(window_ratio * max(max_context_size, 1)))
        return count_tool_tokens([t.base for t in ext]) > token_limit

    def apply_extension_deferral(
        self,
        max_context_size: int = 128_000,
        *,
        enabled: bool = True,
        count_threshold: int = 64,
        token_cap: int = 27_500,
        window_ratio: float = 0.15,
        force: bool = False,
    ) -> bool:
        """Apply or clear extension schema deferral and manage ``tool_search``/``mcp_invoke``."""
        should_defer = enabled and self.should_defer_extensions(
            max_context_size,
            count_threshold=count_threshold,
            token_cap=token_cap,
            window_ratio=window_ratio,
            force=force,
        )
        if should_defer:
            ext_names = {t.name for t in self.extension_tools()}
            self._deferred_tools = ext_names
            from kimi_cli.tools.tool_search import MCPInvokeTool, ToolSearchTool

            for name, cls in (("tool_search", ToolSearchTool), ("mcp_invoke", MCPInvokeTool)):
                if name not in self._tool_dict:
                    self.add(cls(self), source="builtin")
                    self._auto_registered_search_tools.add(name)
                else:
                    self.unhide(name)
            # Whoever survives determines whether `tool_search` must stay visible.
            self._sync_search_tool_registration()
            self._tool_search_version += 1
            return True

        if self._deferred_tools:
            self._deferred_tools.clear()
            # `tool_search` may still be needed by second-class tools, so hide
            # only the tool that has no other reason to exist.
            if "mcp_invoke" in self._auto_registered_search_tools:
                self.hide("mcp_invoke")
            self._sync_search_tool_registration()
            self._tool_search_version += 1
        return False

    def render_deferred_catalog(self, *, max_tokens: int = 2_000) -> str:
        """Render a compact ≤*max_tokens* server-grouped catalog of deferred tools."""
        if not self.deferred_tools:
            return ""
        from kimi_cli.tools.tool_search.index import render_deferred_catalog

        deferred = [
            self._tool_dict[name]
            for name in sorted(self.deferred_tools)
            if name in self._tool_dict and name not in self._hidden_tools
        ]
        return render_deferred_catalog(
            deferred,
            self._tool_server,
            self._tool_sources,
            max_tokens=max_tokens,
            second_class=self._second_class_tools,
        )

    def get_tool_search_index(self) -> Any:
        """Return cached BM25 ``ToolSearchIndex`` for searchable extension tools.

        .. warning::
           Building the index is *blocking*: it imports ``kimix.retrieval``
           (pulling in ``numpy``) and tokenizes every registered extension tool.
           Called from coroutine code — i.e. from a ``tool_search`` invocation —
           that work runs **inside the event loop** and freezes the whole
           process: the in-flight LLM stream stops being read, so every SSE
           event the backend already sent sits in the socket buffer while the
           CLI appears to "hang after a tool call".

           Use :meth:`aget_tool_search_index` from async code instead; it
           builds the index off-loop. This sync accessor is kept for tests and
           genuinely synchronous callers.
        """
        from kimi_cli.tools.tool_search.index import ToolSearchIndex

        if (
            self._tool_search_index_cache is None
            or self._tool_search_cached_version != self._tool_search_version
        ):
            self._tool_search_index_cache = ToolSearchIndex.from_toolset(self)
            self._tool_search_cached_version = self._tool_search_version
        return self._tool_search_index_cache

    async def aget_tool_search_index(self) -> Any:
        """Async variant of :meth:`get_tool_search_index` (never blocks the loop).

        Two hazards make the naive inline build unacceptable from coroutine
        code, and both are handled here:

        1. **Event-loop starvation.** Importing ``kimix.retrieval`` (numpy,
           OpenBLAS) plus tokenizing the whole tool table takes real CPU time.
           Run inline it freezes the loop, so an already-arriving LLM stream is
           not drained — the CLI looks "stuck after a tool call".
        2. **Off-thread import deadlock.** Importing numpy for the *first* time
           from a worker thread wedges on Windows (observed: the thread parks in
           ``importlib`` ``create_module`` inside the CLR/DLL loader lock and
           never returns, while the loop waits on the future forever). The very
           same import on the main thread takes ~50 ms.

        So the import is warmed on the *main* thread first, and only the pure
        CPU tokenization work is dispatched to a worker thread. Concurrent
        callers share a single build.
        """
        from kimi_cli.tools.tool_search.index import ToolSearchIndex, warm_retrieval_import

        version = self._tool_search_version
        if (
            self._tool_search_index_cache is not None
            and self._tool_search_cached_version == version
        ):
            return self._tool_search_index_cache

        pending = self._tool_search_index_pending
        if (
            pending is not None
            and not pending.done()
            and self._tool_search_pending_version == version
        ):
            return await asyncio.shield(pending)

        async def _build() -> Any:
            # (a) Main-thread warmup: import the heavy modules here, where the
            #     import is known-safe, instead of racing the DLL loader lock
            #     from a worker thread.
            warm_retrieval_import()
            # (b) Only the CPU-bound tokenization goes off-loop; by now the
            #     modules are in ``sys.modules`` so the worker does no importing.
            index = await asyncio.to_thread(ToolSearchIndex.from_toolset, self)
            self._tool_search_index_cache = index
            self._tool_search_cached_version = version
            return index

        task = asyncio.ensure_future(_build())
        self._tool_search_index_pending = task
        self._tool_search_pending_version = version
        try:
            # Shield so a cancelled ``tool_search`` does not abort the build
            # other callers may already be awaiting.
            return await asyncio.shield(task)
        finally:
            if self._tool_search_index_pending is task:
                self._tool_search_index_pending = None
                self._tool_search_pending_version = None

    def begin_step(
        self,
        previous_calls: list[tuple[str, str]],
        *,
        step_no: int = 0,
        turn_id: str = "",
    ) -> None:
        """Called before each step to set up deduplication state.

        Args:
            previous_calls: Tool calls from the previous step.
            step_no: The current step number (1-based).
            turn_id: The current turn identifier.

        A fresh previous-calls history (turn start, a retried step or a
        back-to-the-future revert) also resets the loop detector's call history
        and the total call counter: what ran before is no longer relevant.
        """
        self._previous_step_calls = [
            _normalize_call_key(tool_name, arguments) for tool_name, arguments in previous_calls
        ]
        self._current_step_calls = []
        self._current_step_tasks = {}
        self._step_call_key_by_id = {}
        self._step_tool_name_by_id = {}
        self._step_closed = False
        self._dedup_triggered = False
        self._force_stop_turn = False
        self._force_stop_reason = None
        self._force_stop_key = None
        self._step_no = step_no

        # Detect new turn and reset the turn-scoped loop counters.
        if turn_id and turn_id != self._turn_id:
            self._turn_call_history.clear()
            self._tool_call_counts.clear()
            self._normalized_shell_counts.clear()
            self._turn_total_calls = 0
            self._failure_signature_state = None
            self._failure_signature_count = 0

        self._turn_id = turn_id
        if not self._previous_step_calls:
            self._seen_call_keys = set()
            self._turn_call_history.clear()
            self._tool_call_counts.clear()
            self._normalized_shell_counts.clear()
            self._failure_signature_state = None
            self._failure_signature_count = 0
            if not turn_id:
                # No turn id provided: rely on previous_calls emptiness
                self._turn_total_calls = 0
        else:
            self._seen_call_keys.update(self._previous_step_calls)

    def end_step(self) -> list[tuple[str, str]]:
        """Called after each step to capture the calls made in this step."""
        if not self._step_closed:
            self._seen_call_keys.update(self._current_step_calls)
            self._step_closed = True
        return list(self._current_step_calls)

    def _reset_loop_progress_counters(self) -> None:
        """Reset the no-thinking repeat ladders (observable progress seen).

        The identical-failure ladder (``_failure_signature_*``) is separate: a
        progress step resolves it explicitly, while a reasoning block on top of
        an identical failing result never resets it.
        """
        self._seen_call_keys = set()
        self._turn_call_history.clear()
        self._tool_call_counts.clear()
        self._normalized_shell_counts.clear()
        self._turn_total_calls = 0
        self._force_stop_turn = False
        self._force_stop_reason = None
        self._force_stop_key = None

    def reset_loop_detectors(self) -> None:
        """Reset all turn-scoped loop-detection counters (full reset).

        Kept as an explicit full reset (turn boundary / tests). The reasoning
        path no longer calls this blindly: ``record_step_outcomes`` resets the
        ordinary repeat ladders only when a reasoned step made observable
        progress, and never clears the identical-failure ladder for a repeated
        failing signature.
        """
        self._reset_loop_progress_counters()
        self._failure_signature_state = None
        self._failure_signature_count = 0

    def _tool_loop_guard_enabled(self) -> bool:
        # Loop protection is independent of verification and applies to
        # standalone toolsets without a Runtime too.
        control = getattr(getattr(self._runtime, "config", None), "loop_control", None)
        return getattr(control, "tool_loop_guard_enabled", True) is not False

    _NORMALIZED_REPEAT_ADVISORY_AT = 3

    def _normalized_command_reminder(
        self, tool_name: str, arguments: Any
    ) -> str | None:
        """One-line advisory when the same shell command repeats 3+ times.

        Advisory only (never marks force-stop): a whitespace-normalized repeat
        of the same shell command is usually a stuck verify/fix cycle.  Any
        edit/write call resets the counter so legitimate edit -> test loops do
        not trigger it.
        """
        if not self._tool_loop_guard_enabled():
            return None
        try:
            from kimi_cli.soul.tool_taxonomy import (
                COMMAND_PARAM_KEYS,
                EDIT_TOOLS,
                SHELL_TOOLS,
            )
        except Exception:
            return None
        lowered = tool_name.lower()
        if tool_name in EDIT_TOOLS or lowered in ("write", "edit", "apply_patch"):
            self._normalized_shell_counts.clear()
            return None
        if (
            tool_name not in SHELL_TOOLS
            and lowered not in ("bash", "pwsh", "run", "python")
        ):
            return None
        if not isinstance(arguments, dict):
            return None
        command = ""
        for key in COMMAND_PARAM_KEYS:
            value = arguments.get(key)
            if isinstance(value, str) and value.strip():
                command = value.strip()
                break
        if not command:
            return None
        normalized = " ".join(command.split())
        key = f"{lowered}\x00{normalized}"
        count = self._normalized_shell_counts.get(key, 0) + 1
        self._normalized_shell_counts[key] = count
        if count != self._NORMALIZED_REPEAT_ADVISORY_AT:
            return None
        shown = normalized if len(normalized) <= 120 else normalized[:119] + "\u2026"
        return (
            "\n\n<system-reminder>\n"
            f"Same command has run {count} times this turn (`{shown}`). "
            "Reuse the previous result or change the command/approach; "
            "do not retry it unchanged.\n"
            "</system-reminder>"
        )

    def _repeat_reminder(self, call_key: ToolCallKey) -> str | None:
        if not self._tool_loop_guard_enabled():
            return None
        tool_name, canonical_args = call_key
        call_count = self._tool_call_counts[tool_name]
        streak = _adjacent_streak(self._turn_call_history)
        reminders: list[str] = []

        # 1) Adjacent streak: the same call repeated back to back.
        if streak >= _STREAK_FORCE_STOP:
            reminders.append(_make_streak_stop_text(tool_name, streak))
            self._mark_force_stop("adjacent-repeat", call_key)
        elif streak == _STREAK_REMINDER_3_AT:
            reminders.append(_make_streak_reminder_3(tool_name, streak))
        elif streak == _STREAK_REMINDER_2_AT:
            reminders.append(_make_streak_reminder_2(tool_name, streak, canonical_args))
        elif streak == _STREAK_REMINDER_AT:
            reminders.append(_STREAK_REMINDER_TEXT)

        # 2) Different-args overuse: one tool, many distinct calls.  Counted
        # per tool name, so reusing the same tool with new arguments is
        # legitimate work until it gets absurd.
        if call_count >= _DIFF_ARGS_FORCE_STOP:
            reminders.append(_make_diff_args_stop_text(tool_name, call_count))
            self._mark_force_stop("different-args-overuse", call_key)
        elif call_count == _DIFF_ARGS_REMINDER_3_AT:
            reminders.append(_make_diff_args_reminder_3(tool_name, call_count))
        elif call_count == _DIFF_ARGS_REMINDER_2_AT:
            reminders.append(_make_diff_args_reminder_2(tool_name, call_count))
        elif call_count == _DIFF_ARGS_REMINDER_AT:
            reminders.append(_DIFF_ARGS_REMINDER_TEXT)

        # 3) Per-key cycle: one exact call reappearing across the turn.
        # Only meaningful when the call is *not* adjacent to its twin (the
        # streak ladder above owns that case), and only inside a cycle of at
        # most ``_MAX_CYCLE_LENGTH`` calls.  Action tools are exempt: their
        # identical repeats are real clicks, not a repeated reasoning step.
        if streak == 1 and not _is_action_tool(tool_name):
            cycle_count = _cycle_occurrences(self._turn_call_history, call_key)
            if cycle_count >= _CYCLE_FORCE_STOP:
                reminders.append(_make_cycle_stop_text(tool_name, cycle_count))
                self._mark_force_stop("cycle-repeat", call_key)
            elif cycle_count == _CYCLE_REMINDER_AT:
                reminders.append(_make_cycle_reminder_text(tool_name, cycle_count))

        # Soft nudge for very long turns: instead of force-stopping, remind
        # the model how many tools it has called so it can decide to finish.
        if cli_goal_mode.get() and self._turn_total_calls >= _TURN_TOTAL_REMINDER_START and (
            self._turn_total_calls == _TURN_TOTAL_REMINDER_START
            or (self._turn_total_calls - _TURN_TOTAL_REMINDER_START)
            % _TURN_TOTAL_REMINDER_INTERVAL
            == 0
        ):
            reminders.append(_make_turn_total_reminder(self._turn_total_calls))

        return "".join(reminders) if reminders else None

    def _identical_failure_thresholds(self) -> tuple[int, int]:
        warn_at = _IDENTICAL_FAILURE_WARN_AT
        stop_at = _IDENTICAL_FAILURE_STOP_AT
        config = getattr(self._runtime, "config", None)
        loop_control = getattr(config, "loop_control", None)
        cfg_warn = getattr(loop_control, "identical_failure_warn_at", None)
        cfg_stop = getattr(loop_control, "identical_failure_stop_at", None)
        if isinstance(cfg_warn, int) and not isinstance(cfg_warn, bool) and cfg_warn >= 1:
            warn_at = cfg_warn
        if isinstance(cfg_stop, int) and not isinstance(cfg_stop, bool) and cfg_stop >= 1:
            stop_at = max(cfg_stop, warn_at)
        return warn_at, max(stop_at, warn_at)

    @staticmethod
    def _append_outcome_reminder(results: Any, reminder_text: str) -> None:
        """Append *reminder_text* to the error outputs of this step's results."""
        if not isinstance(results, list):
            return
        for index, result in enumerate(results):
            try:
                return_value = result.return_value
                if not bool(getattr(return_value, "is_error", False)):
                    continue
                updated = _append_reminder_to_return_value(return_value, reminder_text)
                results[index] = result.model_copy(update={"return_value": updated})
            except Exception:
                continue

    def record_step_outcomes(
        self,
        results: Sequence[Any],
        *,
        has_reasoning: bool = False,
    ) -> None:
        """Track step outcomes for reasoning-aware loop detection.

        Called by KimiSoul right after tool execution with this step's results
        (and whether the assistant message carried a thinking block).

        * Observable progress (any non-error result, or a changed error
          signature) clears the identical-failure ladder; when the step was
          reasoned, it also resets the ordinary no-thinking repeat ladders.
        * The same failing ``(call_key, error_signature)`` repeating (even
          with reasoning between calls) increments the identical-failure count:
          a targeted warning is appended at the warn threshold (default 3) and
          the turn is force-stopped at the stop threshold (default 5).
        """
        if not self._tool_loop_guard_enabled():
            return
        try:
            result_list = list(results or ())
            failed_entries: list[tuple[ToolCallKey, str]] = []
            has_success = False
            for result in result_list:
                return_value = getattr(result, "return_value", None)
                if return_value is None:
                    continue
                if bool(getattr(return_value, "is_error", False)):
                    call_id = getattr(result, "tool_call_id", None)
                    call_key = (
                        self._step_call_key_by_id.get(call_id) if call_id else None
                    )
                    if call_key is None:
                        tool_name = (
                            self._step_tool_name_by_id.get(call_id, "unknown")
                            if call_id
                            else "unknown"
                        )
                        call_key = (tool_name, "")
                    failed_entries.append(
                        (call_key, _normalize_failure_signature(return_value))
                    )
                else:
                    has_success = True

            if has_success:
                # Observable progress: at least one non-error result. Resolve
                # the identical-failure ladder and honor reasoning progress.
                self._failure_signature_state = None
                self._failure_signature_count = 0
                if has_reasoning:
                    self._reset_loop_progress_counters()
                return

            if failed_entries:
                unique = sorted({f"{key}::{sig}" for key, sig in failed_entries})
                combined = " || ".join(unique)
                primary_key = failed_entries[0][0]
                state = (primary_key, combined)
                if self._failure_signature_state == state:
                    self._failure_signature_count += 1
                    changed_signature = False
                else:
                    previous_state = self._failure_signature_state
                    self._failure_signature_state = state
                    self._failure_signature_count = 1
                    # Only a *changed* error signature is observable progress;
                    # a brand-new failure is not progress over anything.
                    changed_signature = previous_state is not None
                warn_at, stop_at = self._identical_failure_thresholds()
                if changed_signature and has_reasoning:
                    # A *changed* error signature is observable progress even
                    # though every result failed: reset the no-thinking ladders
                    # but keep counting the identical-failure ladder.
                    self._reset_loop_progress_counters()
                if self._failure_signature_count >= stop_at:
                    self._append_outcome_reminder(
                        result_list,
                        _make_identical_failure_stop_text(
                            primary_key[0], self._failure_signature_count
                        ),
                    )
                    self._mark_force_stop("identical-failure", primary_key)
                elif self._failure_signature_count == warn_at:
                    self._append_outcome_reminder(
                        result_list,
                        _make_identical_failure_warning(
                            primary_key[0], self._failure_signature_count
                        ),
                    )
                # Replace the caller's list entries in-place so the reminder
                # reaches the tool messages grown into context next.
                if result_list is not results and isinstance(results, list):
                    results[:] = result_list
                return

            # No tool results (e.g. text-only step): reasoning is progress.
            if has_reasoning:
                self._reset_loop_progress_counters()
        except Exception:  # noqa: BLE001 — loop bookkeeping must never break a step
            logger.debug("record_step_outcomes failed", exc_info=True)

    @property
    def dedup_triggered(self) -> bool:
        """Whether a call repeated from an earlier step was seen in this step."""
        return self._dedup_triggered

    @property
    def force_stop_turn(self) -> bool:
        return self._force_stop_turn

    @property
    def force_stop_reason(self) -> str | None:
        """Why the turn was flagged for a forced stop (``None`` when clear).

        One of ``"adjacent-repeat"`` (the same call repeated back to back),
        ``"cycle-repeat"`` (one exact call reappearing inside a short cycle) or
        ``"different-args-overuse"`` (one tool called with too many distinct
        arguments).
        """
        return self._force_stop_reason

    @property
    def force_stop_key(self) -> ToolCallKey | None:
        """The tool call key (``(tool_name, canonical_args)``) that tripped the
        loop detector, when applicable."""
        return self._force_stop_key

    def _mark_force_stop(self, reason: str, call_key: ToolCallKey) -> None:
        """Flag the turn for a forced stop, keeping the first reason that fired."""
        self._force_stop_turn = True
        if self._force_stop_reason is None:
            self._force_stop_reason = reason
            self._force_stop_key = call_key

    async def handle_direct(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        call_id: str | None = None,
        bypass_step_dedup: bool = True,
        check_hidden: bool = True,
        enforce_second_class: bool = True,
        for_ptc: bool = False,
        blocked_tools: frozenset[str] | set[str] | None = None,
        allowed_tools: frozenset[str] | set[str] | None = None,
    ) -> ToolReturnValue:
        """Invoke a registered tool directly through the full ``handle()`` pipeline.

        Used by ``mcp_invoke`` and Python PTC so deferred/programmatic calls run
        through the exact same argument repair, read-only guard, PreToolUse/PostToolUse
        hooks, approval checks, and output sanitization/truncation as normal tool calls.

        This is the *programmatic* path, so the second-class gate applies by default:
        a second-class tool stays uncallable here until ``tool_search`` activated it.
        Hosts that resolve such a tool through their own discovery channel can opt out
        with ``enforce_second_class=False``.

        ``for_ptc=True`` marks a Python PTC subcall: ``blocked_tools`` /
        ``allowed_tools`` are enforced *after* alias and fuzzy name resolution so
        aliases/redirects cannot bypass the recursion or allowlist guards; the
        subcall is kept out of parent repeat/dedup bookkeeping; ``read`` bypasses
        the content cache; and micro-compression, ``max_bytes`` truncation and
        appended warning/reminder text are skipped so the tool returns complete,
        uncorrupted output.
        """
        resolved = self.resolve_mcp_alias(tool_name) or tool_name
        if check_hidden and resolved in self._hidden_tools:
            return ToolError(
                output="",
                message=f"Tool `{resolved}` is currently unavailable (hidden/removed mid-session).",
                brief="Tool unavailable",
            )
        parent_call = current_tool_call.get()
        synthetic_id = call_id or (
            f"{parent_call.id}:direct:{self._turn_total_calls + 1}"
            if parent_call is not None
            else f"direct:{self._turn_total_calls + 1}"
        )
        encoded_args = orjson.dumps(arguments if isinstance(arguments, dict) else {}).decode("utf-8")
        tc = ToolCall(
            id=synthetic_id,
            function=ToolCall.FunctionBody(name=resolved, arguments=encoded_args),
        )
        res = self._handle_impl(
            tc,
            bypass_step_dedup=bypass_step_dedup,
            enforce_second_class=enforce_second_class,
            for_ptc=for_ptc,
            blocked_tools=blocked_tools,
            allowed_tools=allowed_tools,
        )
        if isinstance(res, asyncio.Task):
            res = await res
        return res.return_value

    def handle(self, tool_call: ToolCall) -> HandleResult:
        return self._handle_impl(tool_call, bypass_step_dedup=False)

    def _handle_impl(
        self,
        tool_call: ToolCall,
        *,
        bypass_step_dedup: bool = False,
        enforce_second_class: bool = True,
        for_ptc: bool = False,
        blocked_tools: frozenset[str] | set[str] | None = None,
        allowed_tools: frozenset[str] | set[str] | None = None,
    ) -> HandleResult:
        token = current_tool_call.set(tool_call)
        try:
            tool_name = tool_call.function.name
            original_tool_name = tool_name
            self._step_tool_name_by_id[tool_call.id] = tool_name

            from kosong.utils.jsonx import loads_relaxed

            try:
                arguments: JsonType = loads_relaxed(tool_call.function.arguments or "{}")
            except (orjson.JSONDecodeError, ValueError) as e:
                logger.warning(
                    "Tool call JSON parse error: {tool_name} (call_id={call_id}): {error}",
                    tool_name=tool_name,
                    call_id=tool_call.id,
                    error=e,
                )
                return ToolResult(tool_call_id=tool_call.id, return_value=ToolParseError(str(e)))

            arguments = _parse_stringified_arguments(arguments)
            if not isinstance(arguments, dict):
                return ToolResult(
                    tool_call_id=tool_call.id,
                    return_value=ToolParseError(
                        "Tool arguments must be a JSON object"
                    ),
                )
            name_note: str | None = None
            arg_repair_notes: list[str] = []

            def _current_repair_warning() -> str | None:
                if for_ptc:
                    return None  # PTC machine-parsed output must never get <system-warning>.
                parts: list[str] = []
                if name_note:
                    parts.append(name_note)
                parts.extend(arg_repair_notes)
                return _format_repair_system_warning(parts)

            def _wrap_sync_result(
                tr: ToolResult, custom_warning: str | None = None
            ) -> ToolResult:
                w = custom_warning if custom_warning is not None else _current_repair_warning()
                if not w or for_ptc:
                    return tr
                return ToolResult(
                    tool_call_id=tr.tool_call_id,
                    return_value=_append_text_preserving_exit_code(tr.return_value, w),
                    started_at=tr.started_at,
                )

            sent_tool_name = tool_name
            if tool_name not in self._tool_dict:
                # Tools callable right now without tool_search: non-hidden AND
                # (not second-class OR already activated).
                callable_first_class = {
                    n
                    for n in self._tool_dict
                    if not self.is_hidden(n)
                    and (not self.is_second_class(n) or self.is_activated(n))
                }
                name_res = resolve_tool_name_v2(
                    tool_name,
                    loaded_names=list(self._tool_dict.keys()),
                    first_class_names=callable_first_class,
                    platform=sys.platform,
                    resolve_mcp_alias=self.resolve_mcp_alias,
                    use_damerau=True,
                    extra_aliases=_PLATFORM_REDIRECTS_NORM,
                )
                if name_res.name is None:
                    extra_lines: list[str] = []
                    # Static guidance for well-known foreign tool names: hint only,
                    # NEVER auto-execute subcommand tools.
                    if sent_tool_name.lower().replace("-", "_") in (
                        "str_replace_editor",
                        "str_replace_based_edit_tool",
                        "text_editor",
                    ):
                        cmd_hint = (
                            arguments.get("command") if isinstance(arguments, dict) else None
                        )
                        if cmd_hint == "view":
                            extra_lines.append(
                                "For viewing/reading files use `read` instead of `str_replace_editor`."
                            )
                        elif cmd_hint in ("str_replace", "insert"):
                            extra_lines.append(
                                "For replacing or inserting text use `edit` instead of `str_replace_editor`."
                            )
                        elif cmd_hint == "create":
                            extra_lines.append(
                                "For creating files use `write` instead of `str_replace_editor`."
                            )
                        else:
                            extra_lines.append(
                                "Use `read` to view files, `edit` to modify text, and `write` "
                                "to create files instead of `str_replace_editor`."
                            )
                    if name_res.suggestions:
                        # ToolNotFoundError already formats `did you mean ...` from suggestions.
                        pass
                    elif callable_first_class:
                        menu = ", ".join(sorted(callable_first_class))
                        extra_lines.append(f"Available tools in this session: {menu}.")
                    err = ToolNotFoundError(sent_tool_name, name_res.suggestions)
                    if extra_lines:
                        err = err.model_copy(
                            update={"message": f"{err.message}\n" + "\n".join(extra_lines)}
                        )
                    return ToolResult(tool_call_id=tool_call.id, return_value=err)

                if name_res.corrected and name_res.name != sent_tool_name:
                    logger.info(
                        "Auto-corrected tool name: {original} -> {target}",
                        original=sent_tool_name,
                        target=name_res.name,
                    )
                    name_note = name_res.note
                tool_name = name_res.name
                self._step_tool_name_by_id[tool_call.id] = tool_name

            # ── PTC recursion / allowlist gate ────────────────────────────────
            # Runs after alias/redirect/fuzzy name resolution so a PTC subcall
            # cannot slip past the recursion (`python`) or ptc_tools allowlist
            # guards by calling through an alias, redirect or fuzzy-matched typo.
            if blocked_tools is not None and tool_name in blocked_tools:
                return _wrap_sync_result(
                    ToolResult(
                        tool_call_id=tool_call.id,
                        return_value=ToolError(
                            output="",
                            message=f"Tool `{tool_name}` is blocked in PTC mode.",
                            brief=(
                                "Recursion blocked"
                                if tool_name == "python"
                                else "Tool blocked"
                            ),
                        ),
                    )
                )
            if (
                allowed_tools is not None
                and tool_name not in allowed_tools
                and original_tool_name not in allowed_tools
            ):
                return _wrap_sync_result(
                    ToolResult(
                        tool_call_id=tool_call.id,
                        return_value=ToolError(
                            output="",
                            message=(
                                f"Tool `{original_tool_name}` (resolved to `{tool_name}`) is not in "
                                "ptc_tools allowlist. Call `tools.list_names()` to see available tools."
                            ),
                            brief="Tool not allowed",
                        ),
                    )
                )

            # ── Second-class gate ─────────────────────────────────────────────
            # Runs right after name resolution and before argument canonicalization,
            # dedup bookkeeping, the read-only guard, PreToolUse and approval, so a
            # call to a second-class tool that was never revealed by `tool_search`
            # executes *no tool logic at all* — it just learns to search first.
            if enforce_second_class:
                rejection = self._second_class_rejection(tool_name)
                if rejection is not None:
                    logger.info(
                        "Rejected early call to second-class tool {tool_name}",
                        tool_name=tool_name,
                    )
                    custom_warning: str | None = None
                    if name_note is not None:
                        matched_note = (
                            f"Tool `{sent_tool_name}` matched second-class tool `{tool_name}`; "
                            "it was not executed. Unlock via the rejection's tool_search "
                            "instructions first."
                        )
                        custom_warning = _format_repair_system_warning(
                            [matched_note, *arg_repair_notes]
                        )
                    return _wrap_sync_result(
                        ToolResult(tool_call_id=tool_call.id, return_value=rejection),
                        custom_warning=custom_warning,
                    )

            tool = self._tool_dict[tool_name]
            arguments = _maybe_unwrap_nested_arguments(arguments, tool)
            # Stage A key normalization runs BEFORE dedup call_key, unsupported-arg
            # warnings, and PreToolUse hooks (only for schema-backed CallableTool2).
            if isinstance(tool, CallableTool2) and isinstance(arguments, dict):
                props = tool.base.parameters.get("properties", {})
                stage_a = normalize_arg_keys_stage_a(
                    tool.params,
                    arguments,
                    wire_properties=props if isinstance(props, dict) else None,
                    max_timeout_seconds=MAX_TIMEOUT_SECONDS,
                )
                arguments = stage_a.arguments
                arg_repair_notes.extend(stage_a.notes)
            canonical_args = _canonical_tool_arguments(arguments)
            call_key = (tool_name, canonical_args)
            self._step_call_key_by_id[tool_call.id] = call_key
            if not for_ptc:
                self._current_step_calls.append(call_key)
                self._turn_total_calls += 1

            # Same-step dedup: wait for the original task and copy its result.
            # Stateful/action tools can legitimately repeat an identical call
            # (double click, shell retry, MCP side effect), so never merge them.
            stateful_call = (
                _is_action_tool(tool_name)
                or tool_name in {"bash", "pwsh", "Run", "python"}
                or tool_name.startswith("mcp__")
            )
            if (
                not bypass_step_dedup
                and not stateful_call
                and call_key in self._current_step_tasks
            ):
                original_task = self._current_step_tasks[call_key]

                async def _await_dup() -> ToolResult:
                    original_result = await original_task
                    return ToolResult(
                        tool_call_id=tool_call.id,
                        return_value=original_result.return_value,
                        started_at=original_result.started_at,
                    )

                return asyncio.create_task(_await_dup())

            # ── Repeat / cycle detection ──────────────────────────────────────
            # Only calls that actually execute are recorded: a same-step
            # duplicate above is a copied result, not extra work.  Wherever a
            # repeat is implied the key is the exact ``(tool name, canonical
            # arguments)`` pair, so the same tool called with different
            # arguments is only ever tracked by the different-args ladder.
            # PTC subcalls run outside the parent's loop/dedup bookkeeping so a
            # programmatic loop never trips the parent's repeat guards or shows
            # up as a call made by the parent step.
            reminder_text: str | None = None
            if not for_ptc:
                self._dedup_triggered = call_key in self._seen_call_keys
                self._turn_call_history.append(call_key)
                self._tool_call_counts[tool_name] = (
                    self._tool_call_counts.get(tool_name, 0) + 1
                )
                reminder_text = self._repeat_reminder(call_key)
                normalized_reminder = self._normalized_command_reminder(
                    tool_name, arguments
                )
                if normalized_reminder:
                    reminder_text = (reminder_text or "") + normalized_reminder

            # Detect argument keys the tool does not support. Never mutates
            # the arguments; the warning is appended to the tool result below.
            unsupported_args_text: str | None = None
            if isinstance(tool, CallableTool2):
                # ``arguments`` is always a dict here (coerced at the top of
                # handle()); detection never mutates it.
                unsupported_keys = _unsupported_argument_keys(tool.params, arguments)
                if unsupported_keys:
                    logger.warning(
                        "Ignoring unsupported argument(s) for tool {tool_name} "
                        "(call_id={call_id}): {keys}",
                        tool_name=tool_name,
                        call_id=tool_call.id,
                        keys=unsupported_keys,
                    )
                    if not for_ptc:
                        unsupported_args_text = _make_unsupported_args_warning(
                            tool_name, tool.params, unsupported_keys
                        )

            # --- Read-only mode guard ---
            if (
                self._runtime is not None
                and self._runtime.read_only
                and tool_name not in _READ_ONLY_ALLOWED_WRITES
                and (
                    tool_name in _READ_ONLY_BLOCKED_TOOLS
                    or tool_name.startswith("mcp__")
                )
            ):
                return _wrap_sync_result(
                    ToolResult(
                        tool_call_id=tool_call.id,
                        return_value=ToolError(
                            message=(
                                f"Tool '{tool_name}' is not available in read-only mode. "
                                "The agent should end the conversation immediately."
                            ),
                            brief="Unavailable in read-only mode",
                        ),
                    )
                )

            async def _call():
                tool_input_dict = arguments if isinstance(arguments, dict) else {}

                # --- PreToolUse ---
                from kimi_cli.hooks import events

                results = await self._hook_engine.trigger(
                    "PreToolUse",
                    matcher_value=tool_name,
                    input_data=events.pre_tool_use(
                        session_id=_get_session_id(),
                        cwd=self._hook_cwd(),
                        tool_name=tool_name,
                        tool_input=tool_input_dict,
                        tool_call_id=tool_call.id,
                    ),
                )
                for result in results:
                    if result.action == "block":
                        return ToolResult(
                            tool_call_id=tool_call.id,
                            return_value=ToolError(
                                message=result.reason or "Blocked by PreToolUse hook",
                                brief="Hook blocked",
                            ),
                        )

                # --- Execute tool ---
                t0 = time.monotonic()
                exec_started_at: float | None = None
                try:
                    if isinstance(tool, CallableTool2):
                        repaired_arguments = repair_tool_arguments(tool.params, arguments)
                    else:
                        repaired_arguments = repair_json_schema_arguments(
                            tool.parameters, arguments
                        )
                    if isinstance(repaired_arguments, dict):
                        repaired_arguments = _repair_todo_arguments(
                            tool_name, repaired_arguments
                        )

                    # Long-content param extraction: detect malformed params and save to temp files.
                    # When the LLM passes a long content param (command, code, content, etc.) in
                    # the wrong format (JSON-encoded, list instead of string, etc.), the raw content
                    # is saved to a temp file and a helpful error message is returned.  The next call
                    # can use ``read`` to inspect the file and retry with the correct format.
                                                  # NOTE: inline import: kimi_cli.tools.common pulls in
                              # kimi_cli.session at import time, so it is loaded lazily
                              # here instead of at toolset module level.
                    from kimi_cli.tools.common import (  # fmt: skip
                        _extract_and_save_long_param,
                        _build_long_param_retry_msg,
                    )
                    saved_files = _extract_and_save_long_param(
                        arguments if isinstance(arguments, dict) else {},
                        tool_name,
                        ext=".txt",
                    )
                    if saved_files:
                        msg = _build_long_param_retry_msg(
                            saved_files,
                            "Parameters appear to be in the wrong format. "
                            "The raw content has been saved to temp files.",
                        )
                        return ToolResult(
                            tool_call_id=tool_call.id,
                            return_value=ToolError(
                                message=msg,
                                brief="Malformed parameter",
                            ),
                        )

                    # PTC reads must return actual file content: the read cache
                    # would otherwise swap it for an "[unchanged since turn N]"
                    # context pointer that is useless inside Python code.
                    if (
                        for_ptc
                        and tool_name == "read"
                        and isinstance(repaired_arguments, dict)
                        and "force_reread" not in repaired_arguments
                    ):
                        repaired_arguments = {
                            **repaired_arguments,
                            "force_reread": True,
                        }
                    async def _invoke_tool() -> ToolReturnValue:
                        nonlocal exec_started_at
                        exec_started_at = time.time()
                        if isinstance(tool, CallableTool2):
                            return await tool.call(
                                repaired_arguments, report_repairs=not for_ptc
                            )
                        return await tool.call(repaired_arguments)

                    # Lightweight concurrency admission (after PreToolUse hook
                    # and argument repair, immediately before tool.call).  All
                    # lock awaits happen inside this spawned coroutine — never
                    # in _handle_impl's synchronous dispatch segment.
                    session_id = _get_session_id()
                    if not session_id and self._runtime is not None:
                        session_id = str(
                            getattr(getattr(self._runtime, "session", None), "id", "")
                            or ""
                        )
                    _admission_category, admission_lock_key = classify_tool_admission(
                        tool_name, repaired_arguments, session_id
                    )
                    if admission_lock_key is not None:
                        async with keyed_lock(admission_lock_key):
                            ret = await _invoke_tool()
                    else:
                        ret = await _invoke_tool()
                    if ret.message:
                        ret.message = _prefilter_tool_result_text(ret.message, tool_name)
                    if ret.is_error and not ret.message:
                        # ToolResult's message converter otherwise falls back to
                        # the unfiltered display brief for an empty error message.
                        ret.message = "Tool call failed; its message was not text-safe."
                    clean_text_tool = tool_name in _CLEAN_TEXT_TOOLS
                    if isinstance(ret.output, str):
                        ret.output = _prefilter_tool_result_text(ret.output, tool_name)
                        if clean_text_tool:
                            ret.output = _strip_invalid_surrogates(ret.output)
                        elif len(ret.output) >= 8192:
                            ret.output = await asyncio.to_thread(
                                _sanitize_tool_output_text, ret.output
                            )
                        else:
                            ret.output = _sanitize_tool_output_text(ret.output)
                    elif isinstance(ret.output, list):
                        sanitized_parts: list[ContentPart] = []
                        for part in ret.output:
                            if isinstance(part, TextPart):
                                cleaned = _prefilter_tool_result_text(part.text, tool_name)
                                cleaned = (
                                    _strip_invalid_surrogates(cleaned)
                                    if clean_text_tool
                                    else sanitize_for_tokenizer(cleaned)
                                )
                                if cleaned or clean_text_tool:
                                    part.text = cleaned
                                    sanitized_parts.append(part)
                            elif isinstance(part, ThinkPart):
                                cleaned = _prefilter_tool_result_text(part.think, tool_name)
                                cleaned = (
                                    _strip_invalid_surrogates(cleaned)
                                    if clean_text_tool
                                    else sanitize_for_tokenizer(cleaned)
                                )
                                if cleaned or clean_text_tool:
                                    part.think = cleaned
                                    sanitized_parts.append(part)
                            else:
                                sanitized_parts.append(part)
                        ret.output = sanitized_parts
                    if not for_ptc:
                        # Layer 1 belt-and-suspenders micro-compression:
                        # cover tools that never integrated Layer 0 (MCP tools).
                        # Clean text tools (read/edit/write/grep/bash/pwsh) skip
                        # micro-compression so file/output bytes stay verbatim.
                        disable_layer1_mc = clean_text_tool or bool(
                            getattr(tool, "disable_layer1_micro_compress", False)
                        )
                        if not disable_layer1_mc:
                            if isinstance(ret.output, str):
                                if len(ret.output) >= _MICRO_COMPRESS_MIN_TEXT:
                                    kind = (
                                        "code"
                                        if _looks_like_readfile_text(ret.output)
                                        else "log"
                                    )
                                    mc_config = MicroCompressConfig()
                                    if len(ret.output) >= 8192:
                                        ret.output = await asyncio.to_thread(
                                            _mc_compress_str,
                                            ret.output,
                                            kind=kind,
                                            config=mc_config,
                                        )
                                    else:
                                        ret.output = _mc_compress_str(
                                            ret.output,
                                            kind=kind,
                                            config=mc_config,
                                        )
                            elif isinstance(ret.output, list):
                                ret.output = _micro_compress_parts(ret.output)
                        self_bounded = bool((ret.extras or {}).get("self_bounded"))
                        max_bytes = self._get_max_output_bytes()
                        ceiling = self._tool_output_byte_ceiling()
                        if isinstance(ret.output, str):
                            output_size = len(ret.output.encode("utf-8"))
                        else:
                            parts = ret.output if isinstance(ret.output, list) else [ret.output]
                            output_size = sum(_part_byte_size(p) for p in parts)
                        # ``self_bounded`` tools (read/grep/shell) cap themselves at
                        # 50 KiB and skip secondary folding of the window-derived
                        # budget — but an explicit ``loop_control.tool_output_max_bytes``
                        # ceiling (e.g. 32 KiB for workers) bounds them too.
                        if output_size > max_bytes and not (self_bounded and ceiling is None):
                            # Keep ToolOk/ToolError status and return a bounded
                            # head+tail preview (at least ~1 KiB) plus persistence pointers.
                            # Under an explicit ceiling, reserve headroom for the
                            # truncation notice so preview + notice also fit inside it.
                            preview_budget = (
                                max(max_bytes - 1024, 1024)
                                if ceiling is not None
                                else max(max_bytes, 1024)
                            )
                            dump_info = await self._dump_oversized_output_info(
                                ret.output, tool_name
                            )
                            display_path = dump_info.display_path
                            recall_callable = (
                                self.find("recall") is not None
                                and (
                                    not self.is_second_class("recall")
                                    or self.is_activated("recall")
                                )
                            )
                            artifact_marker = (
                                dump_info.artifact_marker if recall_callable else ""
                            )
                            if isinstance(ret.output, str):
                                preview = _fold_text_preview_bytes(
                                    ret.output, preview_budget
                                )
                                preview_output: str | list[ContentPart] = preview.text
                            else:
                                media_parts = [
                                    p
                                    for p in parts
                                    if isinstance(
                                        p, (ImageURLPart, AudioURLPart, VideoURLPart)
                                    )
                                ]
                                text_parts = [
                                    p for p in parts if isinstance(p, (TextPart, ThinkPart))
                                ]
                                text_for_preview = _output_to_dump_text(text_parts)
                                preview = _fold_text_preview_bytes(
                                    text_for_preview, preview_budget
                                )
                                preview_output = [
                                    *media_parts,
                                    TextPart(text=preview.text),
                                ]
                            base_message = ret.message.strip() if ret.message else ""
                            if display_path:
                                if output_size <= _OUTPUT_DUMP_MAX_BYTES:
                                    notice = (
                                        f"[Output truncated; full output saved to {display_path}. "
                                        "Read that path with read (offset/limit) or grep to inspect the rest.]"
                                    )
                                else:
                                    notice = (
                                        f"[Output truncated; only the first {_OUTPUT_DUMP_MAX_BYTES} bytes "
                                        f"were saved to {display_path} ({output_size} bytes total). "
                                        "Read that path with read (offset/limit) or grep to inspect the rest.]"
                                    )
                                if artifact_marker:
                                    notice = f"{notice} {artifact_marker}"
                            elif artifact_marker:
                                notice = (
                                    f"Tool output exceeded {output_size} bytes "
                                    f"(limit {max_bytes}); returned a head+tail preview. "
                                    f"{artifact_marker}; use `read` (offset/limit) "
                                    f"or `grep` to inspect it."
                                )
                            else:
                                notice = (
                                    f"Tool output exceeded {output_size} bytes "
                                    f"(limit {max_bytes}); returned a head+tail preview inline. "
                                    f"Narrow the command itself with `| head`/`| tail` or `grep`."
                                )
                            if base_message.startswith("Exit code:"):
                                # Keep `Exit code: N` as ret.message untouched so
                                # tool_result_to_message places it on the final line.
                                extra_text = notice
                                if isinstance(preview_output, str):
                                    preview_output = f"{preview_output}\n\n{extra_text}"
                                else:
                                    preview_output = [
                                        *preview_output,
                                        TextPart(text=extra_text),
                                    ]
                                ret = ret.model_copy(
                                    update={
                                        "output": preview_output,
                                        "message": ret.message,
                                    }
                                )
                            else:
                                new_message = (
                                    f"{base_message}\n{notice}" if base_message else notice
                                )
                                ret = ret.model_copy(
                                    update={
                                        "output": preview_output,
                                        "message": new_message,
                                    }
                                )
                except Exception as e:
                    # Argument-coercion failures are reported as a *value*
                    # (ToolValidateError) so the model can re-format its call.
                    #
                    # This branch must stay inside the generic handler: Python does
                    # not re-dispatch an exception raised inside an `except` clause
                    # to its sibling clauses, so the previous
                    # `except (TypeError, ValueError) ... raise` shape let both
                    # argument errors and unrelated TypeErrors/ValueErrors escape
                    # as a failed task from handle(). StepResult.tool_results()
                    # only converts CancelledError, so the escaped exception was
                    # re-raised in the agent step and aborted the whole turn.
                    # (Regression tests: tests/core/test_toolset.py,
                    # test_handle_*_returns_tool_*_error.)
                    if isinstance(e, (TypeError, ValueError)) and (
                        "dictionary update sequence" in str(e)
                        or "argument" in str(e).lower()
                    ):
                        logger.exception(
                            "Tool argument coercion failed: {tool_name} (call_id={call_id})",
                            tool_name=tool_name,
                            call_id=tool_call.id,
                        )
                        return ToolResult(
                            tool_call_id=tool_call.id,
                            return_value=ToolValidateError(
                                f"Invalid arguments for tool `{tool_name}`: {e}"
                            ),
                            started_at=exec_started_at,
                        )
                    tool_elapsed = time.monotonic() - t0
                    logger.exception(
                        "Tool execution failed: {tool_name} (call_id={call_id})",
                        tool_name=tool_name,
                        call_id=tool_call.id,
                    )
                    # --- PostToolUseFailure (fire-and-forget) ---
                    self._hook_engine.fire_and_forget_trigger(
                        "PostToolUseFailure",
                        matcher_value=tool_name,
                        input_data=events.post_tool_use_failure(
                            session_id=_get_session_id(),
                            cwd=self._hook_cwd(),
                            tool_name=tool_name,
                            tool_input=tool_input_dict,
                            error=str(e),
                            tool_call_id=tool_call.id,
                        ),
                    )

                    return ToolResult(
                        tool_call_id=tool_call.id,
                        return_value=ToolRuntimeError(
                            _prefilter_tool_result_text(str(e), tool_name)
                        ),
                        started_at=exec_started_at,
                    )

                tool_elapsed = time.monotonic() - t0
                logger.info(
                    "Tool {tool_name} completed in {elapsed:.1f}s (call_id={call_id})",
                    tool_name=tool_name,
                    elapsed=tool_elapsed,
                    call_id=tool_call.id,
                )

                # --- PostToolUse (fire-and-forget) ---
                self._hook_engine.fire_and_forget_trigger(
                    "PostToolUse",
                    matcher_value=tool_name,
                    input_data=events.post_tool_use(
                        session_id=_get_session_id(),
                        cwd=self._hook_cwd(),
                        tool_name=tool_name,
                        tool_input=tool_input_dict,
                        tool_output=str(ret)[:2000],
                        tool_call_id=tool_call.id,
                    ),
                )

                return ToolResult(
                    tool_call_id=tool_call.id,
                    return_value=ret,
                    started_at=exec_started_at,
                )

            async def _call_bound():
                """Bind the active tool session so persisted outputs route to
                the durable ArtifactStore."""
                session = (
                    getattr(self._runtime, "session", None)
                    if self._runtime is not None
                    else None
                )
                token = None
                if session is not None:
                    try:
                        from kimi_cli.soul.artifact_store import set_active_session

                        token = set_active_session(session)
                    except Exception:  # noqa: BLE001
                        token = None
                self._inflight_tool_calls += 1
                try:
                    return await _call()
                finally:
                    self._inflight_tool_calls = max(0, self._inflight_tool_calls - 1)
                    if token is not None:
                        try:
                            from kimi_cli.soul.artifact_store import (
                                reset_active_session,
                            )

                            reset_active_session(token)
                        except Exception:  # noqa: BLE001
                            pass

            task = asyncio.create_task(_call_bound())

            # Combine repair warning (name + Stage A arg notes), unsupported-args warning and reminder (dedup) texts.
            # PTC subcalls never get text appended: `<system-warning>` or reminder blocks would corrupt machine-parsed JSON.
            append_text = ""
            if not for_ptc:
                repair_warning = _current_repair_warning()
                if repair_warning is not None:
                    append_text += repair_warning
                if unsupported_args_text is not None:
                    append_text += unsupported_args_text
                if reminder_text is not None:
                    append_text += reminder_text

            if append_text:
                async def _wrap_with_text(
                    inner_task: asyncio.Task[ToolResult],
                    text: str,
                ) -> ToolResult:
                    tr = await inner_task
                    return ToolResult(
                        tool_call_id=tr.tool_call_id,
                        return_value=_append_text_preserving_exit_code(tr.return_value, text),
                        started_at=tr.started_at,
                    )

                task = asyncio.create_task(_wrap_with_text(task, append_text))

            if not bypass_step_dedup:
                self._current_step_tasks[call_key] = task
            return task
        finally:
            current_tool_call.reset(token)

    def register_external_tool(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
    ) -> tuple[bool, str | None]:
        if name in self._tool_dict:
            existing = self._tool_dict[name]
            if not isinstance(existing, WireExternalTool):
                return False, "tool name conflicts with existing tool"
        try:
            tool = WireExternalTool(
                name=name,
                description=description,
                parameters=parameters,
            )
        except Exception as e:
            return False, str(e)
        self.add(tool)
        return True, None

    @property
    def mcp_servers(self) -> dict[str, MCPServerInfo]:
        """Get MCP servers info."""
        return self._mcp_servers

    def mcp_status_snapshot(self) -> MCPStatusSnapshot | None:
        """Return a read-only snapshot of current MCP startup state."""
        if not self._mcp_servers:
            return None

        servers = tuple(
            MCPServerSnapshot(
                name=name,
                status=info.status,
                tools=tuple(tool.name for tool in info.tools),
                resources=info.resources,
                prompts=info.prompts,
            )
            for name, info in self._mcp_servers.items()
        )
        return MCPStatusSnapshot(
            loading=self.has_pending_mcp_tools(),
            connected=sum(1 for server in servers if server.status == "connected"),
            total=len(servers),
            tools=sum(len(server.tools) for server in servers),
            servers=servers,
        )

    def defer_mcp_tool_loading(self, mcp_configs: list[MCPConfig], runtime: Runtime) -> None:
        """Store MCP configs for a later background startup."""
        self._deferred_mcp_load = (list(mcp_configs), runtime)

    def has_deferred_mcp_tools(self) -> bool:
        """Return True when MCP loading is configured but has not started yet."""
        return self._deferred_mcp_load is not None

    async def start_deferred_mcp_tool_loading(self) -> bool:
        """Start any deferred MCP loading in the background."""
        if self._deferred_mcp_load is None:
            return False
        if self._mcp_loading_task is not None or self._mcp_servers:
            self._deferred_mcp_load = None
            return False

        mcp_configs, runtime = self._deferred_mcp_load
        self._deferred_mcp_load = None
        await self.load_mcp_tools(mcp_configs, runtime, in_background=True)
        return True

    def load_tools(self, tool_paths: list[str], dependencies: dict[type[Any], Any]) -> None:
        """
        Load tools from paths like `kimi_cli.tools.shell:Shell`.

        Raises:
            InvalidToolError(KimiCLIException, ValueError): When any tool cannot be loaded.
        """

        from kimi_cli.utils import startup_profile

        # On Windows, ``find_bash()`` and ``find_pwsh()`` each spawn external
        # probe processes (``where.exe`` / ``bash.exe``). When shell tools are
        # in the manifest and their caches are cold, launch the probes in
        # background threads BEFORE loading the remaining tools so OS child-
        # process startup overlaps with Python tool imports. Tools are still
        # registered on ``self`` in exact ``tool_paths`` order.
        shell_paths = {
            p
            for p in tool_paths
            if sys.platform == "win32" and (p.endswith(":bash") or p.endswith(":pwsh"))
        }
        probe_pool, probe_futures = self._start_windows_shell_probes(shell_paths)
        loaded_by_path: dict[str, ToolType | None] = {}
        skipped_paths: set[str] = set()

        def _load_one(tool_path: str) -> None:
            try:
                if startup_profile.is_enabled():
                    with startup_profile.span(f"tool:{tool_path.rsplit(':', 1)[-1]}"):
                        loaded_by_path[tool_path] = self._load_tool(tool_path, dependencies)
                else:
                    loaded_by_path[tool_path] = self._load_tool(tool_path, dependencies)
            except SkipThisTool:
                logger.info("Skipping tool: {tool_path}", tool_path=tool_path)
                skipped_paths.add(tool_path)

        try:
            if probe_futures:
                # Load non-shell tools first while the OS runs shell probes in parallel.
                for tool_path in tool_paths:
                    if tool_path not in shell_paths:
                        _load_one(tool_path)
                with startup_profile.span("wait_shell_probes"):
                    for fut in probe_futures:
                        fut.result()
                for tool_path in tool_paths:
                    if tool_path in shell_paths:
                        _load_one(tool_path)
            else:
                for tool_path in tool_paths:
                    _load_one(tool_path)
        finally:
            if probe_pool is not None:
                probe_pool.shutdown(wait=False)

        good_tools: list[str] = []
        bad_tools: list[str] = []
        for tool_path in tool_paths:
            if tool_path in skipped_paths:
                continue
            tool = loaded_by_path.get(tool_path)
            if tool:
                self.add(tool)
                good_tools.append(tool_path)
            else:
                bad_tools.append(tool_path)
        logger.info("Loaded tools: {good_tools}", good_tools=good_tools)
        if bad_tools:
            raise InvalidToolError(f"Invalid tools: {bad_tools}")
        # Init-time registration point: `add()` only syncs on each second-class
        # addition, so this guarantees the `tool_search` description reflects the
        # *complete* second-class set loaded from the manifest.
        self._sync_search_tool_registration()

    @staticmethod
    def _start_windows_shell_probes(
        shell_paths: set[str],
    ) -> tuple[Any, list[Any]]:
        """Start ``find_bash`` / ``find_pwsh`` probes concurrently on Windows when cold."""
        if not shell_paths:
            return None, []
        from concurrent.futures import ThreadPoolExecutor

        from kimi_cli.tools.file.bash import bash_tool, pwsh_tool

        want_bash = any(p.endswith(":bash") for p in shell_paths)
        want_pwsh = any(p.endswith(":pwsh") for p in shell_paths)
        bash_cold = (
            want_bash
            and hasattr(bash_tool.find_bash, "cache_info")
            and bash_tool.find_bash.cache_info().currsize == 0
        )
        pwsh_cold = (
            want_pwsh
            and hasattr(pwsh_tool.find_pwsh, "cache_info")
            and pwsh_tool.find_pwsh.cache_info().currsize == 0
        )
        if not (bash_cold or pwsh_cold):
            return None, []

        def _probe_bash() -> None:
            if bash_tool._should_enable_bash():
                bash_tool.find_bash()

        pool = ThreadPoolExecutor(max_workers=2)
        futures: list[Any] = []
        if bash_cold:
            futures.append(pool.submit(_probe_bash))
        if pwsh_cold:
            futures.append(pool.submit(pwsh_tool.find_pwsh))
        return pool, futures

    @staticmethod
    def _load_tool(tool_path: str, dependencies: dict[type[Any], Any]) -> ToolType | None:
        logger.debug("Loading tool: {tool_path}", tool_path=tool_path)
        module_name, class_name = tool_path.rsplit(":", 1)
        try:
            module = importlib.import_module(module_name)
        except ImportError as e:
            print_tool_func(str(e))
            logger.warning(
                "Tool module import failed: {module_name}: {error}",
                module_name=module_name,
                error=e,
            )
            return None
        tool_cls = resolve_tool_class(module, class_name)
        if tool_cls is None:
            logger.warning(
                "Tool class not found: {class_name} in {module_name}",
                class_name=class_name,
                module_name=module_name,
            )
            return None
        args: list[Any] = []
        if "__init__" in tool_cls.__dict__:
            # the tool class overrides the `__init__` of base class
            dep_localns = {
                cls.__name__: cls for cls in dependencies if isinstance(cls, type)
            }
            try:
                type_hints = typing.get_type_hints(tool_cls.__init__, localns=dep_localns)
            except Exception:
                type_hints = {}
            init_globals = getattr(tool_cls.__init__, "__globals__", {})
            for param in inspect.signature(tool_cls).parameters.values():
                if param.kind not in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                ):
                    # Only positional parameters are injected. Once we hit a
                    # keyword-only parameter, `*args` or `**kwargs`, stop: a
                    # `**kwargs: Any` catch-all is never a dependency and must
                    # not abort tool loading with
                    # `ValueError: Tool dependency not found: Any`.
                    break
                # all positional parameters should be dependencies to be injected
                annotation = type_hints.get(param.name, param.annotation)
                if isinstance(annotation, str):
                    # Resolve stringified annotations (e.g. "KimiToolset | None")
                    # individually so an unrelated missing TYPE_CHECKING type
                    # on another parameter never prevents resolving this one.
                    annotation = _resolve_string_annotation(
                        annotation, init_globals, dep_localns
                    )
                # Handle Optional[X] / X | None
                annotation = _unwrap_optional(annotation)
                value = _lookup_dependency(annotation, dependencies)
                if value is _MISSING_DEPENDENCY:
                    if param.default is not inspect.Parameter.empty:
                        args.append(param.default)
                        continue
                    missing = (
                        "<missing annotation>"
                        if param.annotation is inspect.Parameter.empty
                        else param.annotation
                    )
                    raise ValueError(
                        f"Tool dependency not found: {missing} "
                        f"({tool_cls.__name__}.__init__ parameter {param.name!r})"
                    )
                args.append(value)
        return tool_cls(*args)

    @staticmethod
    def _find_tool_class_by_name(module: Any, tool_name: str) -> type[ToolType] | None:
        """Return the tool class in *module* whose ``name`` matches *tool_name*.

        Used as a fallback when an agent manifest references a tool by its tool
        name string (e.g. ``read``) instead of the Python class name (``ReadFile``).
        """
        return resolve_tool_class(module, tool_name)

    async def load_mcp_tools(
        self, mcp_configs: list[MCPConfig], runtime: Runtime, in_background: bool = True
    ) -> None:
        """
        Load MCP tools from specified MCP configs.

        Raises:
            MCPRuntimeError(KimiCLIException, RuntimeError): When any MCP server cannot be
                connected.
        """
        from fastmcp.mcp_config import MCPConfig, RemoteMCPServer

        from kimi_cli.mcp.client import MCPClient
        from kimi_cli.mcp.prompts import MCPPromptManager
        from kimi_cli.mcp.resources import MCPResourceManager
        from kimi_cli.mcp.roots import MCPRootsHandler
        from kimi_cli.mcp_oauth import create_mcp_oauth, has_mcp_oauth_tokens

        async def _check_oauth_tokens(server_url: str) -> bool:
            """Check if OAuth tokens exist for the server."""
            return await has_mcp_oauth_tokens(server_url)

        def _toast_mcp(message: str) -> None:
            pass

        def _mark_oauth_unauthorized(server_name: str) -> None:
            logger.warning(
                "Skipping OAuth MCP server '{server_name}': not authorized. "
                "Run 'kimi mcp auth {server_name}' first.",
                server_name=server_name,
            )
            self._mcp_servers[server_name] = MCPServerInfo(
                status="unauthorized", client=None, tools=[]
            )

        async def _connect_server(
            server_name: str, server_info: MCPServerInfo
        ) -> tuple[str, list[LLMToolSchema], list[MCPTool[Any]], Exception | None]:
            if server_info.status != "pending":
                return server_name, [], [], None

            server_info.status = "connecting"
            try:
                assert server_info.client is not None
                client = server_info.client.inner
                async with client:
                    tools = await client.list_tools()
                    # Capture the verbatim tools/list result for the request trace,
                    # sorted deterministically by tool name.
                    sorted_mcp_tools = sorted(tools, key=lambda t: t.name)
                    discovered_schemas = [
                        LLMToolSchema(
                            name=tool.name,
                            description=tool.description or "",
                            parameters=dict(tool.inputSchema),
                        )
                        for tool in sorted_mcp_tools
                    ]
                    built_tools = [
                        MCPTool(server_name, tool, server_info.client, runtime=runtime)
                        for tool in sorted_mcp_tools
                    ]
                    built_tools.sort(key=lambda t: t.name)

                    # Best-effort resource/prompt discovery
                    try:
                        resources = await MCPResourceManager.list_resources(client)
                        server_info.resources = tuple(sorted(str(r.uri) for r in resources[0]))
                    except Exception as exc:
                        logger.debug(
                            "MCP server '{server_name}' does not expose resources: {error}",
                            server_name=server_name,
                            error=exc,
                        )

                    try:
                        prompts = await MCPPromptManager.list_prompts(client)
                        server_info.prompts = tuple(sorted(p.name for p in prompts))
                    except Exception as exc:
                        logger.debug(
                            "MCP server '{server_name}' does not expose prompts: {error}",
                            server_name=server_name,
                            error=exc,
                        )

                server_info.status = "connected"
                logger.info("Connected MCP server: {server_name}", server_name=server_name)
                return server_name, discovered_schemas, built_tools, None
            except Exception as e:
                logger.error(
                    "Failed to connect MCP server: {server_name}, error: {error}",
                    server_name=server_name,
                    error=e,
                )
                server_info.status = "failed"
                return server_name, [], [], e

        async def _connect():
            _toast_mcp("connecting to mcp servers...")
            tasks = [
                asyncio.create_task(_connect_server(server_name, server_info))
                for server_name, server_info in sorted(self._mcp_servers.items())
                if server_info.status == "pending"
            ]
            results = await asyncio.gather(*tasks) if tasks else []
            failed_servers: dict[str, Exception] = {}

            # Register tools deterministically by (server_name, tool.name) AFTER
            # all concurrent server connections complete, avoiding completion-order
            # nondeterminism that would invalidate KV-cache tool prefixes.
            for server_name, discovered_schemas, built_tools, error in sorted(
                results, key=lambda r: r[0]
            ):
                if error is not None:
                    failed_servers[server_name] = error
                    continue
                if not built_tools and not discovered_schemas:
                    continue
                server_info = self._mcp_servers[server_name]
                enabled_names: list[str] = []
                collisions: list[str] = []
                registered_tools: list[MCPTool[Any]] = []
                for tool in sorted(built_tools, key=lambda t: t.name):
                    if tool.name in self._tool_dict:
                        collisions.append(tool.name)
                        continue
                    self.add(tool, source="mcp", server_name=server_name)
                    enabled_names.append(tool.name)
                    registered_tools.append(tool)
                server_info.tools = registered_tools
                self._pending_mcp_discoveries.append(
                    PendingMCPDiscovery(
                        server_name=server_name,
                        tools=discovered_schemas,
                        enabled_names=enabled_names,
                        collisions=collisions,
                    )
                )

            for mcp_config in mcp_configs:
                # Skip empty MCP configs (no servers defined)
                if not mcp_config.mcpServers:
                    logger.debug("Skipping empty MCP config: {mcp_config}", mcp_config=mcp_config)
                    continue

            if failed_servers:
                _toast_mcp("mcp connection failed")
                raise MCPRuntimeError(f"Failed to connect MCP servers: {failed_servers}")
            if any(info.status == "unauthorized" for info in self._mcp_servers.values()):
                _toast_mcp("mcp authorization needed")
            else:
                _toast_mcp("mcp servers connected")

        for mcp_config in mcp_configs:
            if not mcp_config.mcpServers:
                logger.debug("Skipping empty MCP config: {mcp_config}", mcp_config=mcp_config)
                continue

            for server_name, server_config in mcp_config.mcpServers.items():
                if isinstance(server_config, RemoteMCPServer) and server_config.auth == "oauth":
                    if not await _check_oauth_tokens(server_config.url):
                        _mark_oauth_unauthorized(server_name)
                        continue
                    try:
                        auth = create_mcp_oauth(server_config.url)
                    except Exception as e:
                        logger.debug(
                            "Failed to create MCP OAuth storage for {server_name}: {error}",
                            server_name=server_name,
                            error=e,
                        )
                        _mark_oauth_unauthorized(server_name)
                        continue
                    server_config = server_config.model_copy(update={"auth": auth})

                client = MCPClient(
                    MCPConfig(mcpServers={server_name: server_config}),
                    name=server_name,
                    timeout_ms=runtime.config.mcp.client.tool_call_timeout_ms,
                    roots_handler=MCPRootsHandler(work_dir=runtime.session.work_dir),
                )
                self._mcp_servers[server_name] = MCPServerInfo(
                    status="pending", client=client, tools=[]
                )

        if in_background:
            self._mcp_loading_task = asyncio.create_task(_connect())
        else:
            await _connect()

    def drain_pending_mcp_discoveries(self) -> list[PendingMCPDiscovery]:
        """Pop all parked MCP tool discoveries (see `PendingMCPDiscovery`)."""
        drained = self._pending_mcp_discoveries
        self._pending_mcp_discoveries = []
        return drained

    def has_pending_mcp_tools(self) -> bool:
        """Return True if the background MCP tool-loading task is still running."""
        return self._mcp_loading_task is not None and not self._mcp_loading_task.done()

    async def wait_for_mcp_tools(self) -> None:
        """Wait for background MCP tool loading to finish."""
        task = self._mcp_loading_task
        if not task:
            return
        try:
            await task
        finally:
            if self._mcp_loading_task is task and task.done():
                self._mcp_loading_task = None

    async def cleanup(self) -> None:
        """Cleanup any resources held by the toolset."""
        self._deferred_mcp_load = None
        if self._mcp_loading_task:
            self._mcp_loading_task.cancel()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await self._mcp_loading_task
        for server_info in self._mcp_servers.values():
            if server_info.client is not None:
                try:
                    await server_info.client.close()
                except Exception:
                    logger.warning("Failed to close MCP client", exc_info=True)


@dataclass(slots=True)
class MCPServerInfo:
    status: Literal["pending", "connecting", "connected", "failed", "unauthorized"]
    client: MCPClient | None
    tools: list[MCPTool[Any]]
    resources: tuple[str, ...] = ()
    prompts: tuple[str, ...] = ()


class MCPTool(CallableTool):
    def __init__(
        self,
        server_name: str,
        mcp_tool: mcp.Tool,
        client: MCPClient,
        *,
        runtime: Runtime,
        namespaced_name: str | None = None,
        **kwargs: Any,
    ):
        resolved_name = namespaced_name or format_mcp_tool_name(server_name, mcp_tool.name)
        super().__init__(
            name=resolved_name,
            description=(
                f"This is an MCP (Model Context Protocol) tool `{mcp_tool.name}` from MCP server `{server_name}`.\n\n"
                f"{mcp_tool.description or 'No description provided.'}"
            ),
            parameters=mcp_tool.inputSchema,
            **kwargs,
        )
        self._server_name = server_name
        self._raw_tool_name = mcp_tool.name
        self._mcp_tool = mcp_tool
        self._client = client
        self._runtime = runtime
        self._timeout = timedelta(milliseconds=runtime.config.mcp.client.tool_call_timeout_ms)
        self._action_name = f"mcp:{server_name}:{mcp_tool.name}"

    @property
    def server_name(self) -> str:
        return self._server_name

    @property
    def raw_tool_name(self) -> str:
        return self._raw_tool_name

    async def __call__(self, *args: Any, **kwargs: Any) -> ToolReturnValue:
        description = f"Call MCP tool `{self._mcp_tool.name}` on server `{self.server_name}`."
        result = await self._runtime.approval.request(self.name, self._action_name, description)
        if not result:
            return result.rejection_error()

        try:
            result = await self._client.call_tool(
                self._mcp_tool.name,
                kwargs,
                timeout_ms=int(self._timeout.total_seconds() * 1000),
            )
            if result.is_error:
                logger.warning(
                    "MCP tool returned error: {tool_name}: {content}",
                    tool_name=self._mcp_tool.name,
                    content=[str(p) for p in result.content][:3],
                )
            return convert_mcp_tool_result(
                result, runtime=self._runtime, tool_name=self._mcp_tool.name
            )
        except Exception as e:
            # fastmcp raises `RuntimeError` on timeout and we cannot tell it from other errors
            exc_msg = str(e).lower()
            if "timeout" in exc_msg or "timed out" in exc_msg:
                logger.warning(
                    "MCP tool call timed out: {tool_name}: {error}",
                    tool_name=self._mcp_tool.name,
                    error=e,
                )
                return ToolError(
                    message=(
                        f"Timeout while calling MCP tool `{self._mcp_tool.name}`. "
                        "You may explain to the user that the timeout config is set too low."
                    ),
                    brief="Timeout",
                )
            logger.error(
                "MCP tool call failed: {tool_name}: {error}",
                tool_name=self._mcp_tool.name,
                error=e,
            )
            raise


class WireExternalTool(CallableTool):
    def __init__(self, *, name: str, description: str, parameters: dict[str, Any]) -> None:
        super().__init__(
            name=name,
            description=description or "No description provided.",
            parameters=parameters,
        )

    async def __call__(self, *args: Any, **kwargs: Any) -> ToolReturnValue:
        tool_call = get_current_tool_call_or_none()
        if tool_call is None:
            return ToolError(
                message="External tool calls must be invoked from a tool call context.",
                brief="Invalid tool call",
            )

        from kimi_cli.soul import get_wire_or_none

        wire = get_wire_or_none()
        if wire is None:
            logger.error(
                "Wire is not available for external tool call: {tool_name}", tool_name=self.name
            )
            return ToolError(
                message="Wire is not available for external tool calls.",
                brief="Wire unavailable",
            )

        external_tool_call = ToolCallRequest.from_tool_call(tool_call)
        wire.soul_side.send(external_tool_call)
        try:
            return await external_tool_call.wait()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("External tool call failed: {tool_name}:", tool_name=self.name)
            return ToolError(
                message=f"External tool call failed: {e}",
                brief="External tool error",
            )


# Maximum characters allowed in MCP tool output before truncation.
# Built-in tools use 50K via ToolResultBuilder; MCP gets a wider budget because
# multi-part results (e.g. text + image) are common, but still needs a cap to
# prevent context overflow from tools like Playwright that return full DOMs.
MCP_MAX_OUTPUT_CHARS = 100_000


def _media_part_size(part: ContentPart) -> int | None:
    """Return the payload size of a media part, or ``None`` for non-media parts."""
    if isinstance(part, ImageURLPart):
        return len(part.image_url.url)
    if isinstance(part, AudioURLPart):
        return len(part.audio_url.url)
    if isinstance(part, VideoURLPart):
        return len(part.video_url.url)
    return None


def convert_mcp_tool_result(
    result: CallToolResult,
    *,
    runtime: Runtime | None = None,
    tool_name: str = "mcp",
) -> ToolReturnValue:
    """Convert MCP tool result to kosong tool return value.

    All content — text *and* inline media (``data:`` URLs) — is subject to
    a shared *MCP_MAX_OUTPUT_CHARS* character budget.  Text parts are
    truncated in-place; media parts that exceed the remaining budget are
    dropped and replaced with a descriptive placeholder.

    When *runtime* is bound to a session, the complete (untruncated) content is
    additionally dumped to ``<session dir>/tool_output`` on overflow and the
    placeholder points at that file instead of reporting lost content.

    Unsupported content types are caught and replaced with a ``TextPart``
    placeholder instead of crashing the turn.
    """
    converted_parts: list[ContentPart] = []
    for part in result.content:
        try:
            converted = convert_mcp_content(part)
        except ValueError as exc:
            logger.warning(
                "Skipping unsupported MCP content part: {error}",
                error=exc,
            )
            converted = TextPart(text=f"[Unsupported content: {exc}]")
        converted_parts.append(converted)

    # Kept only when a dump may be needed: the content before budget enforcement.
    full_content: list[ContentPart] = converted_parts if runtime is not None else []
    text_parts_all = [p for p in converted_parts if isinstance(p, TextPart)]
    combined_text = "\n".join(p.text for p in text_parts_all)
    total_text_chars = len(combined_text)
    total_lines = combined_text.count("\n") + 1 if combined_text else 0
    text_over_budget = total_text_chars > MCP_MAX_OUTPUT_CHARS

    content: list[ContentPart] = []
    char_budget = MCP_MAX_OUTPUT_CHARS
    truncated = False
    preview_text = ""
    if text_over_budget:
        preview = fold_text_preview(combined_text, MCP_MAX_OUTPUT_CHARS)
        preview_text = preview.text
        char_budget = max(0, MCP_MAX_OUTPUT_CHARS - len(preview_text))
        truncated = True
    preview_emitted = False

    for converted in converted_parts:
        # --- budget enforcement (text) ---
        if isinstance(converted, TextPart):
            if text_over_budget:
                if not preview_emitted:
                    content.append(TextPart(text=preview_text))
                    preview_emitted = True
                continue
            if char_budget <= 0:
                truncated = True
                continue
            if len(converted.text) > char_budget:
                converted = TextPart(text=converted.text[:char_budget])
                truncated = True
            char_budget -= len(converted.text)
            content.append(converted)
            continue

        # --- budget enforcement (media: image / audio / video) ---
        media_size = _media_part_size(converted)
        if media_size is not None:
            if media_size > char_budget:
                truncated = True
                continue  # drop the oversized media part silently
            char_budget -= media_size
            content.append(converted)
            continue

        # Unknown ContentPart subclass — pass through without budget impact
        content.append(converted)

    if text_over_budget and not preview_emitted:
        content.insert(0, TextPart(text=preview_text))

    if truncated:
        saved_sentence = ""
        dump_dir = _output_dump_dir(runtime)
        session = getattr(runtime, "session", None)
        artifact_marker = (
            _store_output_artifact(session, full_content, tool_name)
            if session is not None
            else ""
        )
        if dump_dir is not None:
            dumped = _write_output_dump(dump_dir, full_content, tool_name)
            if dumped is not None:
                saved_sentence = (
                    f" Full output saved to `{_display_dump_path(dumped)}` — read or "
                    "grep that file to get the remaining content."
                )
        if not saved_sentence:
            saved_sentence = (
                " Use pagination or more specific queries to get remaining content."
            )
        marker_suffix = f" {artifact_marker}" if artifact_marker else ""
        if text_over_budget:
            note = (
                f"\n\n[Output truncated: original {total_text_chars} chars / "
                f"{total_lines} lines exceeded the {MCP_MAX_OUTPUT_CHARS:,}-character "
                f"limit; showing head and tail.{saved_sentence}]{marker_suffix}"
            )
        else:
            # Media-only truncation did not produce a text head/tail preview.
            note = (
                f"\n\n[Output truncated: exceeded {MCP_MAX_OUTPUT_CHARS} character "
                f"limit.{saved_sentence}]{marker_suffix}"
            )
        content.append(TextPart(text=note))

    if result.is_error:
        return ToolError(
            output=content,
            message="Tool returned an error. The output may be error message or incomplete output",
            brief="",
        )
    else:
        return ToolOk(output=content)
