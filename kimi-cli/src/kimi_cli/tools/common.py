import asyncio
import atexit
import codecs
import functools
import io
import os
import shutil
import signal
import sys
import textwrap
import time
import unicodedata
import uuid
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple

import orjson
import regex as re
from kimi_cli.native_loader import (
    get_compat as _native_get_compat,
)
from kimi_cli.native_loader import (
    get_module as _native_get_module,
)
from kimi_cli.native_loader import (
    use_native as _native_use_native,
)
from kimi_cli.tools.concurrency import canonical_file_key
from kimi_cli.utils.io import atomic_write_text, atomic_write_text_async
from kimi_cli.utils.keyed_lock import keyed_lock
from kimi_cli.utils.subprocess_cleanup import close_pipe_transports

from kosong.tooling import ToolReturnValue

# ── Long param extraction ──────────────────────────────────────────────────
# Mapping of tool names to their "long content" parameter names.
# These are parameters that can contain extremely long content (code, commands,
# file content, etc.) and are candidates for fuzzy extraction when the LLM
# hallucinates their format.
_LONG_CONTENT_PARAMS: dict[str, list[str]] = {
    "bash": ["command", "cmd"],
    "pwsh": ["command", "cmd"],
    "Run": ["command", "cmd"],
    "python": ["code", "source_code", "file"],
    "write": ["content", "text"],
    "edit": ["old_string", "new_string", "old", "new"],
    "subagent": ["prompt", "task"],
}
"""Tool names mapped to their long-content parameter names.

Tools known to accept large multi-line text payloads (code, commands, file
content, prompts).  When the LLM hallucinates the format of such a parameter
(e.g. a JSON-encoded string instead of a raw string, or a list of lines), the
raw content is extracted and saved to a temp file, and the file path is returned
in the error message so the next call can reference the file directly.
"""


_LONG_PARAM_MIN_LENGTH = 200
"""Minimum character length for a param value to be considered "long".

Values shorter than this are not worth the overhead of saving to a temp file.
"""


_ESCAPED_NEWLINE_MIN_COUNT = 3
"""Minimum number of ``\\n`` escape sequences before suspecting the payload's
line breaks were JSON-escaped.

A *single* ``\\n`` inside a long one-liner is ordinary code, never an encoding
artifact: ``tr '\\n' ' '``, ``printf '%s\\n'``, ``sed 's/\\n//'``,
``awk -F'\\n'`` and the ``"\\n"`` C/Python string literal all carry exactly the
two characters backslash + ``n``.  Requiring several occurrences before
rewriting anything keeps such commands intact — a 440-character ``for`` loop that
piped through ``tr '\\n' ' '`` used to be rejected as a "malformed parameter"
instead of being executed.
"""


_ESCAPED_NEWLINE_STRONG_COUNT = 6
"""Occurrence count at which ``\\n`` alone is trusted to mean "escaped".

At this density the value is a flattened multi-line document; a hand-written
one-liner does not carry six literal ``\\n`` escapes.
"""


_JSON_ESCAPE_HINTS = ('\\"', '\\\\')
"""Other escape artifacts an encoder emits alongside ``\\n``.

A serializer escapes a quote (``\\"``) and doubles a backslash (``\\\\``);
those two are what a flattened document carries besides its ``\\n`` line
separators.  Whitespace hints (``\\t``, ``\\r``) and ``\\uXXXX`` are
deliberately *not* used: ``C:\\temp``, ``C:\\new``, ``C:\\users`` and UNC
``\\\\server\\share`` are ordinary Windows arguments, so those sequences say
nothing about JSON encoding on this platform.  The cost of the narrowed hint
set is a flattened payload with very few line breaks and no quotes at all
passing through untouched — cheap, because a tool error is recoverable, whereas
a wrongly rejected call is not.
"""


def _count_unquoted_escaped_newlines(value: str) -> int:
    """Count the ``\\n`` sequences that no quote protects.

    A literal ``\\n`` is *data* while it sits inside quotes — ``tr '\\n' ' '``,
    ``printf '%s\\n'``, ``printf "...\\n..."``, ``grep '\\n'`` — and an escaped
    line break of a flattened document sits *between* lines, i.e. outside
    quotes.  Scanning quotes is what separates the two without guessing.

    The scan is deliberately forgiving: single quotes never escape, double
    quotes take backslash escapes, and an unterminated quote makes the rest of
    the value count as quoted (the lenient direction — a missed payload only
    costs a tool error, never a rejected call).
    """
    count = 0
    quote: str | None = None
    i = 0
    length = len(value)
    while i < length:
        ch = value[i]
        if ch == '\\':
            if quote is None and i + 1 < length and value[i + 1] == 'n':
                count += 1
            i += 2
            continue
        if quote is None:
            if ch in ('"', "'"):
                quote = ch
        elif ch == quote:
            quote = None
        i += 1
    return count


def _looks_escaped_newlines(value: str) -> bool:
    """Return True when *value* looks like text whose newlines were escaped.

    Only a value that contains **no** real newline can be a flattened payload,
    and even then ``\\n`` must be an encoder's line separator rather than a
    literal escape sequence inside a one-line command or code fragment: it has
    to appear outside quotes, often enough (or next to other encoder artifacts)
    to be a separator.

    This gates the destructive branch of both malformed-param detectors: it is
    the difference between "save the escaped text and ask for a retry" and
    "run the perfectly valid command".
    """
    if not value or '\n' in value:
        return False
    count = value.count('\\n')
    if count < _ESCAPED_NEWLINE_MIN_COUNT:
        return False
    if _count_unquoted_escaped_newlines(value) == 0:
        return False
    if count >= _ESCAPED_NEWLINE_STRONG_COUNT:
        return True
    return any(hint in value for hint in _JSON_ESCAPE_HINTS)


def _looks_like_malformed_json_param(value: str) -> bool:
    """Return True when *value* looks like a malformed JSON string param.

    Detects patterns where the LLM has wrapped a string value in extra JSON
    encoding, such as:
    - Starting with ``""`` (double-quote) -- the value is a JSON-encoded string
    - Starting with ``[`` or ``{`` and the value is clearly a list/object
      being passed where a string is expected
    - Contains a common JSON-encoding artifact pattern

    This is a heuristic: it may produce false positives for legitimate string
    values that happen to start with these characters, but the threshold length
    and the extract-then-retry pattern make this safe.
    """
    if not value or len(value) < _LONG_PARAM_MIN_LENGTH:
        return False
    stripped = value.strip()
    if not stripped:
        return False
    # Case 1: JSON-encoded string: the value is literally "..." with escaped quotes
    if stripped.startswith('"') and stripped.endswith('"'):
        # Try to actually parse it as JSON
        try:
            parsed = orjson.loads(stripped)
            if isinstance(parsed, str) and len(parsed) > _LONG_PARAM_MIN_LENGTH:
                return True
        except Exception:
            pass
        # Also check if it looks like a JSON string that wasn't decoded
        # e.g. starts with " and has escaped quotes inside
        if '"' in stripped[1:-1] and '\\' in stripped:
            return True
    # Case 2 intentionally accepts a plain string that happens to be valid
    # JSON (object/array): write/edit/bash content is often JSON itself.
    # Case 3: Contains escaped newlines (\n instead of actual newlines)
    return _looks_escaped_newlines(stripped)


def _extract_content_from_malformed(value: str) -> str | None:
    """Try to extract the actual content from a malformed param value.

    Returns the extracted content string, or None if extraction is not possible.
    """
    stripped = value.strip()
    if not stripped:
        return None

    # Case 1: JSON-encoded string -- parse it
    if stripped.startswith('"') and stripped.endswith('"'):
        try:
            parsed = orjson.loads(stripped)
            if isinstance(parsed, str):
                return parsed
        except Exception:
            pass

    # Case 2: JSON array of strings -- join them
    if stripped.startswith('['):
        try:
            parsed = orjson.loads(stripped)
            if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
                return "\n".join(parsed)
        except Exception:
            pass

    # Case 3: JSON object -- try to find a content-like key
    if stripped.startswith('{'):
        try:
            parsed = orjson.loads(stripped)
            if isinstance(parsed, dict):
                # Try known content keys
                for key in ("content", "text", "code", "command", "cmd", "prompt", "task", "value"):
                    val = parsed.get(key)
                    if isinstance(val, str) and len(val) > _LONG_PARAM_MIN_LENGTH:
                        return val
                    if isinstance(val, list) and all(isinstance(item, str) for item in val):
                        return "\n".join(val)
        except Exception:
            pass

    # Case 4: Escaped newlines -- replace \\n with \n.  A single literal ``\n``
    # is legal one-line code (``tr '\n' ' '``), so only a genuinely flattened
    # payload is rewritten here; anything else must reach the tool untouched.
    if _looks_escaped_newlines(stripped):
        return stripped.replace('\\n', '\n')

    return None


def _extract_and_save_long_param(
    arguments: dict[str, object],
    tool_name: str,
    *,
    ext: str = ".txt",
) -> dict[str, str] | None:
    """Extract malformed long-content params and save them to temp files.

    Detects when a long-content param (e.g. ``command``, ``code``, ``content``)
    is passed in the wrong format (JSON-encoded, list instead of string, etc.),
    extracts the actual content, saves it to a temp file in the shared temp
    folder, and returns a dict mapping param names to the saved file paths.

    Returns None when no extraction is needed (params are already in the
    correct format).

    The returned file paths can be included in error messages so the LLM can
    ``read`` the file and retry with the correct format.

    Args:
        arguments: The raw tool call arguments dict.
        tool_name: The canonical tool name.
        ext: File extension for the temp file (default ``.txt``).

    Returns:
        A dict mapping param names to temp file paths, or None.
    """
    long_params = _LONG_CONTENT_PARAMS.get(tool_name)
    if not long_params:
        return None

    saved: dict[str, str] = {}
    for param_name in long_params:
        value = arguments.get(param_name)
        if value is None:
            continue

        # Already a plain string -- check if it's malformed
        if isinstance(value, str):
            # If it's a short string, no need to extract
            if len(value) < _LONG_PARAM_MIN_LENGTH:
                continue
            if not _looks_like_malformed_json_param(value):
                continue
            extracted = _extract_content_from_malformed(value)
            if extracted is not None:
                file_path = _create_script_file(extracted, ext=ext)
                saved[param_name] = file_path
        elif isinstance(value, list):
            # List of strings -- save as joined content
            content = "\n".join(str(item) for item in value)
            file_path = _create_script_file(content, ext=ext)
            saved[param_name] = file_path
        elif isinstance(value, dict):
            # Dict -- serialize and save
            try:
                content = orjson.dumps(value, option=orjson.OPT_INDENT_2).decode("utf-8")
            except Exception:
                content = str(value)
            file_path = _create_script_file(content, ext=ext)
            saved[param_name] = file_path

    return saved if saved else None


def _build_long_param_retry_msg(
    saved_files: dict[str, str],
    original_error: str,
) -> str:
    """Build an error message with references to saved temp files.

    When the LLM passes long content params in the wrong format, the raw
    content is saved to temp files.  This function builds an error message
    that tells the LLM about the saved files and suggests reading them.

    Args:
        saved_files: Dict mapping param names to temp file paths.
        original_error: The original error message from the tool.

    Returns:
        A combined error message with file references.
    """
    file_notes = []
    for param_name, file_path in saved_files.items():
        display = _display_temp_path(file_path)
        file_notes.append(
            f"  - `{param_name}`: saved to `{display}`"
        )

    return (
        f"{original_error}\n\n"
        f"[Long content extracted to temp files]\n"
        f"The following parameters appear to be in the wrong format. "
        f"The raw content has been saved to temp files.\n"
        f"Please use `read` to inspect the files and retry with the correct format.\n"
        + "\n".join(file_notes)
    )


# Resolved once at import time: the runtime environment is stable, so
# ``_native_get_module("stream")`` can never change while the process lives.
_NATIVE_STREAM = _native_get_module("stream")
_NATIVE_TOOLS = _native_get_module("tools")
# Pure-Python reference implementations (canonical copies live in the shim);
# resolved lazily to avoid an import-time dependency on the shim package.
_COMPAT_STREAM = None
_COMPAT_SHELL = None


def _compat_stream():
    global _COMPAT_STREAM
    if _COMPAT_STREAM is None:
        _COMPAT_STREAM = _native_get_compat("stream")
    return _COMPAT_STREAM


def _compat_shell():
    global _COMPAT_SHELL
    if _COMPAT_SHELL is None:
        _COMPAT_SHELL = _native_get_compat("_shell_compat")
    return _COMPAT_SHELL


# ── Standard Error Helpers ────────────────────────────────────────────────


class ErrorKind(str, Enum):
    """Standardized error kinds for tool errors."""

    INVALID_PARAMETER = "invalid_parameter"
    FILE_NOT_FOUND = "file_not_found"
    PERMISSION_DENIED = "permission_denied"
    TIMEOUT = "timeout"
    EXECUTION_FAILED = "execution_failed"
    NETWORK_ERROR = "network_error"
    RATE_LIMITED = "rate_limited"
    CONTEXT_FULL = "context_full"
    UNSUPPORTED = "unsupported"


# Common suggested actions for frequent error scenarios.
_SUGGESTED_ACTIONS: dict[str, str] = {
    "file_not_found": "Check the file path with `read` or verify with `bash ls -la`.",
    "timeout": "Increase the `timeout` parameter or simplify the command/query.",
    "permission_denied": "Check file permissions with `bash ls -la`.",
    "network_error": "Check network connectivity and try again. The server may be unreachable.",
    "rate_limited": "Wait a moment and retry with a longer delay between calls.",
    "invalid_parameter": "Review the parameter description and provide a valid value.",
    "execution_failed": "Check the command syntax and try again. Use simpler arguments.",
    "context_full": "Call `compact` with mode='auto' or mode='aggressive' to free up context.",
    "unsupported": "Use an alternative tool or method that supports this operation.",
}


def make_tool_error(
    kind: ErrorKind,
    *,
    user_message: str = "",
    llm_message: str = "",
    recoverable: bool = True,
    suggested_action: str = "",
    output: str = "",
) -> ToolReturnValue:
    """Build a standardized error ToolReturnValue.

    Args:
        kind: The error category.
        user_message: Short human-readable error summary (appears in brief).
        llm_message: Detailed message for the LLM.
        recoverable: Whether the error is recoverable by the LLM.
        suggested_action: Specific action the LLM can take. Falls back to
            the default for the error kind if empty.
        output: Raw output text.
    """
    action = suggested_action or _SUGGESTED_ACTIONS.get(kind.value, "")
    brief_parts = [f"[{kind.value}] {user_message}"] if user_message else [f"[{kind.value}]"]
    message_parts = [llm_message] if llm_message else []
    if action:
        brief_parts.append(action)
        message_parts.append(f"Suggested action: {action}")

    return ToolReturnValue(
        is_error=True,
        output=output or "",
        message=" ".join(message_parts) if message_parts else (user_message or kind.value),
        brief=" | ".join(brief_parts) if len(brief_parts) > 1 else brief_parts[0],
        extras={
            "error_kind": kind.value,
            "recoverable": recoverable,
            "suggested_action": action,
        },
    )

import queue  # noqa: E402 -- deliberately a late import
import subprocess  # noqa: E402 -- deliberately a late import
import threading  # noqa: E402 -- deliberately a late import
from typing import TYPE_CHECKING  # noqa: E402 -- deliberately a late import

# Common error keywords for detecting error lines in process output
_ERROR_KEYWORDS = [
    "error", "exception", "traceback", "failed", "failure",
    "fatal", "panic", "abort", "assertion", "undefined",
    "syntaxerror", "typeerror", "valueerror", "keyerror",
    "importerror", "modulenotfounderror", "attributeerror",
    "nameerror", "runtimeerror", "oserror", "ioerror",
    "zerodivisionerror", "indexerror", "memoryerror",
    "recursionerror", "unboundlocalerror", "referenceerror",
    "permission denied", "access denied", "not found",
    "cannot find", "does not exist", "no such file",
    "connection refused", "timeout", "unhandled",
]

_ERROR_PATTERN = re.compile(
    r'\b(?:' + '|'.join(re.escape(k) for k in _ERROR_KEYWORDS) + r')\b',
    re.IGNORECASE
)


def _find_error_line_index(output: str) -> int | None:
    """Find the 1-based line index of the first line containing a common error keyword."""
    for idx, line in enumerate(output.splitlines(), start=1):
        if _ERROR_PATTERN.search(line):
            return idx
    return None


# RTK (token killer) supported top-level commands.  Subcommands are handled by
# RTK itself, so matching the executable name is sufficient.
_RTK_KNOWN_COMMANDS: frozenset[str] = frozenset(
    [
        # File
        "ls",
        "tree",
        "read",
        "smart",
        # NOTE: `find` is intentionally NOT wrapped by rtk: rtk's find
        # emulation is not a drop-in for the standard find(1) and refuses
        # common predicates (`-not`, `-exec`, compound expressions) with a
        # hard error, breaking legitimate agent usage. The faithful local
        # dedup pipeline (_token_filter_output) still collapses repeated
        # find output, so no token-saving benefit is lost.
        "grep",
        "rg",
        "diff",
        "wc",
        "json",
        "log",
        "env",
        "deps",
        # Git
        "git",
        # Rust
        "cargo",
        # JS/TS
        "vitest",
        "jest",
        "tsc",
        "lint",
        "prettier",
        "format",
        "next",
        "prisma",
        "playwright",
        "npm",
        "npx",
        "pnpm",
        # Python
        "pytest",
        "ruff",
        "mypy",
        "pip",
        "uv",
        # Go
        "go",
        "golangci-lint",
        # Ruby
        "rspec",
        "rubocop",
        "rake",
        # .NET
        "dotnet",
        # Docker/K8s
        "docker",
        "kubectl",
        "oc",
        # Cloud/CLI
        "aws",
        "gh",
        "glab",
        "gt",
        "curl",
        "wget",
        "psql",
        # Other
        "php",
        "phpunit",
        "phpstan",
        "pest",
        "paratest",
        "ecs",
        "pint",
        "gradlew",
        "mvn",
    ]
)


@functools.lru_cache(maxsize=1)
def _rtk_binary_path() -> Path | None:
    """Return the path to the RTK binary in the share ``bin`` directory, if present."""
    from kimi_cli.share import get_share_dir
    bin_name = "rtk.exe" if os.name == "nt" else "rtk"
    candidate = get_share_dir() / "bin" / bin_name
    return candidate if candidate.is_file() else None


@functools.lru_cache(maxsize=1)
def _rtk_available() -> bool:
    return _rtk_binary_path() is not None


def _is_known_rtk_command(name: str) -> bool:
    # Strip Windows .exe extension before lookup, then normalize case.
    if name.lower().endswith(".exe"):
        name = name[:-4]
    return name.lower() in _RTK_KNOWN_COMMANDS


def filter_output(text: str) -> str:
    """Process process pipeline stdout.

    Steps:
        1. Remove ANSI escape sequences (colored text, cursor movement,
           OSC/DCS/PM/APC strings).
        2. Normalize CRLF and lone CR line endings to LF.

    Args:
        text: Raw stdout text.

    Returns:
        Cleaned plain text.
    """
    if not isinstance(text, str):
        raise TypeError("filter_output expects a string")
    # Native acceleration: kimix_native.stream.filter_output (bit-identical
    # ANSI-strip + CRLF normalize).
    if _native_use_native("STREAM") and _NATIVE_STREAM is not None:
        return _NATIVE_STREAM.filter_output(text)
    return _compat_stream()._compat_filter_output(text)


import contextlib  # noqa: E402

from kimi_cli.session import Session  # noqa: E402

if TYPE_CHECKING:
    from kimi_cli.tools.background.utils import BackgroundStream
OUTPUT_LIMIT = 16384
# Keep a single absolute temp folder so writes and cleanup never depend on a
# later process cwd change (SDK/server sessions may run without os.chdir).
_temp_folder = Path('.kimix_cache') / f'tmp_{os.getpid()}'
_temp_folder_abs = _temp_folder.resolve()
_temp_folder.mkdir(parents=True, exist_ok=True)
_temp_idx = 0
_temp_set: dict[Path, int] = dict()
# Guards _temp_idx/_temp_set allocations across session worker threads.
_TEMP_LOCK = threading.Lock()
# Per-temp-path locks used by the synchronous keyed-append export path.
_SYNC_TEMP_LOCKS_GUARD = threading.Lock()
_SYNC_TEMP_LOCKS: dict[str, threading.Lock] = {}


# ── Temp folder lifecycle ──────────────────────────────────────────────────
#
# Every process that imports this module creates its own ``.kimix_cache/tmp_<pid>``
# folder and registers ``cleanup_temp_folder`` with ``atexit``.  That hook only
# runs on graceful interpreter exit, so a process that is killed (tool
# subprocess killed by timeout/Ctrl+C, crash, taskkill, ...) orphans its
# folder forever.  The stale sweep below removes folders whose owning process
# is no longer alive whenever a new process starts (and at every graceful
# exit), so leftovers from dead processes never accumulate.


def _pid_alive(pid: int) -> bool:
    """Return True when *pid* refers to a currently-running process."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        process_query_limited_information = 0x1000
        error_access_denied = 5
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel32.OpenProcess
        open_process.restype = ctypes.c_void_p  # HANDLE is pointer-sized
        open_process.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        close_handle = kernel32.CloseHandle
        close_handle.restype = ctypes.c_int
        close_handle.argtypes = [ctypes.c_void_p]
        handle = open_process(process_query_limited_information, False, pid)
        if handle:
            close_handle(handle)
            return True
        # Access denied means the process exists but is not queryable; treat
        # it as alive so we never delete a live process's folder.
        return ctypes.get_last_error() == error_access_denied
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OverflowError:
        # Out of the C int (pid_t) range: no such process can exist.
        return False
    return True


def _rmtree_retry(path: Path, attempts: int = 3, delay: float = 0.05) -> bool:
    """Recursively remove *path*, retrying transient Windows file locks.

    A subprocess that just exited may still hold a handle on a file inside
    the folder for a moment; a single ``shutil.rmtree`` would then fail and
    (with ``ignore_errors=True``) silently leave the folder behind.
    """
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if attempt + 1 >= attempts:
                return False
            time.sleep(delay)
    return False


# A folder whose newest file is older than this is treated as orphaned even
# when its PID appears alive: Windows recycles PIDs, so an old untouched
# ``tmp_<pid>`` folder whose PID is in use again belongs to a long-dead
# process.  A live kimix process refreshes its folder whenever a tool writes
# output, so a genuinely active process is never touched.
_STALE_TEMP_FOLDER_MAX_AGE = 24 * 60 * 60  # 1 day in seconds


def _folder_has_fresh_file(path: Path, max_age: float = _STALE_TEMP_FOLDER_MAX_AGE) -> bool:
    """Return True when any file inside *path* was modified within *max_age*."""
    try:
        cutoff = time.time() - max_age
        for f in path.rglob("*"):
            try:
                if f.is_file() and f.stat().st_mtime > cutoff:
                    return True
            except OSError:
                continue
    except OSError:
        return True  # cannot inspect -> keep (conservative)
    return False


def _cleanup_temp_folder() -> None:
    """Delete this process's own temp folder (best-effort, never raises)."""
    with contextlib.suppress(Exception):
        _rmtree_retry(_temp_folder_abs)


def _cleanup_stale_temp_folders() -> None:
    """Remove ``.kimix_cache/tmp_<pid>`` folders left by dead processes.

    A folder is removed when its embedded PID is no longer alive, or when the
    PID is alive but the folder has been untouched for over a day (Windows
    recycles PIDs, so an old folder whose PID happens to be in use again
    belongs to a long-dead process).  Fresh folders of live processes
    (including PID reuse by unrelated processes) are always kept.
    Best-effort and never raises.
    """
    base_dir = _temp_folder_abs.parent
    if not base_dir.is_dir():
        return
    own = _temp_folder_abs
    try:
        for entry in base_dir.iterdir():
            if not entry.is_dir():
                continue
            name = entry.name
            if not (name.startswith("tmp_") and name[4:].isdigit()):
                continue
            if entry == own:
                continue
            try:
                pid = int(name[4:])
            except ValueError:
                continue
            if _pid_alive(pid) and _folder_has_fresh_file(entry):
                continue
            with contextlib.suppress(Exception):
                _rmtree_retry(entry)
    except Exception:
        pass


def cleanup_temp_folder() -> None:
    """Public entry point: delete this process's temp folder and stale leftovers.

    Idempotent and safe to call at any time — e.g. from the CLI ``/exit``
    handler before printing the goodbye, or from the atexit hook.  Only
    folders whose owning process is no longer alive are removed.
    """
    _cleanup_temp_folder()
    _cleanup_stale_temp_folders()


# Sweep leftovers from previously killed processes before creating our own
# folder (the sweep skips it anyway) so dead-PID folders never survive a
# later start, then register the graceful-exit cleanup.
_cleanup_stale_temp_folders()
atexit.register(cleanup_temp_folder)




# ── Durable artifact routing ────────────────────────────────
# When a tool executes inside a session (bound by KimiToolset), persisted
# outputs and shell originals go to the durable content-addressed
# ArtifactStore instead of the ephemeral ``.kimix_cache/tmp_<pid>`` folder.
# The temp folder stays strictly for true ephemeral scratch scripts.

_ARTIFACT_KEY_MAP: dict[tuple[str, str], str] = {}
_ARTIFACT_KEY_LOCK = threading.Lock()


def _store_to_active_artifact(
    content: str,
    *,
    kind: str = "tool_output",
    tool_name: str = "",
    command: str = "",
    source_path: str = "",
    key: Path | None = None,
) -> tuple[str, bool] | None:
    """Persist *content* to the active session's ArtifactStore when available.

    Returns ``(durable_path, new_id)`` or ``None`` when no session is bound /
    the store failed (callers then fall back to the shared temp folder).
    Failure-isolated: never raises.
    """
    try:
        from kimi_cli.soul.artifact_store import (
            format_artifact_reference,
            get_active_session,
            get_artifact_store,
        )

        session = get_active_session()
        if session is None:
            return None
        store = get_artifact_store(session)
        if store is None:
            return None
        combined = content
        map_key: tuple[str, str] | None = None
        if key is not None:
            resolved_key = key.resolve() if isinstance(key, Path) else Path(key).resolve()
            map_key = (str(store.root), canonical_file_key(resolved_key))
            with _ARTIFACT_KEY_LOCK:
                prior_id = _ARTIFACT_KEY_MAP.get(map_key)
            if prior_id:
                with contextlib.suppress(Exception):
                    combined = store.read_all(prior_id) + content
        raw = combined.encode("utf-8", errors="replace")
        artifact_id = store.store_bytes(
            raw,
            kind=kind,
            tool_name=tool_name or None,
            command=command or None,
            source_path=source_path or None,
        )
        if not artifact_id:
            return None
        if map_key is not None:
            with _ARTIFACT_KEY_LOCK:
                _ARTIFACT_KEY_MAP[map_key] = artifact_id
        _ = format_artifact_reference
        return str(store.payload_path(artifact_id)), True
    except Exception:  # noqa: BLE001 — routing must never break a tool call
        return None


def _artifact_marker_for_path(path: str | Path | None) -> str:
    """Return the ``[artifact: ...]`` marker when *path* is a durable artifact."""
    if not path:
        return ""
    try:
        from kimi_cli.soul.artifact_store import format_artifact_reference_for_path

        marker = format_artifact_reference_for_path(path)
        return marker or ""
    except Exception:  # noqa: BLE001
        return ""


def _allocate_temp_file_locked(ext: str, key: Path | None) -> tuple[Path, bool]:
    """Allocate/resolve a temp path.  Caller must hold ``_TEMP_LOCK``."""
    global _temp_idx
    if key is not None:
        existing = _temp_set.get(key)
        if existing is not None:
            return _temp_folder / (str(existing) + ext), False
    id = _temp_idx
    _temp_idx += 1
    if key is not None:
        _temp_set[key] = id
        # A recycled PID can leave files from a previous process under the
        # same tmp_<pid> folder.  A newly allocated id must start empty so
        # its first export overwrites rather than appends to stale content.
        for stale in _temp_folder.glob(f"{id}.*"):
            with contextlib.suppress(OSError):
                stale.unlink(missing_ok=True)
    return _temp_folder / (str(id) + ext), True


def _sync_temp_path_lock(name: Path) -> threading.Lock:
    key = canonical_file_key(name)
    with _SYNC_TEMP_LOCKS_GUARD:
        lock = _SYNC_TEMP_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SYNC_TEMP_LOCKS[key] = lock
        return lock


def _read_existing_temp_text(name: Path) -> str:
    try:
        return name.read_text(encoding="utf-8", errors="surrogateescape")
    except FileNotFoundError:
        return ""


def _create_temp_file_name(ext: str = '.md') -> str:
    global _temp_idx
    with _TEMP_LOCK:
        id = _temp_idx
        _temp_idx += 1
    return str(_temp_folder / (str(id) + ext))


def _export_to_temp_file(
    key: Path | None,
    content: str,
    ext: str = '.txt',
    *,
    kind: str = "tool_output",
    tool_name: str = "",
    command: str = "",
    source_path: str = "",
) -> tuple[str, bool]:
    """Export content to a temporary file and return the file path."""
    routed = _store_to_active_artifact(
        content,
        kind=kind,
        tool_name=tool_name,
        command=command,
        source_path=source_path,
        key=key,
    )
    if routed is not None:
        return routed
    with _TEMP_LOCK:
        name, new_id = _allocate_temp_file_locked(ext, key)
    _temp_folder.mkdir(parents=True, exist_ok=True)
    if key is None:
        # A fresh id is only reachable through this call, so no lock registry
        # entry is needed (and none accumulates over the process lifetime).
        atomic_write_text(
            name,
            content,
            encoding='utf-8',
            errors='surrogateescape',
        )
        return str(name), new_id
    lock = _sync_temp_path_lock(name)
    with lock:
        # Always read+append under the path lock: a concurrent same-key call
        # (new_id=False) may enter the lock before the allocating call, and its
        # chunk must be retained regardless of acquisition order.
        combined = _read_existing_temp_text(name) + content
        atomic_write_text(
            name,
            combined,
            encoding='utf-8',
            errors='surrogateescape',
        )
    return str(name), new_id


async def _export_to_temp_file_async(
    key: Path | None,
    content: str,
    ext: str = '.txt',
    *,
    kind: str = "tool_output",
    tool_name: str = "",
    command: str = "",
    source_path: str = "",
) -> tuple[str, bool]:
    """Async version: Export content to a temporary file and return the file path."""
    routed = _store_to_active_artifact(
        content,
        kind=kind,
        tool_name=tool_name,
        command=command,
        source_path=source_path,
        key=key,
    )
    if routed is not None:
        return routed
    with _TEMP_LOCK:
        name, new_id = _allocate_temp_file_locked(ext, key)
    # Keep the async path consistent with the sync variant above: the temp
    # folder may not exist yet when the process cwd changed since import
    # (e.g. a tool ran with a different working directory).
    _temp_folder.mkdir(parents=True, exist_ok=True)
    if key is None:
        # A fresh id is only reachable through this call; atomic publish is
        # enough and no path-lock registry entry is needed.
        await atomic_write_text_async(
            name,
            content,
            encoding='utf-8',
            errors='surrogateescape',
        )
        return str(name), new_id
    # Same-key exports append to one file: serialize across loops/threads and
    # publish the combined content atomically so no chunk is lost or torn.
    async with keyed_lock(canonical_file_key(name)):
        # Always read+append under the path lock: a concurrent same-key call
        # (new_id=False) may enter the lock before the allocating call, and its
        # chunk must be retained regardless of acquisition order.
        existing = await asyncio.to_thread(_read_existing_temp_text, name)
        await atomic_write_text_async(
            name,
            existing + content,
            encoding='utf-8',
            errors='surrogateescape',
        )
    return str(name), new_id


def _create_script_file(content: str, ext: str = '.py') -> str:
    """Write *content* to a new code/script file inside the shared temp folder.

    Tools (e.g. the Python tool's inline code, the Run tool's long
    ``python -c`` payloads) save generated script files to ``_temp_folder``
    (``.kimix_cache/tmp_<pid>``) instead of the session folder, so they don't
    accumulate in session state and are removed at process exit.

    Returns the *absolute* path (resolved against the current process cwd) so
    callers can pass it straight to a subprocess that may run with a different
    cwd.  Use :func:`_display_temp_path` for the short relative form shown in
    return messages.
    """
    global _temp_idx
    with _TEMP_LOCK:
        id = _temp_idx
        _temp_idx += 1
    _temp_folder.mkdir(parents=True, exist_ok=True)
    name = _temp_folder / (str(id) + ext)
    atomic_write_text(name, content, encoding='utf-8')
    return str(name.resolve())

def _display_temp_path(path: str | Path) -> str:
    """Return a short, forward-slashed display form of *path*.

    Paths inside the shared temp folder are shown relative to the process cwd
    (``.kimix_cache/tmp_<pid>/0.py``) instead of the long absolute path, so
    tool return messages stay short.  Paths elsewhere are returned unchanged
    except for forward-slash normalization.
    """
    p = Path(path)
    try:
        rel = p.resolve().relative_to(_temp_folder.resolve())
    except (OSError, ValueError):
        rel = None
    if rel is not None:
        return str(_temp_folder / rel).replace("\\", "/")
    return str(p).replace("\\", "/")


def _original_saved_message(original_path: str | None) -> str:
    """Return a short suffix noting where the original output was saved.

    Returns an empty string when *original_path* is None, so callers can
    append the result unconditionally.  Durable artifacts also quote their
    stable ``art_...`` id.
    """
    if not original_path:
        return ""
    base = f"[original saved to {_display_temp_path(original_path)}]"
    marker = _artifact_marker_for_path(original_path)
    return f"{base} {marker}" if marker else base


def _command_saved_message(command: str, ext: str, tool_name: str) -> str:
    """Save a failed *command* to a temp script file when it is long.

    Commands longer than 50 characters are written to the shared temp folder
    (via :func:`_create_script_file`) with the shell-appropriate extension
    (``.sh`` / ``.ps1``) so the failing command can be inspected or re-run
    directly from the returned path.  Returns a short suffix like
    ``[command saved to .kimix_cache/tmp_<pid>/0.sh] Edit the saved script and
    run it again with this tool (<tool_name>) to retry.``, or ``""`` for empty
    or short commands (saving them adds no value).  Callers append the result
    to the tool ``message`` unconditionally.
    """
    if not command or len(command) <= 400:
        return ""
    script_path = _create_script_file(command, ext=ext)
    saved = f"[command saved to {_display_temp_path(script_path)}]"
    return saved


def resolve_shell_output_limit(
    base: int = OUTPUT_LIMIT,
    source: Any = None,
    *,
    max_context_size: int | None = None,
    min_factor: float = 0.5,
    max_factor: float = 16.0,
) -> int:
    """Context-adaptive output threshold for shell/python/background tools.

    Uses ``max_context_size`` when given, otherwise resolves it from *source*
    (a Runtime or Session). Unknown context sizes keep the baseline *base*.
    """
    from kimi_cli.tools.file.output_utils import (
        resolve_max_context_size,
        scaled_output_limit,
    )

    ctx = max_context_size if max_context_size is not None else resolve_max_context_size(source)
    return scaled_output_limit(
        base, ctx, min_factor=min_factor, max_factor=max_factor
    )


def _fold_export_preview(
    output: str, header: str, limit: int = OUTPUT_LIMIT
) -> str:
    """Return a head+tail preview bounded alongside *header* to *limit*."""
    from kimi_cli.tools.file.output_utils import fold_text_preview

    preview_budget = max(256, limit - len(header) - 1)
    return fold_text_preview(output, preview_budget).text


def _maybe_export_output(
    output: str,
    key: Path | None = None,
    *,
    max_context_size: int | None = None,
    source: Any = None,
) -> str:
    """Check if output is too large and export to temp file if needed.

    The export threshold and inline preview scale with the model context size
    (``max_context_size`` or resolved from ``source``); the full output is
    preserved in the exported file either way.

    Args:
        output: The output string to check.
        key: Optional Path to normalize and use in the output message.

    Returns:
        The output string, or a header (export pointer) followed by a bounded
        head+tail preview of the original output.
    """
    if not output:
        return ''
    limit = resolve_shell_output_limit(
        OUTPUT_LIMIT, source, max_context_size=max_context_size
    )
    if len(output) > limit:
        if key is not None:
            if type(key) is not Path:
                key = Path(key)
            key = key.resolve()
        temp_path, new_id = _export_to_temp_file(key, output)
        base = f"Output too large, {'exported' if new_id else 'added'} to file `{temp_path}`"
        marker = _artifact_marker_for_path(temp_path)
        header = f"{base} {marker}" if marker else base
        preview = _fold_export_preview(output, header, limit)
        return f"{header}\n{preview}"
    return output


async def _maybe_export_output_async(
    output: str,
    key: Path | None = None,
    *,
    max_context_size: int | None = None,
    source: Any = None,
) -> str:
    """Async version: Check if output is too large and export to temp file if needed.

    The export threshold and inline preview scale with the model context size.

    Args:
        output: The output string to check.
        key: Optional Path to normalize and use in the output message.

    Returns:
        The output string, or a header (export pointer) followed by a bounded
        head+tail preview of the original output.
    """
    if not output:
        return ''
    limit = resolve_shell_output_limit(
        OUTPUT_LIMIT, source, max_context_size=max_context_size
    )
    if len(output) > limit:
        if key is not None:
            if type(key) is not Path:
                key = Path(key)
            key = key.resolve()
        temp_path, new_id = await _export_to_temp_file_async(key, output)
        base = f"[Output too large, {'exported' if new_id else 'added'} to file: {temp_path}]"
        marker = _artifact_marker_for_path(temp_path)
        header = f"{base} {marker}" if marker else base
        preview = _fold_export_preview(output, header, limit)
        return f"{header}\n{preview}"
    return output


async def _export_truncated_list_results(
    full_lines: list[str],
    *,
    was_truncated: bool,
    kind: str = "tool_output",
) -> str:
    """Save full list results to a temp file when inline output dropped items.

    Grep keeps its fixed inline fold/byte limit, but never silently loses
    oversized result sets: when inline output is folded or byte-capped, persist
    the complete result lines to a temp (or durable artifact) file first and
    return a model-facing pointer telling the model to page through it with
    ``read`` or search it with ``grep``.

    Returns the extra message fragment (``""`` when nothing was dropped or
    persistence failed — never breaks the tool call). Inline ``output`` is
    left untouched so existing fold/byte budgets stay exact.
    """
    if not was_truncated or not full_lines:
        return ""
    try:
        content = "\n".join(full_lines) + "\n"
        path, _ = await _export_to_temp_file_async(
            key=None, content=content, ext=".txt", kind=kind
        )
    except Exception:
        return ""
    if not path:
        return ""
    total_lines = len(full_lines)
    return (
        f"Full results saved to `{path}` ({total_lines} lines). "
        f"Use `read` on that file (offset/limit) or `grep` on that path "
        f"to inspect all results."
    )


_SUMMARIZER_ERROR_LINES_MAX = 25
_SUMMARIZER_ERROR_LINE_MAX_CHARS = 400
_SUMMARIZER_ERROR_LINE_SCAN_CHARS = 2000
_SUMMARIZER_ERROR_MARKERS = (
    "traceback",
    "error",
    "exception",
    "failed",
    "failure",
    "assert",
    "fatal",
    "panic",
    "segmentation fault",
)
_SUMMARIZER_EXIT_NONZERO_RE = re.compile(r"(?i)exit code [1-9]")


def _summarizer_error_lines(output: str, limit: int = _SUMMARIZER_ERROR_LINES_MAX) -> list[str]:
    """First *limit* distinct error-looking lines from *output* (deterministic)."""
    lines: list[str] = []
    seen: set[str] = set()
    if not output:
        return lines
    for raw in output.splitlines():
        scan = raw.strip()[:_SUMMARIZER_ERROR_LINE_SCAN_CHARS].lower()
        if not scan:
            continue
        if not (
            any(marker in scan for marker in _SUMMARIZER_ERROR_MARKERS)
            or _SUMMARIZER_EXIT_NONZERO_RE.search(raw)
        ):
            continue
        line = raw.strip()[:_SUMMARIZER_ERROR_LINE_MAX_CHARS]
        if not line or line in seen:
            continue
        seen.add(line)
        lines.append(line)
        if len(lines) >= limit:
            break
    return lines


def _fold_summarizer_failure(
    exc: BaseException,
    output: str,
    artifact_path: str | None = None,
    *,
    limit: int | None = None,
) -> str:
    """Deterministic head+tail+error-lines fold bounded to *limit* characters.

    Used when long-output summarization fails (e.g. provider offline): never
    echo a 70KB+ payload verbatim into the context. Head, tail, distinct
    error-looking lines, a short warning and the artifact path (when known)
    are kept within the budget (``limit`` or ``OUTPUT_LIMIT``).
    """
    limit = max(512, limit if limit is not None else OUTPUT_LIMIT)
    warning = (
        f"[Summarization failed: {type(exc).__name__}: {exc}] "
        f"Raw output ({len(output)} chars) folded to fit the context budget."
    )
    if artifact_path:
        warning += f" Full output saved to `{_display_temp_path(artifact_path)}`."
        marker = _artifact_marker_for_path(artifact_path)
        if marker:
            warning += f" {marker}"
    warning += " Error lines, head and tail are preserved below."

    error_lines = _summarizer_error_lines(output)
    error_block = ""
    if error_lines:
        error_block = "Error/warning lines:\n" + "\n".join(error_lines)

    # Reserve room for the section labels and separators.
    labels = "\n\nError/warning lines:\n\nHead:\n\nTail:\n"
    reserved = len(warning) + len(labels)
    if reserved >= limit - 128:
        warning = warning[: max(0, limit - 256)]
        reserved = len(warning) + len(labels)
    error_budget = min(len(error_block), max(0, (limit - reserved) // 3))
    if len(error_block) > error_budget:
        error_block = error_block[:error_budget].rstrip()
    remaining = max(0, limit - reserved - len(error_block))

    if len(output) <= remaining:
        head = output
        tail = ""
    else:
        head_len = remaining // 2
        tail_len = remaining - head_len
        head = output[:head_len]
        tail = output[-tail_len:] if tail_len > 0 else ""

    parts = [warning]
    if error_block:
        parts.append(error_block)
    parts.append("Head:\n" + head)
    if tail:
        parts.append("Tail:\n" + tail)
    result = "\n\n".join(parts)
    if len(result) > limit:
        result = result[:limit]
    return result


def summarize_long_output_enabled(source: Any = None) -> bool:
    """Opt-in gate for hidden LLM tool-output summarization (default False).

    Enabled ONLY via explicit env ``KIMI_SUMMARIZE_LONG_OUTPUT=1`` (or config
    ``summarize_long_output: true`` / ``shell.summarize_long_output`` /
    ``python.summarize_long_output``). Never on by default: oversized outputs
    fall through to deterministic truncation and file dumps.
    """
    env = os.environ.get("KIMI_SUMMARIZE_LONG_OUTPUT", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    if source is None:
        return False
    try:
        custom = getattr(source, "custom_config", None)
        if not isinstance(custom, dict):
            sess = getattr(source, "session", None)
            custom = getattr(sess, "custom_config", None) if sess is not None else None
        if not isinstance(custom, dict):
            return False
        if custom.get("summarize_long_output") is True:
            return True
        cfg = custom.get("config_json")
        if isinstance(cfg, dict):
            if cfg.get("summarize_long_output") is True:
                return True
            for section in ("shell", "bash", "python", "run"):
                sub = cfg.get(section)
                if isinstance(sub, dict) and sub.get("summarize_long_output") is True:
                    return True
    except Exception:
        return False
    return False


async def _summarize_long_output_async(
    session: Session,
    command: str,
    output: str,
    *,
    max_context_size: int | None = None,
) -> str | None:
    """Process a long command output through an anonymous sub-agent (opt-in only).

    Disabled by default: returns ``None`` immediately without creating a session
    or issuing any LLM request unless :func:`summarize_long_output_enabled` is True.
    Callers treat ``None`` by falling through to deterministic truncation/dump.

    The sub-agent is launched with ``agent_summarizer.json`` (read + grep only;
    falls back to ``agent_readonly.json`` when the summarizer manifest is
    missing) and is asked to produce a concise summary of the command output for
    the parent coding agent.

    Args:
        session: The parent tool session.
        command: The command that produced the output.
        output: The full command output.

    Returns:
        A concise summary. When summarization is unavailable/fails, returns a
        deterministic head+tail+error-lines fold bounded to ``OUTPUT_LIMIT``
        (never the raw payload) plus a brief warning and artifact path.
        Returns ``None`` when summarization is disabled (the default).
    """
    if not summarize_long_output_enabled(session):
        return None

    import kimix.base as base
    from kimix.ui.printing import MessageType
    from kimix.utils import _create_session_async, close_session_async, prompt_async
    from kimix.utils.system_prompt import SystemPromptType

    custom_config = session.custom_config
    chat_provider = custom_config.get("chat_provider")
    default_sub_provider = (
        base.get_default_sub_provider("sub_agent")
        or custom_config.get("provider_dict", base._default_provider)
    )

    agent_dir = base._default_agent_file_dir
    agent_file = agent_dir / "agent_summarizer.json"
    if not agent_file.exists():
        agent_file = agent_dir / "agent_readonly.json"

    sub_session_id = str(uuid.uuid4())
    sub_session = None
    artifact_path: str | None = None
    try:
        from kimi_cli.soul.token_ledger import ledger_from_session

        parent_ledger = ledger_from_session(session)
        sub_session = await _create_session_async(
            session_id=sub_session_id,
            work_dir=getattr(session, "work_dir", None),
            agent_file=agent_file,
            agent_type=SystemPromptType.Reader,
            provider_dict=default_sub_provider,
            chat_provider=chat_provider,
            resume=False,
            anonymous=True,
            token_ledger=parent_ledger,
            token_ledger_agent_id=sub_session_id,
            token_ledger_call_kind="summarizer",
        )
        sub_custom_config = sub_session.get_custom_config()
        if sub_custom_config is not None:
            sub_custom_config["is_sub_agent"] = True

        _OUTPUT_FILE_THRESHOLD = 100 * 1024  # noqa: N806
        if len(output) > _OUTPUT_FILE_THRESHOLD:
            temp_path, _ = await _export_to_temp_file_async(
                key=None, content=output, ext=".txt", kind="shell_original"
            )
            artifact_path = temp_path
            display_temp_path = temp_path.replace("\\", "/")
            output_section = (
                f"Output saved to `{display_temp_path}` (>100KB). "
                f"Read the file and summarize it for a coding agent."
            )
        else:
            output_section = f"Output:\n{output}"

        prompt = (
            f"Command:\n{command}\n\n"
            f"{output_section}\n\n"
            "Summarize the output for a coding agent. "
            "Highlight key results, errors, warnings, and next steps. "
            "Do not run commands."
        )

        collected: list[str] = []

        def output_function(text: str, msg_type: MessageType) -> None:
            if text and msg_type == MessageType.Text:
                collected.append(text)

        await prompt_async(
            prompt_str=prompt,
            session=sub_session,
            output_function=output_function,
            info_print=False,
            merge_wire_messages=True,
        )
        summary = "".join(collected).strip()
        if not summary:
            raise RuntimeError(
                "summarizer produced no text output (provider error or empty response)"
            )
        return summary
    except Exception as exc:
        if artifact_path is None and len(output) > OUTPUT_LIMIT:
            with contextlib.suppress(Exception):
                artifact_path, _ = await _export_to_temp_file_async(
                    key=None, content=output, ext=".txt", kind="shell_original"
                )
        fallback_limit = resolve_shell_output_limit(
            OUTPUT_LIMIT, session, max_context_size=max_context_size
        )
        return _fold_summarizer_failure(
            exc, output, artifact_path, limit=fallback_limit
        )
    finally:
        if sub_session is not None:
            with contextlib.suppress(Exception):
                await close_session_async(sub_session)


def _extract_export_path(output: str) -> str | None:
    """If ``output`` is an export-to-file message, return the file path."""
    if not output:
        return None
    patterns = (
        r"exported to file `([^`]+)`",
        r"added to file `([^`]+)`",
        r"exported to file: ([^\]\s]+)",
        r"added to file: ([^\]\s]+)",
        r"exported to durable artifact `([^`]+)`",
        r"added to durable artifact `([^`]+)`",
    )
    for pattern in patterns:
        match = re.search(pattern, output)
        if match is not None:
            return match.group(1)
    markers = [
        "exported to file `",
        "added to file `",
        "exported to file: ",
        "added to file: ",
    ]
    for marker in markers:
        if marker in output:
            return output.split(marker, 1)[-1].split("]", 1)[0].rstrip("`")
    return None


#: Sub-process runtimes below this many seconds are not worth reporting in a
#: tool message: the timing of a fast command is pure noise for the model.
ELAPSED_REPORT_MINIMUM_SECONDS = 1.0

#: Matches an already appended ``(1.23s)`` / ``(1m05s)`` / ``(1h02m)`` suffix.
_ELAPSED_SUFFIX_RE = re.compile(r"\(\s*\d+(?:\.\d+)?(?:s|m\d+s|h\d+m)\s*\)\s*$")


def _coerce_seconds(value: Any) -> float | None:
    """Return *value* as a non-negative float number of seconds, else None.

    Deliberately strict (real ``int``/``float`` only): timing values come from
    ``time.monotonic`` deltas, and rejecting everything else keeps placeholder
    stand-ins — whose ``__float__`` may invent a number — from fabricating a
    duration that was never measured.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    seconds = float(value)
    # ``not (0 <= seconds < inf)`` also filters NaN (all comparisons are False).
    return seconds if 0 <= seconds < float("inf") else None


def _format_elapsed_seconds(elapsed_seconds: float | None) -> str:
    """Return a concise duration string, or ``""`` when it is unknown.

    Formats:
      * ``1.23s``   — under a minute (hundredths of a second),
      * ``1m05s``   — under an hour,
      * ``1h02m``   — an hour or more.
    """
    seconds = _coerce_seconds(elapsed_seconds)
    if seconds is None:
        return ""
    if seconds < 60:
        return f"{seconds:.2f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"
    return f"{int(seconds // 3600)}h{int((seconds % 3600) // 60):02d}m"


def _reportable_seconds(
    elapsed_seconds: float | None,
    *,
    minimum: float = ELAPSED_REPORT_MINIMUM_SECONDS,
) -> float | None:
    """Return *elapsed_seconds* when it is worth reporting, else None.

    Sub-processes that finished in less than *minimum* seconds (default 1s) or
    whose runtime is unknown are not worth mentioning: the timing of a fast
    command is pure noise.
    """
    seconds = _coerce_seconds(elapsed_seconds)
    if seconds is None or seconds < minimum:
        return None
    return seconds


def _elapsed_suffix(
    elapsed_seconds: float | None,
    *,
    minimum: float = ELAPSED_REPORT_MINIMUM_SECONDS,
) -> str:
    """Return ``" (1.23s)"`` for *elapsed_seconds*, or ``""`` when not worth it."""
    seconds = _reportable_seconds(elapsed_seconds, minimum=minimum)
    if seconds is None:
        return ""
    return f" ({_format_elapsed_seconds(seconds)})"


def _elapsed_tag(
    elapsed_seconds: float | None,
    *,
    label: str = "Process completed in",
    minimum: float = ELAPSED_REPORT_MINIMUM_SECONDS,
) -> str:
    """Return ``"[Process completed in 1.23s]"``, or ``""`` when not worth it."""
    seconds = _reportable_seconds(elapsed_seconds, minimum=minimum)
    if seconds is None:
        return ""
    return f"[{label} {_format_elapsed_seconds(seconds)}]"


def _append_elapsed(
    message: str,
    elapsed_seconds: float | None,
    *,
    minimum: float = ELAPSED_REPORT_MINIMUM_SECONDS,
) -> str:
    """Append the spent-time suffix to *message* and return the result.

    Idempotent: a message that already ends with a ``(1.23s)``-style suffix is
    returned unchanged, so the same message can travel through a tool's own
    completion path and through ``job_output`` without being annotated twice.
    """
    suffix = _elapsed_suffix(elapsed_seconds, minimum=minimum)
    if not suffix:
        return message or ""
    text = message or ""
    if not text:
        # No message to decorate: the timing itself is the message.
        return suffix.lstrip()
    if _ELAPSED_SUFFIX_RE.search(text):
        return text
    return f"{text}{suffix}"


def _subprocess_elapsed(
    stream: Any,
    *fallbacks: float | None,
) -> float | None:
    """Return the measured sub-process runtime in seconds, or None.

    Prefers the runtime recorded by the process machinery
    (:attr:`BackgroundStream.process_elapsed`, set when the child exits) and
    falls back to the caller's own wait measurements — the elapsed time of a
    plain wait *is* the sub-process lifetime for a one-shot command.
    """
    recorded = _coerce_seconds(getattr(stream, "process_elapsed", None))
    if recorded is not None:
        return recorded
    for candidate in fallbacks:
        seconds = _coerce_seconds(candidate)
        if seconds is not None:
            return seconds
    return None


def _build_session_output_block(
    *,
    task_id: str,
    status: str,
    output: str,
    wait_matched: bool | None = None,
    elapsed_seconds: float | None = None,
    exit_code: int | None = None,
    exit_code_meaning: str | None = None,
    failure_hint: str | None = None,
    output_path: str | None = None,
    output_truncated: bool = False,
    original_path: str | None = None,
    include_session_fields: bool | None = None,
) -> str:
    """Build a compact YAML-like metadata block for tool output.

    Completed foreground commands (``status == "completed"`` and
    ``include_session_fields`` not True) omit ``task_id``/``status`` and
    ``elapsed_seconds`` — the task is already finished.  Running/background/
    interactive sessions keep ``task_id`` and ``status`` (needed for
    ``job_output``/continuation).  Null/false optional fields are always
    omitted, while ``exit_code: <N>`` stays on its own line (100% compatible
    with ``verification_classifier.extract_exit_code``).
    """
    if include_session_fields is None:
        include_session_fields = status != "completed"
    lines: list[str] = []
    if include_session_fields:
        lines.append(f"task_id: {task_id}")
        lines.append(f"status: {status}")
    lines.append(f"exit_code: {exit_code if exit_code is not None else 'null'}")
    if exit_code_meaning:
        lines.append(f"exit_code_meaning: {exit_code_meaning}")
    if failure_hint:
        lines.append(f"failure_hint: {failure_hint}")
    lines.append("output: |")
    if output:
        lines.extend(textwrap.indent(output.rstrip("\n"), "  ").splitlines())
    else:
        lines.append("  (no output)")
    if output_truncated:
        lines.append("output_truncated: true")
    if output_path:
        lines.append(f"output_path: {output_path}")
    if wait_matched is not None:
        lines.append(f"wait_matched: {str(wait_matched).lower()}")
    if include_session_fields and elapsed_seconds is not None:
        lines.append(f"elapsed_seconds: {elapsed_seconds:.2f}")
    if original_path:
        lines.append(f"original_path: {original_path}")
    return "\n".join(lines)


_BRACE_ONLY_RE = re.compile(r"^[\s\[\](){},;:]+$")
_STRUCTURED_CODE_LINE_RE = re.compile(
    r"^\s*(?:def |class |function |import |from \S+ import |return\b|const |let |var |"
    r"if\s*\(|for\s*\(|while\s*\(|switch\s*\(|public |private |static |package |"
    r"@Override|\}|\]|\)|,|\{|\[)",
)
_DIFF_HUNK_RE = re.compile(r"(?m)^@@ .* @@")
_NUMBERED_CODE_RE = re.compile(r"(?m)^\s*\d+(?:\t|→|: )")


def _looks_like_structured_or_code(output: str) -> bool:
    """Fast heuristic: JSON/AST braces, indented source code, diff, numbered dump.

    Destructive output folding (common-indent removal, near-dup collapse,
    ``(N repeats)`` dedup) destroys nesting/brace matching on code and
    structured output, so the token filter skips those stages entirely.
    """
    if not output:
        return False
    stripped = output.strip()
    if not stripped:
        return False
    if stripped[0] in "{[":  # possible JSON / AST
        try:
            orjson.loads(stripped)
            return True
        except Exception:
            pass
        if stripped[0] in "{[}" and len(stripped.splitlines()) >= 2:
            # Brace-heavy AST/object dump that may not be strict JSON
            brace_only = sum(
                1
                for line in stripped.splitlines()
                if line.strip() and _BRACE_ONLY_RE.match(line)
            )
            if brace_only >= 3:
                return True
    if _DIFF_HUNK_RE.search(output):
        return True
    lines = output.splitlines()
    if len(lines) >= 2:
        brace_only = sum(
            1 for line in lines if line.strip() and _BRACE_ONLY_RE.match(line)
        )
        if brace_only >= 3:
            return True
        code_lines = sum(
            1 for line in lines if _STRUCTURED_CODE_LINE_RE.match(line)
        )
        if code_lines >= 3:
            return True
        numbered = sum(1 for line in lines if _NUMBERED_CODE_RE.match(line))
        if numbered >= 3:
            return True
    return False


def _dedup_output(
    output: str,
    threshold: int = 3,
    *,
    max_block_lines: int = 1,
) -> str:
    """Collapse identical repeated lines or multi-line blocks.

    Lines appearing more than ``threshold`` times are collapsed:
        "ERROR: timeout" x 500  ->  "ERROR: timeout  (500 repeats)"

    When ``max_block_lines`` is greater than 1, contiguous runs of identical
    multi-line blocks are also collapsed. The annotation is placed on the last
    line of the kept block:
        "ERROR: module load failed\n  at /app/main.py:42" x 5
        ->  "ERROR: module load failed\n  at /app/main.py:42  (5 repeats)"

    The first occurrence of a repeated line or block is kept with the count
    annotation; all subsequent duplicates are dropped. Unique lines/blocks and
    those appearing <= threshold times pass through unchanged. Line order is
    preserved.

    Args:
        output: The output string to deduplicate.
        threshold: Minimum repeat count before collapsing (default 3).
        max_block_lines: Maximum height of a repeating block to detect.
            Default 1 keeps the original single-line behavior. Values >= 2
            enable multi-line block detection.

    Returns:
        Deduplicated output string.
    """
    if not output:
        return ""
    nonempty = [line for line in output.splitlines() if line.strip()]
    if nonempty and all(_BRACE_ONLY_RE.match(line) for line in nonempty):
        return output
    # Native acceleration: kimix_native.stream.LineProcessor (dedup_mode
    # 1=counter / 2=block, block_window=max_block_lines).
    if _native_use_native("STREAM") and _NATIVE_STREAM is not None:
        lp = _NATIVE_STREAM.LineProcessor(
            strip_ansi=False,
            dedup_mode=2 if max_block_lines > 1 else 1,
            threshold=threshold,
            block_window=max_block_lines,
        )
        lp.feed(output)
        return "\n".join(lp.flush())
    lines = output.splitlines()

    if max_block_lines <= 1:
        # Count occurrences per line (preserving original form)
        from collections import Counter
        counts = Counter(lines)
        emitted: set[str] = set()
        result: list[str] = []
        for line in lines:
            cnt = counts[line]
            # Never collapse structural/punctuation-only lines (braces, brackets,
            # commas): collapsing closing braces destroys code/JSON nesting.
            if not line.strip() or _BRACE_ONLY_RE.match(line):
                result.append(line)
                continue
            if cnt > threshold:
                if line not in emitted:
                    emitted.add(line)
                    result.append(f"{line}  ({cnt} repeats)")
            else:
                result.append(line)
        return "\n".join(result)

    # Multi-line path: greedy largest-block-first contiguous run detection.
    consumed = [False] * len(lines)
    result: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        if consumed[i]:
            i += 1
            continue

        collapsed = False
        for h in range(min(max_block_lines, n - i), 0, -1):
            block = tuple(lines[i : i + h])
            # Count contiguous repeats starting at i.
            j = i
            repeats = 0
            while j + h <= n and tuple(lines[j : j + h]) == block:
                if any(consumed[k] for k in range(j, j + h)):
                    break
                repeats += 1
                j += h

            if repeats > threshold:
                # Emit one copy of the block.
                for k, line in enumerate(block[:-1]):
                    result.append(line)
                    consumed[i + k] = True
                result.append(f"{block[-1]}  ({repeats} repeats)")
                for k in range(h * repeats):
                    consumed[i + k] = True
                i = i + h * repeats
                collapsed = True
                break

        if not collapsed:
            result.append(lines[i])
            consumed[i] = True
            i += 1

    return "\n".join(result)


def _truncate_lines(
    output: str,
    max_lines: int,
    *,
    preserve_errors: bool = True,
    error_context_lines: int = 2,
) -> str:
    """Truncate to max_lines with head/tail fold.

    Preserves first floor(max_lines/2) lines and last ceil(max_lines/2)-1 lines.
    The middle is replaced with a fold marker indicating how many lines
    were omitted and referencing the original file if available.

    When ``preserve_errors`` is enabled and the output contains a diagnostic
    line (compiler error, traceback, test failure, ...) that would fall inside
    the folded-away region, the first diagnostic line and up to
    ``error_context_lines`` surrounding lines are kept, so a failed build or
    test never hides its first error behind the fold.

    If total_lines <= max_lines, returns output unchanged.

    Args:
        output: The output string to truncate.
        max_lines: Maximum number of lines to keep (min 3).
        preserve_errors: Keep the first diagnostic line (with context) when it
            would otherwise be folded away.
        error_context_lines: Number of lines of context kept around the first
            preserved diagnostic line.

    Returns:
        Truncated output string with fold marker.
    """
    if not output or max_lines <= 0:
        return output
    lines = output.splitlines()
    n = len(lines)
    if n <= max_lines:
        return output
    head_n = max_lines // 2
    tail_n = max_lines - head_n - 1  # -1 reserves one line for fold marker
    omitted = n - head_n - tail_n
    head = "\n".join(lines[:head_n])
    tail = "\n".join(lines[-tail_n:]) if tail_n > 0 else ""

    preserved: list[str] = []
    if preserve_errors:
        err_idx = _find_error_line_index(output)  # 1-based
        if err_idx is not None:
            e = err_idx - 1  # 0-based
            omitted_lo = head_n
            omitted_hi = n - tail_n  # exclusive
            if omitted_lo <= e < omitted_hi:
                lo = max(omitted_lo, e - error_context_lines)
                hi = min(omitted_hi, e + error_context_lines + 1)
                preserved = lines[lo:hi]

    marker_note = (
        f" ({len(preserved)} error-context line(s) preserved)" if preserved else ""
    )
    fold = f"\n\n[... {omitted} lines omitted{marker_note} ...]\n\n"
    if preserved:
        return head + "\n" + "\n".join(preserved) + fold + tail
    if tail:
        return head + fold + tail
    return head + fold


def _find_ansi_c_end(cmd: str, start: int) -> int:
    """Return the index AFTER the closing ``'`` of a ``$'...'`` region."""
    return _compat_shell()._find_ansi_c_end(cmd, start)


def _find_backtick_end(cmd: str, start: int) -> int:
    """Return the index AFTER the closing backtick of a `` `...` `` region."""
    return _compat_shell()._find_backtick_end(cmd, start)


def _find_dq_end(cmd: str, start: int) -> int:
    """Return the index AFTER the closing ``"`` of a double-quoted region."""
    return _compat_shell()._find_dq_end(cmd, start)


def _find_matching_paren(cmd: str, open_pos: int) -> int:
    """Return the index of the ``)`` matching the ``(`` at ``cmd[open_pos]``."""
    return _compat_shell()._find_matching_paren(cmd, open_pos)


def _split_shell_segments(command: str) -> list[tuple[str, str]]:
    """Split a shell command on ``;``, ``&&``, ``||``, and ``|``.

    Quoted regions and command substitutions are protected so that separators
    inside them do not create spurious segments.  A single ``&`` (background)
    is left inside its segment.
    """
    segments: list[tuple[str, str]] = []
    current: list[str] = []
    i = 0
    n = len(command)
    while i < n:
        c = command[i]
        if c == "'":
            end = command.find("'", i + 1)
            if end == -1:
                current.append(command[i:])
                i = n
                continue
            current.append(command[i : end + 1])
            i = end + 1
        elif c == '"':
            end = _find_dq_end(command, i + 1)
            if end == -1:
                current.append(command[i:])
                i = n
                continue
            current.append(command[i:end])
            i = end
        elif c == "$" and i + 1 < n and command[i + 1] == "'":
            end = _find_ansi_c_end(command, i + 2)
            if end == -1:
                current.append(command[i:])
                i = n
                continue
            current.append(command[i:end])
            i = end
        elif c == "$" and i + 1 < n and command[i + 1] == "(":
            end = _find_matching_paren(command, i + 1)
            if end == -1:
                current.append(command[i:])
                i = n
                continue
            current.append(command[i : end + 1])
            i = end + 1
        elif c == "`":
            end = _find_backtick_end(command, i + 1)
            if end == -1:
                current.append(command[i:])
                i = n
                continue
            current.append(command[i:end])
            i = end
        elif c == ";":
            segments.append(("".join(current), ";"))
            current = []
            i += 1
        elif c == "|":
            if i + 1 < n and command[i + 1] == "|":
                segments.append(("".join(current), "||"))
                current = []
                i += 2
            else:
                # Keep single `|` inside the segment; the per-segment rewriter
                # only rewrites the leftmost command in the pipeline.
                current.append(c)
                i += 1
        elif c == "&":
            if i + 1 < n and command[i + 1] == "&":
                segments.append(("".join(current), "&&"))
                current = []
                i += 2
            else:
                current.append(c)
                i += 1
        else:
            current.append(c)
            i += 1
    segments.append(("".join(current), ""))
    return segments


def _read_shell_word(
    cmd: str, i: int
) -> tuple[str, int, int] | tuple[None, None, None]:
    """Read the next shell word starting at or after ``i``.

    Returns ``(word, word_start, next_index)``.  Quoted regions and command
    substitutions are consumed as part of the word.  An unquoted ``|`` ends
    the word so callers can identify the leftmost command in a pipeline.
    """
    n = len(cmd)
    while i < n and cmd[i].isspace():
        i += 1
    if i >= n:
        return None, None, None
    start = i
    chars: list[str] = []
    while i < n:
        c = cmd[i]
        if c.isspace():
            break
        if c == "|":
            break
        if c == "'":
            end = cmd.find("'", i + 1)
            if end == -1:
                chars.append(cmd[i:])
                i = n
                break
            chars.append(cmd[i : end + 1])
            i = end + 1
        elif c == '"':
            end = _find_dq_end(cmd, i + 1)
            if end == -1:
                chars.append(cmd[i:])
                i = n
                break
            chars.append(cmd[i:end])
            i = end
        elif c == "$" and i + 1 < n and cmd[i + 1] == "'":
            end = _find_ansi_c_end(cmd, i + 2)
            if end == -1:
                chars.append(cmd[i:])
                i = n
                break
            chars.append(cmd[i:end])
            i = end
        elif c == "$" and i + 1 < n and cmd[i + 1] == "(":
            end = _find_matching_paren(cmd, i + 1)
            if end == -1:
                chars.append(cmd[i:])
                i = n
                break
            chars.append(cmd[i : end + 1])
            i = end + 1
        elif c == "`":
            end = _find_backtick_end(cmd, i + 1)
            if end == -1:
                chars.append(cmd[i:])
                i = n
                break
            chars.append(cmd[i:end])
            i = end
        else:
            chars.append(c)
            i += 1
    return "".join(chars), start, i


# Prefix commands that should be skipped when finding the real executable token.
# These are modifiers that precede the actual command (e.g. ``sudo git status``).
_PREFIX_SKIP: frozenset[str] = frozenset({"sudo", "time", "nohup", "nice"})

_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _is_shell_assignment(word: str) -> bool:
    return bool(_ASSIGNMENT_RE.match(word))


def _rewrite_shell_segment(
    segment: str, exclude_read: bool, pwsh: bool = False
) -> tuple[str, bool]:
    """Rewrite the leftmost command in a single shell segment, if known to RTK."""
    i = 0
    while True:
        word, start, end = _read_shell_word(segment, i)
        if word is None:
            return segment, False
        if word == "RTK_DISABLED=1":
            return segment, False
        if _is_shell_assignment(word):
            i = end
            continue
        if word in _PREFIX_SKIP:
            i = end
            continue
        # First real executable token in this segment/pipeline.
        token = word
        token_start = start
        break

    # Strip surrounding quotes so quoted absolute paths (e.g. the rewritten
    # rtk prefix) are still matched by stem.
    name = Path(token.strip("\"'")).stem
    if name.lower() in ("rtk", "rtk.exe"):
        return segment, False
    if exclude_read and name.lower() == "read":
        return segment, False
    if not _is_known_rtk_command(name):
        return segment, False

    # Use the bare `rtk` executable name. Callers must ensure the shared
    # `bin` directory is first on PATH (see `_env_with_rg_bin_path`) so this
    # resolves to our binary even if another `rtk` exists globally.
    # PowerShell requires the call operator `&` to invoke a command by name.
    prefix = "& rtk " if pwsh else "rtk "
    return segment[:token_start] + prefix + segment[token_start:], True


def _maybe_rewrite_shell_command_with_rtk(
    command: str, token_kill: bool, exclude_read: bool = False, pwsh: bool = False
) -> tuple[str, bool]:
    """Return ``(rewritten_command, did_rewrite)``.

    Performs robust, quote-aware matching on bash/pwsh style command strings
    that may contain ``&&``, ``||``, ``|``, ``;``.  Commands inside quotes or
    command substitutions are not rewritten.  Segments already starting with
    ``rtk`` or prefixed with ``RTK_DISABLED=1`` are left untouched.

    Multi-segment commands (containing top-level ``;``/``&&``/``||``) are
    intentionally NOT rewritten: rtk cannot guarantee newline-terminated
    output (its git-specific re-annotation, for example, strips the trailing
    newline), so a wrapped segment followed by more output glues the next
    command's text onto the same line (``git status --short; echo x`` renders
    as `` M f.txtx``).  Glued structured output silently misleads the model,
    so such commands fall back to the faithful local dedup pipeline.

    When ``pwsh`` is True the injected ``rtk`` prefix is prefixed with the
    PowerShell call operator ``&`` (required to invoke a command by name).
    """
    if not token_kill:
        return command, False
    if not _rtk_available():
        return command, False
    if not command or command.isspace():
        return command, False

    rtk_path = _rtk_binary_path()
    native_rewrite = getattr(_NATIVE_TOOLS, "try_rewrite_with_rtk", None)
    if native_rewrite is not None and _native_use_native("TOOLS"):
        result = native_rewrite(command, str(rtk_path) if rtk_path else "", exclude_read, pwsh)
        if result is not None:
            return result

    stripped = command.lstrip()
    if (
        stripped.startswith("rtk ")
        or stripped.startswith("rtk\t")
        or stripped == "rtk"
        or stripped.startswith("rtk.exe")
        or stripped.startswith("& rtk ")
        or stripped == "& rtk"
    ):
        return command, False

    # Also leave commands already starting with the absolute rtk path
    # (quoted or not, with or without the pwsh `&` call operator) untouched.
    if rtk_path is not None:
        rtk_str = str(rtk_path)
        head = stripped[2:].lstrip() if stripped.startswith("& ") else stripped
        if head.startswith(rtk_str) or head.startswith(f'"{rtk_str}"'):
            return command, False

    segments = _split_shell_segments(command)
    # Safety guard: rtk's per-segment output is not guaranteed to end with a
    # newline (its git status re-annotation strips it), so when several
    # commands share one output stream the next command's text gets glued
    # onto the previous line (``rtk git status --short; echo x`` ->
    # `` M f.txtx``).  A glued line reads as one unit and has repeatedly
    # misled the agent into misreading structured output (e.g. a clean/dirty
    # git status).  Multi-segment commands therefore skip rtk entirely and
    # use the faithful local dedup pipeline (_token_filter_output).
    if len(segments) > 1:
        return command, False
    new_segments: list[tuple[str, str]] = []
    changed = False
    for seg, sep in segments:
        new_seg, seg_changed = _rewrite_shell_segment(seg, exclude_read, pwsh)
        new_segments.append((new_seg, sep))
        changed |= seg_changed

    if not changed:
        return command, False

    return "".join(seg + sep for seg, sep in new_segments), True


async def _token_filter_output(
    output: str,
    *,
    token_kill: bool = True,
    max_lines: int | None = None,
    rtk_rewritten: bool = False,
    max_block_lines: int = 1,
    preserve_errors: bool = True,
) -> tuple[str, str | None, bool]:
    """Run the token filter post-process pipeline on shell output.

    Stages run in order:
    1. Strip ANSI escape codes (via rich, merged with dedup step)
    2. Dedup (collapse repeated lines/blocks, when token_kill=True and RTK was not used)
    3. Truncate (head/tail fold to max_lines)
    4. Save original to temp file only if the result differs from the input

    Args:
        output: Raw output string (ANSI already stripped by ProcessTask).
        token_kill: Enable token-saving processing. When True and the command
            was not rewritten to RTK, the legacy Python dedup/ANSI pipeline is
            run.  When the command was rewritten to RTK, local dedup is skipped
            because RTK already collapses repeats.
        max_lines: Optional max line count for head/tail truncation.
        rtk_rewritten: Whether the producing command was rewritten to ``rtk``.
        max_block_lines: Maximum height of a repeating block for dedup.
            Default 1 keeps single-line dedup. Values >= 2 enable multi-line
            block detection.
        preserve_errors: When True (default) and the output contains diagnostic
            lines (compiler errors, tracebacks, test failures), the lossy
            annotated micro-compress stages (prefix fold, banner drop,
            intra-line dedup, near-dup collapse) are disabled and truncation
            keeps the first diagnostic line visible.  A near-dup collapse can
            fold two DISTINCT errors that differ only in a counter (e.g. the
            same diagnostic at different lines) into one marker — exactly the
            signal needed to fix a broken build — so error output is preserved
            verbatim instead of being treated like benign log spam.

    Returns:
        (filtered_output, original_path, truncated).
        original_path is None if no filters were active or if the filters
        left the output unchanged.  truncated is True when the pipeline
        dropped content (dedup collapse, micro-compress fold, or max_lines
        head/tail folding) so callers can report ``output_truncated``
        honestly; pure ANSI-code stripping does not count as truncation.
    """
    apply_dedup = token_kill and not rtk_rewritten
    # Structural-safety guard even when token_kill=True: code/JSON/AST/diff
    # output must never be mangled by common-indent removal, near-dup collapse
    # or repeated-line dedup.
    run_lossy = apply_dedup and not _looks_like_structured_or_code(output)
    has_filter = apply_dedup or (max_lines is not None)

    if not has_filter:
        return output, None, False

    # Keep the raw original so we can tell whether the post-process result
    # actually differs. Only generate a temp file when it does.
    original_output = output

    # Detect diagnostics up-front (before any lossy stage) so error output is
    # never mangled or hidden: the annotated micro-compress stages are only
    # safe for benign log spam, not for the text that diagnoses a failure.
    has_errors = preserve_errors and _find_error_line_index(output) is not None

    # Step 1: Strip ANSI escape codes (via rich, merged with dedup step)
    # When dedup is enabled, first strip any remaining ANSI codes using rich's
    # robust ANSI parser to catch edge cases the regex-based filter_output missed.
    if apply_dedup and output:
        from rich.text import Text
        output = Text.from_ansi(output).plain
    # Content-dropping stages (micro-compress, dedup, truncate) are measured
    # against the post-ANSI baseline: stripping escape codes is a rendering
    # cleanup, not a truncation of the visible output.
    content_baseline = output

    # Step 2.5: Micro-compress — lossless stages (1-3, 5) plus the annotated
    # stages (4, 6, 7, 8): timestamp/path prefix folding, banner drop,
    # intra-line repetition and near-duplicate collapse.  All annotated
    # stages emit count-bearing markers so nothing is hidden silently.
    if run_lossy:
        from kimi_cli.tools.file.micro_compress import (
            MicroCompressConfig,
        )
        from kimi_cli.tools.file.micro_compress import (
            compress as _mc_compress,
        )
        if has_errors:  # noqa: SIM108 -- the branch carries an explanatory comment
            # Diagnostics are the most valuable signal for a failed build:
            # run only the lossless stages so error text is preserved verbatim
            # (identical-line dedup below still collapses true redundancy).
            config = MicroCompressConfig(lossless_only=True)
        else:
            config = MicroCompressConfig()
        output = _mc_compress(
            output,
            kind="log",
            config=config,
        )

    # Step 3: Dedup (preserves line order)
    if run_lossy:
        output = _dedup_output(output, max_block_lines=max_block_lines)

    # Step 4: Truncate (head/tail fold), keeping the first diagnostic line
    # visible so a failed build/test never hides its error behind the fold.
    if max_lines is not None:
        output = _truncate_lines(output, max_lines, preserve_errors=preserve_errors)

    # Only save the original when the filter actually changed the output.
    if output == original_output:
        return output, None, False

    original_path, _ = await _export_to_temp_file_async(
        key=None, content=original_output, ext=".txt", kind="shell_original"
    )
    truncated = output != content_baseline
    return output, original_path, truncated


async def _save_original_output_async(output: str, original_path: str | None) -> str | None:
    """Return *original_path*, saving *output* to a temp file when not already saved.

    Callers use this right before a destructive post-process step (e.g.
    replacing a long output with a summary) so the full stream is never lost:
    if no earlier stage (dedup / max_lines / rtk markers) already saved the
    original, persist it here so the result can be reported via
    ``_original_saved_message``.
    """
    if not output or original_path is not None:
        return original_path
    temp_path, _ = await _export_to_temp_file_async(
        key=None, content=output, ext=".txt", kind="shell_original"
    )
    return temp_path


async def _maybe_export_rtk_original_async(output: str) -> tuple[str | None, bool]:
    """Export *output* to a temp file if it contains rtk truncation markers.

    rtk (the token-killing wrapper) injects protocol markers when it folds
    long output, e.g. ``+N more in <path> [see remaining: ...]`` or
    ``+N more files [see remaining: ...]``.  When such markers are present,
    saving the full stream lets the model page through the unfiltered output.

    Returns:
        ``(temp_path, truncated)`` where *temp_path* is the path to the saved
        file (``None`` if no markers were found) and *truncated* is ``True``
        when rtk truncation markers were detected.
    """
    if not output or "[see remaining:" not in output:
        return None, False
    # Import lazily: output_utils is a kimi_cli helper and not needed unless
    # we actually see rtk-style markers.
    from kimi_cli.tools.file.output_utils import parse_rtk_rg_output

    _, meta = parse_rtk_rg_output(output.splitlines())
    if not (meta.get("folded_files") or meta.get("skipped_files")):
        return None, False
    temp_path, _ = await _export_to_temp_file_async(
        key=None, content=output, ext=".txt", kind="shell_original"
    )
    return temp_path, True


def _interactive_scope_text(
    start: str,
    *,
    sessions: bool = True,
    close_hint: bool = True,
) -> str:
    """Return the interactive/background usage scope prompt for tool descriptions.

    ``start`` is the documented way to start a long-running session: the
    ``mode='send'`` / ``mode='interactive'`` switch of Bash, pwsh and python,
    or ``run_in_background=True`` for the ``Run`` tool.  ``sessions`` selects
    the lead ("For long sessions" vs "For long runs") and ``close_hint``
    appends the persistent-shell "send 'exit' to close" sentence.  This is
    the single source of truth so that tool descriptions stay in sync.

    Args:
        start: The start phrase shown to the model, e.g. ``"mode='send'"``.
        sessions: ``True`` for the interactive-shell tools (Bash/pwsh).
        close_hint: ``True`` to document that sending ``exit`` closes the shell.

    Returns:
        A sentence describing how to start interactive/background sessions.
    """
    lead = "For long sessions" if sessions else "For long runs"
    text = (
        f"{lead}: {start}, then task_id=<id> to continue; "
        "wait_for_pattern to block; job_output to monitor"
    )
    if close_hint:
        text += "; send 'exit' to close"
    return text + "."


def _env_with_rg_bin_path(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of environment with the shared ``bin`` directory first on PATH.

    The shared ``bin`` directory contains ``rg`` and ``rtk``.  Prepending it
    (and removing any duplicate entry elsewhere in PATH) guarantees that our
    binaries win over any globally-installed copies.

    Args:
        env: Optional base environment dict. If None, ``os.environ`` is used.

    Returns:
        A new dict with ``PATH`` updated so the shared ``bin`` directory is first.
    """
    from kimi_cli.share import get_share_dir

    rg_bin_dir = str(get_share_dir() / "bin")
    # Scrub credential-looking variables HERE, before any caller merges its own
    # override: ProcessTask updates its (already scrubbed) base copy with this
    # dict, so an unscrubbed snapshot would silently restore every secret.  All
    # eight shell spawn sites (bash x3, pwsh x3, Run, python) derive their env
    # from this function, so this single choke point makes the contract hold.
    from kimi_cli.tools.security import scrub_child_env

    base = os.environ if env is None else env
    result = scrub_child_env(dict(base))

    current_path = result.get("PATH", "")
    path_sep = ";" if os.name == "nt" else ":"
    entries = [e for e in current_path.split(path_sep) if e and e != rg_bin_dir]
    result["PATH"] = path_sep.join([rg_bin_dir] + entries)

    return result


def kill_child_tree(pid: int, *, force: bool = False) -> None:
    """Terminate *pid* and every process in its descendant tree.

    Every stop/kill path in :class:`ProcessTask` routes through this helper so
    that stopping or killing a background task never leaves orphaned
    grandchildren behind (a long-running grandchild also keeps the stdout/stderr
    pipe write ends open, which would otherwise pin the reader tasks and leave
    the task stuck in the "running" state forever).

    Args:
        pid: Process id of the direct child. On POSIX the child must have been
            spawned with ``start_new_session=True`` so that it leads its own
            process group (pgid == pid); on Windows any child works because
            ``taskkill /T`` walks the tree by parent pid.
        force: When True, use SIGKILL (POSIX) or ``taskkill /F`` (Windows) so
            that processes ignoring the graceful signal are killed outright.
            When False, SIGTERM / ``taskkill`` without ``/F`` is used first.

    Errors are swallowed on purpose: the process may already have exited
    (``ProcessLookupError``) or the caller may lack permission; the caller is
    expected to escalate to ``force=True`` if the tree does not die.
    """
    if os.name == "nt":
        args = ["taskkill", "/PID", str(pid), "/T"]
        if force:
            args.append("/F")
        try:  # noqa: SIM105 -- the guarded call carries an explanatory comment
            subprocess.run(
                args,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                # Without /F, taskkill posts WM_CLOSE and waits for the app to
                # close. Console children (which the tools always spawn) cannot
                # close that way and fail immediately, but a GUI child ignoring
                # WM_CLOSE would otherwise hang taskkill forever.  Bound the
                # wait and let the caller escalate to ``force=True``.
                timeout=2.0,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        return
    try:
        # SIGKILL is undefined on Windows; resolve it defensively so the POSIX
        # branch stays testable/portable (the real Windows path never reaches
        # this code because os.name == "nt" is handled above).  ``getattr``
        # also keeps the Windows typeshed (no ``os.killpg``) happy.
        sig = getattr(signal, "SIGKILL", 9) if force else signal.SIGTERM
        killpg = getattr(os, "killpg", None)
        if killpg is not None:
            killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


# ── Process-tree registry ──────────────────────────────────────────────────
#
# Every child spawned by ProcessTask is recorded here so that interpreter
# shutdown can force-kill the whole tree.  BackgroundStream runs its worker in
# a daemon thread; when the interpreter exits, daemon threads are abandoned
# WITHOUT running their ``finally`` cleanup, so the only reliable place to tear
# down still-running process trees is an atexit hook.  The registry is also
# used to forget PIDs once their tree has been reaped, so the atexit hook only
# ever sees live trees.

_process_registry: set[int] = set()
_process_registry_lock = threading.Lock()


def _register_child_process(pid: int) -> None:
    """Record *pid* so its process tree is killed at interpreter exit."""
    with _process_registry_lock:
        _process_registry.add(pid)


def _unregister_child_process(pid: int) -> None:
    """Forget *pid* once its process tree has been reaped."""
    with _process_registry_lock:
        _process_registry.discard(pid)


def _kill_registered_process_trees() -> None:
    """Force-kill every process tree that is still registered.

    Registered as an atexit hook: runs on interpreter exit even when the
    daemon worker threads are abandoned mid-run, which is exactly the case
    where the worker's ``finally`` cleanup never executes.
    """
    with _process_registry_lock:
        pids = list(_process_registry)
    for pid in pids:
        with contextlib.suppress(Exception):
            kill_child_tree(pid, force=True)


atexit.register(_kill_registered_process_trees)


def _local_ansi_codepage() -> str | None:
    """Return the machine's non-UTF-8 code page (e.g. ``cp936``), if any."""
    if sys.platform == "win32":
        try:
            import ctypes

            acp = int(ctypes.windll.kernel32.GetACP())
            if acp and acp != 65001:
                return f"cp{acp}"
        except Exception:
            pass
    try:
        import locale

        preferred = locale.getpreferredencoding(False)
    except Exception:
        preferred = ""
    normalized = preferred.lower().replace("-", "").replace("_", "")
    if preferred and normalized not in ("utf8", "ascii"):
        return preferred
    return None


class TextEncodingInfo(NamedTuple):
    """Full encoding detection result for a byte buffer.

    ``encoding`` is always a valid Python codec name usable with ``str.encode``
    (``has_bom`` records whether a BOM was stripped from the input and must be
    re-applied via :func:`encode_text_preserving_format`).  ``lossy`` is True
    only when the final UTF-8 ``errors="replace"`` fallback was needed (or a
    BOM-marked stream contained invalid sequences that had to be replaced).
    """

    text: str
    encoding: str
    has_bom: bool
    lossy: bool
    newline: str


_UNICODE_BOM_LIST: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF32_LE, "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
    (codecs.BOM_UTF8, "utf-8"),
)

_ENCODING_BOM_MAP: dict[str, tuple[str, bytes]] = {
    "utf-8": ("utf-8", codecs.BOM_UTF8),
    "utf8": ("utf-8", codecs.BOM_UTF8),
    "utf-8-sig": ("utf-8", codecs.BOM_UTF8),
    "utf-16-le": ("utf-16-le", codecs.BOM_UTF16_LE),
    "utf-16-be": ("utf-16-be", codecs.BOM_UTF16_BE),
    "utf-32-le": ("utf-32-le", codecs.BOM_UTF32_LE),
    "utf-32-be": ("utf-32-be", codecs.BOM_UTF32_BE),
    "utf-16": (
        "utf-16-le" if sys.byteorder == "little" else "utf-16-be",
        codecs.BOM_UTF16_LE if sys.byteorder == "little" else codecs.BOM_UTF16_BE,
    ),
    "utf-32": (
        "utf-32-le" if sys.byteorder == "little" else "utf-32-be",
        codecs.BOM_UTF32_LE if sys.byteorder == "little" else codecs.BOM_UTF32_BE,
    ),
}



def detect_newline_style(text: str) -> str:
    """Return the dominant line ending of *text* (``"\\r\\n"``, ``"\\n"``, or ``"\\r"``).

    Defaults to ``"\\n"`` when no line breaks are present.  Ties break toward
    CRLF then LF so Windows files with an occasional LF stay CRLF.
    """
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    cr = text.count("\r") - crlf
    if crlf == 0 and lf == 0 and cr == 0:
        return "\n"
    if crlf > 0 and crlf >= lf and crlf >= cr:
        return "\r\n"
    if lf >= cr and lf > 0:
        return "\n"
    return "\r"



def looks_like_plausible_text(text: str) -> bool:
    """Return True when decoded *text* looks like text rather than binary noise.

    Rejects embedded NUL characters, non-text control characters outside
    ``\\t``/``\\r``/``\\n`` (including C1 controls U+007F..U+009F), and unassigned
    or surrogate code points at rates >= 5%.
    """
    if not text:
        return True
    if "\x00" in text:
        return False
    bad = 0
    for ch in text:
        if ch in "\r\n\t":
            continue
        o = ord(ch)
        if o < 0x20 or 0x7F <= o < 0xA0:
            bad += 1
        elif unicodedata.category(ch) in ("Cn", "Cs"):
            bad += 1
    return (bad / len(text)) < 0.05



def _decode_utf16_sample_strict(chunk: bytes, encoding: str) -> str | None:
    try:
        return chunk.decode(encoding, errors="strict")
    except UnicodeDecodeError:
        # A 4096-byte inspection window can cut a surrogate pair in half.
        if len(chunk) >= 10:
            try:
                return chunk[:-2].decode(encoding, errors="strict")
            except UnicodeDecodeError:
                return None
        return None



def _detect_bomless_utf16(sample: bytes, min_bytes: int = 16) -> str | None:
    """Detect BOM-less UTF-16LE/BE from NUL-byte parity and strict decode.

    Returns ``"utf-16-le"``, ``"utf-16-be"``, or ``None``.  Designed to reject
    binary files (all-zero buffers, PNG/ZIP/ELF headers, random bytes) while
    catching ASCII/mixed UTF-16 text that lacks a BOM.  ``min_bytes`` defaults
    to 16 (stream heuristic); file callers pass ``min_bytes=8``.
    """
    if not sample or len(sample) < max(8, min_bytes):
        return None
    chunk = sample[:4096]
    if len(chunk) % 2:
        chunk = chunk[:-1]
    if len(chunk) < max(8, min_bytes):
        return None

    even = chunk[0::2]
    odd = chunk[1::2]
    pairs = len(even)
    even_nul = even.count(0) / pairs
    odd_nul = odd.count(0) / pairs

    candidates: list[str] = []
    if odd_nul > 0.40 and even_nul < 0.05:
        candidates.append("utf-16-le")
    if even_nul > 0.40 and odd_nul < 0.05:
        candidates.append("utf-16-be")

    for enc in candidates:
        text = _decode_utf16_sample_strict(chunk, enc)
        if text is None:
            continue
        if looks_like_plausible_text(text):
            return enc
    return None



_CN_TRUSTED_MULTIBYTE = frozenset(
    {
        "gb18030",
        "gbk",
        "gb2312",
        "shift_jis",
        "cp932",
        "euc_jp",
        "euc_kr",
        "cp949",
        "big5",
        "cp950",
    }
)

_CN_CURATED_SINGLEBYTE = frozenset(
    {
        "cp1252",
        "cp1250",
        "cp1251",
        "cp1256",
        "cp1257",
        "cp1253",
        "iso-8859-1",
        "latin_1",
        "iso-8859-15",
        "cp737",
        "koi8-r",
        "koi8_r",
    }
)



def _detect_via_charset_normalizer(data: bytes) -> tuple[str, str] | None:
    """Lazily use ``charset_normalizer`` (only when installed, data >= 32 bytes).

    Bounded to a 64KB sample for detection, then strictly decodes the full
    buffer and verifies byte-exact re-encoding so write-back is lossless.
    Never raises.
    """
    if len(data) < 32:
        return None
    try:
        from charset_normalizer import from_bytes  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        best = from_bytes(data[:65536]).best()
    except Exception:
        return None
    if best is None:
        return None

    best_enc = str(getattr(best, "encoding", "") or "").lower()
    if best_enc.replace("-", "_") in ("utf_8", "utf_16", "utf_16_le", "utf_16_be", "utf_32"):
        # UTF-8 strict already failed, and UTF-16/32 handled by earlier steps.
        return None
    try:
        if float(best.percent_chaos) >= 5.0:
            return None
        coherence = float(best.percent_coherence)
    except Exception:
        coherence = 0.0

    raw_candidates = [
        str(c).lower() for c in (getattr(best, "could_be_from_charset", None) or [])
    ]
    candidates = raw_candidates + ([best_enc] if best_enc else [])

    chosen: str | None = None
    if any(c in ("gb18030", "gbk", "gb2312") for c in candidates):
        # gb18030 is a superset of GBK/GB2312 and round-trips their bytes 1:1.
        chosen = "gb18030"
    else:
        cjk: str | None = best_enc if best_enc in _CN_TRUSTED_MULTIBYTE else None
        if cjk is None:
            for c in candidates:
                if c in _CN_TRUSTED_MULTIBYTE:
                    cjk = c
                    break
        if cjk is not None and (cjk == best_enc or coherence >= 10.0):
            chosen = "gb18030" if cjk in ("gbk", "gb2312") else cjk
        else:
            # Single-byte legacy encodings are only trusted from a curated
            # allowlist with strong linguistic coherence AND several non-ASCII
            # bytes — otherwise a handful of stray high bytes in an ASCII file
            # would be mislabelled as e.g. mac_iceland instead of UTF-8-replace.
            sb: str | None = (
                best_enc if best_enc in _CN_CURATED_SINGLEBYTE else None
            )
            if sb is None:
                for c in candidates:
                    if c in _CN_CURATED_SINGLEBYTE:
                        sb = c
                        break
            non_ascii_count = sum(1 for b in data if b >= 0x80)
            if sb is None or coherence < 20.0 or non_ascii_count < 4:
                return None
            chosen = sb

    if not chosen or chosen.replace("-", "_").startswith(("utf_16", "utf_32")):
        return None
    try:
        text = data.decode(chosen, errors="strict")
        if text.encode(chosen, errors="strict") != data:
            return None
    except (UnicodeDecodeError, UnicodeEncodeError, LookupError):
        return None
    if not looks_like_plausible_text(text) or not any(ord(c) > 127 for c in text):
        return None
    return text, chosen



def _decode_bom_payload(payload: bytes, encoding: str) -> tuple[str, bool]:
    try:
        return payload.decode(encoding, errors="strict"), False
    except UnicodeDecodeError:
        return payload.decode(encoding, errors="replace"), True



def detect_file_encoding_info(data: bytes) -> TextEncodingInfo:
    """Detect encoding, BOM, lossiness, and newline style of raw bytes *data*.

    Order:
      1. BOMs (UTF-32 LE/BE, UTF-16 LE/BE, UTF-8) — stripped, ``has_bom=True``.
      2. BOM-less UTF-16LE/BE heuristic (``_detect_bomless_utf16``).
      3. Strict UTF-8.
      4. Local ANSI code page (``_local_ansi_codepage()``) strict + round-trip.
      5. Optional lazy ``charset_normalizer`` (>= 32 bytes, lossless verified).
      6. UTF-8 ``errors="replace"`` with ``lossy=True`` and ``encoding="utf-8"``.
    """
    if not data:
        return TextEncodingInfo("", "utf-8", False, False, "\n")

    for bom, enc in _UNICODE_BOM_LIST:
        if data.startswith(bom):
            text, lossy = _decode_bom_payload(data[len(bom) :], enc)
            return TextEncodingInfo(
                text, enc, True, lossy, detect_newline_style(text)
            )

    u16_enc = _detect_bomless_utf16(data, min_bytes=8)
    if u16_enc is not None:
        try:
            text = data.decode(u16_enc, errors="strict")
            return TextEncodingInfo(
                text, u16_enc, False, False, detect_newline_style(text)
            )
        except UnicodeDecodeError:
            text = data.decode(u16_enc, errors="replace")
            return TextEncodingInfo(
                text, u16_enc, False, True, detect_newline_style(text)
            )

    try:
        text = data.decode("utf-8", errors="strict")
        return TextEncodingInfo(text, "utf-8", False, False, detect_newline_style(text))
    except UnicodeDecodeError:
        pass

    ansi = _local_ansi_codepage()
    if ansi and ansi.lower().replace("-", "") not in ("utf8", "ascii"):
        try:
            text = data.decode(ansi, errors="strict")
            if (
                text.encode(ansi, errors="strict") == data
                and looks_like_plausible_text(text)
            ):
                return TextEncodingInfo(
                    text, ansi, False, False, detect_newline_style(text)
                )
        except (UnicodeDecodeError, UnicodeEncodeError, LookupError):
            pass

    cn = _detect_via_charset_normalizer(data)
    if cn is not None:
        text, enc = cn
        return TextEncodingInfo(text, enc, False, False, detect_newline_style(text))

    text = data.decode("utf-8", errors="replace")
    return TextEncodingInfo(text, "utf-8", False, True, detect_newline_style(text))



def detect_and_decode_bytes(data: bytes) -> tuple[str, str, bool]:
    """Decode *data* and return ``(text, encoding, has_bom)``.

    ``encoding`` is always a valid Python codec name (for the lossy fallback it
    is ``"utf-8"``; use :func:`detect_file_encoding_info` to inspect ``lossy``).
    """
    info = detect_file_encoding_info(data)
    return info.text, info.encoding, info.has_bom



def encode_text_preserving_format(
    text: str,
    encoding: str,
    has_bom: bool,
    newline: str | None = None,
) -> bytes:
    """Encode *text* preserving original encoding, BOM, and optional newline style.

    Normalizes line endings to *newline* (``"\\r\\n"``, ``"\\n"``, or ``"\\r"``)
    when given.  Raises ``UnicodeEncodeError`` (strict) if *text* cannot be
    represented losslessly in *encoding*, and ``LookupError`` for an unknown
    codec.  Never doubles a BOM.
    """
    enc_key = encoding.lower().replace("_", "-")
    errors = "strict"
    if enc_key == "utf-8-replace":
        enc_key = "utf-8"
        errors = "replace"

    mapped = _ENCODING_BOM_MAP.get(enc_key)
    if mapped is not None:
        base_codec, bom = mapped
    else:
        # Validate the codec exists up front (raises LookupError if unknown).
        base_codec = codecs.lookup(encoding).name
        bom = b""

    normalized = text
    if newline in ("\r\n", "\n", "\r"):
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        if newline != "\n":
            normalized = normalized.replace("\n", newline)

    payload = normalized.encode(base_codec, errors=errors)
    if has_bom and bom and not payload.startswith(bom):
        return bom + payload
    return payload



def read_text_auto_encoding(path: Path | str) -> str:
    """Read a text script file handling BOMs, UTF-8, and local ANSI fallback.

    Order:
    1. UTF-32 LE/BE BOM, UTF-16 LE/BE BOM, UTF-8 BOM (BOM stripped).
    2. BOM-less UTF-16 LE/BE heuristic (>= 8 bytes, NUL-parity verified).
    3. UTF-8 strict.
    4. Local non-UTF-8 ANSI code page (e.g. ``cp936`` on Chinese Windows) strict.
    Raises ``OSError`` or ``UnicodeDecodeError`` if reading/decoding fails.
    """
    raw = Path(path).read_bytes()
    if raw.startswith(codecs.BOM_UTF32_LE):
        return raw[len(codecs.BOM_UTF32_LE) :].decode("utf-32-le")
    if raw.startswith(codecs.BOM_UTF32_BE):
        return raw[len(codecs.BOM_UTF32_BE) :].decode("utf-32-be")
    if raw.startswith(codecs.BOM_UTF16_LE):
        return raw[len(codecs.BOM_UTF16_LE) :].decode("utf-16-le")
    if raw.startswith(codecs.BOM_UTF16_BE):
        return raw[len(codecs.BOM_UTF16_BE) :].decode("utf-16-be")
    if raw.startswith(codecs.BOM_UTF8):
        return raw[len(codecs.BOM_UTF8) :].decode("utf-8")
    u16_enc = _detect_bomless_utf16(raw, min_bytes=8)
    if u16_enc is not None:
        try:
            return raw.decode(u16_enc, errors="strict")
        except UnicodeDecodeError:
            pass
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        fallback = _local_ansi_codepage()
        if fallback:
            try:
                return raw.decode(fallback)
            except LookupError:
                pass
        raise



class SmartStreamDecoder:
    """Decode child-process bytes with BOM detection, UTF-8 strict, and local codepage.

    * Detects UTF-32 LE/BE, UTF-16 LE/BE, and UTF-8 BOMs at stream start (using
      an incremental decoder so multi-byte code units split across reads are
      never corrupted and UTF-16 streams are never split on raw ``0x0a`` bytes).
    * Detects BOM-less UTF-16LE/BE from the first 16 bytes (only when NUL bytes
      are present, so short ASCII lines like ``b"ok\\n"`` are never delayed).
    * For other un-BOMmed streams, buffers bytes per line so multi-byte
      characters split across reads are never mangled, trying UTF-8 strict,
      then the machine's local code page (e.g. ``cp936`` on Chinese Windows),
      then UTF-8 ``errors='replace'``.
    """

    _BOMS: tuple[tuple[bytes, str], ...] = (
        (codecs.BOM_UTF32_LE, "utf-32-le"),
        (codecs.BOM_UTF32_BE, "utf-32-be"),
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
        (codecs.BOM_UTF8, "utf-8"),
    )

    def __init__(self) -> None:
        self._buf = b""
        self._fallback = _local_ansi_codepage()
        self._bom_checked = False
        self._u16_checked = False
        self._inc_decoder: codecs.IncrementalDecoder | None = None

    def _detect_bom(self, final: bool) -> bool:
        """Inspect leading bytes for a BOM. Returns False if more bytes are needed."""
        if not self._buf:
            return not final
        # Wait until we have up to 4 bytes unless EOF has been reached, so a
        # UTF-32 LE BOM (FF FE 00 00) isn't mistaken for UTF-16 LE (FF FE).
        if not final and len(self._buf) < 4:
            if any(bom.startswith(self._buf) for bom, _ in self._BOMS):
                return False
        self._bom_checked = True
        for bom, encoding in self._BOMS:
            if self._buf.startswith(bom):
                self._buf = self._buf[len(bom) :]
                self._inc_decoder = codecs.getincrementaldecoder(encoding)(
                    errors="replace"
                )
                return True
        return True

    def _decode_line(self, raw: bytes) -> str:
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            pass
        if self._fallback:
            try:
                return raw.decode(self._fallback)
            except (UnicodeDecodeError, LookupError):
                pass
        return raw.decode("utf-8", errors="replace")

    def decode(self, data: bytes, final: bool = False) -> str:
        if data:
            self._buf += data
        if not self._bom_checked:
            if not self._detect_bom(final):
                return ""
        if self._inc_decoder is None and not self._u16_checked:
            if len(self._buf) >= 16 or final:
                # Enough bytes to decide (or EOF): run the BOM-less UTF-16 check
                # and commit to either the UTF-16 incremental decoder or normal
                # line-buffered mode from now on.
                enc16 = _detect_bomless_utf16(
                    self._buf, min_bytes=16 if len(self._buf) >= 16 else 8
                )
                self._u16_checked = True
                if enc16 is not None:
                    self._inc_decoder = codecs.getincrementaldecoder(enc16)(
                        errors="replace"
                    )
            elif b"\x00" not in self._buf and b"\n" in self._buf:
                # Newline-terminated short line with no NUL bytes: commit to
                # normal line mode immediately ("ok\n" is never delayed).
                self._u16_checked = True
            elif not final:
                # Hold the < 16-byte prefix briefly (line mode also holds bytes
                # until a newline anyway, so line-oriented output sees no extra
                # delay) until we can rule UTF-16 in or out.
                return ""
        if self._inc_decoder is not None:
            chunk = self._buf
            self._buf = b""
            return self._inc_decoder.decode(chunk, final=final)
        if final:
            text = self._decode_line(self._buf) if self._buf else ""
            self._buf = b""
            return text
        parts: list[str] = []
        while True:
            idx = self._buf.find(b"\n")
            if idx == -1:
                break
            parts.append(self._decode_line(self._buf[: idx + 1]))
            self._buf = self._buf[idx + 1 :]
        return "".join(parts)


class ProcessTask:
    """Run a subprocess in the background with stream output and input support."""

    def __init__(
        self,
        path: str,
        args: list[str] | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        append_newline: bool = False,
        scrub_env: bool = True,
        redact: bool = False,
        close_stdin: bool = False,
        tag_stderr: bool = True,
    ) -> None:
        import shutil
        # On Windows, subprocess.Popen with shell=False does not resolve .cmd/.bat
        # via PATHEXT. Use shutil.which to find the real executable (e.g. pnpm.CMD).
        if not Path(path).exists():
            resolved = shutil.which(path)
            if resolved:
                path = resolved
        self.path = path
        self.args = args or []
        self.cwd = cwd
        self.env = env
        self.scrub_env = scrub_env
        self.redact = redact
        self.close_stdin = close_stdin
        self.tag_stderr = tag_stderr
        self._append_newline = append_newline
        self._stop_event = threading.Event()
        self._stop_signal_lock = threading.Lock()
        self._worker_loop: asyncio.AbstractEventLoop | None = None
        self._async_stop_event: asyncio.Event | None = None
        self._process_ref: asyncio.subprocess.Process | None = None
        self._stream: BackgroundStream | None = None
        self._task_id: str | None = None
        self._input_queue: queue.Queue[str] = queue.Queue()

    async def _run_process_bg(self, q: queue.Queue[str]) -> tuple[bool, int | None]:
        """Run the process and collect output into the queue.

        Returns:
            ``(success, exit_code)`` where *exit_code* is the subprocess return
            code (may be ``None`` if the process was stopped before completing).
        """
        process = None
        output_buffer = io.StringIO()
        # Wall-clock start of the child: the delta measured to the end of this
        # function is the sub-process "spent time" reported by the bash/python/
        # pwsh tools and by ``job_output``.
        elapsed_start = time.monotonic()
        # Lazy imports: kimi_cli.tools.security is a light module, but importing it
        # here (rather than at module top) keeps kimi_cli.tools.common importable
        # even when only the process machinery is needed.  The cap is read from
        # the background.utils module namespace at call time so tests can patch
        # ``BACKGROUND_MAX_OUTPUT_CHARS``.
        import kimi_cli.tools.background.utils as _bg_utils
        from kimi_cli.tools.background.utils import bounded_append, bounded_put
        from kimi_cli.tools.security import redact_sensitive_output, scrub_child_env

        def _write_output(text: str) -> None:
            nonlocal output_buffer
            bounded_append(output_buffer, text, _bg_utils.BACKGROUND_MAX_OUTPUT_CHARS)

        # Create the loop-bound stop event on the worker loop before doing any
        # work so ``request_stop()`` (from any thread) can wake it via
        # ``loop.call_soon_threadsafe`` instead of polling ``threading.Event``.
        async_stop_event = asyncio.Event()
        with self._stop_signal_lock:
            self._worker_loop = asyncio.get_running_loop()
            self._async_stop_event = async_stop_event

        try:
            if self._stop_event.is_set():
                async_stop_event.set()
                return False, None
            # Start the process.  The child inherits the parent environment;
            # when scrubbing is enabled, credential-looking variables are
            # removed from the base copy FIRST so that a caller-provided
            # ``self.env`` override can still restore a specific variable.
            process_env = os.environ.copy()
            if self.scrub_env:
                process_env = scrub_child_env(process_env)
            if self.env:
                process_env.update(self.env)
            # On Windows, put the child in its own process group and create it
            # without a console window. A separate process group prevents signals
            # sent to the child via GenerateConsoleCtrlEvent from reaching the
            # parent. Running without a console window detaches the child from the
            # parent's console so that Ctrl+C/Ctrl+Break generated by the user is
            # not broadcast back to the parent Python process. This prevents
            # PowerShell and other console apps from raising KeyboardInterrupt in
            # the current process.
            if os.name == "nt":
                process = await asyncio.create_subprocess_exec(
                    self.path,
                    *self.args,
                    cwd=self.cwd,
                    env=process_env,
                    stdin=(
                        asyncio.subprocess.DEVNULL
                        if self.close_stdin
                        else asyncio.subprocess.PIPE
                    ),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW,
                )
            else:
                # Start the child in its own session/process group so that
                # ``kill_child_tree`` can signal the whole tree with
                # ``os.killpg`` instead of only the direct child.  This is what
                # guarantees that grandchildren (e.g. a shell's background
                # children) die together with the direct child.
                process = await asyncio.create_subprocess_exec(
                    self.path,
                    *self.args,
                    cwd=self.cwd,
                    env=process_env,
                    stdin=(
                        asyncio.subprocess.DEVNULL
                        if self.close_stdin
                        else asyncio.subprocess.PIPE
                    ),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
            self._process_ref = process
            # Track the process tree so that interpreter exit (where the
            # daemon worker thread is abandoned without running its finally
            # cleanup) can still force-kill every descendant.
            _register_child_process(process.pid)
            # Read stdout and stderr concurrently with stop checking

            if process.stdout is None:
                raise RuntimeError("Subprocess stdout is None")

            async def read_stdout() -> None:
                decoder = SmartStreamDecoder()
                try:
                    while True:
                        if self._stop_event.is_set():
                            break
                        data = await process.stdout.read(4096)
                        if data:
                            text = decoder.decode(data)
                            if text:
                                text = filter_output(text)
                                if self.redact:
                                    text = redact_sensitive_output(text)
                                bounded_put(q, text)
                                _write_output(text)
                        else:
                            text = decoder.decode(b'', final=True)
                            if text:
                                text = filter_output(text)
                                if self.redact:
                                    text = redact_sensitive_output(text)
                                bounded_put(q, text)
                                _write_output(text)
                            break
                except (IOError, OSError, ValueError):
                    pass
                finally:
                    text = decoder.decode(b'', final=True)
                    if text:
                        text = filter_output(text)
                        if self.redact:
                            text = redact_sensitive_output(text)
                        bounded_put(q, text)
                        _write_output(text)

            async def read_stderr() -> None:
                if process.stderr is None:
                    return
                decoder = SmartStreamDecoder()
                try:
                    while True:
                        if self._stop_event.is_set():
                            break
                        data = await process.stderr.read(4096)
                        if data:
                            text = decoder.decode(data)
                            if text:
                                text = filter_output(text)
                                if self.redact:
                                    text = redact_sensitive_output(text)
                                msg = ("[stderr] " + text) if self.tag_stderr else text
                                bounded_put(q, msg)
                                _write_output(msg)
                        else:
                            text = decoder.decode(b'', final=True)
                            if text:
                                text = filter_output(text)
                                if self.redact:
                                    text = redact_sensitive_output(text)
                                msg = ("[stderr] " + text) if self.tag_stderr else text
                                bounded_put(q, msg)
                                _write_output(msg)
                            break
                except (IOError, OSError, ValueError):
                    pass
                finally:
                    text = decoder.decode(b'', final=True)
                    if text:
                        text = filter_output(text)
                        if self.redact:
                            text = redact_sensitive_output(text)
                        msg = ("[stderr] " + text) if self.tag_stderr else text
                        bounded_put(q, msg)
                        _write_output(msg)

            async def write_stdin() -> None:
                try:
                    while True:
                        if self._stop_event.is_set() or process.returncode is not None:
                            break
                        if process.stdin is None:
                            return
                        try:
                            data = self._input_queue.get_nowait()
                        except queue.Empty:
                            await asyncio.sleep(0.01)
                            continue
                        process.stdin.write(data.encode('utf-8', errors='replace'))
                        await process.stdin.drain()
                except (IOError, OSError, ValueError, asyncio.CancelledError):
                    pass

            # Start reader/writer tasks
            stdout_task = asyncio.create_task(read_stdout())
            stderr_task: asyncio.Task[None] | None = None
            if process.stderr is not None:
                stderr_task = asyncio.create_task(read_stderr())
            stdin_task = asyncio.create_task(write_stdin())

            # Event-driven wait: wake immediately on either process exit or a
            # stop request — never poll with sleep(0.1) and never park an
            # executor thread on ``threading.Event.wait``.
            proc_wait_task = asyncio.create_task(process.wait())
            stop_task = asyncio.create_task(async_stop_event.wait())
            try:
                done, _pending = await asyncio.wait(
                    {proc_wait_task, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if (
                    stop_task in done
                    and self._stop_event.is_set()
                    and proc_wait_task not in done
                ):
                    # Kill the whole process tree (grandchildren included), not
                    # just the direct child, so no orphan can keep the stdout/
                    # stderr pipe write ends open and pin this task as running.
                    await asyncio.to_thread(kill_child_tree, process.pid)
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(proc_wait_task), timeout=0.5
                        )
                    except TimeoutError:
                        await asyncio.to_thread(
                            kill_child_tree, process.pid, force=True
                        )
                        await asyncio.shield(proc_wait_task)
            finally:
                for wait_task in (proc_wait_task, stop_task):
                    if not wait_task.done():
                        wait_task.cancel()
                for wait_task in (proc_wait_task, stop_task):
                    with contextlib.suppress(BaseException):
                        await wait_task

            if process.returncode is not None and not self._stop_event.is_set():
                await process.wait()

            # Cancel tasks and wait for them to finish
            stdout_task.cancel()
            if stderr_task is not None:
                stderr_task.cancel()
            stdin_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stdout_task
            if stderr_task is not None:
                with contextlib.suppress(asyncio.CancelledError):
                    await stderr_task
            with contextlib.suppress(asyncio.CancelledError):
                await stdin_task

            # Read any remaining data from stdout and stderr
            try:
                remaining_stdout = await process.stdout.read()
                if remaining_stdout:
                    text = SmartStreamDecoder().decode(remaining_stdout, final=True)
                    text = filter_output(text)
                    if self.redact:
                        text = redact_sensitive_output(text)
                    bounded_put(q, text)
                    _write_output(text)
            except (IOError, OSError, ValueError):
                pass
            if process.stderr is not None:
                try:
                    remaining_stderr = await process.stderr.read()
                    if remaining_stderr:
                        text = SmartStreamDecoder().decode(remaining_stderr, final=True)
                        text = filter_output(text)
                        if self.redact:
                            text = redact_sensitive_output(text)
                        msg = ("[stderr] " + text) if self.tag_stderr else text
                        bounded_put(q, msg)
                        _write_output(msg)
                except (IOError, OSError, ValueError):
                    pass
            # Report completion status
            return_code = process.returncode
            if self._stop_event.is_set():
                if self.tag_stderr:
                    q.put_nowait("\n[Process stopped by user]")
                return False, return_code
            elif return_code is not None and return_code != 0:
                if self.tag_stderr:
                    full_output = output_buffer.getvalue()
                    error_line = _find_error_line_index(full_output)
                    if error_line is not None:
                        q.put_nowait(f"\n[Process exited with code {return_code}, error at line {error_line}]")
                    else:
                        q.put_nowait(f"\n[Process exited with code {return_code}]")
                return False, return_code
            return True, return_code

        except Exception as e:
            q.put_nowait(f"\n[Error: {str(e)}]")
            return False, None
        finally:
            self.request_stop()
            # Publish the sub-process lifetime before the stream is marked as
            # completed, so every caller that observes completion (foreground
            # tools, ``job_output``, finished-task history) can report it.
            if self._stream is not None and self._stream.process_elapsed is None:
                self._stream.process_elapsed = time.monotonic() - elapsed_start
            if process is not None:
                # The tree has been reaped (or was never spawned); stop
                # tracking it so the atexit hook only sees live trees.
                _unregister_child_process(process.pid)
            if process is not None and process.returncode is None:
                try:
                    await asyncio.to_thread(kill_child_tree, process.pid, force=True)
                    await process.wait()
                except Exception:
                    pass
            if process is not None:
                # Deterministic teardown: the child is reaped, so release its
                # stdin/stdout/stderr pipe transports now.  A transport that
                # outlives the worker loop would be closed underneath asyncio
                # by ``loop.close()`` and later trip the GC __del__ with
                # ``ValueError: I/O operation on closed pipe``.
                close_pipe_transports(process)
            with self._stop_signal_lock:
                self._worker_loop = None
                self._async_stop_event = None

    def request_stop(self) -> None:
        """Request stop from any thread and wake the worker loop immediately."""
        self._stop_event.set()
        with self._stop_signal_lock:
            loop = self._worker_loop
            async_stop_event = self._async_stop_event
        if loop is not None and async_stop_event is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(async_stop_event.set)

    async def _stop_function(self) -> None:
        """Signal the background process to stop (kills the whole process tree)."""
        self.request_stop()
        # Also try to terminate the whole process tree directly if it's running.
        proc = self._process_ref
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(kill_child_tree, proc.pid)

    async def _force_stop_function(self) -> None:
        """Immediately force-kill the whole subprocess tree for job_output kill."""
        self.request_stop()
        proc = self._process_ref
        if proc is not None and proc.returncode is None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(kill_child_tree, proc.pid, force=True)

    async def _input_function(self, data: str) -> bool:
        """Push data to the process's stdin.

        Args:
            data: The string data to write to stdin.

        Returns:
            True if data was written successfully, False otherwise.
        """
        proc = None
        # Wait for the process to be available
        while True:
            if self._stop_event.is_set():
                return False
            proc = self._process_ref
            if proc is None:
                await asyncio.sleep(0.05)
            else:
                break

        # Write data to stdin
        try:
            if proc.stdin is not None and proc.returncode is None:
                if self._append_newline and not data.endswith("\n"):
                    data += "\n"
                self._input_queue.put_nowait(data)
                return True
        except (IOError, OSError, ValueError):
            # Process may have terminated or stdin is closed
            pass
        return False

    async def start(self, session: Session, kind: str = "run", name: str | None = None) -> str:
        """Start the background process and register it as a task.

        Args:
            session: The session instance.
            kind: Task kind prefix for the task ID.
            name: Optional name for the task ID (defaults to the executable stem).

        Returns:
            The generated task ID.
        """
        from kimi_cli.tools.background.utils import BackgroundStream, add_task, generate_task_id
        self._stream = BackgroundStream()
        self._stream.force_stop_function = self._force_stop_function
        # Generate a task ID based on the executable name
        self._task_id = generate_task_id(session, kind, name)
        await self._stream.start(self._run_process_bg,
                           self._stop_function, self._input_function)
        # Register the task
        add_task(session, self._task_id, self._stream)
        assert self._task_id is not None
        return self._task_id

    async def wait(self, timeout: float | None = None) -> None:
        await self._stream.wait(timeout)

    async def wait_with_monitor(
        self,
        timeout: float,
        inactivity_timeout: float | None = None,
    ) -> tuple[bool, float, bool]:
        """Wait for the process, exiting early if output stalls too long.

        Args:
            timeout: Maximum total seconds to wait.
            inactivity_timeout: Seconds of output inactivity that triggers an
                early return when ``timeout`` is larger. Defaults to
                ``DEFAULT_INACTIVITY_TIMEOUT`` at call time so tests can patch
                the module constant.

        Returns:
            ``(completed, elapsed_seconds, inactivity_timed_out)``.
        """
        if inactivity_timeout is None:
            from kimi_cli.tools.background.utils import DEFAULT_INACTIVITY_TIMEOUT
            inactivity_timeout = DEFAULT_INACTIVITY_TIMEOUT
        if self._stream is None:
            return True, 0.0, False
        return await self._stream.wait_with_inactivity_timeout(timeout, inactivity_timeout)

    async def thread_is_alive(self) -> bool:
        return await self._stream.thread_is_alive()

    async def stop(self) -> None:
        """Stop the background process."""
        self.request_stop()
        if self._stream is not None:
            await self._stream.stop()

    async def input(self, data: str) -> bool:
        """Push data to the process's stdin.

        Args:
            data: The string data to write to stdin.

        Returns:
            True if data was written successfully, False otherwise.
        """
        if self._stream is not None:
            return await self._stream.input(data)
        return False

    @property
    def task_id(self) -> str | None:
        """The task ID if the process has been started."""
        return self._task_id

    @property
    def stream(self) -> BackgroundStream | None:
        """The underlying BackgroundStream if the process has been started."""
        return self._stream

    @property
    def completed_event(self) -> threading.Event | None:
        """The threading.Event that is set when the background thread completes."""
        if self._stream is not None:
            return self._stream._completed_event
        return None



async def stop_process_task_and_wait(
    process_task: ProcessTask,
    *,
    timeout: float = 5.0,
) -> None:
    """Stop *process_task* and wait for its subprocess and worker thread to exit.

    Designed for ``except asyncio.CancelledError`` blocks: the cleanup coroutine
    is shielded and awaited to completion even if additional cancellations
    arrive, escalating to a force kill when a child ignores the initial stop
    signal (e.g. console children on Windows).  Callers should re-raise
    ``CancelledError`` after this returns.
    """
    async def _cleanup() -> None:
        with contextlib.suppress(BaseException):
            await process_task.stop()
        with contextlib.suppress(BaseException):
            await process_task.wait(timeout=0.5)

        alive = False
        with contextlib.suppress(BaseException):
            alive = bool(await process_task.thread_is_alive())
        proc = getattr(process_task, "_process_ref", None)
        child_running = (
            proc is not None and getattr(proc, "returncode", None) is None
        )
        if alive or child_running:
            with contextlib.suppress(BaseException):
                await process_task._force_stop_function()
            with contextlib.suppress(BaseException):
                await process_task.wait(timeout=timeout)

    cleanup_task = asyncio.ensure_future(_cleanup())
    while not cleanup_task.done():
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            continue
        except BaseException:
            break
    with contextlib.suppress(BaseException):
        cleanup_task.result()
