"""Wire-message streaming and rendering for kimix (P8: extracted from kimix.base).

Tool-call stream printing, display-block formatting and
``print_agent_json``. Import from here instead of ``kimix.base`` for new
code.
"""

from __future__ import annotations

import asyncio
import functools
import io
import os
import regex as re
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import orjson
from kosong.tooling import (
    TOOL_NAME_REDIRECTS,
    normalize_tool_name,
    resolve_tool_name,
)
from kimi_cli.wire.types import (
    ApprovalRequest,
    BackgroundTaskDisplayBlock,
    BriefDisplayBlock,
    CompactionBegin,
    CompactionEnd,
    DiffDisplayBlock,
    DisplayBlock,
    ReasoningBegin,
    ShellDisplayBlock,
    StepBegin,
    StepInterrupted,
    TextPart,
    ThinkPart,
    TodoDisplayBlock,
    ToolCall,
    ToolCallPart,
    ToolResult,
    UnknownDisplayBlock,
)

from kimix.ui.printing import (
    Color,
    Color256,
    GRAY,
    GRAY_LIGHT,
    MessageType,
    PrintStream,
    StreamPrintState,
    _PRINT_LOCK,
    _quiet,
    _stream,
    colorful_text,
    print,
)

if TYPE_CHECKING:
    from kimi_agent_sdk import Session

class _TextBufferTLS(threading.local):
    """Per-thread ``format_output`` text buffer.

    Parallel agents (e.g. subagents prompted from their own threads) each
    buffer their own assistant text here; a single module-global buffer used
    to mix their chunks together and let whichever thread flushed first print
    — and discard — the other agent's text.
    """

    def __init__(self) -> None:
        self.buf: io.StringIO | None = None


_text_buffer_tls = _TextBufferTLS()

_TOOL_TYPES = (ToolCall, ToolCallPart, ToolResult)
_PRINT_AGENT_JSON_MESSAGE_TYPE_ATTR = "_kimix_print_agent_json_message_type"

# -- reasoning debug stub ------------------------------------------------------
#
# Env-gated diagnostics for the "reasoning was streamed by the provider but
# never printed" class of issues.  Uses the same ``KIMIX_DEBUG_REASONING``
# switch as the provider-side stub in
# ``kosong.chat_provider.openai_common`` so one env var traces a thinking
# block end to end (chunk -> ThinkPart -> wire -> print).  The flag is read
# once and cached; tests may reset ``_REASONING_DEBUG_ENABLED`` to re-read.
_REASONING_DEBUG_ENABLED: bool | None = None


def _reasoning_debug_enabled() -> bool:
    global _REASONING_DEBUG_ENABLED
    if _REASONING_DEBUG_ENABLED is None:
        _REASONING_DEBUG_ENABLED = os.getenv("KIMIX_DEBUG_REASONING", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
    return _REASONING_DEBUG_ENABLED


def _reasoning_debug_log(message: str) -> None:
    """Emit one reasoning-debug line on stderr.

    Uses the real builtin print so the debug stream never goes through the
    (possibly native/buffered) ``_print_func`` being debugged.
    """
    if _reasoning_debug_enabled():
        import builtins

        builtins.print(f"[reasoning-debug] {message}", file=sys.stderr, flush=True)


def _message_transition_type(wire_msg: Any) -> MessageType | None:
    if isinstance(wire_msg, TextPart):
        return MessageType.Text
    if isinstance(wire_msg, ThinkPart):
        return MessageType.Thinking
    if isinstance(wire_msg, _TOOL_TYPES):
        return MessageType.ToolCalling
    return None


def context_usage_known(session: Any) -> bool:
    """Whether *session* carries a real context-usage measurement yet.

    A fresh session reports ``0.0% (0 tokens)`` until its first LLM step
    completes and the provider-reported token count is written back, so the
    banner must not open every session with a placeholder measurement.

    Usage is unknown when no token count has been recorded yet (``0``), when the
    ratio is the ``-1.0`` "unknown" sentinel, and when the status object is
    missing or malformed — a display helper must never raise.
    """
    status = getattr(session, "status", None)
    if status is None:
        return False
    try:
        tokens = int(getattr(status, "context_tokens", 0) or 0)
        usage = float(getattr(status, "context_usage", 0.0) or 0.0)
    except (TypeError, ValueError):
        return False
    return tokens > 0 and usage >= 0.0


#: Block types the assistant renders inline as prose/reasoning.  A banner never
#: *opens* one of them (see :func:`print_transition_usage`); it only closes a run
#: of them, i.e. it lands where the assistant output gives way to tool execution.
_INLINE_BLOCK_TYPES = frozenset({MessageType.Text, MessageType.Thinking})


def print_transition_usage(session: Session | None, message_type: MessageType | None) -> None:
    """Render the ``Context usage`` banner once a display block is *done*.

    A block switch is text → thinking → tool-calling (and back); the banner is a
    block-switch marker, independent of *how* the block itself is rendered, so it
    must appear even when reasoning is collapsed (``show_thinking_stream = false``).

    The banner is printed only when the switch leaves the assistant's own output
    — never when the new block is inline prose (text) or reasoning.  Opening a
    block with a banner duplicated the very same measurement, once for every
    boundary of a thinking → text → tool-calling step::

        ===== Context usage: 14.2% ... =====   # thinking → text
        Now the commit gate (plan freeze, ...)
        ===== Context usage: 14.2% ... =====   # text → tool-calling

    Entering a reasoning block was silenced first (the banner used to sit both
    before and after ``thinking...``); entering *text* is silenced for exactly
    the same reason, so the single banner of that step lands **after** the text,
    right before the tool call — which is also where usage is interesting, since
    tool output is what grows the context.  Recording the block type on every
    switch (including the silenced ones) is what keeps the following switch
    banner-carrying.

    The banner is also skipped while the context usage is still unknown (see
    :func:`context_usage_known`): the first switch of a session used to print a
    meaningless ``0.0% (0 tokens)`` before the first LLM step reported its usage.
    The block type is recorded regardless, so every later switch prints its
    banner normally.

    Public because the collapsed ``thinking...`` indicator in
    :mod:`kimix.utils.prompting` renders ``ThinkPart`` messages itself — bypassing
    :func:`print_agent_json` — and must still record the reasoning block, which
    in turn is what makes the following thinking → tool switch show.
    """
    if session is None or message_type is None:
        return
    previous_type = getattr(session, _PRINT_AGENT_JSON_MESSAGE_TYPE_ATTR, None)
    if (
        previous_type is not None
        and previous_type != message_type
        # Never open an inline block (reasoning or text) with a banner: print it
        # only once that block is done, i.e. when the switch targets a tool
        # block.  Both display types are skipped so a thinking → text → tool
        # step shows one banner, after the text, not one per boundary.
        and message_type not in _INLINE_BLOCK_TYPES
        and context_usage_known(session)
    ):
        split_str = '=' * 20
        usage = percentage_and_token(session)
        left = f"{split_str} Context usage: {usage} "
        target_width = 80
        right_split = '=' * max(target_width - len(left), 1)
        _stream.colorful_print_word(
            f"{left}{right_split}\n",
            fg=GRAY,
            require_new_line=True,
            flush=True,
        )
    setattr(session, _PRINT_AGENT_JSON_MESSAGE_TYPE_ATTR, message_type)


# Backwards-compatible private alias: the name predates the public helper.
_print_transition_usage = print_transition_usage


def thinking_stream_enabled(session: Any, override: bool | None = None) -> bool:
    """Whether reasoning may be printed as the ``[Think]`` block for *session*.

    ``show_thinking_stream`` is the single reasoning-display switch, so when it
    is off the raw block — text *and* its ``[Think]`` banner — must never reach
    the terminal: the collapsed ``thinking...`` indicator
    (:class:`kimix.utils.prompting._ThinkingIndicator`) is the only reasoning
    display in that mode.  The banner used to leak through the
    ``print_agent_json`` path for *encrypted* reasoning parts
    (``think=""``, ``encrypted=...``: Anthropic thinking signatures, OpenAI
    ``encrypted_content``), which the indicator deliberately passes through
    instead of absorbing — the terminal then showed a bare ``[Think]`` line
    with no reasoning behind it while streaming was disabled.

    ``override`` is the prompt API's argument: when it is a bool it wins over
    every session-derived value, which is how a caller that drives *another*
    agent's session (``subagent``, plan mode) makes the child follow the
    reasoning display of the session that spawned it.

    Resolution lives in :func:`kimix.utils.prompting._resolve_show_thinking_stream`
    (override → live ``Config`` → ``custom_config`` → schema default) so this
    gate and the indicator can never answer differently.  Imported lazily
    because :mod:`kimix.utils.prompting` imports this module.
    """
    if isinstance(override, bool):
        return override
    try:
        from kimix.utils.prompting import _resolve_show_thinking_stream
    except Exception:  # pragma: no cover - degraded install: keep old behaviour
        _reasoning_debug_log("show_thinking_stream unresolved; streaming reasoning")
        return True
    return _resolve_show_thinking_stream(session)


def _format_display_blocks(display: list[Any]) -> str | None:
    """Format display blocks into a colored terminal string.

    Returns a string ending with ``\n`` so that ``PrintStream.print_word``
    correctly tracks ``_last_char_was_newline`` after the output.
    """
    if not display:
        return None
    parts: list[str] = []
    for block in display:
        if isinstance(block, BriefDisplayBlock):
            if block.text:
                parts.append(colorful_text(block.text, fg=Color.BRIGHT_BLACK))
        elif isinstance(block, DiffDisplayBlock):
            parts.append(colorful_text(
                f"Diff: {block.path}", fg=Color.BRIGHT_YELLOW))
            for line in block.old_text.splitlines():
                parts.append(colorful_text(f"- {line}", fg=Color.BRIGHT_RED))
            for line in block.new_text.splitlines():
                parts.append(colorful_text(f"+ {line}", fg=Color.BRIGHT_GREEN))
        elif isinstance(block, TodoDisplayBlock):
            for item in block.items:
                status = item.status.replace("_", " ").lower()
                if status == "done":
                    parts.append(colorful_text(
                        f"- ~~{item.title}~~", fg=Color.BRIGHT_BLACK))
                elif status == "in progress":
                    parts.append(colorful_text(
                        f"- {item.title} \u2190", fg=Color.BRIGHT_YELLOW))
                else:
                    parts.append(colorful_text(
                        f"- {item.title}", fg=GRAY_LIGHT))
        elif isinstance(block, ShellDisplayBlock):
            # Command output is shown via the success/failure message
            pass
        elif isinstance(block, BackgroundTaskDisplayBlock):
            parts.append(
                colorful_text(
                    f"[{block.status}] {block.task_id}: {block.description}", fg=Color.BRIGHT_BLACK)
            )
        elif isinstance(block, UnknownDisplayBlock):
            parts.append(colorful_text(str(block.data), fg=Color.BRIGHT_BLACK))
        elif isinstance(block, DisplayBlock):
            data = block.model_dump()
            if data:
                parts.append(colorful_text(str(data), fg=GRAY_LIGHT))
    if not parts:
        return None
    return "\n".join(parts) + "\n"


def _format_tool_result(result: ToolResult) -> str:
    """Format a ToolResult for the output function."""
    rv = result.return_value
    return rv.message or ""


_LAST_TOOL_CALL_KEY = "_kimix_last_tool_call"
_TOOL_CALL_STREAM_KEY = "_kimix_tool_call_stream"
_TOOL_CALL_STREAMS_KEY = "_kimix_tool_call_streams"

# Capacity of the tool-call record history (LRU, per session).
#
# Parallel tool calls keep one printing record *each* — the record a
# ``ToolCallPart`` fragment belongs to is found by tool-call id / arrival
# order (see :class:`_ToolCallStreams`) — and recently finished records stay
# reachable so a late fragment of a just-finished call still lands on its own
# line.  The history is bounded: an unbounded ``id -> record`` map would keep
# every tool call of the whole session alive forever.
_TOOL_CALL_RECORD_HISTORY = 8

# Minimum payload size before a cumulative ``ToolCallingPart`` snapshot is
# emitted to ``output_function``; afterwards the emission threshold doubles
# each time. Consumers replace (not append) the previous snapshot, so
# coalescing intermediate snapshots is invisible while avoiding O(N^2)
# bytes for long streamed tool arguments.
_TOOL_CALL_PART_MIN_EMIT_BYTES = 4096


_ORPHAN_TOOL_CALL_STREAMS: "_ToolCallStreams | None" = None


def _tool_call_streams(
    session: Session, *, create: bool = False
) -> "_ToolCallStreams | None":
    """Return the session's tool-call printing registry (optionally create it).

    The registry lives in ``session._tmp_data`` so it is cleared together with
    the rest of a session's scratch state.  A session object without that dict
    (a lightweight double in tests, a custom ``Session`` implementation) falls
    back to one bounded module-level registry: printing must keep working
    without inventing per-session storage the session does not have.
    """
    global _ORPHAN_TOOL_CALL_STREAMS
    tmp_data = getattr(session, "_tmp_data", None)
    if tmp_data is None:
        if _ORPHAN_TOOL_CALL_STREAMS is None and create:
            _ORPHAN_TOOL_CALL_STREAMS = _ToolCallStreams(session)
        return _ORPHAN_TOOL_CALL_STREAMS
    streams = tmp_data.get(_TOOL_CALL_STREAMS_KEY)
    if streams is None and create:
        streams = _ToolCallStreams(session)
        tmp_data[_TOOL_CALL_STREAMS_KEY] = streams
    return streams


def _flush_tool_call_part_output(
    session: Session,
    output_function: Callable[[str, MessageType], Any] | None,
) -> None:
    """Emit pending coalesced ``ToolCallingPart`` snapshots.

    Called when a tool call finishes (a non-``ToolCallPart`` wire message
    arrives) or is superseded by a new ``ToolCall``, guaranteeing the final
    full snapshot of every in-flight call is delivered exactly once.  The
    coalescing state lives on each call's record, so parallel calls no longer
    overwrite each other's snapshot.
    """
    if output_function is None:
        return
    streams = _tool_call_streams(session)
    if streams is None:
        return
    for record in streams.pending_snapshots():
        payload = f"{record.raw_name} {record.tool_call.function.arguments or ''}"
        output_function(payload, MessageType.ToolCallingPart)
        record.emitted_len = len(payload)
        record.pending_snapshot = False


# Mapping from argument-key aliases to the canonical key used for
# streaming decisions, color lookup, and display.
#
# This must stay in parity with the execution-side key repair in
# ``kosong.tooling`` (the pydantic ``Field(alias=...)`` declarations plus
# the ``FIELD_ALIASES_*`` tables applied by ``_repair_dict_for_model``):
# the toolset repairs hallucinated keys at execution time, but the wire
# messages shown here still carry the *raw* keys the model sent.  Keys
# that kosong repairs but this map misses would silently lose the live
# decoded streaming display (they fall back to a truncated 60-char
# compact line).  Only alias targets relevant to the streaming display
# are listed — kosong's tables contain conflicting entries for other
# tools (e.g. ``text -> title``, ``path -> directory``) that must NOT be
# applied here.
_ARG_KEY_ALIASES: dict[str, str] = {
    # pydantic Field(alias=...) declarations.
    "old_string": "old",
    "new_string": "new",
    "text": "content",
      "source_code": "code",
      "task": "prompt",
    "file_path": "path",
    "cmd": "command",
    "session": "session_id",
    "edits": "edit",
    "items": "todos",
    "block": "wait",
    "token_kill": "deduplicate_output",
    # kosong FIELD_ALIASES_FILE parity (common LLM key substitutions,
    # frequent with kimi/anthropic providers — e.g. Claude's native editor
    # uses ``old_str`` / ``new_str``).
    "old_str": "old",
    "new_str": "new",
    "old_content": "old",
    "new_content": "new",
    "original": "old",
    "replace_with": "new",
    "data": "content",
    "body": "content",
    "file": "path",
    "filepath": "path",
    "filename": "path",
    "file_name": "path",
    "changes": "edit",
    "modifications": "edit",
    # Grep CLI-style flag aliases (parity with Grep.field_aliases).
    "-A": "after_context",
    "-B": "before_context",
    "-C": "context",
    "-n": "line_number",
    "-i": "ignore_case",
}


def _canonical_key(key: str) -> str:
    """Return the canonical form of *key*, resolving known LLM aliases.

    Case-insensitive fallback mirrors the case-insensitive fuzzy key
    matching applied by kosong at execution time."""
    canonical = _ARG_KEY_ALIASES.get(key)
    if canonical is not None:
        return canonical
    return _ARG_KEY_ALIASES.get(key.lower(), key)


# Pre-normalized redirect map for tool-name resolution, mirroring
# ``kosong.tooling._TOOL_NAME_REDIRECTS_NORMALIZED`` (built here from the
# public table to avoid relying on a private name).
_TOOL_NAME_REDIRECTS_NORM: dict[str, str] = {
    normalize_tool_name(k): v for k, v in TOOL_NAME_REDIRECTS.items() if k != v
}


def _session_tool_names(session: Session) -> tuple[str, ...]:
    """Names of the tools registered in the session's live toolset.

    Uses ``all_registered_tools()`` rather than ``tools`` so second-class
    (withheld) tools are still canonicalized in the display: they are callable
    but no longer part of the inline tool list.
    Returns an empty tuple when the toolset is not reachable (tests,
    custom session implementations); name resolution then falls back to
    the redirect table only.
    """
    try:
        toolset = session._cli.soul.agent.toolset  # type: ignore[attr-defined]
        registered = getattr(toolset, "all_registered_tools", None)
        tools = registered() if callable(registered) else toolset.tools
        return tuple(tool.name for tool in tools)
    except AttributeError:
        return ()


def _resolve_display_tool_name(name: str, session: Session) -> str:
    """Resolve a (possibly hallucinated) tool name for the header display.

    Every tool is streamable — there is no whitelist.  This only picks the
    *canonical name* shown in the ``⚡ Name`` header, mirroring the
    execution-side resolution in ``kosong.tooling`` (``resolve_tool_name``
    + ``TOOL_NAME_REDIRECTS``, applied by ``KimiToolset.handle``): a model
    that sends ``write_file`` or ``AppendFile`` has its call auto-corrected
    to ``write`` at execution time, but the wire message shown here
    still carries the raw name.

    Future-compatible: the candidate names come from the session's live
    toolset, so newly registered tools resolve with no code change here.
    Falls back to the raw wire name when nothing matches.
    """
    candidates = _session_tool_names(session)
    if not candidates:
        return _TOOL_NAME_REDIRECTS_NORM.get(normalize_tool_name(name), name)
    resolution = resolve_tool_name(
        name, candidates, redirects=_TOOL_NAME_REDIRECTS_NORM
    )
    return resolution.name if resolution.name is not None else name

# Tool-call argument keys whose (potentially very long) string values are
# printed decoded, token by token, as they stream in from the LLM.
# Aliases (e.g. old_string, new_string, text, source_code, task) are
# canonicalized via _canonical_key() before lookup.
_STREAM_ARG_KEYS = frozenset({
    "content",       # WriteFile / write_plan
    "code",          # Python
    "prompt",        # Agent
    "old", "new",    # EditFile / edit_plan edit items
    "question", "context", "instruction",
    "command",       # Run / Powershell / Bash
})

# Streamed argument keys (a subset of :data:`_STREAM_ARG_KEYS`) whose values
# are printed *inline* after the tool header (space separator, no "key:\n"
# label).  Used so that ``⚡ Powershell Get-Date`` stays on one line instead
# of breaking the command onto a new ``command:\n`` line.
#
# Keys are canonical (resolved via _canonical_key()), so the "cmd" alias
# is automatically covered — no need to list it separately.
#
# All other (short) argument values are printed inline as `` key:value``
# on the header line — see ``_ToolCallStreamPrinter._emit_compact``.
_INLINE_ARG_KEYS = frozenset({
    "command",       # Run / Powershell / Bash (alias "cmd" also covered)
})

# Foreground color for the "⚡ ToolName" header printed when a tool call
# starts. All tool names use the same BRIGHT_MAGENTA color.
_TOOL_HEADER_COLOR: Color = Color.BRIGHT_MAGENTA


def _tool_header_color(name: str) -> Color:
    """Return the foreground color for the tool-call header '⚡ Name'.

    All tool names use BRIGHT_MAGENTA; the result colors (success green,
    failure red) are handled separately when the tool result is printed.
    """
    del name  # unused: every tool header uses the same color
    return _TOOL_HEADER_COLOR


# Maximum length of a single argument value in the compact one-line
# summary produced by :func:`format_tool_args` (and in the inline
# `` key:value`` segments printed by the stream printer).
_COMPACT_VALUE_MAX_LEN = 60


def format_tool_args(args: str | None) -> str | None:
    """Format raw tool-call arguments JSON as a compact one-line summary.

    Fully generic — every argument renders as ``key:value`` separated by
    spaces, so new tools need no per-tool display code.  Keys are
    canonicalized via :func:`_canonical_key` (alias spellings such as
    ``cmd`` or ``file_path`` display under their canonical name); values
    longer than :data:`_COMPACT_VALUE_MAX_LEN` characters are truncated.

    Returns ``None`` when *args* is ``None`` or not valid JSON, ``""`` for
    empty arguments.
    """
    if args is None:
        return None
    if args == "":
        return ""
    try:
        parsed = orjson.loads(args)
    except (orjson.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return orjson.dumps(parsed).decode("utf-8")
    parts: list[str] = []
    for key, value in parsed.items():
        text = str(value)
        if len(text) > _COMPACT_VALUE_MAX_LEN:
            text = text[:_COMPACT_VALUE_MAX_LEN] + "..."
        parts.append(f"{_canonical_key(key)}:{text}")
    return " ".join(parts)


class _ToolCallStreamPrinter:
    """Incrementally lexes streamed tool-call arguments JSON and prints
    decoded argument values live (token by token) as fragments arrive.

    Lifecycle: created when a ``ToolCall`` arrives; :meth:`feed` is called per
    ``ToolCallPart`` fragment; :meth:`finish` is called when the arguments JSON
    parses completely, when a non-``ToolCallPart`` wire message arrives (safety
    net for truncated or malformed JSON), or when the tool result is printed.

    Each argument is printed beneath the ``⚡ Name`` header. String values
    for keys in :data:`_STREAM_ARG_KEYS` are printed decoded, fragment by
    fragment, each in a per-key color from :attr:`_STREAM_KEY_COLORS`
    (fallback ``GRAY_LIGHT``); keys in :data:`_INLINE_ARG_KEYS` follow the
    header inline (space separator, no label) while the rest get a
    ``key:\n`` label on their own line. Other short scalar values are
    buffered and printed on completion — inline as `` key: value`` for
    keys in :data:`_INLINE_ARG_KEYS`, otherwise as compact ``key:\nvalue``
    lines.

    Output goes through *sink* when one is given — the call's
    :class:`_ToolCallRecord`, which owns the terminal line and keeps parallel
    calls from writing into each other's arguments line.  Without a sink the
    printer writes straight to the terminal, so it stays usable standalone.
    """

    # Lexer states.
    _EXPECT_KEY = 0
    _IN_KEY = 1
    _EXPECT_COLON = 2
    _EXPECT_VALUE = 3
    _IN_STRING = 4
    _IN_BARE = 5
    _AFTER_VALUE = 6
    _DONE = 7

    _SIMPLE_ESCAPES = {
        "n": "\n", "t": "\t", "r": "\r", '"': '"',
        "\\": "\\", "/": "/", "b": "\b", "f": "\f",
    }

    # Flush streamed output to the terminal at least every this many bytes.
    # Keeps long values visibly "live" without paying one terminal flush
    # (a syscall on real consoles/pipes) per LLM fragment.
    _FLUSH_INTERVAL_BYTES = 256
    _BARE_LITERALS = {"true": "True", "false": "False", "null": "None"}

    # Key -> foreground color for streamed argument values printed live by
    # _flush_emit. Keys not listed here fall back to GRAY_LIGHT.
    _STREAM_KEY_COLORS: dict[str, Color | Color256] = {
        "old": Color.BRIGHT_RED,
        "new": Color.BRIGHT_GREEN,
        "code": Color.BRIGHT_BLUE,
        "prompt": Color.BRIGHT_YELLOW,
        "question": Color.BRIGHT_YELLOW,
        "instruction": Color.BRIGHT_YELLOW,
        "content": Color.BRIGHT_BLACK,
        "context": GRAY,
        "source_code": Color.BRIGHT_CYAN,
        "text": GRAY_LIGHT,
        "task": Color.BRIGHT_YELLOW,
        "command": Color.BRIGHT_BLUE,
    }

    def __init__(self, tool_name: str, session: Session, sink: Any = None) -> None:
        self._tool_name = tool_name
        self._session = session
        # ``None`` = write straight to the terminal (standalone use).
        self._sink = sink
        self._state = self._EXPECT_VALUE
        self._stack: list[str] = []
        self._current_key = ""
        self._key_chars: list[str] = []
        self._value_chars: list[str] = []
        self._emit_chars: list[str] = []
        self._escape_buf = ""
        self._in_escape = False
        self._pending_high_surrogate: int | None = None
        self._string_streamed = False
        self._stream_color: Color | Color256 = GRAY_LIGHT  # resolved per-key in _begin_string_value
        self._json_parts: list[str] = []
        self._finished = False
        self._broken = False
        self._bytes_since_flush = 0

    @staticmethod
    def _stream_color_for_key(key: str) -> Color | Color256:
        """Return the foreground color for a streamed argument key."""
        return _ToolCallStreamPrinter._STREAM_KEY_COLORS.get(key, GRAY_LIGHT)

    # ----------------------------------------------------------- output sink

    def _write(self, text: str, fg: Any = None, flush: bool = False) -> None:
        """Emit one fragment of this call's output.

        Attached to a session, the fragment is routed through the call's
        :class:`_ToolCallRecord`, which owns the terminal line and buffers the
        fragment while *another* parallel call is still streaming on it.
        Standalone printers write straight to the shared stream.
        """
        sink = self._sink
        if sink is None:
            _stream.colorful_print_word(
                text, fg=fg, require_new_line=False, flush=flush)
        else:
            sink.write(text, fg=fg, flush=flush)

    def _end_line(self) -> None:
        """Terminate the line this call has been printing on."""
        sink = self._sink
        if sink is None:
            _stream.print_word("", True, flush=True)
        else:
            sink.close_line()

    # ------------------------------------------------------------------ API

    def feed(self, fragment: str) -> None:
        """Feed one raw JSON fragment; prints decoded output as it goes."""
        if self._finished:
            return
        if fragment:
            self._json_parts.append(fragment)
            if self._broken:
                self._write(fragment, fg=GRAY_LIGHT, flush=True)
            else:
                try:
                    self._lex(fragment)
                    self._flush_emit()
                except Exception:
                    # Defensive fallback: never let a lexer error break output.
                    self._broken = True
                    self._write(fragment, fg=GRAY_LIGHT, flush=True)
        self._check_complete()

    def finish(self) -> None:
        """Flush pending buffers, terminate the line and detach from the session."""
        if self._finished:
            return
        self._finished = True
        try:
            if self._in_escape and self._escape_buf:
                # Incomplete escape at end of input: emit verbatim.
                self._append_value_char(self._escape_buf)
                self._in_escape = False
                self._escape_buf = ""
            if self._pending_high_surrogate is not None:
                self._append_value_char("\ufffd")
                self._pending_high_surrogate = None
            if self._state == self._IN_STRING:
                if self._string_streamed:
                    self._flush_emit(flush=True)
                elif self._value_chars:
                    self._emit_compact("".join(self._value_chars) + "...")
            elif self._state == self._IN_BARE and self._value_chars:
                self._end_bare_value()
            else:
                self._flush_emit(flush=True)
        except Exception:
            pass
        self._end_line()
        _stream._state = StreamPrintState.Other
        # Release accumulated fragments promptly; they are no longer needed.
        self._json_parts.clear()
        if self._session._tmp_data.get(_TOOL_CALL_STREAM_KEY) is self:
            self._session._tmp_data.pop(_TOOL_CALL_STREAM_KEY, None)

    # ------------------------------------------------------------- internal

    def _check_complete(self) -> None:
        if not self._json_parts:
            return
        # Structural gate: only run the full JSON validation when the document
        # may actually be complete. Re-joining and re-parsing every accumulated
        # fragment on each feed() is O(N^2) in the number of fragments.
        if self._broken:
            # Lexer unavailable (defensive fallback): a complete JSON document
            # can only end right after a container close or a closing quote.
            tail = self._json_parts[-1].rstrip()
            if not tail or tail[-1] not in '}]"':
                return
        elif self._state != self._DONE:
            # The incremental lexer tracks container balance. The document can
            # only be complete once the outermost container has closed (_DONE),
            # or when a top-level string/bare value has just ended (empty stack).
            if self._stack or self._state not in (self._AFTER_VALUE, self._IN_BARE):
                return
        try:
            orjson.loads("".join(self._json_parts))
        except (orjson.JSONDecodeError, TypeError, ValueError):
            return
        self.finish()

    # Terminates a bare (unquoted) JSON value: comma, container close, or
    # JSON insignificant whitespace. Mirrors the set handled in _feed_char.
    _BARE_VALUE_TERMINATOR = re.compile(r"[,}\] \t\r\n]")

    def _lex(self, fragment: str) -> None:
        """Lex one raw JSON fragment.

        Fast paths consume "boring" spans in bulk via C-level ``str.find`` /
        regex search — string content without quotes or escapes, bare
        literals, and insignificant whitespace. Only boundary characters go
        through the per-char state machine, which keeps the emitted output
        byte-for-byte identical while cutting the per-char dispatch cost.
        """
        i = 0
        n = len(fragment)
        while i < n:
            if self._in_escape:
                self._feed_escape_char(fragment[i])
                i += 1
                continue
            state = self._state
            if state == self._DONE:
                # Characters after a complete document are ignored.
                return
            if state == self._IN_STRING or state == self._IN_KEY:
                # Bulk-consume up to the next quote or escape introducer.
                q = fragment.find('"', i)
                b = fragment.find('\\', i)
                if q == -1:
                    j = b if b != -1 else n
                elif b == -1:
                    j = q
                else:
                    j = q if q < b else b
                if j > i:
                    self._append_value_char(fragment[i:j])
                    i = j
                    continue
            elif state == self._IN_BARE:
                m = self._BARE_VALUE_TERMINATOR.search(fragment, i)
                j = m.start() if m is not None else n
                if j > i:
                    self._value_chars.append(fragment[i:j])
                    i = j
                    continue
            elif fragment[i] in ' \t\r\n':
                # Insignificant whitespace outside strings / bare values is
                # ignored by every remaining state; skip without dispatch.
                i += 1
                continue
            self._feed_char(fragment[i])
            i += 1

    def _feed_char(self, ch: str) -> None:
        if self._in_escape:
            self._feed_escape_char(ch)
            return
        state = self._state
        if state == self._DONE:
            return
        if state == self._EXPECT_KEY:
            if ch == '"':
                self._key_chars = []
                self._state = self._IN_KEY
            elif ch == '}':
                self._close_container()
        elif state == self._IN_KEY:
            if ch == '\\':
                self._in_escape = True
                self._escape_buf = "\\"
            elif ch == '"':
                self._current_key = "".join(self._key_chars)
                self._state = self._EXPECT_COLON
            else:
                self._key_chars.append(ch)
        elif state == self._EXPECT_COLON:
            if ch == ':':
                self._state = self._EXPECT_VALUE
        elif state == self._EXPECT_VALUE:
            if ch == '"':
                self._begin_string_value()
            elif ch == '{':
                self._stack.append('{')
                self._state = self._EXPECT_KEY
            elif ch == '[':
                self._stack.append('[')
            elif ch == ']' or ch == '}':
                self._close_container()
            elif ch not in ' \t\r\n':
                self._value_chars = [ch]
                self._state = self._IN_BARE
        elif state == self._IN_STRING:
            if ch == '\\':
                self._in_escape = True
                self._escape_buf = "\\"
            elif ch == '"':
                self._end_string_value()
            else:
                self._append_value_char(ch)
        elif state == self._IN_BARE:
            if ch == ',':
                self._end_bare_value()
                self._after_comma()
            elif ch == '}' or ch == ']':
                self._end_bare_value()
                self._close_container()
            elif ch in ' \t\r\n':
                self._end_bare_value()
            else:
                self._value_chars.append(ch)
        elif state == self._AFTER_VALUE:
            if ch == ',':
                self._after_comma()
            elif ch == '}' or ch == ']':
                self._close_container()

    def _feed_escape_char(self, ch: str) -> None:
        self._escape_buf += ch
        buf = self._escape_buf
        if len(buf) == 2 and buf[1] != 'u':
            decoded = self._SIMPLE_ESCAPES.get(ch)
            self._reset_escape()
            if decoded is None:
                # Unknown two-char escape (e.g. a single-backslash Windows
                # path ``C:\dev\src`` or a regex ``\d`` emitted without
                # JSON escaping): keep the backslash verbatim — decoding
                # to the bare character would silently corrupt the
                # displayed code.
                decoded = f"\\{ch}"
            self._append_value_char(decoded)
        elif buf.startswith("\\u") and len(buf) == 6:
            self._reset_escape()
            try:
                cp = int(buf[2:], 16)
            except ValueError:
                self._append_value_char(buf)
                return
            self._handle_code_point(cp)
        elif len(buf) > 6 or (len(buf) > 2 and not buf.startswith("\\u")):
            # Should not happen; emit verbatim and recover.
            self._reset_escape()
            self._append_value_char(buf)
        else:
            # Incomplete ``\u`` escape.  A ``\u`` is only well-formed when
            # exactly 4 hex digits follow (possibly split across streamed
            # fragments).  A non-hex digit arriving before completion means
            # this ``\u`` was never a unicode escape — LLMs emit raw ``\u``
            # when writing Python raw strings like ``r"\u"`` or paths such
            # as ``C:\users\...``.  Emit the buffered escape verbatim,
            # reset, and reprocess the current character normally —
            # otherwise a following closing quote would be swallowed and
            # the rest of the JSON document would leak into the streamed
            # value.
            if len(buf) > 2 and ch not in "0123456789abcdefABCDEF":
                self._reset_escape()
                # Emit everything buffered so far *except* the offending
                # character (it is not part of the escape), then reprocess
                # the character normally — a closing quote still terminates
                # the string, a plain char is appended exactly once.
                self._append_value_char(buf[:-1])
                self._feed_char(ch)

    def _reset_escape(self) -> None:
        self._in_escape = False
        self._escape_buf = ""

    def _handle_code_point(self, cp: int) -> None:
        hi = self._pending_high_surrogate
        if hi is not None:
            self._pending_high_surrogate = None
            if 0xDC00 <= cp <= 0xDFFF:
                self._append_value_char(
                    chr(0x10000 + ((hi - 0xD800) << 10) + (cp - 0xDC00)))
                return
            self._append_value_char("\ufffd")
        if 0xD800 <= cp <= 0xDBFF:
            self._pending_high_surrogate = cp
        elif 0xDC00 <= cp <= 0xDFFF:
            self._append_value_char("\ufffd")
        else:
            self._append_value_char(chr(cp))

    def _append_value_char(self, s: str) -> None:
        if self._state == self._IN_KEY:
            self._key_chars.append(s)
        elif self._string_streamed:
            self._emit_chars.append(s)
        else:
            self._value_chars.append(s)

    def _begin_string_value(self) -> None:
        self._current_key = _canonical_key(self._current_key)
        self._string_streamed = self._current_key in _STREAM_ARG_KEYS
        self._value_chars = []
        self._state = self._IN_STRING
        if self._string_streamed:
            self._stream_color = self._stream_color_for_key(self._current_key)
            if self._current_key in _INLINE_ARG_KEYS:
                # Inline: print a space, no label — value follows on same line.
                self._write(" ", fg=GRAY, flush=True)
            else:
                self._write(
                    f"{self._separator()}{self._current_key}:\n",
                    fg=GRAY, flush=True)

    def _end_string_value(self) -> None:
        if self._string_streamed:
            if self._pending_high_surrogate is not None:
                self._emit_chars.append("\ufffd")
                self._pending_high_surrogate = None
            self._flush_emit(flush=True)
        else:
            self._emit_compact("".join(self._value_chars))
        self._value_chars = []
        self._state = self._AFTER_VALUE

    def _end_bare_value(self) -> None:
        text = "".join(self._value_chars)
        self._value_chars = []
        self._emit_compact(self._BARE_LITERALS.get(text, text))
        self._state = self._AFTER_VALUE

    def _emit_compact(self, text: str) -> None:
        """Print a short (non-streamed) argument value.

        Short arguments never get their own line: they stay inline on the
        header line as `` key:value`` segments, e.g.::

            ⚡ edit path:C:/dev/x.py line_offset:1125 max_char:15000

        Only values whose keys are in :data:`_STREAM_ARG_KEYS` are printed
        on a new line (decoded, token by token) — see
        :meth:`_begin_string_value`.
        """
        if len(text) > _COMPACT_VALUE_MAX_LEN:
            text = text[:_COMPACT_VALUE_MAX_LEN] + "..."
        canonical_key = _canonical_key(self._current_key) if self._current_key else ""
        segment = f" {canonical_key}:{text}" if canonical_key \
            else f" {text}"
        self._write(segment, fg=Color.BRIGHT_MAGENTA, flush=True)

    def _separator(self) -> str:
        # Each tool argument starts on its own line beneath the tool header.
        return "\n"

    def _flush_emit(self, flush: bool = False) -> None:
        """Print buffered decoded output.

        ``flush=True`` forces a terminal flush (value boundaries, finish);
        otherwise a flush happens only once every
        :data:`_FLUSH_INTERVAL_BYTES` streamed bytes. Printed bytes are
        identical either way — only the flush cadence changes.
        """
        if not self._emit_chars:
            return
        chunk = "".join(self._emit_chars)
        self._emit_chars = []
        self._bytes_since_flush += len(chunk)
        if flush or self._bytes_since_flush >= self._FLUSH_INTERVAL_BYTES:
            self._bytes_since_flush = 0
            flush = True
        self._write(chunk, fg=self._stream_color, flush=flush)

    def _after_comma(self) -> None:
        if self._stack and self._stack[-1] == '{':
            self._state = self._EXPECT_KEY
        elif self._stack:
            self._state = self._EXPECT_VALUE

    def _close_container(self) -> None:
        if self._stack:
            self._stack.pop()
        self._state = self._AFTER_VALUE if self._stack else self._DONE


class _ToolCallRecord:
    """Printing state of one streamed tool call.

    One record per tool call: its ``⚡ Name`` header line, the incremental
    arguments printer writing onto that line, and the output buffered while
    *another* call's line is open.  A record is created when the ``ToolCall``
    header arrives, and stays in the session's :class:`_ToolCallStreams`
    history after it finishes so a late ``ToolCallPart`` still finds its call.
    """

    __slots__ = (
        "tool_call",
        "tool_call_id",
        "raw_name",
        "display_name",
        "seq",
        "printer",
        "ever_printed",
        "printer_finished",
        "deferred",
        "emitted_len",
        "pending_snapshot",
        "_streams",
    )

    def __init__(
        self,
        streams: "_ToolCallStreams",
        tool_call: ToolCall,
        display_name: str,
        seq: int,
    ) -> None:
        self._streams = streams
        self.tool_call = tool_call
        self.tool_call_id = tool_call.id
        self.raw_name = tool_call.function.name
        self.display_name = display_name
        self.seq = seq
        self.printer = _ToolCallStreamPrinter(
            display_name, streams.session, sink=self)
        self.ever_printed = False
        self.printer_finished = False
        # Output that arrived while another call owned the terminal line:
        # (text, foreground color, flush) in arrival order.
        self.deferred: list[tuple[str, Any, bool]] = []
        # ``output_function`` snapshot coalescing (per call, not per session).
        self.emitted_len = 0
        self.pending_snapshot = False

    # -- sink protocol used by _ToolCallStreamPrinter -------------------------
    def write(self, text: str, fg: Any = None, flush: bool = False) -> None:
        """Print one fragment on this call's line (or buffer it)."""
        self._streams.write(self, text, fg=fg, flush=flush)

    def close_line(self) -> None:
        """Terminate this call's line and let the next queued call print."""
        self._streams.close_line(self)

    def finish(self) -> None:
        """Flush the arguments printer (idempotent)."""
        self.printer.finish()


class _ToolCallStreams:
    """Per-session printing records for streamed tool calls — bounded LRU.

    **The problem this solves.**  Providers that stream tool calls header-first
    (Anthropic "tool_use", OpenAI *Responses* style ``ToolCall(arguments="")``
    + one ``ToolCallPart`` per call) emit *all* the headers of a parallel batch
    before any arguments::

        ToolCall(id=0, bash, "")        → ⚡ bash
        ToolCall(id=1, bash, "")        → ⚡ bash      (steals the line)
        ToolCallPart('{"command": "command0"}')
        ToolCallPart('{"command": "command1"}')

    A single printer slot ("the last tool call wins") printed the first call's
    arguments onto the second call's line — or dropped them entirely::

        ⚡ bash
        ⚡ bash command1

    **The fix.**  Every tool call keeps its own record, so a fragment can only
    ever reach its own call's line.  A terminal appends, so at most one record
    owns the open line: a record that cannot own it buffers its output (in
    arrival order) and is promoted — header plus buffered arguments together —
    as soon as the line is released::

        ⚡ bash command0
        ⚡ bash command1

    A record releases the line when its arguments JSON completes, and the
    oldest in-flight record is promoted next (FIFO by arrival).  A record whose
    line was already terminated repaints its header on a fresh line instead of
    gluing its output onto somebody else's line.

    Records live in an LRU bounded by :data:`_TOOL_CALL_RECORD_HISTORY`, so the
    per-session tool-call state cannot grow with every call of a long session
    while late fragments of a just-finished call still resolve.
    """

    def __init__(self, session: Session, limit: int = _TOOL_CALL_RECORD_HISTORY) -> None:
        self.session = session
        self._limit = max(1, limit)
        # id -> record, ordered least- to most-recently used (an OrderedDict so
        # eviction is O(1)); ``record.seq`` carries the arrival order used for
        # FIFO promotion, which LRU touches must not disturb.
        self._records: OrderedDict[str, _ToolCallRecord] = OrderedDict()
        # Tool-call id of the record that owns the currently open line.
        self._owner: str | None = None
        self._seq = 0

    # ------------------------------------------------------------- creation
    def open(self, tool_call: ToolCall, display_name: str) -> _ToolCallRecord:
        """Register a new tool call and paint its ``⚡ Name`` header when possible.

        The header is printed immediately when the terminal line is free (the
        long-standing behaviour: a tool call shows up as soon as it is
        announced).  While another parallel call still owns the line the header
        waits in the queue, which is exactly what keeps the two calls' argument
        lines separate.
        """
        with _PRINT_LOCK:
            # A reused tool-call id (replayed wire history) must not inherit
            # the previous call's line ownership.
            previous = self._records.pop(tool_call.id, None)
            if previous is not None and self._owner == tool_call.id:
                self._release_line()
            record = _ToolCallRecord(self, tool_call, display_name, self._seq)
            self._seq += 1
            self._records[tool_call.id] = record
            self._evict()
            if self._owner is None:
                self._activate(record)
            return record

    def get(self, tool_call_id: str) -> _ToolCallRecord | None:
        """Look a record up by tool-call id (marks it as recently used)."""
        with _PRINT_LOCK:
            record = self._records.get(tool_call_id)
            if record is not None:
                self._records.move_to_end(tool_call_id)
            return record

    def routing_target(self) -> _ToolCallRecord | None:
        """Record that receives the next id-less ``ToolCallPart`` fragment.

        Wire ``ToolCallPart`` carries no tool-call id, so a fragment goes to the
        oldest call whose arguments JSON is still incomplete — the same
        first-in-first-out assumption the execution-side merger makes, and the
        order providers emit parallel fragments in.  ``None`` means no call is
        streaming any more (truncated or already completed stream).

        Ambiguity is inherent: a fragment arriving while an earlier call has
        announced itself but printed no argument yet is indistinguishable from
        that earlier call's own first fragment.  FIFO is the only order the
        wire format justifies, and it is what keeps the common case — every
        parallel call delivers its arguments, in order — correct.
        """
        with _PRINT_LOCK:
            for record in self._by_arrival():
                if not record.printer_finished:
                    return record
            return None

    def records(self) -> list["_ToolCallRecord"]:
        """In-flight and recently finished records, in arrival order."""
        with _PRINT_LOCK:
            return self._by_arrival()

    def pending_snapshots(self) -> list["_ToolCallRecord"]:
        """Records with a coalesced ``ToolCallingPart`` snapshot to deliver."""
        with _PRINT_LOCK:
            return [r for r in self._by_arrival() if r.pending_snapshot]

    # -------------------------------------------------------------- writing
    def write(self, record: _ToolCallRecord, text: str, fg: Any = None, flush: bool = False) -> None:
        """Print *text* on *record*'s line, buffering it when the line is taken."""
        with _PRINT_LOCK:
            if self._owner != record.tool_call_id:
                if not self._claim_line(record):
                    record.deferred.append((text, fg, flush))
                    return
            elif not _stream.holds_terminal():
                # Another agent's thread took the shared terminal in between:
                # repaint this call's header instead of appending the fragment
                # to somebody else's output.
                self._owner = None
                if not self._claim_line(record):
                    record.deferred.append((text, fg, flush))
                    return
            _stream.colorful_print_word(
                text, fg=fg, require_new_line=False, flush=flush)

    def close_line(self, record: _ToolCallRecord) -> None:
        """Mark *record*'s arguments as finished and release the line."""
        with _PRINT_LOCK:
            record.printer_finished = True
            if self._owner != record.tool_call_id:
                # Its whole block is still queued; it is painted on promotion.
                return
            self._release_line()
            self._promote()

    def finish_all(self) -> None:
        """Finish every in-flight record and paint whatever is still queued.

        Called before output that is not a streamed tool call (tool result,
        assistant text, usage banner, ...): nothing may stay buffered, and no
        tool line may stay open, once other output starts.
        """
        with _PRINT_LOCK:
            for record in self._by_arrival():
                if not record.printer_finished:
                    # Closing a printer may promote the next record, which then
                    # paints its own header + buffered arguments in order.
                    record.finish()
            for record in self._by_arrival():
                if not self._needs_line(record):
                    continue
                if self._claim_line(record):
                    self._release_line()
            self._release_line()

    # ------------------------------------------------------------- internal
    def _by_arrival(self) -> list[_ToolCallRecord]:
        return sorted(self._records.values(), key=_record_seq)

    def _needs_line(self, record: _ToolCallRecord) -> bool:
        """Whether *record* still has output the terminal has not shown."""
        return bool(record.deferred) or not record.ever_printed

    def _claim_line(self, record: _ToolCallRecord) -> bool:
        """Give the open line to *record*; return False when it must stay queued."""
        owner_id = self._owner
        if owner_id is not None and owner_id != record.tool_call_id:
            owner = self._records.get(owner_id)
            if owner is not None and not owner.printer_finished:
                # Another call is still streaming its arguments: wait our turn
                # so its arguments stay on its own line.
                return False
            self._release_line()
        if self._owner is not None:
            return False
        self._activate(record)
        return True

    def _activate(self, record: _ToolCallRecord) -> None:
        """Paint *record*'s header on a fresh line and replay its buffered output."""
        name = record.display_name
        _stream.colorful_print_word(
            f"⚡ {name}",
            fg=_tool_header_color(name),
            require_new_line=True,
            flush=True,
        )
        record.ever_printed = True
        self._owner = record.tool_call_id
        deferred, record.deferred = record.deferred, []
        for text, fg, flush in deferred:
            _stream.colorful_print_word(
                text, fg=fg, require_new_line=False, flush=flush)

    def _release_line(self) -> None:
        """Terminate the open line (no-op when none is open)."""
        if self._owner is None:
            return
        self._owner = None
        _stream.print_word("", True, flush=True)

    def _promote(self) -> None:
        """Let the oldest call that still has output to show own the line."""
        if self._owner is not None:
            return
        for record in self._by_arrival():
            if not self._needs_line(record):
                continue
            if self._claim_line(record):
                return

    def _evict(self) -> None:
        """Drop least-recently-used records beyond the history bound.

        Only records that are completely painted (finished, own no line, and
        have nothing buffered) are dropped, so eviction can never swallow
        output; a burst of more than :attr:`_limit` parallel calls simply keeps
        its in-flight records alive.
        """
        while len(self._records) > self._limit:
            victim = next(
                (
                    tool_call_id
                    for tool_call_id, record in self._records.items()
                    if record.printer_finished
                    and not record.deferred
                    and tool_call_id != self._owner
                ),
                None,
            )
            if victim is None:
                return
            self._records.pop(victim, None)


def _record_seq(record: _ToolCallRecord) -> int:
    """Arrival order of a tool-call record (module-level for a fast sort key)."""
    return record.seq


def _finish_tool_call_stream(session: Session) -> None:
    """Finish every streamed tool-call line for the session.

    All in-flight calls are flushed in arrival order and their lines are
    terminated; the records themselves stay in the bounded history so a
    late fragment still resolves to its own call.
    """
    tmp_data = getattr(session, "_tmp_data", None)
    if not tmp_data:
        return
    streams = tmp_data.get(_TOOL_CALL_STREAMS_KEY)
    if streams is not None:
        streams.finish_all()
    tmp_data.pop(_TOOL_CALL_STREAM_KEY, None)
    tmp_data.pop(_LAST_TOOL_CALL_KEY, None)


def finish_streamed_line(
    session: Session,
    output_function: Callable[[str, MessageType], Any] | None = None,
    format_output: bool = False,
) -> None:
    """Close any line a live stream left open before other output is printed.

    Mirrors the pre-processing :func:`print_agent_json` does for every non
    tool-call message: render any buffered assistant text, finish *every*
    in-flight streamed tool call (parallel calls each own a line — see
    :class:`_ToolCallStreams`, and their buffered output is painted in arrival
    order), and deliver the pending coalesced ``ToolCallingPart`` snapshots.
    Exposed for callers that render a wire message themselves instead of going
    through ``print_agent_json`` — e.g. the collapsed ``thinking...`` indicator
    in :mod:`kimix.utils.prompting`, which must not append its text to a
    half-open ``⚡ tool`` line or jump ahead of text that is still buffered.
    """
    if format_output and _stream._state == StreamPrintState.Text:
        _flush_agent_json_text()
        _stream._state = StreamPrintState.Other
    _finish_tool_call_stream(session)
    _flush_tool_call_part_output(session, output_function)


def _handle_tool_call(
    wire_msg: ToolCall | ToolCallPart,
    output_function: Callable[[str, MessageType], Any] | None,
    session: Session,
    format_output: bool = False,
) -> None:
    streams = _tool_call_streams(session, create=True)
    if isinstance(wire_msg, ToolCall):
        # A new tool call is *not* a reason to close the previous one: with
        # parallel calls every header arrives before any argument, so closing
        # the earlier line here is exactly what used to swallow its
        # arguments.  The registry keeps one record per call and lets the
        # earlier call finish on its own line (see _ToolCallStreams).
        _flush_tool_call_part_output(session, output_function)
        session._tmp_data[_LAST_TOOL_CALL_KEY] = wire_msg
        name = wire_msg.function.name
        args = wire_msg.function.arguments
        # Every tool call streams — there is no whitelist and no legacy
        # compact path.  The header shows the resolved canonical name — the
        # name the toolset will actually execute after its own auto-correction
        # (the raw wire name may be a hallucination such as ``write_file`` or
        # ``AppendFile``).
        resolved_name = _resolve_display_tool_name(name, session)
        _stream._state = StreamPrintState.Other
        assert streams is not None  # created above (`create=True`)
        record = streams.open(wire_msg, resolved_name)
        # NOTE: empty initial arguments (``args == ""`` or ``None``) must NOT
        # skip the stream printer. Anthropic-protocol and OpenAI-Responses
        # providers emit the streamed call header as ``ToolCall(arguments="")``
        # and deliver the arguments via subsequent ``ToolCallPart`` fragments.
        session._tmp_data[_TOOL_CALL_STREAM_KEY] = record.printer
        if args:
            record.printer.feed(args)
        if output_function:
            output_function(
                f"{name} {args or ''}", MessageType.ToolCalling)
        return
    else:  # ToolCallPart
        # Route the fragment to *its own* call.  A wire ``ToolCallPart``
        # carries no call id, so the fragment belongs to the oldest call whose
        # arguments JSON is still open — with parallel calls that is the call
        # whose fragments are currently streaming, never a later call that has
        # already announced its (still empty) arguments.
        record = streams.routing_target() if streams is not None else None
        if record is not None:
            record.tool_call.merge_in_place(wire_msg)
            session._tmp_data[_TOOL_CALL_STREAM_KEY] = record.printer
            record.printer.feed(wire_msg.arguments_part or "")
            if output_function:
                # Coalesce cumulative snapshots: building and emitting the
                # full accumulated arguments for every fragment is O(N^2) in
                # the number of fragments. Consumers replace the previous
                # snapshot, so only emit at geometrically growing thresholds;
                # the final snapshot is flushed by
                # _flush_tool_call_part_output when the tool call ends.
                payload = (
                    f"{record.raw_name} {record.tool_call.function.arguments or ''}"
                )
                if len(payload) >= max(
                    _TOOL_CALL_PART_MIN_EMIT_BYTES, record.emitted_len * 2
                ):
                    output_function(payload, MessageType.ToolCallingPart)
                    record.emitted_len = len(payload)
                    record.pending_snapshot = False
                else:
                    record.pending_snapshot = True
        else:
            # No in-flight call to merge into (truncated or already completed
            # stream): keep the raw fragment flowing to programmatic
            # consumers instead of dropping it on the floor.
            if output_function:
                part = wire_msg.arguments_part or ""
                if part:
                    output_function(part, MessageType.ToolCallingPart)
            _stream.print_word('', True)
        _stream._state = StreamPrintState.Other


def _handle_tool_result(wire_msg: ToolResult, output_function: Callable[[str, MessageType], Any] | None, _session: Session, format_output: bool = False) -> None:
    rv = wire_msg.return_value
    display_text = _format_display_blocks(rv.display)
    _stream.print_word(display_text, require_new_line=True)
    result_text = _format_tool_result(wire_msg)

    prefix = ("✗ " if rv.is_error else "✓ ")
    # The result belongs to one specific call: look *that* record up instead of
    # touching whatever call happens to be latest, so a result arriving while a
    # parallel call is still streaming cannot corrupt the in-flight display.
    streams = _tool_call_streams(_session)
    record = streams.get(wire_msg.tool_call_id) if streams is not None else None
    name = record.raw_name if record is not None else None
    if name is None:
        # Fallback for a result whose call never streamed (replayed history,
        # evicted record): use the last announced call only when it *is* this
        # call — otherwise the name would be a different call's.
        last_tc: ToolCall | None = _session._tmp_data.get(_LAST_TOOL_CALL_KEY)
        if last_tc is not None and last_tc.id == wire_msg.tool_call_id:
            name = last_tc.function.name
            _session._tmp_data.pop(_LAST_TOOL_CALL_KEY, None)

    if name is not None:
        # Primary: show "✓ ToolName" (or "✗ ToolName")
        _stream.colorful_print_word(
            f"{prefix}{name}",
            fg=Color.BRIGHT_RED if rv.is_error else Color.BRIGHT_GREEN,
            require_new_line=True,
            flush=True,
        )
        # Supplementary: show message detail in dim text if non-trivial
        if result_text and result_text not in ("success", "failed", "[rtk] success", "[rtk] failed"):
            _stream.colorful_print_word(
                f"  {result_text}",
                fg=Color.BRIGHT_BLACK,
                require_new_line=True,
                flush=True,
            )
    elif result_text:
        # Fallback: no tool call available, show message directly
        _stream.colorful_print_word(
            f"{prefix}{result_text}",
            fg=Color.BRIGHT_RED if rv.is_error else Color.BRIGHT_GREEN,
            require_new_line=True,
            flush=True,
        )
    else:
        _stream.print_word('', True, flush=True)

    _stream._state = StreamPrintState.Other
    if output_function:
        formatted = f"[ToolResult] {_format_tool_result(wire_msg)}"
        if formatted:
            output_function(formatted, MessageType.ToolResult)


def _handle_approval_request(wire_msg: ApprovalRequest, _output_function: Callable[[str, MessageType], Any] | None, _session: Session, format_output: bool = False) -> None:
    wire_msg.resolve("approve")


def _handle_noop(_wire_msg: Any, _output_function: Callable[[str, MessageType], Any] | None, _session: Session, format_output: bool = False) -> None:
    pass


def _handle_compaction_begin(_wire_msg: Any, _output_function: Callable[[str, MessageType], Any] | None, _session: Session, format_output: bool = False) -> None:
    _stream.colorful_print_word(
        "Compacting...", require_new_line=True, fg=Color.BRIGHT_MAGENTA, flush=True)


def _handle_think_part(wire_msg: ThinkPart, output_function: Callable[[str, MessageType], Any] | None, _session: Session, format_output: bool = False) -> None:
    """Print one reasoning block (``[Think]`` banner, then the raw text).

    Only reached while the reasoning display is *on*: :func:`print_agent_json`
    suppresses every ``ThinkPart`` — banner and text — when the effective
    ``show_thinking_stream`` is off (see :func:`thinking_stream_enabled`), so
    this printer can never re-introduce the ``[Think]`` symbol in that mode.
    """
    think_content = wire_msg.think
    _reasoning_debug_log(
        f"print_agent_json received ThinkPart ({len(think_content)} chars, "
        f"encrypted={wire_msg.encrypted is not None}, quiet={_quiet}, "
        f"state={_stream._state.name})"
    )
    if not _quiet:
        if output_function:
            output_function(think_content, MessageType.Thinking)
        if _stream._state != StreamPrintState.Thinking:
            _stream.colorful_print_word(
                f"[Think] {think_content}", fg=Color.BRIGHT_CYAN, require_new_line=True, flush=True)
        else:
            _stream.colorful_print_word(
                f"{think_content}", fg=Color.BRIGHT_CYAN, require_new_line=False, flush=True)
        _stream._state = StreamPrintState.Thinking
    else:
        _reasoning_debug_log("ThinkPart NOT printed because _quiet is set")


def _handle_text_part(wire_msg: TextPart, output_function: Callable[[str, MessageType], Any] | None, _session: Session, format_output: bool = False) -> None:
    chunk = wire_msg.text
    if output_function:
        output_function(chunk, MessageType.Text)
    if format_output:
        buf = _text_buffer_tls.buf
        if buf is None:
            buf = _text_buffer_tls.buf = io.StringIO()
        buf.write(chunk)
    else:
        _stream.print_word(
            chunk, require_new_line=_stream._state != StreamPrintState.Text)
    _stream._state = StreamPrintState.Text



def _handle_other(_wire_msg: Any, _output_function: Callable[[str, MessageType], Any] | None, _session: Session, format_output: bool = False) -> None:
    _stream._state = StreamPrintState.Other


_PRINT_AGENT_JSON_DISPATCH: dict[type, Callable[[Any, Callable[[str, MessageType], Any] | None, Session, bool], None]] = {
    ToolCall: _handle_tool_call,
    ToolCallPart: _handle_tool_call,
    ToolResult: _handle_tool_result,
    ApprovalRequest: _handle_approval_request,
    StepBegin: _handle_noop,
    StepInterrupted: _handle_noop,
    # Reasoning-start signal is consumed by ``_ThinkingIndicator``; when the
    # indicator is off (raw ``[Think]`` streaming or quiet mode) it must not
    # fall through to ``_handle_other`` and reset the stream state.
    ReasoningBegin: _handle_noop,
    CompactionEnd: _handle_noop,
    CompactionBegin: _handle_compaction_begin,
    ThinkPart: _handle_think_part,
    TextPart: _handle_text_part,
}


def _flush_agent_json_text() -> None:
    """Flush any buffered text parts as formatted markdown.

    Only the *calling thread's* buffer is flushed — see :class:`_TextBufferTLS`.
    """
    buf = _text_buffer_tls.buf
    if buf is not None:
        text = buf.getvalue()
        buf.close()
        _text_buffer_tls.buf = None
        if text:
            from kimix.cli_impl.utils import render_markdown
            _stream.print_word(render_markdown(text), require_new_line=True, flush=True)


def print_agent_json_flush_text() -> None:
    """Public helper to flush buffered text parts as formatted markdown."""
    _flush_agent_json_text()


async def print_agent_json(
    wire_msg: Any,
    session: Session,
    output_function: Callable[[str, MessageType], Any] | None = None,
    format_output: bool = False,
    *,
    show_thinking_stream: bool | None = None,
) -> None:
    """Pretty-print a streaming wire message from an agent session.

    Awaitable; the internal handlers are synchronous (printing is sync I/O).

    ``show_thinking_stream`` is the reasoning-display switch (see
    :func:`thinking_stream_enabled`).  When it resolves to ``False`` a
    ``ThinkPart`` is *not* printed — no ``[Think]`` banner, no reasoning text —
    because the collapsed ``thinking...`` indicator owns that display; the part
    is still handed to ``output_function`` so programmatic consumers (SSE
    feeds, CoT extraction) keep receiving every reasoning chunk.  ``None``
    (the default) resolves the setting from *session*.

    Every tool call is printed via the incremental stream printer: the
    ``⚡ Name`` header appears as soon as the ``ToolCall`` arrives, long
    string values whose keys are in ``_STREAM_ARG_KEYS`` (e.g. the
    ``content`` parameter of ``write``) are streamed decoded token by
    token as ``ToolCallPart`` fragments arrive from the LLM, each on its
    own ``key:\n`` line, while short arguments print inline on the header
    line as `` key:value`` segments.  The design is fully generic — new
    tools need no per-tool display code.

    Parallel tool calls each keep their own printing record
    (:class:`_ToolCallStreams`), so a batch whose headers all arrive before
    its arguments still renders one complete line per call::

        ⚡ bash command0
        ⚡ bash command1

    With ``merge_wire_messages=True`` a single complete ``ToolCall`` arrives,
    so the full decoded value is printed in one go by the same stream
    printer.
    """
    if format_output and _stream._state == StreamPrintState.Text and not isinstance(wire_msg, TextPart):
        _flush_agent_json_text()
        _stream._state = StreamPrintState.Other
    if not isinstance(wire_msg, (ToolCall, ToolCallPart)):
        # Terminate any streamed tool-call argument line before other output
        # (tool results, text parts, usage banners, ...).
        _finish_tool_call_stream(session)
        # Deliver the final coalesced ToolCallingPart snapshot (if any)
        # before this message's own output.
        _flush_tool_call_part_output(session, output_function)
    print_transition_usage(session, _message_transition_type(wire_msg))
    if isinstance(wire_msg, ThinkPart):
        if _quiet:
            _reasoning_debug_log("ThinkPart NOT printed because _quiet is set")
            return
        if not thinking_stream_enabled(session, show_thinking_stream):
            # Collapsed reasoning display: nothing of the block reaches the
            # terminal (the ``[Think]`` banner included) — the ``thinking...``
            # indicator printed it already.  ``output_function`` stays
            # wire-exact: the display switch never hides reasoning from data
            # consumers.
            _reasoning_debug_log(
                "ThinkPart NOT printed because show_thinking_stream is off "
                f"({len(wire_msg.think)} chars, encrypted={wire_msg.encrypted is not None})"
            )
            if output_function:
                output_function(wire_msg.think, MessageType.Thinking)
            return
    if isinstance(wire_msg, (ToolCall, ToolCallPart)):
        _handle_tool_call(wire_msg, output_function, session, format_output)
        return
    handler = _PRINT_AGENT_JSON_DISPATCH.get(type(wire_msg))
    if handler is not None:
        handler(wire_msg, output_function, session, format_output)
    else:
        _handle_other(wire_msg, output_function, session, format_output)




def percentage_str(num: float) -> str:
    return f"{num * 100:.1f}%"


def percentage_and_token(session: Any) -> str:
    status = session.status
    return f"{status.context_usage * 100:.1f}% ({status.context_tokens} tokens)"
