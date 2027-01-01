r"""Per-command MSYS argv path-conversion policy for native Windows tools.

Git Bash / MSYS2 rewrites arguments that look like POSIX paths (``/FO``,
``/TN``, ``/c/x``, ``/d/...``) into native ``C:/...`` spellings before a
*native* Windows program starts.  That conversion is helpful for programs that
take filesystem paths (``python -m app /d/work/input dir`` must receive
``D:/work/input dir``), but it corrupts single-slash switches of native Windows
tools (``tasklist /FO`` becomes ``C:/Program Files/Git/FO``).

The Bash tool therefore used to disable conversion unconditionally for every
command (``MSYS_NO_PATHCONV=1`` + ``MSYS2_ARG_CONV_EXCL=*``), which fixed the
slash-switch tools but broke POSIX path arguments held in shell variables for
every other native program.  This module decides *per command* whether the
command invokes one of the known slash-flag native tools
(:data:`~kimix_native.shell_compat.native_flags._NATIVE_SLASH_TOOLS`).

Detection runs over the lossless tolerant shell IR
(:mod:`kimix_native.shell_compat.parser`) so quoting, pipelines, command
lists, compound bodies, command substitutions and runtime-reparsed embedded
scripts (``bash -c '...'``) are all understood — never a raw regex.  Simple
executable wrappers (``env``, ``timeout``, ``nohup``, ...) and conditional
keywords (``if``/``while``/``do``) are unwrapped before the command word is
classified, and the tool name may be a full path (both ``/`` and ``\\``
separators) with an optional ``.exe``.

A conservative fallback covers native executables missing from the curated
table: when the command word is an explicit Windows executable (``*.exe`` or a
path under ``C:\\Windows\\...``) and any argument is a bare single-slash switch
(``/FO``, ``/F``, ``/user:...``; no second ``/``), conversion is disabled too.
Quoted words (``python "/d/x/y"``) never trigger the fallback.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

try:
    import regex as re
except ImportError:  # pragma: no cover
    import re  # stdlib: the patterns are stdlib-compatible

from kimix_native.shell_compat.native_flags import (
    _CONDITION_KEYWORDS,
    _DEGRADED_PIPELINE_FORBIDDEN,
    _NATIVE_SLASH_TOOLS,
    _is_array_literal_compound,
    _tool_name,
)

__all__ = [
    "msys_path_conversion_disabled",
    "native_slash_tool_name",
]

#: Recursion bound for the tolerant-IR walk (pathological nesting).
_MAX_WALK_DEPTH = 16

#: Wrapper command words whose operand is the real command.  ``watch`` is
#: excluded: its operand is a quoted script, parsed into an EmbeddedScriptNode
#: and visited separately.
_UNWRAP_WRAPPERS = frozenset(
    {
        "builtin",
        "command",
        "coproc",
        "env",
        "exec",
        "nohup",
        "sudo",
        "time",
        "timeout",
        "stdbuf",
        "nice",
        "xargs",
    }
)


#: A bare single-slash switch: ``/FO``, ``/F``, ``/user:me``, ``/c:...``.  A
#: second ``/`` (``/d/x/y``) or quotes/escapes make it path-like instead.
_SINGLE_SLASH_SWITCH_RE = re.compile(r"^/[A-Za-z][A-Za-z0-9_-]*(?::[^/]*)?$")

#: An explicit Windows system path spelling (``C:\Windows\...`` or the Git-Bash
#: ``/c/Windows/...`` spelling).
_WINDOWS_PATH_RE = re.compile(
    r"^(?:[A-Za-z]:[\\/]|/[A-Za-z][\\/])Windows(?:[\\/]|$)",
    re.IGNORECASE,
)


def _is_explicit_windows_executable(raw: str) -> bool:
    """True when *raw* names an explicit Windows executable (``*.exe`` / System32)."""
    text = raw.strip().strip("'\"")
    if not text:
        return False
    if text.lower().endswith(".exe"):
        return True
    return _WINDOWS_PATH_RE.match(text) is not None


def _is_bare_single_slash_switch(word: object, source: str) -> bool:
    """True when *word* is an unquoted argument spelled like ``/FO``."""
    raw = source[word.span.start : word.span.end]
    if not raw.startswith("/"):
        return False
    if getattr(word, "literal_value", None) != raw:
        # Quoted (``"/FO"``) or escape-bearing words are not bare switches.
        return False
    return _SINGLE_SLASH_SWITCH_RE.match(raw) is not None


def _unwrap_command(
    words: List[object], source: str
) -> Optional[Tuple[object, List[object]]]:
    """Return ``(command_word, arguments)`` after keywords/wrappers."""
    from kimix_native.shell_compat.nested_shells import _skip_wrapper_prefix

    current = list(words)
    hops = 0
    while current and hops < 16:
        hops += 1
        head = current[0]
        rest = current[1:]
        raw = source[head.span.start : head.span.end]
        name = _tool_name(raw, getattr(head, "literal_value", None))
        if not name:
            return None
        if name in _CONDITION_KEYWORDS and rest:
            current = rest
            continue
        if name in _UNWRAP_WRAPPERS and rest:
            index = _skip_wrapper_prefix(name, rest, source)
            if index is None or index >= len(rest):
                return None
            current = rest[index:]
            continue
        return head, rest
    return None


def _unwrap_command_word(
    words: List[object], source: str
) -> Optional[str]:
    """Return the final command name after keywords/wrappers, else ``None``."""
    resolved = _unwrap_command(words, source)
    if resolved is None:
        return None
    head, _arguments = resolved
    raw = source[head.span.start : head.span.end]
    return _tool_name(raw, getattr(head, "literal_value", None))


def _command_uses_slash_tool(words: List[object], source: str) -> Optional[str]:
    resolved = _unwrap_command(words, source)
    if resolved is None:
        return None
    head, arguments = resolved
    raw = source[head.span.start : head.span.end]
    name = _tool_name(raw, getattr(head, "literal_value", None))
    if name is None:
        return None
    if name in _NATIVE_SLASH_TOOLS:
        return name
    # Conservative fallback: an explicit Windows executable handed a bare
    # single-slash switch needs conversion off even when its name is absent
    # from the curated table.
    if _is_explicit_windows_executable(raw) and any(
        _is_bare_single_slash_switch(argument, source) for argument in arguments
    ):
        return name
    return None


def _walk(node: object, source: str, depth: int) -> Optional[str]:
    """Return the first native slash-flag tool name invoked, else ``None``."""
    if depth > _MAX_WALK_DEPTH:
        return None
    from kimix_native.shell_compat.models import NodeKind

    kind = node.kind
    if kind == NodeKind.COMMAND:
        command = node
        word = getattr(command, "command_word", None)
        if word is not None:
            hit = _command_uses_slash_tool(
                [word, *getattr(command, "arguments", ())], source
            )
            if hit is not None:
                return hit
        # Runtime-reparsed quoted scripts (``bash -c '...'``, ``eval '...'``,
        # ``watch '...'``): their inner ScriptNode owns its own source string.
        for embedded in getattr(command, "embedded", ()) or ():
            inner = getattr(embedded, "inner", None)
            if inner is not None:
                hit = _walk(inner, getattr(inner, "source", ""), depth + 1)
                if hit is not None:
                    return hit
        for expansion in getattr(command, "expansions", ()) or ():
            hit = _walk(expansion, source, depth + 1)
            if hit is not None:
                return hit
        return None
    if kind == NodeKind.PIPELINE:
        commands = node.commands
        if commands and all(
            getattr(child, "kind", None) == NodeKind.WORD for child in commands
        ):
            # Degraded tiling: one simple command stored as bare words.  Only
            # trust it when the span cannot hold two logical commands.
            span_text = source[node.span.start : node.span.end]
            if not any(ch in _DEGRADED_PIPELINE_FORBIDDEN for ch in span_text):
                return _command_uses_slash_tool(list(commands), source)
            return None
        for child in commands:
            hit = _walk(child, source, depth + 1)
            if hit is not None:
                return hit
        return None
    if kind == NodeKind.EXPANSION:
        child = node.child
        if child is not None:
            return _walk(child, source, depth + 1)
        return None
    if kind in (NodeKind.EMBEDDED, NodeKind.HEREDOC, NodeKind.RAW):
        # Heredoc bodies are data; Embedded nodes are walked from their parent
        # command (with their own inner source string).
        return None
    for attr in ("children", "commands"):
        for child in getattr(node, attr, ()) or ():
            hit = _walk(child, source, depth + 1)
            if hit is not None:
                return hit
    if kind == NodeKind.COMPOUND:
        if _is_array_literal_compound(node, source):
            return None
        for _part_name, part in node.parts:
            hit = _walk(part, source, depth + 1)
            if hit is not None:
                return hit
    return None


def native_slash_tool_name(source: str) -> Optional[str]:
    """Return the first known slash-flag native tool invoked by *source*."""
    if not source or not source.strip():
        return None
    try:
        from kimix_native.shell_compat.parser import parse

        script = parse(source)
        return _walk(script, source, 0)
    except Exception:  # pragma: no cover - never break the shell tool
        return None


def msys_path_conversion_disabled(source: str) -> bool:
    """True when *source* invokes a native tool whose ``/flag`` switches MSYS
    argument path conversion would rewrite into ``C:/.../flag`` paths.

    For all other commands path conversion stays enabled so native programs
    receive converted Windows paths for POSIX-looking path arguments.
    """
    return native_slash_tool_name(source) is not None
