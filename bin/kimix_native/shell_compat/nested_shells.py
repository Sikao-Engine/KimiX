r"""Recursive cross-shell post-pass engine.

Part of the lossless tolerant-IR ``kimix_native.shell_compat`` implementation
package behind the stable ``_shell_compat`` facade.

Why a dedicated cross-shell dispatcher
--------------------------------------
``bash_core._SHELL_WRAPPERS`` is intentionally limited to Git-Bash-substitutable
POSIX shells (``bash``, ``sh``, ``dash``, ``ash``) because the scanner unwraps
redundant leading invocations of those shells.  Extending that set with ``zsh``,
``ksh``, ``pwsh`` or ``powershell`` would wrongly execute non-bash syntax as
bash.

Instead, this module walks every parsed command tree (including wrapper chains
such as ``env``, ``timeout``, ``nohup``, ``nice``, ``busybox``, ``wsl.exe``,
``xargs``, ``find -exec/-execdir/-ok/-okdir``, and ``cmd.exe /c`` command
strings) and dispatches each inline script word according to its **target shell
dialect**, recursively up to :data:`_MAX_NESTED_DEPTH`:

* **POSIX inline-script shells** (``bash``, ``sh``, ``dash``, ``ash``, ``zsh``,
  ``ksh``, ``ksh93``, ``mksh``, ``yash``, ``pdksh``) via ``-c`` / ``-lc`` /
  ``-ec`` / ``-ilc`` (and ``eval`` / ``trap`` / ``watch``): applies the
  deterministic post-passes (``native_flags``, ``cmd_command_string``,
  ``cmd_script_paths``) and recurses into further nested shells without
  injecting bash-only fallback preludes (safe for ``zsh``/``ksh`` too).
* **Windows ``cmd`` / ``cmd.exe``** via ``/c`` / ``/k`` (any spelling): runs
  the cmd passes on its command string and continues unwrapping nested shells
  invoked inside it (``cmd /c bash -c ...``, ``cmd /c pwsh -Command ...``,
  ``cmd /c cmd /c ...``, ``cmd /c wsl.exe bash -c ...``).
* **PowerShell** (``pwsh`` / ``powershell``) via ``-Command`` / ``-c`` (never
  ``-EncodedCommand`` or ``-File``): runs :func:`fix_pwsh_command` (when it
  actually changes the script) and scans PowerShell statements to recurse into
  nested ``bash`` / ``sh`` / ``cmd`` / ``pwsh`` / ``powershell`` / ``wsl``
  invocations.

Conservative pass-through policy:
* Unchanged inputs return ``None`` so callers keep the original object.
* Heredoc bodies and raw regions are never entered.
* Unquoted / expansion-bearing / malformed script operands are never rewritten.
* Double-quoted operands containing ``$`` or `` ` `` are only re-emitted when
  switching to single quotes is explicitly safe (PowerShell ``-Command`` scripts
  inside a POSIX shell, where ``$null`` would otherwise be expanded by bash).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

try:  # pragma: no cover - both spellings are stdlib-compatible
    import regex as re
except ImportError:  # pragma: no cover
    import re  # stdlib: the used patterns are all stdlib-compatible

__all__ = [
    "NestedShellResult",
    "nested_shell_fix",
]

#: Maximum recursive cross-shell descent depth (mirrors ``_MAX_WALK_DEPTH``).
_MAX_NESTED_DEPTH = 16
#: Maximum IR walk depth inside a single parsed script.
_MAX_WALK_DEPTH = 16

#: POSIX/Bourne-family shells supporting ``-c '<script>'``.
_POSIX_SHELLS = frozenset(
    {"bash", "sh", "dash", "ash", "zsh", "ksh", "ksh93", "mksh", "yash", "pdksh"}
)
#: PowerShell executables supporting ``-Command '<script>'`` / ``-c '<script>'``.
_PWSH_SHELLS = frozenset({"pwsh", "powershell"})
#: Windows Command Processor.
_CMD_SHELLS = frozenset({"cmd"})
#: WSL launcher (its remaining words start a Linux command).
_WSL_SHELLS = frozenset({"wsl"})
#: Builtins that re-parse their operand word(s) as POSIX shell code.
_REPARSE_BUILTINS = frozenset({"eval", "trap", "watch"})
#: Options of ``find`` that start an exec command clause terminated by ``;``/``+``.
_FIND_EXEC_OPTS = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
#: Value-taking options of ``wsl.exe``.
_WSL_VALUE_OPTS = frozenset(
    {"-d", "--distribution", "-u", "--user", "--cd", "--shell-type"}
)
#: Flags of ``wsl.exe`` that end option parsing immediately.
_WSL_EXEC_OPTS = frozenset({"-e", "--exec", "--"})
#: Value-taking PowerShell startup options (lowercased).
_PWSH_VALUE_OPTS = frozenset(
    {
        "-executionpolicy",
        "-ep",
        "-windowstyle",
        "-w",
        "-workingdirectory",
        "-wd",
        "-inputformat",
        "-if",
        "-outputformat",
        "-of",
        "-configurationname",
        "-config",
        "-custompipename",
        "-version",
        "-settingsfile",
    }
)
#: PowerShell options whose operand must NEVER be treated as an inline script.
_PWSH_REFUSED_OPTS = frozenset(
    {"-encodedcommand", "-enc", "-ec", "-e", "-file", "-f"}
)
#: PowerShell inline-command switch names (lowercased).
_PWSH_COMMAND_OPTS = frozenset({"-command", "-c", "/command", "/c"})
#: Option clusters of POSIX shells whose final flag is ``c``.
_POSIX_C_OPT_RE = re.compile(r"^-[A-Za-z]*c$")
#: Cheap pre-gate: any quote character must appear for an inline script to exist.
_QUOTE_CHARS = ("'", '"')
#: Cheap pre-gate: case-insensitive substrings that can introduce a nested shell.
_NESTED_GATE_RE = re.compile(
    r"(?i)(?:bash|sh|dash|ash|zsh|ksh|mksh|yash|cmd|pwsh|powershell|wsl|eval|trap|watch|find|xargs|busybox)"
)

Edit = Tuple[int, int, str]


@dataclass(frozen=True)
class NestedShellResult:
    """Result of :func:`nested_shell_fix` with categorized repair notes."""

    command: str
    native_flag_fixes: Tuple[str, ...] = ()
    cmd_command_string_fixes: Tuple[str, ...] = ()
    cmd_path_fixes: Tuple[str, ...] = ()
    pwsh_fixes: Tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(
            self.native_flag_fixes
            or self.cmd_command_string_fixes
            or self.cmd_path_fixes
            or self.pwsh_fixes
        )


def _merge_notes(
    base: "_Notes",
    *,
    flag_fixes: Sequence[str] = (),
    cmd_string_fixes: Sequence[str] = (),
    cmd_path_fixes: Sequence[str] = (),
    pwsh_fixes: Sequence[str] = (),
) -> None:
    base.flags.extend(flag_fixes)
    base.cmd_strings.extend(cmd_string_fixes)
    base.cmd_paths.extend(cmd_path_fixes)
    base.pwsh.extend(pwsh_fixes)


class _Notes:
    __slots__ = ("flags", "cmd_strings", "cmd_paths", "pwsh")

    def __init__(self) -> None:
        self.flags: List[str] = []
        self.cmd_strings: List[str] = []
        self.cmd_paths: List[str] = []
        self.pwsh: List[str] = []

    def empty(self) -> bool:
        return not (self.flags or self.cmd_strings or self.cmd_paths or self.pwsh)

    def extend_from(self, other: "_Notes") -> None:
        self.flags.extend(other.flags)
        self.cmd_strings.extend(other.cmd_strings)
        self.cmd_paths.extend(other.cmd_paths)
        self.pwsh.extend(other.pwsh)

    def to_result(self, command: str) -> NestedShellResult:
        return NestedShellResult(
            command=command,
            native_flag_fixes=tuple(self.flags),
            cmd_command_string_fixes=tuple(self.cmd_strings),
            cmd_path_fixes=tuple(self.cmd_paths),
            pwsh_fixes=tuple(self.pwsh),
        )


# ── token / quoting helpers ──────────────────────────────────────────────────


def _tool_stem(raw: str, literal: Optional[str]) -> str:
    """Normalized command stem (basename without ``.exe``, lowercased)."""
    text = literal if literal is not None else raw
    if not text:
        return ""
    if (
        len(text) >= 2
        and text[0] == text[-1]
        and text[0] in ("'", '"')
    ):
        text = text[1:-1]
    name = text.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if name.endswith(".exe"):
        name = name[:-4]
    return name


def _decode_posix_script_word(
    word: object,
    source: str,
) -> Optional[Tuple[str, object]]:
    """Decode a statically quoted POSIX word -> ``(inner, quote_kind)``."""
    from kimix_native.shell_compat.models import WordPartKind

    literal = getattr(word, "literal_value", None)
    parts = tuple(getattr(word, "parts", ()) or ())
    if literal is None or not parts:
        return None
    quote_kinds = (
        WordPartKind.SINGLE_QUOTE,
        WordPartKind.DOUBLE_QUOTE,
        WordPartKind.ANSI_C_QUOTE,
        WordPartKind.LOCALE_QUOTE,
    )
    if len(parts) == 1:
        kind, span = parts[0]
        if kind not in quote_kinds or span != word.span:
            return None
        return literal, kind
    allowed = quote_kinds + (WordPartKind.ESCAPED_CHARACTER,)
    has_quote = False
    pos = word.span.start
    for kind, span in parts:
        if kind not in allowed or span.start != pos:
            return None
        if kind in quote_kinds:
            has_quote = True
        pos = span.end
    if not has_quote or pos != word.span.end:
        return None
    if any(k != WordPartKind.DOUBLE_QUOTE for k, _s in parts):
        return literal, WordPartKind.SINGLE_QUOTE
    return literal, WordPartKind.DOUBLE_QUOTE


def _requote_posix(
    inner: str,
    quote_kind: object,
    *,
    prefer_single_if_dollar: bool = False,
) -> Optional[str]:
    """Re-quote *inner* for a POSIX shell word."""
    from kimix_native.shell_compat.models import WordPartKind

    if prefer_single_if_dollar and ("$" in inner or "`" in inner):
        return "'" + inner.replace("'", "'\\''") + "'"
    if quote_kind == WordPartKind.SINGLE_QUOTE:
        return "'" + inner.replace("'", "'\\''") + "'"
    if quote_kind == WordPartKind.DOUBLE_QUOTE:
        if "$" in inner or "`" in inner:
            return None
        escaped = inner.replace("\\", "\\\\").replace('"', '\\"')
        return '"' + escaped + '"'
    return None


def _requote_pwsh(inner: str, quote_kind: str) -> Optional[str]:
    """Re-quote *inner* using PowerShell quoting rules (``'`` or ``"``)."""
    if quote_kind == "'":
        return "'" + inner.replace("'", "''") + "'"
    if quote_kind == '"':
        if "$" in inner or "`" in inner:
            return None
        return '"' + inner.replace('"', '`"') + '"'
    return None


def _word_value(word: object, source: str) -> str:
    raw = source[word.span.start : word.span.end]
    lit = getattr(word, "literal_value", None)
    return lit if lit is not None else raw


# ── command-list unwrappers (POSIX IR) ───────────────────────────────────────


def _skip_wrapper_prefix(
    wrapper_name: str,
    arguments: Sequence[object],
    source: str,
) -> Optional[int]:
    """Return index of the wrapped command word inside *arguments*, or ``None``."""
    try:
        from kimix_native.shell_compat.bash_core import (
            _ASSIGNMENT_RE,
            _WRAPPER_OPERAND_COUNTS,
            _WRAPPER_OPTIONS_WITH_VALUE,
        )
    except ImportError:  # pragma: no cover
        return None
    value_opts = _WRAPPER_OPTIONS_WITH_VALUE.get(wrapper_name, frozenset())
    operands_left = _WRAPPER_OPERAND_COUNTS.get(wrapper_name, 0)
    skip_next = False
    options_ended = False
    for idx, arg in enumerate(arguments):
        val = _word_value(arg, source)
        if skip_next:
            skip_next = False
            continue
        if not options_ended:
            if val == "--":
                options_ended = True
                continue
            if val.startswith("-") and val != "-":
                if val in value_opts:
                    skip_next = True
                continue
            if wrapper_name == "env" and _ASSIGNMENT_RE.match(val):
                continue
        if operands_left > 0:
            operands_left -= 1
            continue
        return idx
    return None


def _skip_wsl_prefix(arguments: Sequence[object], source: str) -> Optional[int]:
    """Return index of the Linux command word after ``wsl.exe`` options."""
    skip_next = False
    for idx, arg in enumerate(arguments):
        val = _word_value(arg, source)
        if skip_next:
            skip_next = False
            continue
        low = val.lower()
        if low in _WSL_EXEC_OPTS:
            return idx + 1 if idx + 1 < len(arguments) else None
        if low in _WSL_VALUE_OPTS:
            skip_next = True
            continue
        if low.startswith("-"):
            # Skip combined flags such as ``--distribution=Ubuntu`` or ``--system``.
            continue
        return idx
    return None


def _find_posix_c_operand(
    arguments: Sequence[object],
    source: str,
) -> Optional[object]:
    """Return the script ``WordNode`` following a POSIX shell's ``-c`` flag."""
    try:
        from kimix_native.shell_compat.bash_core import _SHELL_VALUE_OPTIONS
    except ImportError:  # pragma: no cover
        _SHELL_VALUE_OPTIONS = frozenset(
            {"-o", "+o", "-O", "+O", "--rcfile", "--init-file"}
        )
    skip_next = False
    for idx, arg in enumerate(arguments):
        val = _word_value(arg, source)
        if skip_next:
            skip_next = False
            continue
        if val == "--":
            return None
        if val in _SHELL_VALUE_OPTIONS:
            skip_next = True
            continue
        if _POSIX_C_OPT_RE.match(val):
            return arguments[idx + 1] if idx + 1 < len(arguments) else None
        if val.startswith(("-", "+")):
            continue
        return None
    return None


def _find_pwsh_command_operand(
    arguments: Sequence[object],
    source: str,
) -> Optional[object]:
    """Return the script ``WordNode`` following PowerShell's ``-Command``/``-c``."""
    skip_next = False
    for idx, arg in enumerate(arguments):
        val = _word_value(arg, source)
        if skip_next:
            skip_next = False
            continue
        low = val.lower()
        if low in _PWSH_REFUSED_OPTS:
            return None
        if low in _PWSH_COMMAND_OPTS:
            return arguments[idx + 1] if idx + 1 < len(arguments) else None
        if low in _PWSH_VALUE_OPTS:
            skip_next = True
            continue
        if low.startswith(("-", "/")):
            continue
        return None
    return None


def _find_cmd_run_start(
    arguments: Sequence[object],
    source: str,
) -> Optional[int]:
    from kimix_native.shell_compat.cmd_script_paths import _command_string_start

    return _command_string_start(arguments, source)


def _iter_find_exec_clauses(
    arguments: Sequence[object],
    source: str,
) -> List[List[object]]:
    """Extract every ``-exec <cmd> ... ;/+`` word slice from ``find`` args."""
    clauses: List[List[object]] = []
    idx = 0
    n = len(arguments)
    while idx < n:
        val = _word_value(arguments[idx], source)
        if val in _FIND_EXEC_OPTS:
            start = idx + 1
            end = start
            while end < n:
                tok = _word_value(arguments[end], source)
                if tok in (";", "+"):
                    break
                end += 1
            if end > start:
                clauses.append(list(arguments[start:end]))
            idx = end + 1
            continue
        idx += 1
    return clauses


# ── POSIX-side recursive scanner ─────────────────────────────────────────────


def _handle_posix_words(
    words: Sequence[object],
    source: str,
    edits: List[Edit],
    notes: _Notes,
    depth: int,
    max_depth: int,
) -> None:
    """Inspect a command word slice, unwrapping wrappers & descending into shells."""
    if not words or depth >= max_depth:
        return
    try:
        from kimix_native.shell_compat.bash_core import (
            _COMMAND_WRAPPERS,
            _SAME_SHELL_WRAPPERS,
        )
        from kimix_native.shell_compat.native_flags import _CONDITION_KEYWORDS
    except ImportError:  # pragma: no cover
        return

    cur_words: List[object] = list(words)
    hops = 0
    while cur_words and hops < 16:
        hops += 1
        head = cur_words[0]
        args = cur_words[1:]
        raw_head = source[head.span.start : head.span.end]
        stem = _tool_stem(raw_head, getattr(head, "literal_value", None))
        if not stem:
            return

        # 1. Reserved condition prefix (``if cmd /c ...``)
        if stem in _CONDITION_KEYWORDS and args:
            cur_words = args
            continue

        # 2. Transparent/exec wrappers (``env``, ``timeout``, ``nohup``, ``nice``, ...)
        if (stem in _COMMAND_WRAPPERS or stem in _SAME_SHELL_WRAPPERS) and args:
            if stem == "watch":
                _rewrite_posix_operand(
                    args[0], source, "posix", edits, notes, depth, max_depth
                )
                return
            next_idx = _skip_wrapper_prefix(stem, args, source)
            if next_idx is None:
                return
            cur_words = args[next_idx:]
            continue

        # 3. ``busybox sh -c ...``
        if stem == "busybox" and args:
            cur_words = args
            continue

        # 4. ``wsl.exe [-d ...] bash -c ...``
        if stem in _WSL_SHELLS and args:
            next_idx = _skip_wsl_prefix(args, source)
            if next_idx is None:
                return
            cur_words = args[next_idx:]
            continue

        # 5. ``find ... -exec <cmd> ... ;``
        if stem == "find" and args:
            for clause in _iter_find_exec_clauses(args, source):
                _handle_posix_words(clause, source, edits, notes, depth, max_depth)
            return

        # 6. ``cmd.exe /c <inner command...>``
        if stem in _CMD_SHELLS and args:
            start = _find_cmd_run_start(args, source)
            if start is None or start >= len(args):
                return
            cur_words = args[start:]
            continue

        # 7. ``eval`` / ``trap``
        if stem in _REPARSE_BUILTINS and args:
            target = args[0]
            _rewrite_posix_operand(
                target, source, "posix", edits, notes, depth, max_depth
            )
            return

        # 8. POSIX inline-script shells (``bash``, ``sh``, ``dash``, ``ash``, ``zsh``, ``ksh``, ...)
        if stem in _POSIX_SHELLS and args:
            script_word = _find_posix_c_operand(args, source)
            if script_word is not None:
                _rewrite_posix_operand(
                    script_word, source, "posix", edits, notes, depth, max_depth
                )
            return

        # 9. PowerShell (``pwsh`` / ``powershell``)
        if stem in _PWSH_SHELLS and args:
            script_word = _find_pwsh_command_operand(args, source)
            if script_word is not None:
                _rewrite_posix_operand(
                    script_word, source, "pwsh", edits, notes, depth, max_depth
                )
            return

        return


def _rewrite_posix_operand(
    word: object,
    source: str,
    dialect: str,
    edits: List[Edit],
    notes: _Notes,
    depth: int,
    max_depth: int,
) -> None:
    if depth >= max_depth:
        return
    decoded = _decode_posix_script_word(word, source)
    if decoded is None:
        return
    inner, quote_kind = decoded
    if not inner:
        return
    if dialect == "pwsh":
        sub = _apply_pwsh_passes(inner, depth=depth + 1, max_depth=max_depth)
    else:
        sub = _apply_posix_passes(inner, depth=depth + 1, max_depth=max_depth)
    if sub is None or sub.command == inner:
        return
    requoted = _requote_posix(
        sub.command,
        quote_kind,
        prefer_single_if_dollar=(dialect == "pwsh"),
    )
    if requoted is None:
        return
    span = word.span
    edits.append((span.start, span.end, requoted))
    _merge_notes(
        notes,
        flag_fixes=sub.native_flag_fixes,
        cmd_string_fixes=sub.cmd_command_string_fixes,
        cmd_path_fixes=sub.cmd_path_fixes,
        pwsh_fixes=sub.pwsh_fixes,
    )


def _walk_posix_ir(
    node: object,
    source: str,
    edits: List[Edit],
    notes: _Notes,
    depth: int,
    max_depth: int,
    walk_depth: int,
) -> None:
    if walk_depth > _MAX_WALK_DEPTH or depth >= max_depth:
        return
    from kimix_native.shell_compat.models import EmbeddedScriptNode, NodeKind

    if isinstance(node, EmbeddedScriptNode):
        owner = getattr(node, "owner_word", None)
        inner_node = getattr(node, "inner", None)
        if owner is None or inner_node is None or not inner_node.source:
            return
        inner = inner_node.source
        sub = _apply_posix_passes(inner, depth=depth + 1, max_depth=max_depth)
        if sub is None or sub.command == inner:
            return
        requoted = _requote_posix(sub.command, getattr(node, "quote_kind", None))
        if requoted is None:
            return
        edits.append((node.span.start, node.span.end, requoted))
        _merge_notes(
            notes,
            flag_fixes=sub.native_flag_fixes,
            cmd_string_fixes=sub.cmd_command_string_fixes,
            cmd_path_fixes=sub.cmd_path_fixes,
            pwsh_fixes=sub.pwsh_fixes,
        )
        return

    kind = getattr(node, "kind", None)
    if kind in (NodeKind.HEREDOC, NodeKind.RAW):
        return

    if kind == NodeKind.COMMAND:
        # Handle parser-attached embedded scripts (bash/sh/dash/ash/eval/trap/watch).
        embedded = list(getattr(node, "embedded", ()) or ())
        for emb in embedded:
            _walk_posix_ir(emb, source, edits, notes, depth, max_depth, walk_depth + 1)
        # Also inspect the command's raw word sequence for shells the parser does
        # not attach ``EmbeddedScriptNode``s to: ``zsh``, ``ksh``, ``pwsh``,
        # ``powershell``, ``wsl.exe``, ``busybox``, ``cmd.exe /c <shell>``,
        # ``env/timeout/... <shell>``, and ``find -exec <shell>``.
        cmd_word = getattr(node, "command_word", None)
        args = list(getattr(node, "arguments", ()) or ())
        if cmd_word is not None:
            _handle_posix_words(
                [cmd_word, *args], source, edits, notes, depth, max_depth
            )
        for exp in getattr(node, "expansions", ()) or ():
            _walk_posix_ir(exp, source, edits, notes, depth, max_depth, walk_depth + 1)
        return

    if kind == NodeKind.EXPANSION:
        child = getattr(node, "child", None)
        if child is not None:
            _walk_posix_ir(child, source, edits, notes, depth, max_depth, walk_depth + 1)
        return

    for attr in ("children", "commands"):
        for child in getattr(node, attr, ()) or ():
            _walk_posix_ir(child, source, edits, notes, depth, max_depth, walk_depth + 1)
    if kind == NodeKind.COMPOUND:
        for _part_name, part in getattr(node, "parts", ()) or ():
            _walk_posix_ir(part, source, edits, notes, depth, max_depth, walk_depth + 1)


def _apply_edits(source: str, edits: List[Edit]) -> str:
    """Apply disjoint ``(start, end, replacement)`` edits in reverse order."""
    # Deduplicate exact-span duplicates (e.g. an embedded word also seen via args).
    seen = set()
    unique: List[Edit] = []
    for edit in sorted(edits, key=lambda e: (e[0], -(e[1] - e[0]))):
        start, end, _repl = edit
        if (start, end) in seen:
            continue
        if unique and start < unique[-1][1]:
            continue
        seen.add((start, end))
        unique.append(edit)
    out = source
    for start, end, replacement in reversed(unique):
        out = out[:start] + replacement + out[end:]
    return out


def _apply_posix_passes(
    source: str,
    *,
    depth: int,
    max_depth: int,
) -> Optional[NestedShellResult]:
    """Run deterministic post-passes + recursive nested-shell dispatch on POSIX text."""
    if not source or depth > max_depth:
        return None
    from kimix_native.shell_compat.cmd_command_string import cmd_command_string_fix
    from kimix_native.shell_compat.cmd_script_paths import cmd_script_path_fix
    from kimix_native.shell_compat.native_flags import native_flag_fix

    cur = source
    notes = _Notes()

    if "//" in cur:
        flag_fix = native_flag_fix(cur)
        if flag_fix is not None:
            cur, words = flag_fix
            notes.flags.extend(words)

    if "cmd" in cur.lower() and '"' in cur:
        str_fix = cmd_command_string_fix(cur)
        if str_fix is not None:
            cur, programs = str_fix
            notes.cmd_strings.extend(programs)

    if "cmd" in cur.lower():
        path_fix = cmd_script_path_fix(cur)
        if path_fix is not None:
            cur, words = path_fix
            notes.cmd_paths.extend(words)

    if depth < max_depth:
        sub = _scan_posix_nested(cur, depth=depth, max_depth=max_depth)
        if sub is not None and sub.command != cur:
            cur = sub.command
            _merge_notes(
                notes,
                flag_fixes=sub.native_flag_fixes,
                cmd_string_fixes=sub.cmd_command_string_fixes,
                cmd_path_fixes=sub.cmd_path_fixes,
                pwsh_fixes=sub.pwsh_fixes,
            )

    if cur == source:
        return None
    return notes.to_result(cur)


def _scan_posix_nested(
    source: str,
    *,
    depth: int,
    max_depth: int,
) -> Optional[NestedShellResult]:
    if (
        depth >= max_depth
        or not source
        or not any(q in source for q in _QUOTE_CHARS)
        or _NESTED_GATE_RE.search(source) is None
    ):
        return None
    try:
        from kimix_native.shell_compat.parser import parse
    except ImportError:  # pragma: no cover
        return None

    edits: List[Edit] = []
    notes = _Notes()
    _walk_posix_ir(parse(source), source, edits, notes, depth, max_depth, 0)
    if not edits:
        return None
    fixed = _apply_edits(source, edits)
    if fixed == source:
        return None
    return notes.to_result(fixed)


# ── PowerShell statement tokenizer & recursive dispatcher ────────────────────


@dataclass(frozen=True)
class _PwshToken:
    start: int
    end: int
    value: str
    quote: str  # "", "'", '"'


def _iter_pwsh_statements(source: str) -> List[List[_PwshToken]]:
    """Lightweight quote- and comment-aware PowerShell statement splitter.

    Only splits top-level statement tokens (``;``, ``|``, ``&&``, ``||``,
    ``\\n``, ``{``, ``}``, ``(``, ``)``) and skips here-strings (``@'...'@``,
    ``@"..."@``) and comments (``#`` / ``<#...#>``) as data.
    """
    n = len(source)
    i = 0
    stmts: List[List[_PwshToken]] = []
    cur: List[_PwshToken] = []

    def _flush() -> None:
        nonlocal cur
        if cur:
            stmts.append(cur)
            cur = []

    while i < n:
        ch = source[i]
        if ch in " \t\r":
            i += 1
            continue
        if ch == "\n" or ch in ";|{}()":
            _flush()
            i += 1
            continue
        if ch == "&" and i + 1 < n and source[i + 1] == "&":
            _flush()
            i += 2
            continue
        if ch == "#":
            nl = source.find("\n", i + 1)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "<" and i + 1 < n and source[i + 1] == "#":
            close = source.find("#>", i + 2)
            if close < 0:
                break
            i = close + 2
            continue
        if ch == "@" and i + 1 < n and source[i + 1] in ("'", '"'):
            q = source[i + 1]
            # Here-string: skip to line starting with '<q>@' / '"@'.
            close_pat = "\n" + q + "@"
            close = source.find(close_pat, i + 2)
            if close < 0:
                break
            i = close + len(close_pat)
            continue
        if ch == "'":
            start = i
            j = i + 1
            chars: List[str] = []
            closed = False
            while j < n:
                if source[j] == "'":
                    if j + 1 < n and source[j + 1] == "'":
                        chars.append("'")
                        j += 2
                        continue
                    closed = True
                    j += 1
                    break
                chars.append(source[j])
                j += 1
            if not closed:
                break
            cur.append(_PwshToken(start, j, "".join(chars), "'"))
            i = j
            continue
        if ch == '"':
            start = i
            j = i + 1
            chars = []
            closed = False
            has_expansion = False
            while j < n:
                c = source[j]
                if c == "`" and j + 1 < n:
                    chars.append(source[j + 1])
                    j += 2
                    continue
                if c == '"':
                    if j + 1 < n and source[j + 1] == '"':
                        chars.append('"')
                        j += 2
                        continue
                    closed = True
                    j += 1
                    break
                if c == "$":
                    has_expansion = True
                chars.append(c)
                j += 1
            if not closed:
                break
            cur.append(
                _PwshToken(start, j, "" if has_expansion else "".join(chars), '"' if not has_expansion else "")
            )
            i = j
            continue
        start = i
        while i < n and source[i] not in " \t\r\n;|{}()'\"#":
            if source[i] == "&" and i + 1 < n and source[i + 1] == "&":
                break
            i += 1
        if i == start:
            i += 1
            continue
        cur.append(_PwshToken(start, i, source[start:i], ""))
    _flush()
    return stmts


def _handle_pwsh_statement(
    tokens: Sequence[_PwshToken],
    source: str,
    edits: List[Edit],
    notes: _Notes,
    depth: int,
    max_depth: int,
) -> None:
    if not tokens or depth >= max_depth:
        return
    idx = 0
    # Strip leading call operator ``&``.
    if tokens[0].value == "&" and len(tokens) > 1:
        idx = 1
    hops = 0
    while idx < len(tokens) and hops < 16:
        hops += 1
        stem = _tool_stem(tokens[idx].value, None)
        args = tokens[idx + 1 :]
        if not stem or not args:
            return
        if stem == "busybox":
            idx += 1
            continue
        if stem in _WSL_SHELLS:
            j = 0
            skip_next = False
            found = None
            while j < len(args):
                if skip_next:
                    skip_next = False
                    j += 1
                    continue
                low = args[j].value.lower()
                if low in _WSL_EXEC_OPTS:
                    found = j + 1 if j + 1 < len(args) else None
                    break
                if low in _WSL_VALUE_OPTS:
                    skip_next = True
                    j += 1
                    continue
                if low.startswith("-"):
                    j += 1
                    continue
                found = j
                break
            if found is None:
                return
            idx = idx + 1 + found
            continue
        if stem in _CMD_SHELLS:
            # First run the cmd.exe passes directly over the raw command slice
            # (handles ``cmd.exe /c dir /b bin\``, ``cmd //c``, quoted strings),
            # then continue unwrapping nested shells after ``/c``/``/k``.
            cmd_start = tokens[idx].start
            cmd_end = tokens[-1].end
            cmd_slice = source[cmd_start:cmd_end]
            from kimix_native.shell_compat.cmd_command_string import (
                cmd_command_string_fix,
            )
            from kimix_native.shell_compat.cmd_script_paths import cmd_script_path_fix
            from kimix_native.shell_compat.native_flags import native_flag_fix

            cur_cmd = cmd_slice
            sub_notes = _Notes()
            if "//" in cur_cmd:
                ff = native_flag_fix(cur_cmd)
                if ff is not None:
                    cur_cmd, words = ff
                    sub_notes.flags.extend(words)
            if "cmd" in cur_cmd.lower() and '"' in cur_cmd:
                sf = cmd_command_string_fix(cur_cmd)
                if sf is not None:
                    cur_cmd, progs = sf
                    sub_notes.cmd_strings.extend(progs)
            if "cmd" in cur_cmd.lower():
                pf = cmd_script_path_fix(cur_cmd)
                if pf is not None:
                    cur_cmd, words = pf
                    sub_notes.cmd_paths.extend(words)
            if cur_cmd != cmd_slice:
                edits.append((cmd_start, cmd_end, cur_cmd))
                notes.extend_from(sub_notes)
                return
            j = 0
            found = None
            while j < len(args):
                val = args[j].value
                low = val.lower()
                if low in ("/c", "/k", "//c", "//k", "-c", "-k"):
                    found = j + 1 if j + 1 < len(args) else None
                    break
                if val.startswith(("/", "-")) and "/" not in val[1:] and "\\" not in val:
                    j += 1
                    continue
                break
            if found is None:
                return
            idx = idx + 1 + found
            continue
        if stem in _POSIX_SHELLS:
            try:
                from kimix_native.shell_compat.bash_core import _SHELL_VALUE_OPTIONS
            except ImportError:  # pragma: no cover
                _SHELL_VALUE_OPTIONS = frozenset(
                    {"-o", "+o", "-O", "+O", "--rcfile", "--init-file"}
                )
            skip_next = False
            for j, tok in enumerate(args):
                if skip_next:
                    skip_next = False
                    continue
                if tok.value == "--":
                    return
                if tok.value in _SHELL_VALUE_OPTIONS:
                    skip_next = True
                    continue
                if _POSIX_C_OPT_RE.match(tok.value):
                    if j + 1 < len(args):
                        _rewrite_pwsh_operand(
                            args[j + 1], "posix", edits, notes, depth, max_depth
                        )
                    return
                if tok.value.startswith(("-", "+")):
                    continue
                return
            return
        if stem in _PWSH_SHELLS:
            skip_next = False
            for j, tok in enumerate(args):
                if skip_next:
                    skip_next = False
                    continue
                low = tok.value.lower()
                if low in _PWSH_REFUSED_OPTS:
                    return
                if low in _PWSH_COMMAND_OPTS:
                    if j + 1 < len(args):
                        _rewrite_pwsh_operand(
                            args[j + 1], "pwsh", edits, notes, depth, max_depth
                        )
                    return
                if low in _PWSH_VALUE_OPTS:
                    skip_next = True
                    continue
                if low.startswith(("-", "/")):
                    continue
                return
            return
        return


def _rewrite_pwsh_operand(
    tok: _PwshToken,
    dialect: str,
    edits: List[Edit],
    notes: _Notes,
    depth: int,
    max_depth: int,
) -> None:
    if depth >= max_depth or not tok.quote or not tok.value:
        return
    if dialect == "pwsh":
        sub = _apply_pwsh_passes(tok.value, depth=depth + 1, max_depth=max_depth)
    else:
        sub = _apply_posix_passes(tok.value, depth=depth + 1, max_depth=max_depth)
    if sub is None or sub.command == tok.value:
        return
    requoted = _requote_pwsh(sub.command, tok.quote)
    if requoted is None:
        return
    edits.append((tok.start, tok.end, requoted))
    _merge_notes(
        notes,
        flag_fixes=sub.native_flag_fixes,
        cmd_string_fixes=sub.cmd_command_string_fixes,
        cmd_path_fixes=sub.cmd_path_fixes,
        pwsh_fixes=sub.pwsh_fixes,
    )


def _apply_pwsh_passes(
    source: str,
    *,
    depth: int,
    max_depth: int,
) -> Optional[NestedShellResult]:
    if not source or depth > max_depth:
        return None
    cur = source
    notes = _Notes()

    try:
        from kimix_native.shell_compat.pwsh_fix import fix_pwsh_command

        pwsh_res = fix_pwsh_command(cur)
        if pwsh_res is not None and pwsh_res.changed and pwsh_res.command != cur:
            cur = pwsh_res.command
            notes.pwsh.append(pwsh_res.warning)
    except ImportError:  # pragma: no cover
        pass

    if depth < max_depth and _NESTED_GATE_RE.search(cur) is not None:
        edits: List[Edit] = []
        sub_notes = _Notes()
        for stmt in _iter_pwsh_statements(cur):
            _handle_pwsh_statement(stmt, cur, edits, sub_notes, depth, max_depth)
        if edits:
            fixed = _apply_edits(cur, edits)
            if fixed != cur:
                cur = fixed
                notes.extend_from(sub_notes)

    if cur == source:
        return None
    return notes.to_result(cur)


# ── public entry point ───────────────────────────────────────────────────────


def nested_shell_fix(
    source: str,
    *,
    _depth: int = 0,
    _max_depth: int = _MAX_NESTED_DEPTH,
) -> Optional[NestedShellResult]:
    """Recursively repair nested shell commands of any supported dialect.

    Returns a :class:`NestedShellResult` when at least one nested shell command
    changed, else ``None`` (preserving byte-for-byte pass-through identity).
    """
    return _scan_posix_nested(source, depth=_depth, max_depth=_max_depth)
