"""Pre-flight path validation and failure suggestions for shell commands.

Defect (kimix_defection.md K-5): 12% of the tool calls in a benchmark run
failed, and the failures cluster on the cheapest mistakes — ``cd`` into a path
that does not exist, or reading a file that is not there.  The shell only
reports those after spawning a process, and the model then retries with a
guess, which costs a full context replay per attempt.  Naming the nearest
existing path in the first answer turns that retry into a hit.

Two entry points, both pure and conservative:

* :func:`preflight_error` — reject an obviously-doomed command before spawn:
  a ``cd <literal>`` into a missing directory (also as the leading segment of
  ``cd <dir> && <rest>``) and a simple ``cat``/``head``/``tail`` of a literal
  missing file.  Variables, globs, ``~``, flags, redirections, pipes and
  anything the tokenizer cannot handle are left to the shell.
* :func:`suggest_failure_hint` — after a real failure, add "did you mean"
  candidates parsed from a ``No such file or directory`` failure line.

Nothing here mutates tool state and nothing raises: a validation error is
returned as a message for the caller to wrap in its own ``ToolError``.
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path

import regex as re

__all__ = ["preflight_error", "suggest_failure_hint", "suggest_recovery_hint"]

#: Commands whose literal operands are files the user expects to exist.
_READ_FILE_COMMANDS: frozenset[str] = frozenset(
    {"cat", "head", "tail", "wc", "nl", "less", "more"}
)

_MAX_SUGGESTIONS = 3
_SIMILARITY_CUTOFF = 55
_GLOB_CHARS = ("*", "?", "[", "{", "}")
_WINDOWS_POSIX_DRIVE_RE = re.compile(r"^/([a-zA-Z])(?:/(.*))?$")
_MISSING_FILE_RE = re.compile(
    r"(?P<who>[^:\n]+):\s*(?P<path>[^:\n]+):\s*No such file or directory",
    re.IGNORECASE,
)


def _split_top_level(command: str) -> list[str]:
    """Split *command* on unquoted ``&&`` / ``||`` / ``;`` / ``|`` / ``&``.

    Returns at least one element.  Quote handling is minimal (single/double
    quotes and backslash escapes) — callers only inspect the first segment and
    bail out on anything ambiguous.
    """
    segments: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    length = len(command)
    while i < length:
        ch = command[i]
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < length:
                buf.append(command[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < length:
            buf.append(command[i : i + 2])
            i += 2
            continue
        two = command[i : i + 2]
        if two in ("&&", "||"):
            segments.append("".join(buf))
            buf = []
            i += 2
            continue
        if ch in (";", "|", "&", "\n"):
            segments.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    segments.append("".join(buf))
    return [seg.strip() for seg in segments]


def _resolve(cwd: Path, target: str) -> Path:
    """Resolve a shell literal *target* against *cwd* (Windows POSIX paths too)."""
    match = _WINDOWS_POSIX_DRIVE_RE.match(target)
    if match and os.name == "nt":
        drive = match.group(1).upper()
        rest = (match.group(2) or "").replace("/", "\\")
        return Path(f"{drive}:\\{rest}") if rest else Path(f"{drive}:\\")
    candidate = Path(target)
    if candidate.is_absolute():
        return candidate
    return cwd / candidate


def _has_shell_syntax(token: str) -> bool:
    """True when *token* is not a plain literal path (expansion, glob, flag).

    Also true for paths the platform cannot resolve from the filesystem here:
    on Windows a Git-Bash/MSYS path (``/dev/null``, ``/tmp/x``, ``/home/...``)
    is not ``<drive>:/dev/null`` — those are shell-virtual and must be left to
    the shell instead of being rejected as missing.
    """
    if not token or token.startswith("-") or token.startswith("~"):
        return True
    if os.name == "nt" and token.startswith("/") and not _WINDOWS_POSIX_DRIVE_RE.match(
        token
    ):
        return True
    return any(ch in token for ch in ("$", "`")) or any(
        c in token for c in _GLOB_CHARS
    )


def _similar_names(name: str, directory: Path) -> list[str]:
    """Return up to ``_MAX_SUGGESTIONS`` entries of *directory* close to *name*."""
    try:
        entries = [entry.name for entry in directory.iterdir()]
    except OSError:
        return []
    if not entries or not name:
        return []
    lowered = {entry.lower(): entry for entry in entries}
    try:
        from rapidfuzz import process

        matches = process.extract(
            name.lower(),
            list(lowered.keys()),
            score_cutoff=_SIMILARITY_CUTOFF,
            limit=_MAX_SUGGESTIONS,
        )
        return [lowered[key] for key, _score, _ in matches]
    except Exception:
        prefix = name.lower()[:1]
        return [entry for entry in entries if entry.lower().startswith(prefix)][
            :_MAX_SUGGESTIONS
        ]


def _format_suggestions(target: str, suggestions: list[str]) -> str:
    if not suggestions:
        return ""
    listed = ", ".join(f"`{name}`" for name in suggestions)
    return f" Did you mean {listed}?"


def _missing_path_message(target: str, resolved: Path, cwd: Path) -> str:
    parent = resolved.parent
    name = resolved.name or target
    suggestions = _similar_names(name, parent)
    hint = _format_suggestions(target, suggestions)
    if not hint and parent != cwd:
        # The parent directory itself is missing: suggest siblings of that
        # parent inside the working directory instead.
        grandparent = parent.parent
        suggestions = _similar_names(parent.name, grandparent)
        hint = _format_suggestions(parent.name or target, suggestions)
    if not hint:
        try:
            dirs = sorted(
                entry.name for entry in cwd.iterdir() if entry.is_dir()
            )[:_MAX_SUGGESTIONS]
        except OSError:
            dirs = []
        hint = _format_suggestions(target, dirs)
    return hint


def _parse_tokens(segment: str) -> list[str] | None:
    try:
        tokens = shlex.split(segment, posix=True)
    except ValueError:
        return None
    return tokens or None


def _validate_cd(target: str, cwd: Path) -> str | None:
    if _has_shell_syntax(target):
        return None
    resolved = _resolve(cwd, target)
    if resolved.is_dir():
        return None
    if resolved.exists():
        return (
            f"`cd {target}` cannot run: that path is a file, not a directory "
            f"({resolved})."
        )
    hint = _missing_path_message(target, resolved, cwd)
    return (
        f"`cd {target}` cannot run: directory does not exist ({resolved}).{hint}"
    )


#: Short/long flags whose *value* is the next argument (never a path).
_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-n", "-c", "-m", "-w", "-l", "--lines", "--bytes", "--max-count", "--width", "--line-length"}
)


def _validate_read_command(command: str, args: list[str], cwd: Path) -> str | None:
    checked = 0
    missing: list[tuple[str, Path]] = []
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg == "--":
            # Everything after `--` is a path operand.
            while index < len(args):
                candidate = args[index]
                index += 1
                if _has_shell_syntax(candidate):
                    continue
                checked += 1
                resolved = _resolve(cwd, candidate)
                if not resolved.exists():
                    missing.append((candidate, resolved))
            break
        if arg in _VALUE_FLAGS:
            index += 1  # skip the flag's value
            continue
        if arg.startswith("-"):
            continue
        if _has_shell_syntax(arg):
            continue
        checked += 1
        resolved = _resolve(cwd, arg)
        if not resolved.exists():
            missing.append((arg, resolved))
    if not missing or checked == 0:
        return None
    descriptions = []
    for arg, resolved in missing:
        hint = _missing_path_message(arg, resolved, cwd)
        if hint:
            descriptions.append(f"`{arg}` does not exist.{hint}")
        else:
            descriptions.append(f"`{arg}` does not exist ({resolved}).")
    return f"`{command}` cannot run: " + " ".join(descriptions)


def preflight_error(command: str, cwd: str | Path | None) -> str | None:
    """Return a message when *command* is doomed before spawn, else ``None``.

    Only literal paths in a simple command are validated; everything else is
    handed to the shell unchanged.
    """
    if not command or cwd is None:
        return None
    text = command.strip()
    if not text or "\n" in text:
        return None
    try:
        work_dir = Path(cwd)
        if not work_dir.is_dir():
            return None
    except OSError:
        return None
    segments = _split_top_level(text)
    first = segments[0] if segments else ""
    if not first:
        return None
    # Redirections/substitutions anywhere in the inspected segment: let the
    # shell decide (the redirect target may be the file being created).
    if any(marker in first for marker in (">", "<", "`", "$(", "$[")):
        return None
    tokens = _parse_tokens(first)
    if not tokens:
        return None
    head = tokens[0]
    rest = tokens[1:]

    if head == "cd":
        if len(rest) != 1:
            return None
        error = _validate_cd(rest[0], work_dir)
        if error is None:
            return None
        if len(segments) == 1:
            # Bare `cd X`: the same error the shell would print, plus a hint.
            return error
        # `cd X && <rest>`: nothing after it runs once `cd` fails.  Any other
        # operator (`;`, `||`, `|`) continues without the directory, so the
        # shell decides.
        tail = text[len(first) :].lstrip()
        return error if tail.startswith("&&") else None

    if len(segments) > 1:
        # Compound command that does not start with a literal `cd`: skip.
        return None
    if head in _READ_FILE_COMMANDS:
        return _validate_read_command(head, rest, work_dir)
    return None


def _normalize_command_path(path: str) -> str:
    """Normalize a literal path operand for created/used comparisons."""
    text = path.strip().strip("'\"").replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    while "//" in text:
        text = text.replace("//", "/")
    return text.casefold() if os.name == "nt" else text


#: ``<<WORD`` / ``<<-WORD`` / ``<<'WORD'`` heredoc operator (not ``<<<``).
_HEREDOC_OPERATOR_RE = re.compile(
    r"(?<!<)<<(?!<)-?\s*['\"]?(?P<delim>[A-Za-z_][A-Za-z0-9_]*)['\"]?"
)


def _mask_heredoc_bodies(text: str) -> str:
    """Mask heredoc body characters with spaces (string length preserved).

    Heredoc bodies are data, never command syntax; masking them keeps every
    offset into the original command valid while hiding body lines (which may
    look like ``cd ...`` or ``mkdir ...``) from the directory analysis.
    """
    if "<<" not in text:
        return text
    chars = list(text)
    pending: list[tuple[str, bool]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        line_start = offset
        offset += len(line)
        stripped = line.rstrip("\r\n")
        if pending:
            delimiter, strip_tabs = pending[0]
            candidate = stripped.lstrip("\t") if strip_tabs else stripped
            if candidate == delimiter:
                pending.pop(0)
            else:
                for index in range(line_start, line_start + len(stripped)):
                    chars[index] = " "
            continue
        for operator in _HEREDOC_OPERATOR_RE.finditer(stripped):
            before = stripped[: operator.start()]
            if before.count("'") % 2 or before.count('"') % 2:
                continue
            pending.append(
                (operator.group("delim"), operator.group(0).startswith("<<-"))
            )
    return "".join(chars)


def _failing_reference_offset(
    command: str, masked: str, raw_path: str, output: str, prefix_end: int
) -> int:
    """Return the offset in *command* of the failing path reference.

    ``bash: line N:`` prefixes on builtin failures (``cd``) locate the exact
    line; otherwise the first occurrence of the reported path outside heredoc
    bodies is used.  ``len(command)`` (the whole command) is returned when no
    occurrence can be located.
    """
    line_match = re.search(r"\bline\s+(\d+)\b", output[:prefix_end])
    if line_match is not None:
        line_number = max(1, int(line_match.group(1)))
        line_start = 0
        current = 1
        for line in command.splitlines(keepends=True):
            if current == line_number:
                break
            line_start += len(line)
            current += 1
        line_end = command.find("\n", line_start)
        if line_end == -1:
            line_end = len(command)
        position = masked.find(raw_path, line_start, line_end)
        if position != -1:
            return position
        if line_start < len(command):
            return line_start
    position = masked.find(raw_path)
    if position != -1:
        return position
    return len(command)


def _command_directory_context(
    command: str, *, limit: int | None = None
) -> tuple[set[str], bool]:
    """Return (directories created by ``mkdir``, whether a ``cd`` precedes *limit*).

    *command* should already have heredoc bodies masked.  Only the prefix
    before *limit* (the failing path reference) is inspected: a ``cd`` or
    ``mkdir`` that runs after the failing command (or inside a heredoc body)
    must not change the verdict.
    """
    text = command or ""
    if limit is not None:
        text = text[:limit]
    created: set[str] = set()
    changed_dir = False
    for segment in _split_top_level(text):
        tokens = _parse_tokens(segment)
        if not tokens:
            continue
        head = tokens[0]
        if head == "mkdir":
            args = tokens[1:]
            index = 0
            while index < len(args):
                arg = args[index]
                index += 1
                if arg == "--":
                    for rest in args[index:]:
                        if not _has_shell_syntax(rest):
                            created.add(_normalize_command_path(rest))
                    break
                if arg.startswith("-"):
                    if arg in ("-m", "--mode"):
                        index += 1
                    continue
                if not _has_shell_syntax(arg):
                    created.add(_normalize_command_path(arg))
        elif head == "cd":
            changed_dir = True
    return created, changed_dir


def suggest_failure_hint(
    output: str, command: str = "", cwd: str | Path | None = None
) -> str | None:
    """Return a "did you mean" hint for a missing-path failure, else ``None``.

    Parses ``<cmd>: <path>: No such file or directory`` lines and compares the
    basename against the entries of the directory it was looked up in.

    When the command itself already created that path (``mkdir -p``) or ran a
    ``cd`` earlier, a relative "does not exist" verdict (and suggestions
    resolved against the original workspace root) would be misleading — e.g.
    ``mkdir -p d && cd d && ... && cd d`` fails because the second ``cd d``
    runs *inside* ``d``.  Those cases get a qualified message instead.
    """
    if not output or cwd is None:
        return None
    try:
        work_dir = Path(cwd)
        if not work_dir.is_dir():
            return None
    except OSError:
        return None
    match = _MISSING_FILE_RE.search(output[:4000])
    if match is None:
        return None
    raw_path = match.group("path").strip().strip("'\"")
    if not raw_path or _has_shell_syntax(raw_path):
        return None
    resolved = _resolve(work_dir, raw_path)
    if resolved.exists():
        return None
    normalized = _normalize_command_path(raw_path)
    is_relative = not (
        raw_path.startswith("/")
        or _WINDOWS_POSIX_DRIVE_RE.match(raw_path) is not None
        or Path(raw_path).is_absolute()
    )
    masked = _mask_heredoc_bodies(command)
    limit = _failing_reference_offset(command, masked, raw_path, output, match.start())
    created, changed_dir = _command_directory_context(masked, limit=limit)
    exact_created = any(normalized == item for item in created)
    inside_created = any(normalized.startswith(item + "/") for item in created)
    if is_relative and (exact_created or inside_created or changed_dir):
        if exact_created:
            return (
                f"`{raw_path}` was not found from the current directory "
                "(the command already created it earlier with `mkdir`; a later "
                "`cd` or relative-path context is likely the mismatch — use an "
                "absolute path or check the directory)."
            )
        if inside_created:
            return (
                f"`{raw_path}` was not found from the current directory "
                "(the path is inside a directory the command created earlier "
                "with `mkdir`; a later `cd` or relative-path context is likely "
                "the mismatch — use an absolute path or check the directory)."
            )
        return (
            f"`{raw_path}` was not found from the current directory "
            "(the command already changed directory earlier, so the path is "
            "relative to that directory rather than the workspace root)."
        )
    suggestions = _similar_names(
        resolved.name or raw_path, resolved.parent if resolved.parent.is_dir() else work_dir
    )
    hint = _format_suggestions(raw_path, suggestions)
    if not hint:
        return None
    return f"`{raw_path}` does not exist.{hint}"


_CLASSWORLDS_RE = re.compile(r"classworlds", re.IGNORECASE)
_GIT_REPO_RE = re.compile(r"not a git repository", re.IGNORECASE)
_JEST_NO_TESTS_RE = re.compile(r"No tests found", re.IGNORECASE)
_JEST_MODULE_RE = re.compile(r"(?:Cannot find module|Cannot find package)", re.IGNORECASE)


def suggest_recovery_hint(output: str, command: str = "") -> str | None:
    """Return a deterministic recovery hint for known environment failures.

    Patterns observed in the benchmark runs (kimix_defection.md defects 6/7):

    * Maven ``classworlds.launcher.Launcher`` ClassNotFoundException — the
      POSIX ``mvn`` shell script hands a POSIX classpath to native java.exe on
      Windows (14 failures over T21-T24);
    * ``fatal: not a git repository`` in a workspace stripped of ``.git`` (4
      failures over T02/T06/T10/T30);
    * jest ``No tests found`` / ``Cannot find module`` (2-3 retries each in
      T25/T27/T28).
    """
    text = output or ""
    hints: list[str] = []
    if _CLASSWORLDS_RE.search(text):
        hints.append(
            "Maven classworlds launcher failure: the POSIX `mvn` script does not "
            "work on Windows; use `cmd //c mvn.cmd ...` instead (do not hand-roll "
            "`java -cp`)."
        )
    if _GIT_REPO_RE.search(text):
        hints.append(
            "This workspace has no `.git` metadata: do not run git commands here."
        )
    if _JEST_NO_TESTS_RE.search(text):
        hints.append(
            "Jest found no tests: pass the test file path explicitly "
            "(`node node_modules/jest/bin/jest.js <path>`) or check the repo's "
            "jest config (testMatch / --testPathIgnorePatterns)."
        )
    elif _JEST_MODULE_RE.search(text) and "jest" in (command or "").lower():
        hints.append(
            "Jest could not load the test/module: use the repo's own jest binary "
            "(`node node_modules/jest/bin/jest.js <path>`), verify the path, and "
            "check whether the file is ESM vs CJS."
        )
    if not hints:
        return None
    return " ".join(hints)
