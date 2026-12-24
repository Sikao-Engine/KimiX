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
        if ch in (";", "|", "&"):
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


def suggest_failure_hint(
    output: str, command: str = "", cwd: str | Path | None = None
) -> str | None:
    """Return a "did you mean" hint for a missing-path failure, else ``None``.

    Parses ``<cmd>: <path>: No such file or directory`` lines and compares the
    basename against the entries of the directory it was looked up in.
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
