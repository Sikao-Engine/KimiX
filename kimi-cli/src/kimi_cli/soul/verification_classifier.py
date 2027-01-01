"""Result-aware objective verification classifier.

Inspects BOTH sides of each tool call in a turn:

* the assistant's ``ToolCall`` (tool name + JSON arguments), and
* the paired ``role == "tool"`` result message (matched by
  ``tool_call.id == msg.tool_call_id``).

Only a *passing* verification invocation that ran AFTER the last code edit
counts as verification. Trivial shell commands (``echo``/``ls``/``git status``
…), failed/non-zero/timed-out results, unpaired calls, and ``todo_list``
alone never satisfy code-edit verification. Docs-only edits (markdown/txt)
need no test run at all.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson
import regex as re

from kimi_cli.soul.tool_taxonomy import (
    COMMAND_PARAM_KEYS,
    EDIT_TOOLS,
    EXECUTION_TOOLS,
    PATH_PARAM_KEYS,
    is_code_edit_path,
)
from kosong.message import Message, TextPart

__all__ = [
    "VerificationCheck",
    "TurnVerificationAnalysis",
    "analyze_turn_verification",
    "classify_execution",
    "classify_turn_verification",
    "edit_paths_from_args",
    "explicit_check_targets",
    "extract_exit_code",
    "is_shell_verification_command",
    "is_python_verification_code",
    "is_result_error",
    "summarize_turn_checks",
]


@dataclass(slots=True)
class VerificationCheck:
    """One objective verification invocation and its outcome."""

    tool: str
    command: str
    passed: bool
    exit_code: int | None
    position: int
    timestamp: float = field(default_factory=time.time)
    files: tuple[str, ...] = ()
    detail: str = ""
    error: str | None = None
    tool_call_id: str = ""

    def evidence(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "command": self.command,
            "exit_code": self.exit_code,
            "passed": self.passed,
            "timestamp": self.timestamp,
            "files": list(self.files),
        }


@dataclass(slots=True)
class TurnVerificationAnalysis:
    """Structured result of classifying a turn's edits and verifications."""

    has_code_edits: bool = False
    edited_paths: tuple[str, ...] = ()
    code_edited_paths: tuple[str, ...] = ()
    passing_verifications: list[VerificationCheck] = field(default_factory=list)
    failing_verifications: list[VerificationCheck] = field(default_factory=list)
    last_edit_pos: int = -1
    last_passing_verification_pos: int = -1

    @property
    def has_verification_after_last_edit(self) -> bool:
        return self.last_passing_verification_pos > self.last_edit_pos

    @property
    def latest_failing_verification(self) -> VerificationCheck | None:
        if not self.failing_verifications:
            return None
        return max(self.failing_verifications, key=lambda c: c.position)

    @property
    def active_failing_verifications(self) -> list[VerificationCheck]:
        """Failures not superseded by a later edit or a later passing check."""
        cutoff = max(self.last_edit_pos, self.last_passing_verification_pos)
        return [c for c in self.failing_verifications if c.position > cutoff]

    @property
    def latest_active_failing_verification(self) -> VerificationCheck | None:
        active = self.active_failing_verifications
        if not active:
            return None
        return max(active, key=lambda c: c.position)


# ---------------------------------------------------------------------------
# Argument parsing helpers
# ---------------------------------------------------------------------------

def parse_tool_arguments(arguments: str | None) -> dict[str, Any]:
    if not arguments:
        return {}
    try:
        data = orjson.loads(arguments)
    except (orjson.JSONDecodeError, TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _first_str(args: dict[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _patch_target_paths(patch_text: str) -> list[str]:
    """Extract target file paths from a unified diff ``patch`` payload."""
    paths: list[str] = []
    pending_old: str | None = None
    for raw_line in patch_text.splitlines():
        if raw_line.startswith("--- "):
            token = raw_line[4:].split("\t", 1)[0].strip()
            if token.startswith(("a/", "b/")):
                token = token[2:]
            pending_old = None if token == "/dev/null" else token
        elif raw_line.startswith("+++ "):
            token = raw_line[4:].split("\t", 1)[0].strip()
            if token.startswith(("a/", "b/")):
                token = token[2:]
            target = pending_old if token == "/dev/null" else token
            if target and target not in paths:
                paths.append(target)
            pending_old = None
    return paths


def edit_paths_from_args(args: dict[str, Any], tool_name: str) -> list[str]:
    """Use the same paths for the gate, dispatch snapshots and working state."""
    paths: list[str] = []
    for key in (*PATH_PARAM_KEYS, "file", "target_file"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            paths.append(value.strip())
        elif isinstance(value, (list, tuple)):
            paths.extend(v.strip() for v in value if isinstance(v, str) and v.strip())
    if tool_name.lower() in ("apply_patch", "applypatch", "apply_patch_tool"):
        patch = _first_str(args, ("patch", "diff", "input")) or ""
        paths.extend(_patch_target_paths(patch))
        paths.extend(re.findall(
            r"^\*\*\* (?:Add|Update|Delete) File:\s*(.+?)\s*$", patch, re.MULTILINE,
        ))
    return list(dict.fromkeys(paths))


# ---------------------------------------------------------------------------
# Shell command classification
# ---------------------------------------------------------------------------

# Commands that are read-only / trivial and can never verify code edits.
_TRIVIAL_COMMAND_TOKENS: frozenset[str] = frozenset(
    {
        "echo",
        "ls",
        "dir",
        "pwd",
        "cd",
        "chdir",
        "cat",
        "type",
        "head",
        "tail",
        "more",
        "less",
        "git",
        "mkdir",
        "md",
        "rm",
        "rmdir",
        "del",
        "cp",
        "copy",
        "mv",
        "move",
        "touch",
        "sleep",
        "start-sleep",
        "true",
        "false",
        ":",
        "printf",
        "write-output",
        "write-host",
        "get-childitem",
        "gci",
        "get-content",
        "gc",
        "tree",
        "set",
        "export",
        "source",
    }
)

# Verification executables recognized by their leading token.
_DIRECT_VERIFICATION_TOKENS: frozenset[str] = frozenset(
    {
        "pytest",
        "py.test",
        "unittest",
        "py_compile",
        "compileall",
        "ruff",
        "mypy",
        "pyright",
        "basedpyright",
        "flake8",
        "pylint",
        "pytype",
        "tox",
        "nox",
        "tsc",
        "eslint",
        "jest",
        "vitest",
        "mocha",
        "ava",
        "tap",
        "jasmine",
        "karma",
        "stylelint",
        "oxlint",
        "biome",
        "ctest",
        "invoke-pester",
        "pester",
    }
)

_PYTHON_MODULE_VERIFY: frozenset[str] = frozenset(
    {
        "pytest",
        "unittest",
        "py_compile",
        "compileall",
        "mypy",
        "ruff",
        "flake8",
        "pylint",
        "pyright",
        "doctest",
        "nose",
    }
)

_JS_MANAGERS = frozenset({"npm", "pnpm", "yarn", "bun"})
_JS_VERIFY_SCRIPTS = frozenset(
    {"test", "tests", "build", "check", "lint", "typecheck", "type-check", "verify"}
)
_CARGO_VERIFY = frozenset({"test", "check", "clippy", "build", "nextest"})
_GO_VERIFY = frozenset({"test", "vet", "build"})
_MAKE_VERIFY = frozenset({"test", "check", "verify", "lint"})
_XMAKE_VERIFY = frozenset({"build", "test", "check"})
_DOTNET_VERIFY = frozenset({"test", "build", "check"})
_PYTHON_RUNNERS = frozenset({"python", "python3", "py"})
_SCRIPT_RUNNERS = frozenset({"uv", "poetry", "pdm", "pipenv"})
_WRAPPER_TOKENS = frozenset({"rtk", "npx", "bunx", "pnpx", "pipx"})

_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_PS_ENV_ASSIGN_RE = re.compile(r"^\$env:[A-Za-z_][A-Za-z0-9_]*=.*$", re.IGNORECASE)
_TOKEN_RE = re.compile(r'"([^"]*)"|\'([^\']*)\'|(\S+)')
_VAR_REF_RE = re.compile(r"^\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?$")
_POSIX_VAR_ASSIGN_RE = re.compile(
    r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=('[^']*'|\"[^\"]*\"|[^\s;&|]+)"
)
_PS_VAR_ASSIGN_RE = re.compile(
    r"^\s*\$([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:'([^']*)'|\"([^\"]*)\"|([^\s;&|]+))"
)

_NODE_RUNNERS: frozenset[str] = frozenset({"node", "nodejs", "deno", "bun"})
_NODE_VERIFY_KEYWORDS: tuple[str, ...] = (
    "jest",
    "vitest",
    "mocha",
    "ava",
    "tap",
    "jasmine",
    "eslint",
    "tsc",
    "test",
    "spec",
    "check",
    "verify",
    "repro",
    "smoke",
)
_GRADLE_MVN_VERIFY: frozenset[str] = frozenset(
    {
        "test",
        "check",
        "verify",
        "build",
        "package",
        "install",
        "integration-test",
        "surefire:test",
        "failsafe:integration-test",
    }
)
_MVN_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-f",
        "--file",
        "-s",
        "--settings",
        "-gs",
        "-pl",
        "--projects",
        "-t",
        "-p",
        "--project-dir",
        "-x",
        "--tests",
    }
)
_SCRIPT_VERIFY_RE = re.compile(
    r"(^|[._/-])(test|tests|doctest|check|checks|verify|smoke)([._-]|$)"
)
_PYTHON_SCRIPT_VERIFY_KEYWORDS = ("test", "check", "verify", "smoke", "repro", "doctest", "syntax_check")
_PY_INLINE_MARKERS = (
    r"\bassert\b",
    r"\bpytest\b",
    r"\bunittest\b",
    r"\bpy_compile\b",
    r"ast\.parse",
    r"\bdoctest\b",
    r"\bsys\.exit\b",
    r"raise\s+AssertionError",
)
_NODE_INLINE_MARKERS = (
    r"\bassert\b",
    r"expect\s*\(",
    r"strictEqual",
    r"deepEqual",
    r"deepStrictEqual",
    r"process\.exit",
    r"throw\s+new\s+Error",
    r"console\.assert",
)


def _split_shell_segments_safe(command: str, *, operators: list[str] | None = None) -> list[str]:
    """Split *command* on top-level ``&&``/``||``/``;``/``|``/newlines.

    Quote- and heredoc-aware: separators inside single/double quotes,
    PowerShell here-strings (``@'...'@`` / ``@"..."@``) and POSIX heredocs
    (``<<'EOF' ... EOF`` / ``<<-EOF ... EOF``) never split.  A heredoc body
    stays attached to the segment that owns its ``<<`` marker.
    """
    segments: list[str] = []
    buf: list[str] = []
    i, n = 0, len(command)
    quote: str | None = None
    pending_heredocs: list[tuple[str, bool]] = []
    pending_newline = False
    while i < n:
        ch = command[i]
        if quote is None and ch == "#" and (not buf or command[i - 1].isspace()):
            # A comment can contain apparent operators or runner names.
            end = command.find("\n", i)
            i = n if end == -1 else end
            continue
        if pending_newline and not ch.isspace():
            if operators is not None:
                operators.append("\n")
            pending_newline = False
        # PowerShell here-string start (@' / @")
        if quote is None and ch == "@" and i + 1 < n and command[i + 1] in ("'", '"'):
            q = command[i + 1]
            end_marker = q + "@"
            idx = command.find(end_marker, i + 2)
            if idx == -1:
                buf.append(command[i:])
                i = n
            else:
                stop = idx + len(end_marker)
                buf.append(command[i:stop])
                i = stop
            continue
        # POSIX heredoc marker (ignore bash here-string <<<)
        if (
            quote is None
            and command.startswith("<<", i)
            and not command.startswith("<<<", i)
            and (i == 0 or command[i - 1] != "<")
        ):
            j = i + 2
            strip_tabs = False
            if j < n and command[j] == "-":
                strip_tabs = True
                j += 1
            while j < n and command[j] in " \t":
                j += 1
            delim_chars: list[str] = []
            while j < n and command[j] not in " \t\r\n;&|<>":
                c = command[j]
                if c in ("'", '"'):
                    q = c
                    j += 1
                    while j < n and command[j] != q:
                        delim_chars.append(command[j])
                        j += 1
                    if j < n:
                        j += 1
                elif c == "\\" and j + 1 < n:
                    delim_chars.append(command[j + 1])
                    j += 2
                else:
                    delim_chars.append(c)
                    j += 1
            delim = "".join(delim_chars)
            if delim:
                pending_heredocs.append((delim, strip_tabs))
            buf.append(command[i:j])
            i = j
            continue
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < n:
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
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(command[i + 1])
            i += 2
            continue
        if ch == "\n":
            buf.append(ch)
            i += 1
            if pending_heredocs:
                for delim, strip_tabs in pending_heredocs:
                    while i < n:
                        nl = command.find("\n", i)
                        line_end = n if nl == -1 else nl
                        line = command[i:line_end]
                        buf.append(line)
                        i = line_end
                        if i < n:
                            buf.append("\n")
                            i += 1
                        candidate = line.lstrip("\t") if strip_tabs else line
                        if candidate.rstrip("\r") == delim:
                            break
                pending_heredocs = []
            # Newlines separate commands just like semicolons. A simple
            # variable assignment before the runner is setup, and a newline
            # immediately following && or | only continues that expression.
            line = "".join(buf).strip()
            if line:
                pending_newline = operators is not None and not (
                    _POSIX_VAR_ASSIGN_RE.fullmatch(line) or _PS_VAR_ASSIGN_RE.fullmatch(line)
                )
                segments.append(line)
            buf = []
            continue
        if ch == ";":
            if operators is not None:
                operators.append(ch)
            segments.append("".join(buf))
            buf = []
            i += 1
            continue
        if ch == "|":
            if operators is not None:
                operators.append(ch)
            segments.append("".join(buf))
            buf = []
            i += 2 if i + 1 < n and command[i + 1] == "|" else 1
            continue
        if ch == "&" and i + 1 < n and command[i + 1] == "&":
            segments.append("".join(buf))
            buf = []
            i += 2
            continue
        buf.append(ch)
        i += 1
    segments.append("".join(buf))
    return [seg.strip() for seg in segments if seg.strip()]


def _extract_shell_vars(segments: Sequence[str]) -> dict[str, str]:
    """Capture simple variable assignments (``PY=/path``, ``$py = '...'``)."""
    table: dict[str, str] = {}
    for seg in segments:
        match = _POSIX_VAR_ASSIGN_RE.match(seg)
        if match:
            value = match.group(2).strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            table[match.group(1)] = value
            continue
        match = _PS_VAR_ASSIGN_RE.match(seg)
        if match:
            value = match.group(2) or match.group(3) or match.group(4) or ""
            table[match.group(1)] = value
    return table


def _lookup_shell_var(name: str, shell_vars: dict[str, str] | None) -> str | None:
    if not shell_vars:
        return None
    if name in shell_vars:
        return shell_vars[name]
    lowered = name.lower()
    for key, value in shell_vars.items():
        if key.lower() == lowered:
            return value
    return None


def _resolve_var_token(token: str, shell_vars: dict[str, str] | None) -> str:
    """Expand a leading ``$VAR`` / ``${VAR}`` / ``"$VAR"`` token if known."""
    raw = token.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        raw = raw[1:-1]
    match = _VAR_REF_RE.match(raw)
    if not match:
        return token
    value = _lookup_shell_var(match.group(1), shell_vars)
    return value if value else token


def _tokenize_segment(segment: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(segment):
        token = match.group(1) or match.group(2) or match.group(3) or ""
        if token:
            tokens.append(token)
    return tokens


def _norm_token(token: str) -> str:
    token = token.strip().strip("\"'").replace("\\", "/")
    base = token.rsplit("/", 1)[-1].lower()
    for suffix in (".exe", ".cmd", ".bat", ".ps1"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return base


def _strip_leading_noise(
    tokens: list[str], shell_vars: dict[str, str] | None = None
) -> list[str]:
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        # PowerShell call operator (`& 'python.exe' ...`) / dot-sourcing.
        if tok in ("&", ".") and i + 1 < len(tokens):
            i += 1
            continue
        if tok.startswith("&") and len(tok) > 2 and tok[1] in ("'", '"'):
            tokens = [tok[1:], *tokens[i + 1 :]]
            i = 0
            continue
        if _ENV_ASSIGN_RE.match(tok) or _PS_ENV_ASSIGN_RE.match(tok):
            i += 1
            continue
        norm = _norm_token(tok)
        if norm in ("time", "command", "env", "call"):
            i += 1
            # `env FOO=1 cmd` — skip following env assignments.
            while i < len(tokens) and (
                _ENV_ASSIGN_RE.match(tokens[i]) or _PS_ENV_ASSIGN_RE.match(tokens[i])
            ):
                i += 1
            continue
        if norm == "set" and i + 1 < len(tokens):
            # `set -e` / `set -euo pipefail`: not a verification command.
            return []
        if tok.startswith("$"):
            resolved = _resolve_var_token(tok, shell_vars)
            if resolved != tok:
                tokens = [resolved, *tokens[i + 1 :]]
                i = 0
                continue
        break
    return tokens[i:]


def _command_matches_configured(command: str, configured_commands: Sequence[str]) -> bool:
    if not configured_commands:
        return False
    normalized = " ".join(command.split()).lower()
    if not normalized:
        return False
    for raw in configured_commands:
        if not isinstance(raw, str):
            continue
        candidate = " ".join(raw.split()).lower()
        if candidate and (normalized == candidate or normalized.startswith(candidate + " ")):
            return True
    return False


def _contains_any(text: str, patterns: Sequence[str]) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def _python_inline_code(rest_norm: Sequence[str]) -> bool:
    """True when the *python* interpreter itself runs inline code via ``-c``.

    Only a ``-c`` that comes before any script path / ``-m <module>`` belongs
    to the interpreter.  A ``-c`` after ``-m`` (``python -m pytest -c
    pyproject.toml``) or after a script (``python manage.py test -c settings``)
    is an argument of that program: treating it as inline code sent those
    real runner commands down the ``_PY_INLINE_MARKERS`` path and classified
    them as *not* a verification.
    """
    value_flags = ("-W", "-X", "-Q")
    idx = 0
    while idx < len(rest_norm):
        tok = rest_norm[idx]
        if tok == "-c" or (tok.startswith("-c") and len(tok) > 2):
            return True
        if tok in ("-m", "-"):
            return False
        if tok in value_flags:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return False  # first positional token is a script path
    return False


def _invocation_tokens(
    segment: str, shell_vars: dict[str, str] | None = None
) -> list[str]:
    """Unwrap known runners without executing or expanding the command."""
    raw = _tokenize_segment(segment)
    tokens = _strip_leading_noise(raw, shell_vars)
    if tokens and tokens[0].replace("\\", "/").rsplit("/", 1)[-1].lower() in ("cmd", "cmd.exe"):
        # /C consumes the original remainder. Rejoining tokenized words here
        # loses the distinction between a quoted executable and a quoted line.
        i = 1
        while i < len(tokens) and tokens[i].lower() in ("/d", "/s", "/q", "/v:off"):
            i += 1
        if i >= len(tokens) or tokens[i].lower() not in ("/c", "//c"):
            return []
        matches = [m for m in _TOKEN_RE.finditer(segment) if any(m.groups())]
        payload = segment[matches[len(raw) - len(tokens) + i].end():].strip()
        if not payload:
            return []
        # cmd /s /c ""C:\Program Files\tool.exe" args", or a whole
        # command quoted for Bash. Leave "path with spaces" args intact.
        if payload[0] in "\"'" and payload[-1] == payload[0] and (
            payload.startswith('""') or len(_tokenize_segment(payload)) == 1
            or r'\"' in payload
        ):
            payload = payload[1:-1].replace(r'\"', '"')
        if payload.count('"') % 2 or any(c in payload for c in ("^", "&", "|", "\n")):
            return []
        tokens = _strip_leading_noise(_tokenize_segment(payload))

    # Explicit trailing/leading wrappers.
    while tokens:
        head = _norm_token(tokens[0])
        if head in _WRAPPER_TOKENS:
            tokens = tokens[1:]
            # Skip wrapper flags (e.g. `npx --yes jest`).
            while tokens and tokens[0].startswith("-"):
                tokens = tokens[1:]
            continue
        if head in _SCRIPT_RUNNERS:
            rest = tokens[1:]
            # Skip runner-level flags before the subcommand (e.g. `uv run --no-sync pytest`).
            idx = 0
            while idx < len(rest) and rest[idx].startswith("-"):
                idx += 1
            rest = rest[idx:]
            if rest and _norm_token(rest[0]) == "run":
                tokens = rest[1:]
                # Skip flags after `run` (e.g. `uv run --no-sync pytest -q`).
                while tokens and tokens[0].startswith("-"):
                    tokens = tokens[1:]
                continue
            return []
        if head in ("run",) and len(tokens) > 1:
            tokens = tokens[1:]
            continue
        break
    return tokens


def _segment_is_verification(
    segment: str, *, shell_vars: dict[str, str] | None = None
) -> bool:
    tokens = _invocation_tokens(segment, shell_vars)
    if not tokens:
        return False

    head = _norm_token(tokens[0])
    rest = tokens[1:]
    rest_norm = [_norm_token(tok) for tok in rest]
    has_heredoc = "<<" in segment

    if any(flag in rest for flag in ("--help", "--version", "--collect-only", "--co", "--dry-run")):
        return False

    if head in _DIRECT_VERIFICATION_TOKENS:
        return True

    if head in _PYTHON_RUNNERS:
        if _python_inline_code(rest_norm) or has_heredoc:
            # Inline code (`python -c` / `python - <<EOF`): only real
            # assertion / test-runner evidence counts.  Falling through to
            # the filename-keyword scan below classified any heredoc that
            # merely printed something after a comment like "# test ..."
            # as a verification run (kimix_defection.md K-1: exploration
            # probes were treated as repeated verification).
            return _contains_any(segment, _PY_INLINE_MARKERS)
        for idx, tok in enumerate(rest_norm):
            if tok == "-m" and idx + 1 < len(rest_norm):
                if rest_norm[idx + 1] in _PYTHON_MODULE_VERIFY:
                    return True
            if tok.endswith("syntax_check.py") or tok.endswith("syntax_check"):
                return True
            if tok.endswith(".py") and any(
                keyword in tok for keyword in _PYTHON_SCRIPT_VERIFY_KEYWORDS
            ):
                return True
        for raw_tok in rest:
            if raw_tok.startswith("-"):
                continue
            normalized_path = raw_tok.replace("\\", "/").lower()
            if _SCRIPT_VERIFY_RE.search(normalized_path):
                return True
        return False

    if head in _NODE_RUNNERS:
        if "--check" in rest_norm or "-c" in rest_norm or "--test" in rest_norm:
            return True
        if "-e" in rest or "--eval" in rest_norm or has_heredoc:
            # Same inline-code rule as Python: markers only.
            return _contains_any(segment, _NODE_INLINE_MARKERS)

        for raw_tok in rest:
            if raw_tok.startswith("-"):
                continue
            lowered = raw_tok.replace("\\", "/").lower()
            if any(keyword in lowered for keyword in _NODE_VERIFY_KEYWORDS):
                return True
        return False

    if head in _JS_MANAGERS:
        words = [tok for tok in rest_norm if not tok.startswith("-")]
        if not words:
            return False
        first = words[0]
        if first in _JS_VERIFY_SCRIPTS:
            return True
        if first == "run" and len(words) > 1 and words[1] in _JS_VERIFY_SCRIPTS:
            return True
        return False

    if head == "cargo":
        words = [tok for tok in rest_norm if not tok.startswith("-")]
        return bool(words and words[0] in _CARGO_VERIFY)

    if head == "go":
        words = [tok for tok in rest_norm if not tok.startswith("-")]
        return bool(words and words[0] in _GO_VERIFY)

    if head in ("make", "gmake", "mingw32-make", "nmake"):
        words = [tok for tok in rest_norm if not tok.startswith("-")]
        return bool(words and words[0] in _MAKE_VERIFY)

    if head == "xmake":
        words = [tok for tok in rest_norm if not tok.startswith("-")]
        return bool(words and words[0] in _XMAKE_VERIFY)

    if head in ("gradle", "gradlew", "mvn", "mvnw"):
        return _gradle_mvn_is_verification(rest)

    if head == "dotnet":
        words = [tok for tok in rest_norm if not tok.startswith("-")]
        return bool(words and words[0] in _DOTNET_VERIFY)

    # `./run_tests.sh`, `bin/test`, `bin/doctest`, `test_suite.py`, ...
    if (
        head.startswith("./")
        or "/" in tokens[0]
        or tokens[0].startswith("./")
        or head.endswith(".py")
        or head.endswith(".sh")
    ):
        if _SCRIPT_VERIFY_RE.search(head):
            return True

    return False


def _gradle_mvn_is_verification(args: Sequence[str]) -> bool:
    """True when a Maven/Gradle invocation runs a verify/test goal."""
    rest_norm = [arg.lower() for arg in args]
    for i, tok in enumerate(rest_norm):
        if re.fullmatch(r"-d(?:skiptests|maven\.test\.skip(?:\.exec)?)(?:=(?!false$).*)?", tok):
            return False
        if (tok in ("-x", "--exclude-task") and i + 1 < len(rest_norm)
                and rest_norm[i + 1].split(":")[-1] == "test"):
            return False
        if tok in ("-xtest", "--exclude-task=test", "-m"):
            return False
    idx = 0
    while idx < len(rest_norm):
        tok = rest_norm[idx]
        if tok.startswith("-"):
            if tok in _MVN_VALUE_FLAGS or args[idx] == "-b":
                idx += 2
                continue
            idx += 1
            continue
        if tok in _GRADLE_MVN_VERIFY or tok.endswith(":test") or tok.endswith(":check"):
            return True
        idx += 1
    return False


def is_shell_verification_command(
    command: str | None,
    *,
    configured_commands: Sequence[str] = (),
) -> bool:
    """True when *command* invokes a real verification tool/command.

    Trivial commands (``echo``/``ls``/``git status``/…) are never verification,
    even when their arguments mention ``pytest`` (``echo pytest``) or when a
    trivial string is configured.
    """
    if not command or not command.strip():
        return False
    command = command.strip()
    segments = _split_shell_segments_safe(command)
    if not segments:
        return False
    shell_vars = _extract_shell_vars(segments)

    leading_tokens = [
        _norm_token(tokens[0])
        for seg in segments if (tokens := _invocation_tokens(seg, shell_vars))
    ]
    if all(tok in _TRIVIAL_COMMAND_TOKENS for tok in leading_tokens):
        return False

    if _command_matches_configured(command, configured_commands):
        return True
    for seg in segments:
        if _command_matches_configured(seg, configured_commands):
            return True
    return any(
        _segment_is_verification(seg, shell_vars=shell_vars) for seg in segments
    )


def is_python_verification_code(
    code: str | None,
    edited_paths: Sequence[str] = (),
) -> bool:
    """True when python-tool *code* is a real verification (not a print no-op)."""
    if not code or not code.strip():
        return False
    stripped = code.strip()
    if re.search(r"\bassert\b", stripped):
        return True
    if any(
        marker in stripped
        for marker in ("pytest", "unittest", "py_compile", "compileall", "doctest")
    ):
        return True
    if "ast.parse" in stripped or re.search(r"\bcompile\s*\(", stripped):
        return True
    for path in edited_paths:
        if not path:
            continue
        stem = Path(str(path).replace("\\", "/")).stem
        if not stem or stem == "__init__":
            continue
        escaped = re.escape(stem)
        if re.search(rf"\b(?:import|from)\s+{escaped}\b", stripped):
            return True
        if re.search(rf"(?:import_module|__import__)\s*\(\s*['\"]{escaped}", stripped):
            return True
        if str(path) in stripped and re.search(r"runpy|exec\s*\(", stripped):
            return True
    return False


def explicit_check_targets(command: str) -> list[str]:
    """Only literal file operands of known checkers, never guessed dependencies."""
    if len(_split_shell_segments_safe(command)) != 1 or "\n" in command:
        return []
    tokens = _invocation_tokens(command)
    if len(tokens) >= 3 and _norm_token(tokens[0]) in _PYTHON_RUNNERS and tokens[1] == "-m":
        tokens = tokens[2:]
    if not tokens:
        return []
    checker = _norm_token(tokens[0])
    args = tokens[1:]
    if checker == "ruff" and args[:1] == ["check"]:
        args = args[1:]
    elif checker not in ("py_compile", "pytest", "py.test", "mypy", "pyright", "flake8"):
        return []
    # Unknown switches could consume an operand (config file, output, etc.).
    if any(arg.startswith("-") and arg not in ("-q", "-v", "--quiet", "--verbose") for arg in args):
        return []
    return [arg for arg in args if arg.endswith((".py", ".pyi")) and not re.search(r"[$*?<>]", arg)]


@dataclass(frozen=True, slots=True)
class CheckResult:
    passed: bool
    inconclusive: bool = False
    test_count: int | None = None


@dataclass(frozen=True, slots=True)
class ExecutionReceipt:
    verification: bool
    exit_code: int | None
    result: CheckResult
    match_expectation: str | None = None


def classify_execution(
    tool_name: str,
    command: str,
    text: str,
    return_value: Any,
    *,
    configured_commands: Sequence[str],
    changed_files: Sequence[str],
) -> ExecutionReceipt:
    """One receipt interpretation for retry, convergence and working state."""
    extras = getattr(return_value, "extras", None) or {}
    code = extras["exit_code"] if "exit_code" in extras else extract_exit_code(text)
    is_error = bool(getattr(return_value, "is_error", False))
    expectation = extras.get("match_expectation")
    python = tool_name.lower() == "python"
    if expectation in ("present", "absent"):
        verification = True
    elif python:
        verification = is_python_verification_code(command, changed_files)
    else:
        verification = is_shell_verification_command(
            command, configured_commands=configured_commands
        )
    if verification:
        result = evaluate_check(
            command, text, code, is_error=is_error,
            match_expectation=expectation, require_exit_code=not python,
        )
    else:
        expected = bool(extras.get("expected_exit_reason"))
        result = CheckResult(not is_error and (
            expected or (code in (None, 0) and "Traceback (most recent call last)" not in text)
        ))
    return ExecutionReceipt(verification, code, result, expectation)


def evaluate_check(
    command: str, text: str, exit_code: int | None, *, is_error: bool,
    match_expectation: str | None = None, require_exit_code: bool = True,
) -> CheckResult:
    """Interpret this invocation's receipt, without reading old reports from disk."""
    if match_expectation in ("present", "absent"):
        expected = 0 if match_expectation == "present" else 1
        return CheckResult(not is_error and exit_code == expected)
    if is_error or exit_code not in (0, None) or "Traceback (most recent call last)" in text:
        return CheckResult(False)
    if require_exit_code and exit_code is None:
        return CheckResult(False, inconclusive=True)
    # A pipeline or fallback may mask an earlier failure. A fresh process
    # exit alone cannot establish success for the individual test in it.
    operators: list[str] = []
    segments = _split_shell_segments_safe(command, operators=operators) if require_exit_code else []
    if operators and len(segments) > 1:
        return CheckResult(False, inconclusive=True)
    # CTest can exit zero after printing usage, listing tests or finding no
    # configuration. Require a real result summary before crediting a run.
    tokens = _invocation_tokens(segments[0]) if segments else []
    if tokens and _norm_token(tokens[0]) == "ctest":
        summary = re.search(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", text)
        if not summary:
            return CheckResult(False, inconclusive=True)
        percentage, failures, total = map(int, summary.groups())
        return CheckResult(
            total > 0 and percentage == 100 and failures == 0,
            inconclusive=total == 0,
            test_count=total,
        )
    # Surefire prints per-class counts followed by a combined summary.
    summaries = re.findall(
        r"Tests run:\s*(\d+),\s*Failures:\s*(\d+),\s*Errors:\s*(\d+),\s*Skipped:\s*(\d+)",
        text, re.I,
    )
    if summaries:
        count, failures, errors, skipped = map(int, summaries[-1])
        if failures or errors:
            return CheckResult(False, test_count=count)
        return CheckResult(count > skipped, inconclusive=count <= skipped, test_count=count)
    ran = re.search(r"\bRan (\d+) tests?\b", text)
    if ran:
        count = int(ran[1])
        if re.search(r"(?m)^\s*FAILED\s*\(", text):
            return CheckResult(False, test_count=count)
        skipped = re.search(r"OK \(skipped=(\d+)\)", text)
        empty = count == 0 or (skipped is not None and int(skipped[1]) >= count)
        return CheckResult(not empty, inconclusive=empty, test_count=count)
    # Some wrappers exit zero even when pytest reports both passes and
    # failures. A passing count alone cannot override the failure summary.
    if re.search(r"(?m)^\s*=*\s*(?:\d+ \w+, )*[1-9]\d* (?:failed|errors?)\b", text):
        return CheckResult(False)
    passed = re.search(r"\b(\d+) passed\b", text)
    if passed:
        count = int(passed[1])
        return CheckResult(count > 0, inconclusive=count == 0, test_count=count)
    if re.search(
        r"(?i)\b(?:no tests (?:ran|found|collected|to run)|tests are skipped|"
        r"\d+ skipped|collected 0 items|test (?:SKIPPED|UP-TO-DATE|FROM-CACHE|NO-SOURCE))\b",
        text,
    ):
        return CheckResult(False, inconclusive=True, test_count=0)
    if tokens and _norm_token(tokens[0]) in ("mvn", "mvnw"):
        return CheckResult(False, inconclusive=True)
    return CheckResult(True)


# ---------------------------------------------------------------------------
# Tool result parsing
# ---------------------------------------------------------------------------

_SYSTEM_WRAP_RE = re.compile(r"^<system>(.*)</system>$", re.DOTALL)
_EXIT_CODE_BLOCK_RE = re.compile(r"(?m)^\s*exit_code\s*:\s*(-?\d+)\s*$")
_EXIT_CODE_NULL_RE = re.compile(r"(?m)^\s*exit_code\s*:\s*null\s*$")
_EXIT_CODE_GENERIC_RE = re.compile(
    r"""(?i)(?:["']?exit[_ ]code["']?\s*[:=]\s*|exit code\s+)(-?\d+)"""
)
_TRACEBACK_RE = re.compile(
    r"(?i)(traceback \(most recent call last\)|"
    r"\b(?:AssertionError|ModuleNotFoundError|ImportError|SyntaxError|NameError|"
    r"TypeError|ValueError|RuntimeError|ZeroDivisionError):|"
    r"\b[A-Za-z_][A-Za-z0-9_]*Error:|"
    r"\bFAILED\b|\b[1-9]\d*\s+failed\b)"
)
_TIMEOUT_RE = re.compile(r"(?i)\b(?:timed out|timeout)\b")
_STRUCTURED_VERIFY_TOOL_RE = re.compile(
    r"(?i)(diagnos|lsp|lint|type_?check|check_errors|static_check|verify)"
)
_STRUCTURED_ERROR_RE = re.compile(r"(?i)\b(?:[1-9]\d*)\s+errors?\b")


def _system_message_text(msg: Message) -> str:
    for part in msg.content:
        if not isinstance(part, TextPart):
            continue
        text = part.text.strip()
        match = _SYSTEM_WRAP_RE.match(text)
        if match:
            return match.group(1).strip()
        # A plain first text part that starts with ERROR: is also an error.
        if text[:6].upper() == "ERROR:":
            return text
        break
    return ""


_TRAILING_EXIT_CODE_RE = re.compile(r"^Exit code:\s*(-?\d+)$")


def _last_non_empty_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def is_result_error(msg: Message | None) -> bool:
    """True when the tool result message encodes an error (is_error marker)."""
    if msg is None:
        return False
    system_text = _system_message_text(msg)
    if system_text[:6].upper() == "ERROR:":
        return True
    # Some callers/tests may put the marker in any content part.
    text = msg.extract_text("\n")
    if re.search(r"(?is)<system>\s*ERROR:", text):
        return True
    m_exit = _TRAILING_EXIT_CODE_RE.match(_last_non_empty_line(text))
    if m_exit:
        try:
            return int(m_exit.group(1)) != 0
        except ValueError:
            return False
    return False


def extract_exit_code(text: str) -> int | None:
    """Extract the process exit code from a tool result text/block."""
    if not text:
        return None
    # A trailing `Exit code: N` line (OpenCode/shell layout) wins over any
    # mid-body mention of "exit code 0" in program output.
    m_trailing = _TRAILING_EXIT_CODE_RE.match(_last_non_empty_line(text))
    if m_trailing:
        try:
            return int(m_trailing.group(1))
        except ValueError:
            return None
    match = _EXIT_CODE_BLOCK_RE.search(text)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    if _EXIT_CODE_NULL_RE.search(text):
        return None
    match = _EXIT_CODE_GENERIC_RE.search(text)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def _result_timeout(msg: Message) -> bool:
    system_text = _system_message_text(msg)
    if system_text and _TIMEOUT_RE.search(system_text):
        return True
    # The structured output block may carry `status: timeout` / timed out text.
    text = msg.extract_text("\n")
    return bool(re.search(r"(?im)^\s*status\s*:\s*timeout\b", text))


def _evaluate_result(
    tool_name: str, msg: Message | None, command: str, expectation: str | None,
) -> tuple[bool, int | None, str]:
    """Return ``(passed, exit_code, detail)`` for one verification tool result."""
    if msg is None:
        return False, None, "no result recorded (tool call did not complete)"
    text = msg.extract_text("\n")
    is_error = is_result_error(msg)
    exit_code = extract_exit_code(text)
    timed_out = _result_timeout(msg) or (
        is_error and bool(_TIMEOUT_RE.search(_system_message_text(msg)))
    )
    if timed_out:
        return False, exit_code, "verification timed out"
    if is_error:
        return False, exit_code, "tool reported an error"
    if exit_code is None and _TRACEBACK_RE.search(text):
        return False, None, "result contains an error/traceback marker"
    result = evaluate_check(
        command, text, exit_code, is_error=False, match_expectation=expectation,
        require_exit_code=tool_name.lower() != "python",
    )
    if result.inconclusive:
        return False, exit_code, "no conclusive verification result"
    detail = f"exited with code {exit_code}" if exit_code is not None else "completed without error"
    return result.passed, exit_code, detail


# ---------------------------------------------------------------------------
# Turn analysis
# ---------------------------------------------------------------------------

def summarize_turn_checks(state: dict[str, Any], turn_id: str) -> dict[str, Any]:
    """Summarize the bounded state snapshot independently of gate nudges.

    A later pass resolves only the same command. File-scoped results can
    survive an unrelated edit. Unknown scope needs an unchanged revision.
    """
    if not turn_id or state.get("current_turn_id") != turn_id:
        return {"status": "insufficient_evidence", "checks": []}
    files = state["changed_files"]
    revision = state["edit_revision"]
    edits = {
        path: {"revision": entry["edit_revision"], "artifact_id": entry.get("diff_artifact_id")}
        for path, entry in files.items() if entry.get("turn_id") == turn_id
    }
    checks = [
        c for c in state["checks"] if c.get("turn_id") == turn_id and c.get("verification")
    ]
    current: dict[tuple[str, str], dict[str, Any]] = {}
    for check in checks:
        if check.get("stale"):
            continue
        key = (check["tool"], check["command_id"])
        previous = current.get(key)
        if check.get("inconclusive") and previous and not previous["passed"]:
            continue  # An empty retry cannot resolve a known failure.
        current[key] = check
    decisive = [c for c in current.values() if not c.get("inconclusive")]
    passes = [c for c in decisive if c.get("passed")]
    covered = {path for c in passes for path in c["file_versions"]}
    # A selected suite can report passing cases without mapping any of
    # its tests to edited source. Keep that task result separate from
    # per-file evidence. A file-only check still needs the right targets.
    file_only = all(
        c["file_versions"] or (c["covered_files"] and not c.get("test_count"))
        for c in passes
    )
    partial_scope = file_only and not covered.issuperset(edits)
    if not checks and not state.get("dropped_turn_checks"):
        status = "not_run"
    elif not decisive:
        status = "insufficient_evidence"
    elif not passes:
        status = "failed"
    elif len(passes) != len(current) or state.get("dropped_turn_checks") or partial_scope:
        status = "partial"
    else:
        status = "passed"
    return {
        "status": status,
        "edit_revision": revision,
        "edited_files": edits,
        "checks": list(current.values()),
        "superseded_checks": len(checks) - len(current),
        "truncated": state.get("dropped_turn_checks", False),
    }


def analyze_turn_verification(
    turn_history: Sequence[Message],
    *,
    configured_commands: Sequence[str] = (),
) -> TurnVerificationAnalysis:
    """Classify a turn's edits and objective verification results."""
    analysis = TurnVerificationAnalysis()

    results_by_id: dict[str, Message] = {}
    for msg in turn_history:
        if msg.role == "tool" and msg.tool_call_id:
            results_by_id[msg.tool_call_id] = msg

    edited_paths: list[str] = []
    code_edited_paths: list[str] = []
    position = 0

    for msg in turn_history:
        if msg.role != "assistant" or not msg.tool_calls:
            continue
        for tool_call in msg.tool_calls:
            position += 1
            name = tool_call.function.name
            args = parse_tool_arguments(tool_call.function.arguments)
            result_msg = results_by_id.get(tool_call.id)

            if name in EDIT_TOOLS:
                paths = edit_paths_from_args(args, name)
                if not paths:
                    paths = [""]
                for path in paths:
                    if path and path not in edited_paths:
                        edited_paths.append(path)
                    if is_code_edit_path(path or None, tool_name=name):
                        analysis.has_code_edits = True
                        analysis.last_edit_pos = position
                        if path and path not in code_edited_paths:
                            code_edited_paths.append(path)
                continue

            if name not in EXECUTION_TOOLS and not _STRUCTURED_VERIFY_TOOL_RE.search(name):
                continue

            if name in EXECUTION_TOOLS:
                command = _first_str(args, COMMAND_PARAM_KEYS) or ""
                expectation = args.get("match_expectation") if name == "bash" else None
                if expectation in ("present", "absent"):
                    is_verification = True
                elif name in ("python", "Python"):
                    is_verification = is_python_verification_code(
                        command, code_edited_paths
                    )
                else:
                    is_verification = is_shell_verification_command(
                        command, configured_commands=configured_commands
                    )
                if not is_verification:
                    continue
            else:
                # Structured LSP/diagnostic verification hook.
                command = name
                text = result_msg.extract_text("\n") if result_msg is not None else ""
                if result_msg is None:
                    continue
                has_errors = _STRUCTURED_ERROR_RE.search(text) is not None
                passed = (
                    not is_result_error(result_msg)
                    and not has_errors
                    and bool(
                        re.search(r"(?i)\b0\s+errors?\b|no (?:errors|diagnostics)", text)
                        or extract_exit_code(text) == 0
                    )
                )
                check = VerificationCheck(
                    tool=name,
                    command=command,
                    passed=passed,
                    exit_code=extract_exit_code(text),
                    position=position,
                    detail="diagnostics clean" if passed else "diagnostics reported problems",
                )
                if passed:
                    analysis.passing_verifications.append(check)
                    analysis.last_passing_verification_pos = max(
                        analysis.last_passing_verification_pos, position
                    )
                else:
                    analysis.failing_verifications.append(check)
                continue

            passed, exit_code, detail = _evaluate_result(name, result_msg, command, expectation)
            check = VerificationCheck(
                tool=name,
                tool_call_id=tool_call.id,
                command=command[:400],
                passed=passed,
                exit_code=exit_code,
                position=position,
                files=(
                    tuple(explicit_check_targets(command))
                    if name.lower() != "python" and not (args.get("cwd") or args.get("workdir"))
                    else ()
                ),
                detail=detail,
                error=None if passed else detail,
            )
            if passed:
                analysis.passing_verifications.append(check)
                analysis.last_passing_verification_pos = max(
                    analysis.last_passing_verification_pos, position
                )
            else:
                analysis.failing_verifications.append(check)

    analysis.edited_paths = tuple(edited_paths)
    analysis.code_edited_paths = tuple(code_edited_paths)
    return analysis


# Alias for callers that prefer the classify_* naming.
classify_turn_verification = analyze_turn_verification
