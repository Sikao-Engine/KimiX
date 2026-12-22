"""Result-aware objective verification classifier (P2 / D2).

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import orjson
import regex as re
from kosong.message import Message, TextPart

from kimi_cli.soul.tool_taxonomy import (
    COMMAND_PARAM_KEYS,
    EDIT_TOOLS,
    EXECUTION_TOOLS,
    PATH_PARAM_KEYS,
    PLAN_EDIT_TOOLS,
    is_code_edit_path,
)

__all__ = [
    "VerificationCheck",
    "TurnVerificationAnalysis",
    "analyze_turn_verification",
    "classify_turn_verification",
    "extract_exit_code",
    "is_shell_verification_command",
    "is_python_verification_code",
    "is_result_error",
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


def _edit_paths_from_args(args: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in PATH_PARAM_KEYS:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            paths.append(value)
        elif isinstance(value, (list, tuple)):
            paths.extend(str(v) for v in value if isinstance(v, str) and v.strip())
    patch_text = args.get("patch")
    if isinstance(patch_text, str) and patch_text.strip():
        for target in _patch_target_paths(patch_text):
            if target not in paths:
                paths.append(target)
    return paths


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
_GRADLE_MVN_VERIFY = frozenset({"test", "check", "verify", "build", "compile"})
_DOTNET_VERIFY = frozenset({"test", "build", "check"})
_PYTHON_RUNNERS = frozenset({"python", "python3", "py"})
_SCRIPT_RUNNERS = frozenset({"uv", "poetry", "pdm", "pipenv"})
_WRAPPER_TOKENS = frozenset({"rtk", "npx", "bunx", "pnpx", "pipx"})

_SEGMENT_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|\||\n)\s*")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_PS_ENV_ASSIGN_RE = re.compile(r"^\$env:[A-Za-z_][A-Za-z0-9_]*=.*$", re.IGNORECASE)
_TOKEN_RE = re.compile(r'"([^"]*)"|\'([^\']*)\'|(\S+)')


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


def _strip_leading_noise(tokens: list[str]) -> list[str]:
    i = 0
    while i < len(tokens):
        tok = tokens[i]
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
        if candidate and (normalized == candidate or normalized.startswith(candidate)):
            return True
    return False


def _segment_is_verification(segment: str) -> bool:
    tokens = _strip_leading_noise(_tokenize_segment(segment))
    if not tokens:
        return False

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
            if rest and _norm_token(rest[0]) == "run":
                tokens = rest[1:]
                continue
            return False
        if head in ("run",) and len(tokens) > 1:
            tokens = tokens[1:]
            continue
        break
    if not tokens:
        return False

    head = _norm_token(tokens[0])
    rest = tokens[1:]
    rest_norm = [_norm_token(tok) for tok in rest]

    if head in _DIRECT_VERIFICATION_TOKENS:
        return True

    if head in _PYTHON_RUNNERS:
        for idx, tok in enumerate(rest_norm):
            if tok == "-m" and idx + 1 < len(rest_norm):
                if rest_norm[idx + 1] in _PYTHON_MODULE_VERIFY:
                    return True
            if tok.endswith("syntax_check.py") or tok.endswith("syntax_check"):
                return True
            if tok == "-c" and idx + 1 < len(rest):
                code = rest[idx + 1]
                if re.search(r"\bassert\b", code) or any(
                    mod in code for mod in ("pytest", "unittest", "py_compile", "ast.parse")
                ):
                    return True
            if tok.endswith(".py") and (
                "test" in tok or "check" in tok or "verify" in tok
            ):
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
        words = [tok for tok in rest_norm if not tok.startswith("-")]
        return bool(words and words[0] in _GRADLE_MVN_VERIFY)

    if head == "dotnet":
        words = [tok for tok in rest_norm if not tok.startswith("-")]
        return bool(words and words[0] in _DOTNET_VERIFY)

    # `./run_tests.sh`, `test_suite.py`, ... runnable check scripts.
    if head.startswith("./") or "/" in tokens[0] or head.endswith(".py") or head.endswith(".sh"):
        if re.search(r"(^|[._-])(test|tests|check|checks|verify)([._-]|$)", head):
            return True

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
    segments = [seg.strip() for seg in _SEGMENT_SPLIT_RE.split(command) if seg.strip()]
    if not segments:
        return False

    leading_tokens = [
        _norm_token(_strip_leading_noise(_tokenize_segment(seg))[0])
        if _strip_leading_noise(_tokenize_segment(seg))
        else ""
        for seg in segments
    ]
    if all(tok in _TRIVIAL_COMMAND_TOKENS for tok in leading_tokens if tok):
        return False

    if _command_matches_configured(command, configured_commands):
        return True
    for seg in segments:
        if _command_matches_configured(seg, configured_commands):
            return True
    return any(_segment_is_verification(seg) for seg in segments)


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


def is_result_error(msg: Message | None) -> bool:
    """True when the tool result message encodes an error (is_error marker)."""
    if msg is None:
        return False
    system_text = _system_message_text(msg)
    if system_text[:6].upper() == "ERROR:":
        return True
    # Some callers/tests may put the marker in any content part.
    text = msg.extract_text("\n")
    return bool(re.search(r"(?is)<system>\s*ERROR:", text))


def extract_exit_code(text: str) -> int | None:
    """Extract the process exit code from a tool result text/block."""
    if not text:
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


def _evaluate_result(tool_name: str, msg: Message | None) -> tuple[bool, int | None, str]:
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
    if exit_code is not None:
        if exit_code != 0:
            return False, exit_code, f"exited with code {exit_code}"
        return True, 0, "exit code 0"
    # No structured exit code: fall back to error/traceback markers.
    if _TRACEBACK_RE.search(text):
        return False, None, "result contains an error/traceback marker"
    if tool_name in EXECUTION_TOOLS:
        # Only trust an execution result without an explicit exit code when the
        # tool itself did not mark an error (e.g. simple ToolOk output).
        return True, None, "completed without error"
    return True, None, "completed without error"


# ---------------------------------------------------------------------------
# Turn analysis
# ---------------------------------------------------------------------------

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
                paths = _edit_paths_from_args(args)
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
                if name in ("python", "Python"):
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
                    files=tuple(code_edited_paths),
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

            passed, exit_code, detail = _evaluate_result(name, result_msg)
            check = VerificationCheck(
                tool=name,
                command=command[:400],
                passed=passed,
                exit_code=exit_code,
                position=position,
                files=tuple(code_edited_paths),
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
