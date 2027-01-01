"""Failure localization and classification.

Unifies tool / test / verification failure output into a :class:`FailureAnalysis`:

* **Taxonomy** (:data:`FailureClass`): ``implementation_bug``, ``pre_existing``,
  ``environment``, ``flaky``, ``test_harness`` and ``loop_or_budget``.
* **Localization**: intersects parsed :class:`StructuredDiagnostic` locations
  and Python stack frames with the current turn's changed files / hunks to
  identify the culprit edited hunk versus an upstream caller or untouched
  module.
* **Baseline awareness**: matches ``env_recon.pre_existing_failures`` so a
  failure already present before the turn is not blamed on the edit.
* **Flaky detection**: same command passed *and* failed on identical repo state
  hashes (from the per-turn command history).

The module is pure/synchronous and never raises on malformed input.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import regex as re
import xxhash

from kimi_cli.tools.file.diagnostics import (
    StructuredDiagnostic,
    extract_diagnostics,
)

__all__ = [
    "FailureAnalysis",
    "FailureClass",
    "LocalizedFailure",
    "analyze_failure",
    "is_hard_environment_signal",
    "normalize_changed_files",
    "parse_traceback_frames",
    "parse_unified_diff_hunks",
]

FailureClass = Literal[
    "implementation_bug",
    "pre_existing",
    "environment",
    "flaky",
    "test_harness",
    "loop_or_budget",
]

_ALL_FAILURE_CLASSES: tuple[str, ...] = (
    "implementation_bug",
    "pre_existing",
    "environment",
    "flaky",
    "test_harness",
    "loop_or_budget",
)

# Roles assigned by localization.
ROLE_CULPRIT_HUNK = "culprit_edited_hunk"
ROLE_EDITED_FILE = "edited_file"
ROLE_UPSTREAM_CALLER = "upstream_caller"
ROLE_UNTOUCHED = "untouched"
ROLE_UNKNOWN = "unknown"


def _norm_path(path: Any) -> str:
    text = str(path or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _path_matches(left: str, right: str) -> bool:
    a = _norm_path(left).lower()
    b = _norm_path(right).lower()
    if not a or not b:
        return False
    if a == b:
        return True
    if a.endswith("/" + b) or b.endswith("/" + a):
        return True
    return False


# ---------------------------------------------------------------------------
# Changed-file / hunk normalization
# ---------------------------------------------------------------------------

_HUNK_RE = re.compile(r"^@@\s*-\d+(?:,\d+)?\s+\+(?P<start>\d+)(?:,(?P<count>\d+))?\s*@@")


def parse_unified_diff_hunks(diff_text: str) -> list[tuple[int, int]]:
    """Return new-file ``(start, end)`` line ranges touched by a unified diff."""
    hunks: list[tuple[int, int]] = []
    for line in str(diff_text or "").splitlines():
        match = _HUNK_RE.match(line)
        if match is None:
            continue
        start = int(match.group("start"))
        raw_count = match.group("count")
        count = int(raw_count) if raw_count is not None else 1
        if count <= 0:
            continue
        hunks.append((start, start + count - 1))
    return hunks


def _coerce_hunks(raw: Any) -> list[tuple[int, int]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return parse_unified_diff_hunks(raw)
    hunks: list[tuple[int, int]] = []
    if isinstance(raw, Mapping):
        raw = [raw]
    if isinstance(raw, (list, tuple, set)):
        for item in raw:
            if isinstance(item, Mapping):
                if item.get("unified_diff"):
                    hunks.extend(parse_unified_diff_hunks(str(item.get("unified_diff"))))
                    continue
                start = item.get("start") or item.get("line")
                end = item.get("end") or start
                if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                    hunks.append((int(start), int(end)))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                start, end = item[0], item[1]
                if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                    hunks.append((int(start), int(end)))
            elif isinstance(item, (int, float)):
                hunks.append((int(item), int(item)))
    return hunks


def normalize_changed_files(
    changed_files: Iterable[Any] | str | Mapping[str, Any] | None,
    changed_hunks: Mapping[str, Any] | None = None,
) -> dict[str, list[tuple[int, int]]]:
    """Normalize changed files / hunks into ``{norm_path: [(start, end), ...]}``.

    Accepts plain path strings, ``EditArtifact``-like mappings (``path`` +
    ``unified_diff``), mappings with explicit ``hunks``, or a ``{path: hunks}``
    mapping from *changed_hunks*. A changed file with no hunk information maps
    to an empty hunk list (any line in the file counts as edited).
    """
    out: dict[str, list[tuple[int, int]]] = {}

    def _add(path: Any, hunks: Any = None) -> None:
        norm = _norm_path(path)
        if not norm:
            return
        bucket = out.setdefault(norm, [])
        for hunk in _coerce_hunks(hunks):
            if hunk not in bucket:
                bucket.append(hunk)

    if isinstance(changed_files, (str, Path)):
        _add(changed_files)
    elif isinstance(changed_files, Mapping):
        # Either a single artifact dict or a {path: hunks} mapping.
        if "path" in changed_files or "unified_diff" in changed_files:
            _add(
                changed_files.get("path"),
                changed_files.get("hunks")
                if changed_files.get("hunks") is not None
                else changed_files.get("unified_diff"),
            )
        else:
            for key, value in changed_files.items():
                _add(key, value)
    elif changed_files is not None:
        for item in changed_files:
            if item is None:
                continue
            if isinstance(item, Mapping):
                _add(
                    item.get("path") or item.get("file"),
                    item.get("hunks")
                    if item.get("hunks") is not None
                    else item.get("unified_diff"),
                )
            elif isinstance(item, (list, tuple)) and item:
                _add(item[0], item[1] if len(item) > 1 else None)
            else:
                raw_path = getattr(item, "path", None)
                if isinstance(raw_path, str):
                    _add(
                        raw_path,
                        getattr(item, "hunks", None)
                        or getattr(item, "unified_diff", None),
                    )
                else:
                    _add(item)
    if isinstance(changed_hunks, Mapping):
        for key, value in changed_hunks.items():
            _add(key, value)
    return out


# ---------------------------------------------------------------------------
# Stack frames
# ---------------------------------------------------------------------------

_PY_TB_FRAME_RE = re.compile(
    r'^\s*File "(?P<path>[^"]+)", line (?P<line>\d+)(?:, in [^\n]+)?\s*$'
)


def parse_traceback_frames(text: str) -> list[tuple[str, int]]:
    """Extract Python traceback ``(path, line)`` frames in call order."""
    frames: list[tuple[str, int]] = []
    for line in str(text or "").splitlines():
        match = _PY_TB_FRAME_RE.match(line)
        if match is not None:
            frames.append((match.group("path"), int(match.group("line"))))
    return frames


@dataclass(slots=True)
class LocalizedFailure:
    """One failure location (diagnostic or stack frame) with its role."""

    path: str = ""
    line: int = 0
    col: int = 0
    role: str = ROLE_UNTOUCHED
    changed_file: bool = False
    in_changed_hunk: bool = False
    code: str = ""
    message: str = ""
    test_name: str | None = None
    stack_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "col": self.col,
            "role": self.role,
            "changed_file": self.changed_file,
            "in_changed_hunk": self.in_changed_hunk,
            "code": self.code,
            "message": self.message,
            "test_name": self.test_name,
            "stack_index": self.stack_index,
        }

    def location(self) -> str:
        if not self.path:
            return "<output>"
        if self.line <= 0:
            return self.path
        if self.col <= 0:
            return f"{self.path}:{self.line}"
        return f"{self.path}:{self.line}:{self.col}"


@dataclass(slots=True)
class FailureAnalysis:
    """Structured classification + localization of one failure."""

    failure_class: FailureClass = "implementation_bug"
    signature: str = ""
    summary: str = ""
    confidence: float = 0.5
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    localized: list[dict[str, Any]] = field(default_factory=list)
    culprit: dict[str, Any] | None = None
    culprit_role: str = ROLE_UNKNOWN
    changed_files: list[str] = field(default_factory=list)
    test_names: list[str] = field(default_factory=list)
    frames: list[dict[str, Any]] = field(default_factory=list)
    environment_signals: list[str] = field(default_factory=list)
    pre_existing_matches: list[str] = field(default_factory=list)
    flaky_evidence: dict[str, Any] | None = None
    is_environment_blocker: bool = False
    timestamp: float = field(default_factory=time.time)

    @property
    def localized_culprit_hunk(self) -> dict[str, Any] | None:
        if self.culprit and self.culprit.get("role") == ROLE_CULPRIT_HUNK:
            return self.culprit
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_class": self.failure_class,
            "signature": self.signature,
            "summary": self.summary,
            "confidence": self.confidence,
            "diagnostics": list(self.diagnostics),
            "localized": list(self.localized),
            "culprit": dict(self.culprit) if self.culprit else None,
            "culprit_role": self.culprit_role,
            "changed_files": list(self.changed_files),
            "test_names": list(self.test_names),
            "frames": list(self.frames),
            "environment_signals": list(self.environment_signals),
            "pre_existing_matches": list(self.pre_existing_matches),
            "flaky_evidence": dict(self.flaky_evidence) if self.flaky_evidence else None,
            "is_environment_blocker": self.is_environment_blocker,
            "timestamp": self.timestamp,
        }

    def render(self) -> str:
        parts = [f"[{self.failure_class}] {self.summary}"]
        if self.culprit:
            parts.append(
                f"culprit ({self.culprit_role}): "
                f"{self.culprit.get('path')}:{self.culprit.get('line', 0)}"
            )
        return " ".join(part for part in parts if part)


# ---------------------------------------------------------------------------
# Pattern tables
# ---------------------------------------------------------------------------

_LOOP_BUDGET_RE = re.compile(
    r"\[budget-exhausted\]|task budget exhausted|budget exhausted|"
    r"maxstepsreached|max steps reached|step budget|loop detected|"
    r"infinite repetition loop|\[loop-recovery\]|max_steps_per_turn",
    re.IGNORECASE,
)

_TEST_HARNESS_RE = re.compile(
    r"\b(?:error at setup|failed on setup|fixture(?:lookup)?(?:error)?|"
    r"in setup\b|setup failed|teardown failed|conftest(?:\.py)?|"
    r"before test body|failed to setup|fixture setup)\b",
    re.IGNORECASE,
)

_ENV_COMMAND_NOT_FOUND_RE = re.compile(
    r"command not found|is not recognized as an internal or external command|"
    r"executable not found|no such tool|not found in PATH|program .* not found",
    re.IGNORECASE,
)
_MISSING_MODULE_RE = re.compile(
    r"(?:ModuleNotFoundError:\s*)?No module named ['\"]?(?P<module>[A-Za-z_][\w.]*)",
)
_ENV_PERMISSION_RE = re.compile(
    r"permission denied|access is denied|errno 13\b|\bEACCES\b|"
    r"operation not permitted",
    re.IGNORECASE,
)
_ENV_NETWORK_RE = re.compile(
    r"\bEADDRINUSE\b|address already in use|port .* (?:in use|already)|"
    r"connection refused|connection reset by peer|network is unreachable|"
    r"temporary failure in name resolution|could not resolve host|"
    r"certificate verify failed|failed to establish a new connection|"
    r"proxyerror|sslerror",
    re.IGNORECASE,
)
_ENV_TIMEOUT_RE = re.compile(r"\btimed out\b|\btimeout\b|\btimeout expired\b", re.IGNORECASE)
_ENV_PACKAGE_RE = re.compile(
    r"could not find a version that satisfies|no matching distribution found|"
    r"package .* is not installed|uv: (?:command )?not found|"
    r"virtualenv.*not found|no such file or directory: ['\"][^'\"]*(?:python|pytest|npm|node|uv)",
    re.IGNORECASE,
)

_ERROR_MARKER_RE = re.compile(
    r"traceback \(most recent call last\)|\bAssertionError\b|\bModuleNotFoundError\b|"
    r"\bImportError\b|\bSyntaxError\b|\bNameError\b|\bTypeError\b|\bValueError\b|"
    r"\bRuntimeError\b|\bKeyError\b|\bAttributeError\b|\bIndexError\b|"
    r"\bZeroDivisionError\b|\bRecursionError\b|\bFAILED\b|\b[1-9]\d*\s+failed\b|"
    r"<system>ERROR:",
    re.IGNORECASE,
)

_TEST_NAME_RE = re.compile(r"^(?:FAILED|ERROR)\s+(?P<nodeid>\S+)", re.MULTILINE)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_ENVELOPE_LINE_RE = re.compile(
    r"^(?:task_id|status|exit_code|exit_code_meaning|failure_hint|output_truncated|"
    r"output_path|wait_matched|elapsed_seconds|original_path|output)\s*:",
    re.IGNORECASE,
)
_CODE_LINE_RE = re.compile(
    r"^\s*(?:#|//|def |class |function |import |from |console\.|const |let |var |"
    r"assert\b|print\s*\(|raise |return |if |for |while |echo |printf |write-output |"
    r"write-host )",
    re.IGNORECASE,
)
_CMD_NOT_FOUND_NAME_RES = (
    re.compile(r"(?:^|:\s*)(?:line \d+:\s*)?([A-Za-z0-9_.\-]+):\s*command not found", re.IGNORECASE),
    re.compile(
        r"['\"]([^'\"]+)['\"]\s+is not recognized as an internal or external command",
        re.IGNORECASE,
    ),
    re.compile(r"['\"]([^'\"]+)['\"]\s+not found\b", re.IGNORECASE),
    re.compile(r"\bprogram\s+['\"]?([^'\"\s]+)['\"]?\s+not found", re.IGNORECASE),
)


def _strip_envelope_and_echoed_command(
    raw_text: str, command: str | None = None
) -> str:
    """Strip leading shell metadata envelope lines from a tool output block."""
    lines: list[str] = []
    for raw in str(raw_text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if _ENVELOPE_LINE_RE.match(line):
            continue
        if line.startswith("<system>") and line.endswith("</system>"):
            continue
        lines.append(raw)
    return "\n".join(lines)


def _first_error_line(text: str) -> str:
    for raw in _strip_envelope_and_echoed_command(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("=", "-", "#")):
            continue
        if len(line) > 240:
            line = line[:240]
        return line
    return ""


def _looks_like_code_or_echo(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _CODE_LINE_RE.match(stripped):
        return True
    if len(stripped) >= 2 and stripped[0] in ("'", '"') and stripped[-1] == stripped[0]:
        return True
    if stripped.endswith((";", ")", "}", ",")) and ("'" in stripped or '"' in stripped):
        return True
    return False


def _extract_command_head(command: str | None) -> str:
    """Normalized executable + first subcommand tokens (heredoc bodies ignored)."""
    if not command:
        return ""
    text = str(command)
    lines = text.splitlines()
    first_line = lines[0] if lines else ""
    parts = [p.strip("\"'") for p in first_line.strip().split() if p.strip()]
    return " ".join(parts[:3]).lower()[:120]


def _extract_command_not_found_name(line: str) -> str:
    for pattern in _CMD_NOT_FOUND_NAME_RES:
        match = pattern.search(line)
        if match:
            name = match.group(1).strip().strip("\"'")
            if name and name.lower() not in ("bash", "sh", "zsh", "cmd", "powershell", "pwsh"):
                return name.lower()
    return ""


def _env_attr(env_recon: Any, name: str, default: Any = None) -> Any:
    if env_recon is None:
        return default
    if isinstance(env_recon, Mapping):
        return env_recon.get(name, default)
    return getattr(env_recon, name, default)


def _normalize_command(command: str) -> str:
    return " ".join(str(command or "").split()).lower()


def _normalize_history(
    command_history: Iterable[Any] | None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if not command_history:
        return entries
    for item in command_history:
        command = ""
        passed: Any = None
        repo_hash = ""
        timestamp: Any = None
        if isinstance(item, Mapping):
            command = str(item.get("command") or "")
            passed = item.get("passed")
            repo_hash = str(item.get("repo_hash") or "")
            timestamp = item.get("timestamp")
        elif isinstance(item, (tuple, list)) and len(item) >= 3:
            command = str(item[0] or "")
            repo_hash = str(item[1] or "")
            passed = item[2]
        else:
            command = str(getattr(item, "command", "") or "")
            passed = getattr(item, "passed", None)
            repo_hash = str(getattr(item, "repo_hash", "") or "")
            timestamp = getattr(item, "timestamp", None)
        if passed is None:
            continue
        entries.append(
            {
                "command": command,
                "passed": bool(passed),
                "repo_hash": repo_hash,
                "timestamp": timestamp,
            }
        )
    return entries


def _detect_flaky(
    entries: list[dict[str, Any]],
    *,
    command: str | None,
    repo_hash: str | None,
) -> dict[str, Any] | None:
    """Same command passed and failed on identical repo state hash."""
    if not entries:
        return None
    target = _normalize_command(command) if command else ""
    current_hash = str(repo_hash) if repo_hash is not None else None
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for entry in entries:
        cmd_norm = _normalize_command(entry.get("command", ""))
        if target and cmd_norm and cmd_norm != target:
            continue
        if target and not cmd_norm:
            continue
        state = str(entry.get("repo_hash") or "")
        bucket = grouped.setdefault(cmd_norm or target or "*", {}).setdefault(state, {"passed": [], "failed": []})
        bucket["passed" if entry.get("passed") else "failed"].append(entry)
    for cmd_key, by_hash in grouped.items():
        for state_hash, outcomes in by_hash.items():
            # When the current attempt carries an explicit repo hash, only
            # that identical state counts as flaky evidence.
            if current_hash is not None and state_hash and state_hash != current_hash:
                continue
            if outcomes["passed"] and outcomes["failed"]:
                return {
                    "command": cmd_key,
                    "repo_hash": state_hash,
                    "passed_runs": len(outcomes["passed"]),
                    "failed_runs": len(outcomes["failed"]),
                }
            if outcomes["passed"] and current_hash is not None and state_hash == current_hash:
                # A prior passing run on this exact state + current failure.
                return {
                    "command": cmd_key,
                    "repo_hash": state_hash,
                    "passed_runs": len(outcomes["passed"]),
                    "failed_runs": len(outcomes["failed"]) + 1,
                    "current_failed": True,
                }
    return None


def _match_pre_existing(
    baseline: Sequence[str],
    *,
    text: str,
    diagnostics: Sequence[StructuredDiagnostic],
) -> list[str]:
    matches: list[str] = []
    lowered_text = str(text or "").lower()
    for raw in baseline:
        entry = str(raw or "").strip()
        if not entry:
            continue
        needle = entry.lower()
        hit = needle in lowered_text
        if not hit:
            for diag in diagnostics:
                if diag.test_name and (
                    needle == diag.test_name.lower()
                    or needle in diag.test_name.lower()
                    or diag.test_name.lower() in needle
                ):
                    hit = True
                    break
                if diag.path and (
                    _path_matches(diag.path, entry)
                    or _norm_path(entry).lower().endswith(_norm_path(diag.path).lower())
                ):
                    hit = True
                    break
                ident = (
                    f"{_norm_path(diag.path).lower()}:{diag.code.lower()}:"
                    f"{diag.message.lower()}"
                )
                if needle in ident:
                    hit = True
                    break
        if hit and entry not in matches:
            matches.append(entry)
    return matches


# Environment signals that mean "something is missing from this environment
# and no agent retry can fix it" — those escalate immediately. The remaining
# signals (``timeout`` / ``network_or_port`` / ``permission_denied``) are
# routinely produced by the project's own code or tests (a server bound to the
# wrong port, an assertion on an error message, a fixture that returns an
# error string), so they stay evidence-gated like any other failure and must
# not abort an ordinary debugging session.
_HARD_ENV_SIGNAL_PREFIXES: tuple[str, ...] = (
    "command_not_found",
    "missing_module:",
    "missing_package_or_venv",
)


def is_hard_environment_signal(signal: Any) -> bool:
    """True when *signal* is an unresolvable environment blocker."""
    return str(signal or "").startswith(_HARD_ENV_SIGNAL_PREFIXES)


def _environment_signal(
    text: str,
    *,
    changed: dict[str, list[tuple[int, int]]],
    changed_stems: set[str],
    work_dir: Path | None,
) -> str | None:
    cleaned = _strip_envelope_and_echoed_command(text)
    for raw_line in cleaned.splitlines():
        if _looks_like_code_or_echo(raw_line):
            continue
        if _ENV_COMMAND_NOT_FOUND_RE.search(raw_line):
            missing_cmd = _extract_command_not_found_name(raw_line)
            return (
                f"command_not_found:{missing_cmd}"
                if missing_cmd
                else "command_not_found"
            )
    missing = _MISSING_MODULE_RE.search(text)
    if missing is not None:
        module = missing.group("module")
        tokens = {part.lower() for part in module.split(".") if part}
        local = bool(tokens & changed_stems)
        if not local and work_dir is not None:
            top = module.split(".")[0]
            try:
                local = (
                    (work_dir / f"{top}.py").exists()
                    or (work_dir / top).is_dir()
                    or (work_dir / "src" / f"{top}.py").exists()
                    or (work_dir / "src" / top).is_dir()
                )
            except OSError:
                local = False
        if not local:
            return f"missing_module:{module}"
    if _ENV_PERMISSION_RE.search(text):
        return "permission_denied"
    if _ENV_NETWORK_RE.search(text):
        return "network_or_port"
    if _ENV_PACKAGE_RE.search(text):
        return "missing_package_or_venv"
    if _ENV_TIMEOUT_RE.search(text):
        return "timeout"
    return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def analyze_failure(
    text: str,
    *,
    changed_files: Iterable[Any] | str | Mapping[str, Any] | None = None,
    env_recon: Any | None = None,
    command_history: Iterable[Any] | None = None,
    command: str | None = None,
    repo_hash: str | None = None,
    changed_hunks: Mapping[str, Any] | None = None,
    work_dir: str | Path | None = None,
    max_diagnostics: int = 80,
) -> FailureAnalysis:
    """Classify and localize one failure text (pure, never raises)."""
    try:
        raw_text = str(text or "")
        changed = normalize_changed_files(changed_files, changed_hunks)
        changed_list = sorted(changed)
        changed_stems = {
            Path(path).stem.lower()
            for path in changed_list
            if Path(path).stem and Path(path).stem != "__init__"
        }
        root: Path | None = None
        if work_dir is not None and not str(work_dir).startswith("<"):
            try:
                root = Path(str(work_dir))
            except Exception:
                root = None

        diagnostics = extract_diagnostics(raw_text, max_diagnostics=max_diagnostics) if raw_text else []
        frames = parse_traceback_frames(raw_text)
        test_names = sorted(
            {d.test_name for d in diagnostics if d.test_name}
            | {m.group("nodeid") for m in _TEST_NAME_RE.finditer(raw_text)}
        )

        # ── localization: diagnostics ──────────────────────────────────────
        localized: list[dict[str, Any]] = []
        seen_locations: set[tuple[str, int, int, str]] = set()

        def _role_for(path: str, line: int) -> tuple[str, bool, bool]:
            matched = False
            in_hunk = False
            for changed_path, hunks in changed.items():
                if not _path_matches(path, changed_path):
                    continue
                matched = True
                if not hunks:
                    in_hunk = True
                    break
                if line > 0 and any(start <= line <= end for start, end in hunks):
                    in_hunk = True
                    break
            if not matched:
                return ROLE_UNTOUCHED, False, False
            if in_hunk:
                return ROLE_CULPRIT_HUNK, True, True
            return ROLE_EDITED_FILE, True, False

        diag_entries: list[LocalizedFailure] = []
        for diag in diagnostics:
            role, is_changed, in_hunk = _role_for(diag.path, diag.line)
            entry = LocalizedFailure(
                path=_norm_path(diag.path),
                line=diag.line,
                col=diag.col,
                role=role,
                changed_file=is_changed,
                in_changed_hunk=in_hunk,
                code=diag.code,
                message=diag.message,
                test_name=diag.test_name,
            )
            key = (entry.path.lower(), entry.line, entry.col, entry.role)
            if key in seen_locations:
                continue
            seen_locations.add(key)
            diag_entries.append(entry)

        # ── localization: stack frames ─────────────────────────────────────
        frame_entries: list[LocalizedFailure] = []
        for index, (path, line) in enumerate(frames):
            role, is_changed, in_hunk = _role_for(path, line)
            frame_entries.append(
                LocalizedFailure(
                    path=_norm_path(path),
                    line=line,
                    role=role,
                    changed_file=is_changed,
                    in_changed_hunk=in_hunk,
                    stack_index=index,
                )
            )
        # If the deepest frame is in an untouched module but a caller frame is
        # in an edited file, the edited frame is the upstream caller.
        if frame_entries and not frame_entries[-1].changed_file:
            for entry in reversed(frame_entries[:-1]):
                if entry.changed_file:
                    entry.role = ROLE_UPSTREAM_CALLER
                    break

        # ── culprit resolution ─────────────────────────────────────────────
        culprit: LocalizedFailure | None = None
        culprit_role = ROLE_UNKNOWN
        for entry in reversed(frame_entries + diag_entries):
            if entry.role == ROLE_CULPRIT_HUNK:
                culprit = entry
                culprit_role = ROLE_CULPRIT_HUNK
                break
        if culprit is None:
            for entry in reversed(frame_entries + diag_entries):
                if entry.role in (ROLE_EDITED_FILE, ROLE_UPSTREAM_CALLER):
                    culprit = entry
                    culprit_role = entry.role
                    break
        if culprit is None and (frame_entries or diag_entries):
            culprit_role = ROLE_UNTOUCHED

        for entry in frame_entries + diag_entries:
            localized.append(entry.to_dict())

        # ── classification ─────────────────────────────────────────────────
        environment_signals: list[str] = []
        pre_existing_matches: list[str] = []
        flaky_evidence: dict[str, Any] | None = None
        failure_class: FailureClass = "implementation_bug"
        confidence = 0.6
        summary = ""

        history_entries = _normalize_history(command_history)
        flaky = _detect_flaky(history_entries, command=command, repo_hash=repo_hash)

        baseline_raw = _env_attr(env_recon, "pre_existing_failures", None) or []
        baseline = (
            [str(item) for item in baseline_raw if str(item).strip()]
            if isinstance(baseline_raw, (list, tuple, set, frozenset))
            else []
        )
        baseline_status = str(_env_attr(env_recon, "baseline_status", "unknown") or "unknown")

        if _LOOP_BUDGET_RE.search(raw_text):
            failure_class = "loop_or_budget"
            confidence = 0.95
            summary = "loop or budget limit reached"
            environment_signals.append("loop_or_budget_limit")
        elif flaky is not None:
            failure_class = "flaky"
            confidence = 0.85
            flaky_evidence = flaky
            summary = (
                f"flaky: command `{flaky.get('command') or command or '?'}` passed and failed "
                f"on identical repo state hash `{flaky.get('repo_hash') or '<unknown>'}`"
            )
        elif _TEST_HARNESS_RE.search(raw_text):
            failure_class = "test_harness"
            confidence = 0.8
            summary = "test harness / fixture setup failure before the test body"
        else:
            env_signal = _environment_signal(
                raw_text,
                changed=changed,
                changed_stems=changed_stems,
                work_dir=root,
            )
            pre_matches = _match_pre_existing(
                baseline, text=raw_text, diagnostics=diagnostics
            )
            if pre_matches:
                pre_existing_matches = pre_matches
            diagnostics_untouched = bool(diag_entries) and all(
                entry.role == ROLE_UNTOUCHED for entry in diag_entries
            )
            if env_signal is not None:
                failure_class = "environment"
                confidence = 0.9 if env_signal.startswith(("command_not_found", "missing_module")) else 0.8
                environment_signals.append(env_signal)
                summary = f"environment failure ({env_signal})"
            elif pre_matches or (
                baseline_status == "pre_existing_failures"
                and diagnostics_untouched
                and not baseline
                and bool(frames or diag_entries)
            ):
                failure_class = "pre_existing"
                confidence = 0.9 if pre_matches else 0.65
                summary = (
                    "pre-existing failure (matches env_recon baseline)"
                    if pre_matches
                    else "failure occurs solely in untouched modules (baseline pre_existing_failures)"
                )
            else:
                failure_class = "implementation_bug"
                if culprit_role in (ROLE_CULPRIT_HUNK, ROLE_EDITED_FILE, ROLE_UPSTREAM_CALLER):
                    confidence = 0.85
                    summary = (
                        f"failure localizes to edited code ({culprit_role}"
                        + (
                            f" at {culprit.path}:{culprit.line}"
                            if culprit is not None and culprit.path
                            else ""
                        )
                        + ")"
                    )
                elif _ERROR_MARKER_RE.search(raw_text):
                    confidence = 0.55
                    summary = "error/traceback marker without an edited-file intersection"
                else:
                    confidence = 0.4
                    summary = "unclassified failure defaulting to implementation_bug"

        # ── signature ──────────────────────────────────────────────────────
        if diagnostics:
            basis = "|".join(
                sorted(
                    {
                        f"{_norm_path(d.path)}:{d.code}:{d.message.strip()}:{d.test_name or ''}"
                        for d in diagnostics[:20]
                    }
                )
            )
        else:
            basis = _first_error_line(raw_text)
            cmd_head = _extract_command_head(command)
            if environment_signals or cmd_head:
                signals_part = ",".join(sorted(environment_signals))
                signature_basis = (
                    f"{failure_class}|{cmd_head}|{signals_part}|"
                    f"{basis or raw_text[:200]}"
                )
            else:
                signature_basis = f"{failure_class}|{basis or raw_text[:200]}"
        if diagnostics:
            signature_basis = f"{failure_class}|{basis or raw_text[:200]}"
        signature = xxhash.xxh64(signature_basis.encode("utf-8", errors="replace")).hexdigest()[:16]

        if not summary:
            summary = _first_error_line(raw_text)[:200] or failure_class

        is_blocker = failure_class == "loop_or_budget" or (
            failure_class == "environment"
            and bool(environment_signals)
            and all(is_hard_environment_signal(sig) for sig in environment_signals)
        )
        return FailureAnalysis(
            failure_class=failure_class,
            signature=signature,
            summary=summary[:400],
            confidence=confidence,
            diagnostics=[diag.to_dict() for diag in diagnostics],
            localized=localized,
            culprit=culprit.to_dict() if culprit is not None else None,
            culprit_role=culprit_role,
            changed_files=changed_list,
            test_names=test_names[:20],
            frames=[
                {"path": _norm_path(path), "line": line}
                for path, line in frames[:30]
            ],
            environment_signals=environment_signals,
            pre_existing_matches=pre_existing_matches,
            flaky_evidence=flaky_evidence,
            is_environment_blocker=is_blocker,
        )
    except Exception as exc:  # noqa: BLE001 — analysis is advisory, never break a turn
        return FailureAnalysis(
            failure_class="implementation_bug",
            signature=xxhash.xxh64(f"error:{exc}".encode()).hexdigest()[:16],
            summary=f"failure analysis error: {exc}"[:300],
            confidence=0.1,
        )
