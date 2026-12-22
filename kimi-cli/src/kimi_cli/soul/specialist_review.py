"""Risk-triggered specialist reviewers (Phase 6 Part B §2.7).

Inspects changed files and unified diffs and triggers targeted, read-only
(``agent_readonly.json``) specialist checklists ONLY when relevant risk
patterns match the diff:

* **security** — auth, secrets, subprocess/shell execution, path validation,
  SQL/network handlers
* **concurrency** — ``asyncio.Lock``, ``threading``, ``keyed_lock``,
  worktrees, shared state/caches, atomic I/O
* **schema** — SQLite/APSW schema/migrations, JSONL record formats, Pydantic
  config models, wire protocol types
* **test_coverage** — source files modified with zero corresponding test
  changes or uncovered error branches

Returns structured findings (``severity``, ``path:line``, ``issue``,
``suggested_fix``) rather than unverified prose.  The deterministic
pattern-based analysis is fully testable standalone; an optional read-only
reviewer agent invocation (``run_readonly_specialist_agent``) is
failure-isolated and only used when a runtime/provider is configured.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import regex as re

__all__ = [
    "REVIEWER_CHECKLISTS",
    "SPECIALIST_AGENT_FILE",
    "SpecialistReviewResult",
    "ReviewFinding",
    "analyze_changes",
    "analyze_specialist_review",
    "build_specialist_checklist_prompt",
    "collect_git_review_inputs",
    "detect_required_reviewers",
    "iter_diff_added_lines",
    "parse_agent_findings",
    "render_findings",
    "render_specialist_review_for_prompt",
    "run_readonly_specialist_agent",
    "select_reviewers",
]

ReviewerName = Literal["security", "concurrency", "schema", "test_coverage"]
Severity = Literal["critical", "high", "medium", "low", "info"]

SPECIALIST_AGENT_FILE = "agent_readonly.json"
SEVERITY_ORDER: dict[str, int] = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
    "info": 0,
}

REVIEWER_CHECKLISTS: dict[str, tuple[str, ...]] = {
    "security": (
        "Verify authentication/authorization checks are enforced on every path",
        "Confirm no secrets/credentials are hardcoded or logged",
        "Validate untrusted input before shell/subprocess execution (no shell=True)",
        "Validate path containment within the workspace before file I/O",
        "Use parameterized SQL and timeouts/error handling for network calls",
    ),
    "concurrency": (
        "Check lock ordering and deadlock freedom under concurrent access",
        "Ensure no blocking I/O runs while holding an asyncio.Lock",
        "Verify shared caches/state are synchronized across threads/tasks",
        "Confirm worktree paths and cleanup are safe under cancellation",
        "Verify atomic writes replace files atomically on Windows and POSIX",
    ),
    "schema": (
        "Update migrations and verify backward-compatible SQLite/APSW schema reads",
        "Keep JSONL readers tolerant of missing/new fields and add round-trip tests",
        "Update Pydantic config model validation tests and snapshots",
        "Keep wire protocol payloads backward compatible and serde-tested",
    ),
    "test_coverage": (
        "Add or update focused tests for every changed source file",
        "Cover new error/failure branches and boundary conditions",
        "Verify tests fail before the fix and pass after it",
    ),
}

_HUNK_RE = re.compile(
    r"^@@\s*-\d+(?:,\d+)?\s+\+(?P<start>\d+)(?:,(?P<count>\d+))?\s*@@"
)
_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__)/|(?:^|/)test_[^/]+$|_test\.(?:py|ts|tsx|js|jsx|go|rs)$|"
    r"(?:^|/)conftest\.py$|\.(?:test|spec)\.(?:ts|tsx|js|jsx)$",
    re.IGNORECASE,
)
_DOC_EXTENSIONS: frozenset[str] = frozenset(
    {".md", ".markdown", ".rst", ".txt", ".adoc"}
)
_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".go",
        ".rs",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hpp",
        ".java",
        ".rb",
        ".sql",
        ".sh",
        ".ps1",
    }
)
_ERROR_BRANCH_RE = re.compile(
    r"\b(?:raise\b|except\b|if\s+.+\bis\s+None\b|return\s+None\b)"
)


def _normalize_path(raw: Any) -> str:
    text = str(raw or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def is_test_path(path: str) -> bool:
    norm = _normalize_path(path)
    return bool(norm and _TEST_PATH_RE.search(norm))


def is_source_path(path: str) -> bool:
    norm = _normalize_path(path)
    if not norm or is_test_path(norm):
        return False
    suffix = Path(norm).suffix.lower()
    if suffix in _DOC_EXTENSIONS:
        return False
    if suffix in _SOURCE_EXTENSIONS:
        return True
    # Extensionless scripts or config-ish source files are ignored unless they
    # are clearly code; treat only known code extensions as source.
    return False


def iter_diff_added_lines(diff_text: str) -> list[tuple[int, str]]:
    """Return ``(new_file_line_number, text)`` for added lines in a unified diff.

    Handles multi-hunk diffs.  A plain text payload without unified-diff
    headers is treated as added lines starting at line 1 (useful for tests and
    whole-file diffs); a diff header with no hunks yields no lines.
    """
    text = str(diff_text or "")
    if not text.strip():
        return []
    lines = text.splitlines()
    added: list[tuple[int, str]] = []
    current: int | None = None
    saw_hunk = False
    for line in lines:
        match = _HUNK_RE.match(line)
        if match is not None:
            saw_hunk = True
            current = int(match.group("start"))
            continue
        if current is None:
            continue
        if line.startswith("+"):
            if line.startswith("+++"):
                continue
            added.append((current, line[1:]))
            current += 1
        elif line.startswith("-"):
            if line.startswith("---"):
                continue
        elif line.startswith(" "):
            current += 1
        elif line.startswith("\\"):
            continue
        else:
            # diff --git header / next file section ends the current hunk.
            current = None
    if saw_hunk:
        return added
    stripped = text.lstrip()
    if stripped.startswith("diff --git") or stripped.startswith("--- "):
        return []
    return [(index + 1, line) for index, line in enumerate(lines)]


@dataclass(slots=True)
class ReviewFinding:
    """One structured specialist review finding."""

    reviewer: str
    severity: str = "medium"
    path: str = ""
    line: int = 0
    issue: str = ""
    suggested_fix: str = ""
    evidence: str = ""

    def location(self) -> str:
        if not self.path:
            return "<unknown>"
        if self.line and self.line > 0:
            return f"{self.path}:{self.line}"
        return self.path

    def to_dict(self) -> dict[str, Any]:
        return {
            "reviewer": self.reviewer,
            "severity": self.severity,
            "path": self.path,
            "line": int(self.line or 0),
            "location": self.location(),
            "issue": self.issue,
            "suggested_fix": self.suggested_fix,
            "evidence": self.evidence,
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, default_reviewer: str = "security") -> "ReviewFinding":
        severity = str(data.get("severity") or "medium").strip().lower()
        if severity not in SEVERITY_ORDER:
            severity = "medium"
        path = _normalize_path(data.get("path") or "")
        line_raw = data.get("line")
        try:
            line = int(line_raw) if line_raw is not None else 0
        except (TypeError, ValueError):
            line = 0
        return cls(
            reviewer=str(data.get("reviewer") or default_reviewer).strip().lower(),
            severity=severity,
            path=path,
            line=max(0, line),
            issue=str(data.get("issue") or "").strip(),
            suggested_fix=str(data.get("suggested_fix") or "").strip(),
            evidence=str(data.get("evidence") or "").strip(),
        )


@dataclass(slots=True)
class SpecialistReviewResult:
    """Result of one risk-triggered specialist review pass."""

    reviewers: list[str] = field(default_factory=list)
    findings: list[ReviewFinding] = field(default_factory=list)
    checklists: dict[str, list[str]] = field(default_factory=dict)
    triggered_patterns: dict[str, list[str]] = field(default_factory=dict)

    @property
    def has_findings(self) -> bool:
        return bool(self.findings)

    @property
    def high_risk_findings(self) -> list[ReviewFinding]:
        return [
            finding
            for finding in self.findings
            if finding.severity in ("high", "critical")
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reviewers": list(self.reviewers),
            "findings": [finding.to_dict() for finding in self.findings],
            "checklists": {key: list(value) for key, value in self.checklists.items()},
            "triggered_patterns": {
                key: list(value) for key, value in self.triggered_patterns.items()
            },
            "high_risk_count": len(self.high_risk_findings),
        }

    def render(self) -> str:
        return render_findings(self)


# ---------------------------------------------------------------------------
# Pattern tables
# ---------------------------------------------------------------------------

# (label, compiled regex, severity, issue, suggested_fix)
_ReviewRule = tuple[str, re.Pattern[str], str, str, str]

_SECURITY_RULES: tuple[_ReviewRule, ...] = (
    (
        "hardcoded_secret",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|"
            r"auth[_-]?token)\s*[:=]\s*[\"'][^\"']{4,}[\"']|"
            r"\bsk-[A-Za-z0-9_-]{10,}"
        ),
        "critical",
        "Hardcoded secret/credential literal",
        "Read secrets from environment/config/secret store and rotate the exposed value.",
    ),
    (
        "shell_execution",
        re.compile(
            r"\b(?:subprocess\.(?:run|Popen|call|check_call|check_output)|"
            r"os\.system|os\.popen|shell\s*=\s*True|eval\(|exec\()"
            r"|\basyncio\.create_subprocess"
        ),
        "high",
        "Dynamic process/shell execution introduced",
        "Use an argv list without shell=True and validate/allowlist all inputs.",
    ),
    (
        "auth_logic",
        re.compile(
            r"(?i)\b(?:authenticate|authorization|authorize|login|logout|password|"
            r"credential|jwt|oauth|rbac|csrf|session_cookie|permission_check)\b"
        ),
        "medium",
        "Authentication/authorization logic touched",
        "Verify every branch enforces authorization and add negative-path auth tests.",
    ),
    (
        "path_validation",
        re.compile(
            r"(?i)(?:os\.path\.join\([^)]*(?:request|user|input|param|query|filename)|"
            r"\bPath\([^)]*(?:request|user|input|param|query)|"
            r"\bopen\([^)]*(?:request|user|input|param|query)|"
            r"\.\./|\bis_within_directory\b)"
        ),
        "high",
        "Path construction/validation touched",
        "Validate path containment within the workspace before file I/O.",
    ),
    (
        "sql_network",
        re.compile(
            r"(?i)\b(?:execute|executemany)\(|\bselect\s+.+\s+from\b|"
            r"\binsert\s+into\b|\bupdate\s+\w+\s+set\b|\bdelete\s+from\b|"
            r"\b(?:requests|httpx|aiohttp|socket)\.(?:get|post|put|patch|delete|"
            r"request|connect|send)\("
        ),
        "medium",
        "SQL/network handler touched",
        "Use parameterized queries, explicit timeouts/error handling, and add tests.",
    ),
)

_CONCURRENCY_RULES: tuple[_ReviewRule, ...] = (
    (
        "lock_or_thread",
        re.compile(
            r"\b(?:asyncio\.Lock|asyncio\.Semaphore|asyncio\.Event|"
            r"threading\.(?:Lock|RLock|Thread|Event|Semaphore)|keyed_lock|worktree)\b|"
            r"\b(?:Lock|RLock|Semaphore)\(\)"
        ),
        "medium",
        "Concurrency primitive or worktree change",
        "Check lock ordering/deadlock freedom, avoid blocking under the lock, and add a concurrency test.",
    ),
    (
        "shared_state_atomic_io",
        re.compile(
            r"\b(?:global\s+\w+|shared[_ ](?:state|cache)|atomic_write|"
            r"atomic_replace|os\.replace|aiofiles)\b"
        ),
        "medium",
        "Shared state/atomic I/O change",
        "Verify thread/process safety and atomic publish ordering on all platforms.",
    ),
)

_SCHEMA_RULES: tuple[_ReviewRule, ...] = (
    (
        "sqlite_schema",
        re.compile(
            r"(?i)\b(?:apsw|sqlite3?|create\s+table|alter\s+table|drop\s+table|"
            r"create\s+index|pragma\s+\w+|migration|migrate)\b"
        ),
        "high",
        "SQLite/APSW schema or migration change",
        "Update migrations and verify backward-compatible reads/writes with an apsw test.",
    ),
    (
        "jsonl_format",
        re.compile(r"(?i)\b(?:jsonl|json_lines|record_format)\b|\"kind\"\s*:\s*\""),
        "medium",
        "JSONL record format touched",
        "Keep readers tolerant of missing/new fields and add a ledger round-trip test.",
    ),
    (
        "pydantic_model",
        re.compile(r"\b(?:BaseModel|model_config\s*=|Field\(|pydantic)\b"),
        "medium",
        "Pydantic config/wire model changed",
        "Update config/model validation tests and snapshots for old and new payloads.",
    ),
    (
        "wire_protocol",
        re.compile(
            r"\b(?:WireMessage|wire\s+protocol)\b|wire/types\.py|wire/types\.py"
        ),
        "medium",
        "Wire protocol type touched",
        "Update serialize/deserialize round-trip tests and keep wire payloads backward compatible.",
    ),
)

_REVIEWER_RULES: dict[str, tuple[_ReviewRule, ...]] = {
    "security": _SECURITY_RULES,
    "concurrency": _CONCURRENCY_RULES,
    "schema": _SCHEMA_RULES,
}


# ---------------------------------------------------------------------------
# Change collection
# ---------------------------------------------------------------------------


def _collect_sources(
    changed_files: Any | None,
    diffs: Any | None,
) -> dict[str, str]:
    sources: dict[str, str] = {}

    def _add(path: Any, diff: Any) -> None:
        rel = _normalize_path(path)
        if not rel:
            return
        text = ""
        if isinstance(diff, Mapping):
            text = str(
                diff.get("unified_diff")
                or diff.get("diff")
                or diff.get("content")
                or ""
            )
        elif diff is not None:
            text = str(diff)
        if rel in sources and sources[rel] and not text:
            return
        sources[rel] = text

    if isinstance(changed_files, Mapping):
        if "path" in changed_files or "unified_diff" in changed_files:
            _add(
                changed_files.get("path") or changed_files.get("file"),
                changed_files.get("unified_diff")
                or changed_files.get("diff")
                or changed_files.get("content"),
            )
        else:
            for key, value in changed_files.items():
                if isinstance(value, Mapping):
                    _add(value.get("path") or key, value)
                else:
                    _add(key, value)
    elif isinstance(changed_files, (str, Path)):
        _add(changed_files, None)
    elif changed_files is not None:
        for item in changed_files:
            if item is None:
                continue
            if isinstance(item, Mapping):
                _add(
                    item.get("path") or item.get("file"),
                    item.get("unified_diff")
                    or item.get("diff")
                    or item.get("content"),
                )
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                _add(item[0], item[1])
            elif hasattr(item, "path"):
                _add(
                    getattr(item, "path", None),
                    getattr(item, "unified_diff", None)
                    or getattr(item, "diff", None),
                )
            else:
                _add(item, None)
    if isinstance(diffs, Mapping):
        for key, value in diffs.items():
            if isinstance(value, Mapping):
                _add(value.get("path") or key, value)
            else:
                _add(key, value)
    elif diffs is not None:
        _add("", diffs)
    return sources


def _lines_for_source(
    path: str,
    diff_text: str,
    work_dir: Path | None,
) -> list[tuple[int, str]]:
    if diff_text.strip():
        return iter_diff_added_lines(diff_text)
    if work_dir is None:
        return []
    try:
        full = Path(work_dir) / path
        if not full.is_file():
            return []
        try:
            if full.stat().st_size > 512 * 1024:
                return []
        except OSError:
            return []
        text = full.read_text(encoding="utf-8", errors="replace")
        return [(index + 1, line) for index, line in enumerate(text.splitlines())]
    except Exception:
        return []


def _test_stem_matches(source_path: str, test_paths: Sequence[str]) -> bool:
    stem = Path(source_path).stem.lower()
    if not stem:
        return False
    for test_path in test_paths:
        candidate = Path(test_path).name.lower()
        if stem in candidate:
            return True
    return False


# ---------------------------------------------------------------------------
# Deterministic analysis
# ---------------------------------------------------------------------------


def analyze_specialist_review(
    changed_files: Any | None = None,
    diffs: Any | None = None,
    *,
    work_dir: str | Path | None = None,
    include_reviewers: Iterable[str] | None = None,
    max_findings_per_reviewer: int = 40,
) -> SpecialistReviewResult:
    """Deterministically trigger specialist reviewers and emit findings."""
    try:
        sources = _collect_sources(changed_files, diffs)
        root = Path(str(work_dir)) if work_dir is not None and str(work_dir).strip() else None
        requested: set[str] | None = None
        if include_reviewers is not None:
            requested = {str(r).strip().lower() for r in include_reviewers if str(r).strip()}

        normalized_paths = sorted(sources)
        test_paths = [path for path in normalized_paths if is_test_path(path)]
        source_paths = [path for path in normalized_paths if is_source_path(path)]

        findings: list[ReviewFinding] = []
        triggered: dict[str, list[str]] = {}
        reviewers: list[str] = []

        def _allow(reviewer: str) -> bool:
            return requested is None or reviewer in requested

        counts: dict[str, int] = {}

        def _add_finding(finding: ReviewFinding) -> None:
            if counts.get(finding.reviewer, 0) >= max_findings_per_reviewer:
                return
            counts[finding.reviewer] = counts.get(finding.reviewer, 0) + 1
            findings.append(finding)

        for path in normalized_paths:
            path_lower = path.lower()
            lines = _lines_for_source(path, sources.get(path, ""), root)
            for reviewer, rules in _REVIEWER_RULES.items():
                if not _allow(reviewer):
                    continue
                matched_labels: list[str] = []
                for label, pattern, severity, issue, fix in rules:
                    pattern_hit = False
                    for line_no, line_text in lines:
                        match = pattern.search(line_text)
                        if match is None:
                            continue
                        pattern_hit = True
                        if label not in matched_labels:
                            matched_labels.append(label)
                            triggered.setdefault(reviewer, []).append(f"{path}:{line_no}:{label}")
                        _add_finding(
                            ReviewFinding(
                                reviewer=reviewer,
                                severity=severity,
                                path=path,
                                line=line_no,
                                issue=issue,
                                suggested_fix=fix,
                                evidence=match.group(0)[:160],
                            )
                        )
                    if (
                        not pattern_hit
                        and label == "wire_protocol"
                        and path_lower.endswith("wire/types.py")
                    ):
                        matched_labels.append(label)
                        triggered.setdefault(reviewer, []).append(f"{path}:wire_protocol")
                        _add_finding(
                            ReviewFinding(
                                reviewer=reviewer,
                                severity=severity,
                                path=path,
                                line=0,
                                issue=issue,
                                suggested_fix=fix,
                                evidence="wire/types.py modified",
                            )
                        )
                if matched_labels and reviewer not in reviewers:
                    reviewers.append(reviewer)

        # Test-coverage reviewer: source changed with no corresponding test.
        if _allow("test_coverage") and source_paths:
            test_triggered = False
            for path in source_paths:
                corresponding = _test_stem_matches(path, test_paths)
                if not test_paths:
                    test_triggered = True
                    _add_finding(
                        ReviewFinding(
                            reviewer="test_coverage",
                            severity="medium",
                            path=path,
                            line=0,
                            issue="Source file modified without corresponding test changes",
                            suggested_fix=(
                                "Add or update focused tests covering the changed "
                                "behavior and error branches."
                            ),
                            evidence="no test files changed",
                        )
                    )
                elif not corresponding:
                    test_triggered = True
                    _add_finding(
                        ReviewFinding(
                            reviewer="test_coverage",
                            severity="medium",
                            path=path,
                            line=0,
                            issue=(
                                "Source file modified without a corresponding test change"
                            ),
                            suggested_fix=(
                                f"Add/update a test whose name references '{Path(path).stem}' "
                                "and covers the changed behavior."
                            ),
                            evidence="changed tests do not reference this source stem",
                        )
                    )
                if not corresponding:
                    error_lines = [
                        (line_no, line_text)
                        for line_no, line_text in _lines_for_source(
                            path, sources.get(path, ""), root
                        )
                        if _ERROR_BRANCH_RE.search(line_text)
                    ]
                    for line_no, line_text in error_lines[:3]:
                        test_triggered = True
                        _add_finding(
                            ReviewFinding(
                                reviewer="test_coverage",
                                severity="low",
                                path=path,
                                line=line_no,
                                issue=(
                                    "Error/failure branch added without a corresponding "
                                    "test change"
                                ),
                                suggested_fix=(
                                    f"Add a test exercising the new error branch at "
                                    f"{path}:{line_no}."
                                ),
                                evidence=line_text.strip()[:160],
                            )
                        )
            if test_triggered and "test_coverage" not in reviewers:
                reviewers.append("test_coverage")

        # Canonical reviewer order.
        order = ("security", "concurrency", "schema", "test_coverage")
        reviewers = [name for name in order if name in reviewers]
        checklists = {
            name: list(REVIEWER_CHECKLISTS.get(name, ())) for name in reviewers
        }
        findings.sort(
            key=lambda f: (
                order.index(f.reviewer) if f.reviewer in order else len(order),
                -SEVERITY_ORDER.get(f.severity, 0),
                f.path,
                f.line,
                f.issue,
            )
        )
        return SpecialistReviewResult(
            reviewers=reviewers,
            findings=findings,
            checklists=checklists,
            triggered_patterns={k: list(v)[:20] for k, v in triggered.items()},
        )
    except Exception:
        return SpecialistReviewResult()


def detect_required_reviewers(
    changed_files: Any | None = None,
    diffs: Any | None = None,
    *,
    work_dir: str | Path | None = None,
) -> list[str]:
    """Return the specialist reviewer names triggered by the changes."""
    return analyze_specialist_review(
        changed_files, diffs, work_dir=work_dir
    ).reviewers


# Convenience aliases.
analyze_changes = analyze_specialist_review
select_reviewers = detect_required_reviewers


# ---------------------------------------------------------------------------
# Rendering / optional reviewer agent
# ---------------------------------------------------------------------------


def render_findings(result: SpecialistReviewResult | Sequence[ReviewFinding]) -> str:
    if isinstance(result, SpecialistReviewResult):
        findings = result.findings
        reviewers = result.reviewers
    else:
        findings = list(result)
        reviewers = []
    if not findings and not reviewers:
        return ""
    lines: list[str] = ["## Specialist Review Findings"]
    if reviewers:
        lines.append("triggered_reviewers: " + ", ".join(reviewers))
    for finding in findings:
        lines.append(
            f"- [{finding.severity}] {finding.reviewer} {finding.location()} — "
            f"{finding.issue}"
            + (
                f" (fix: {finding.suggested_fix})"
                if finding.suggested_fix
                else ""
            )
        )
    return "\n".join(lines)


def render_specialist_review_for_prompt(
    result: SpecialistReviewResult | None,
) -> str:
    """Render a compact prompt section, or ``""`` when nothing triggered."""
    if result is None or (not result.findings and not result.reviewers):
        return ""
    return render_findings(result)


def build_specialist_checklist_prompt(result: SpecialistReviewResult) -> str:
    """Prompt for the optional read-only reviewer agent (targeted checklists)."""
    lines = [
        "You are a read-only specialist reviewer. Do NOT modify any files.",
        "Review only the triggered specialist checklists below and return",
        "a JSON array of findings:",
        '[{"reviewer": "...", "severity": "critical|high|medium|low", '
        '"path": "file", "line": 1, "issue": "...", "suggested_fix": "..."}]',
        "",
    ]
    for reviewer in result.reviewers or list(result.checklists):
        lines.append(f"## {reviewer} checklist")
        for item in result.checklists.get(reviewer, REVIEWER_CHECKLISTS.get(reviewer, ())):
            lines.append(f"- {item}")
        lines.append("")
    rendered = render_findings(result)
    if rendered:
        lines.append("## Deterministic pattern findings")
        lines.append(rendered)
    return "\n".join(lines)


def parse_agent_findings(
    raw: str | bytes | Sequence[Mapping[str, Any]] | None,
    *,
    default_reviewers: Sequence[str] | None = None,
) -> list[ReviewFinding]:
    """Parse structured findings from reviewer-agent text or data (guarded)."""
    try:
        import orjson

        data: Any = raw
        if isinstance(raw, (str, bytes, bytearray)):
            text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else raw
            text = text.strip()
            if not text:
                return []
            raw_data: Any = None
            with contextlib.suppress(Exception):
                raw_data = orjson.loads(text)
            if raw_data is None:
                start = text.find("[")
                end = text.rfind("]")
                if start >= 0 and end > start:
                    with contextlib.suppress(Exception):
                        raw_data = orjson.loads(text[start : end + 1])
            if raw_data is None:
                start = text.find("{")
                end = text.rfind("}")
                if start >= 0 and end > start:
                    with contextlib.suppress(Exception):
                        raw_data = orjson.loads(text[start : end + 1])
            if raw_data is None:
                return []
            data = raw_data
        if isinstance(data, Mapping):
            if isinstance(data.get("findings"), (list, tuple)):
                data = data["findings"]
            else:
                data = [data]
        if not isinstance(data, (list, tuple)):
            return []
        default = (
            str(default_reviewers[0]).lower()
            if default_reviewers
            else "security"
        )
        findings: list[ReviewFinding] = []
        for item in data:
            if not isinstance(item, Mapping):
                continue
            finding = ReviewFinding.from_mapping(item, default_reviewer=default)
            if finding.issue or finding.suggested_fix:
                findings.append(finding)
            if len(findings) >= 50:
                break
        return findings
    except Exception:
        return []


async def run_readonly_specialist_agent(
    result: SpecialistReviewResult,
    *,
    parent_session: Any | None,
    work_dir: str | Path | None = None,
    timeout_s: float = 60.0,
) -> list[ReviewFinding]:
    """Optionally invoke the read-only (``agent_readonly.json``) reviewer agent.

    Failure-isolated: returns extra findings (possibly empty) and never raises.
    Requires a live SDK ``parent_session`` with provider/work_dir config; plain
    embedded/test callers can ignore this hook.
    """
    try:
        if parent_session is None or not (result.reviewers or result.findings):
            return []
        import asyncio

        from kimi_cli.tools.swarm import (
            SwarmTask,
            _mark_session_read_only,
            _resolve_subagent_session,
        )

        try:
            import kimix.base as base
            import kimix.utils as utils
            from kimix.utils.system_prompt import SystemPromptType
        except Exception:
            return []

        prompt = build_specialist_checklist_prompt(result)
        task = SwarmTask(prompt=prompt, agent_id=None, index=0)
        session, _session_id, resolved_prompt = await _resolve_subagent_session(
            task,
            "explore",
            parent_session,
            work_dir_override=Path(str(work_dir)) if work_dir is not None else None,
            agent_file_override=base._default_agent_file_dir / SPECIALIST_AGENT_FILE,
            agent_type_override=SystemPromptType.Reader,
        )
        chunks: list[str] = []

        def _output(text: str, _msg_type: Any) -> None:
            if text:
                chunks.append(str(text))

        async def _run() -> None:
            _mark_session_read_only(session)
            await utils.prompt_async(
                prompt_str=resolved_prompt,
                session=session,
                output_function=_output,
                info_print=False,
                merge_wire_messages=True,
                format_output=True,
            )

        try:
            await asyncio.wait_for(_run(), timeout=max(1.0, float(timeout_s)))
        finally:
            with contextlib.suppress(Exception):
                await utils.close_session_async(session)
        return parse_agent_findings(
            "".join(chunks), default_reviewers=result.reviewers
        )
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Git workspace change collection (supervisor review stage)
# ---------------------------------------------------------------------------


def collect_git_review_inputs(
    work_dir: str | Path,
    *,
    max_files: int = 40,
    max_file_bytes: int = 256 * 1024,
    timeout_s: float = 5.0,
) -> tuple[list[str], dict[str, str]]:
    """Synchronously collect changed files + diffs from a git worktree.

    Returns ``([], {})`` outside a git repo or on any failure.  Untracked files
    are represented as synthetic all-added diffs so pattern scanning can still
    inspect them.
    """
    import subprocess

    changed: list[str] = []
    diffs: dict[str, str] = {}
    try:
        root = Path(str(work_dir))
        if not root.is_dir():
            return [], {}
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        if status.returncode != 0 or not status.stdout:
            return [], {}
        for line in status.stdout.splitlines():
            if len(line) < 3:
                continue
            prefix = line[:2]
            path_text = line[2:].strip()
            if " -> " in path_text:
                path_text = path_text.split(" -> ", 1)[1].strip()
            path_text = _normalize_path(path_text.strip('"'))
            if path_text and path_text not in changed:
                changed.append(path_text)
        changed = changed[:max_files]
        for rel in changed:
            diff_text = ""
            with contextlib.suppress(Exception):
                result = subprocess.run(
                    ["git", "diff", "HEAD", "--", rel],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_s,
                )
                if result.returncode == 0:
                    diff_text = result.stdout or ""
            if not diff_text.strip():
                # Untracked file: synthesize an all-added diff so patterns match.
                full = root / rel
                with contextlib.suppress(Exception):
                    if full.is_file() and full.stat().st_size <= max_file_bytes:
                        content = full.read_text(encoding="utf-8", errors="replace")
                        lines = content.splitlines()
                        header = f"@@ -0,0 +1,{max(1, len(lines))} @@\n"
                        diff_text = header + "\n".join(f"+{line}" for line in lines)
            if diff_text:
                diffs[rel] = diff_text[:max_file_bytes]
        return changed, diffs
    except Exception:
        return [], {}
