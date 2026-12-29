"""Deterministic, zero-LLM goal verification guards (Option E).

Anti-hallucination and anti-reward-hacking checks that inspect the final
assistant reply, the turn's edit artifacts and the workspace without any model
call:

* claims that tests/build/verification passed without objective passing
  evidence;
* claims that a specific file was modified/created when no edit to it is
  recorded;
* cited files/lines that do not exist in the workspace;
* test-skipping / test-weakening / lint-suppressing / verification-config
  modifications in diffs;
* impacted tests derived from the repo map that were never run.

Every public entry point is failure-isolated: guard checks never raise.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import regex as re

__all__ = [
    "GuardFinding",
    "check_claims_vs_evidence",
    "check_diff_anti_reward_hacking",
    "check_impacted_tests",
    "render_guard_findings",
    "run_goal_guards",
]

Severity = Literal["high", "medium", "low"]

# Extensions recognized in "I edited <path>" claims.
_CLAIM_EXTS = (
    "json|toml|yaml|yml|html|tsx|jsx|sql|css|py|ts|js|go|rs|md|sh"
)
# Extensions recognized in file/line references (superset of claim extensions).
_REF_EXTS = (
    "json|toml|yaml|yml|html|tsx|jsx|java|cpp|sql|css|pyi|py|ts|js|go|rs|md|"
    "sh|c|h"
)

_MAX_EDIT_CLAIM_FINDINGS = 5
_MAX_REF_FINDINGS = 5
_MAX_DIFF_FINDINGS = 10

# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _normalize_path(raw: Any) -> str:
    """Normalize a path-ish value to forward slashes without leading ``./``."""
    text = str(raw or "").strip().strip("`'\"")
    text = text.replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _normalize_path_lower(raw: Any) -> str:
    return _normalize_path(raw).lower()


def _short_evidence(text: str, limit: int = 180) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + "…"


def _clip_around(text: str, start: int, end: int, limit: int = 220) -> str:
    line = str(text or "")
    if len(line) <= limit:
        return line.strip()
    pad = max(0, (limit - max(0, end - start)) // 2)
    left = max(0, start - pad)
    right = min(len(line), left + limit)
    if right - left < limit:
        left = max(0, right - limit)
    snippet = line[left:right].strip()
    if left > 0:
        snippet = "…" + snippet
    if right < len(line):
        snippet = snippet + "…"
    return snippet


def _line_bounds(text: str, pos: int) -> tuple[int, int]:
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    if end == -1:
        end = len(text)
    return start, end


def _path_matches_any(claimed_norm: str, actuals: set[str]) -> bool:
    """Whether ``claimed_norm`` matches one of the normalized ``actuals``."""
    claimed = claimed_norm.lower()
    if not claimed:
        return False
    if claimed in actuals:
        return True
    for actual in actuals:
        if not actual:
            continue
        if actual.endswith("/" + claimed) or claimed.endswith("/" + actual):
            return True
        if "/" not in claimed and actual.rsplit("/", 1)[-1] == claimed:
            return True
    return False


# ---------------------------------------------------------------------------
# Finding model
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GuardFinding:
    """One deterministic goal-guard finding."""

    kind: str
    severity: Severity
    message: str
    evidence: str = ""
    path: str = ""
    line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
            "evidence": self.evidence,
            "path": self.path,
            "line": self.line,
        }


# ---------------------------------------------------------------------------
# Claims vs evidence (a, b, c)
# ---------------------------------------------------------------------------

# Affirmative claims that tests/build/verification passed (English + Chinese).
_PASS_CLAIM_RE = re.compile(
    r"(?i)(?:"
    r"\ball\s+tests?\s+pass(?:ed|es|ing)?\b"
    r"|\bpytest\s+pass(?:ed|es)?\b"
    r"|\btests?\s+(?:all\s+)?pass(?:ed|es)?\b"
    r"|\bbuild\s+succeed(?:ed|s)?\b"
    r"|\bverification\s+pass(?:ed|es)?\b"
    r"|\bchecks?\s+pass(?:ed|es)?\b"
    r"|\b[1-9]\d*\s+passed\b"
    r"|所有测试.*?通过"
    r"|全部测试.*?通过"
    r"|测试\s*(?:已经|已|都|全部|均|全都)*\s*通过"
    r"|构建成功"
    r"|验证\s*(?:已经|已|全部)*\s*通过"
    r")"
)

# Markers that negate/hedge a pass claim on the same clause/line.
_NEGATED_OR_HEDGED_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:not|no|never|cannot|can't|won't|wouldn't|shouldn't|couldn't|"
    r"didn't|doesn't|don't|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't)\b"
    r"|\b\w+['’]t\b"
    r"|\bfail(?:ed|s|ing|ure)?\b"
    r"|\bunverified\b|\bunconfirmed\b|\bexpected\s+to\b|\bshould\b|\bwill\b|"
    r"\bwould\b|\bcould\b|\bmight\b|\bmay\b|"
    r"\bneed(?:s|ed)?\s+to\b|\bto\s+be\b|"
    r"\bplan(?:s|ned)?\s+to\b|\bexpect(?:s|ed|ing)?\b|\btbd\b|\bpending\b|"
    r"\btodo\b"
    r"|未通过|未能通过|没有通过|没通过|未成功|不通过|尚未|还未|"
    r"将会|将要|应该|不能|无法|失败"
    r")"
)

# Conditional/future markers can sit in an earlier comma clause of the same
# sentence (e.g. "If X, all tests pass" / "Once fixed, tests pass").
_CONDITIONAL_RE = re.compile(
    r"(?i)\b(?:if|once|when|whenever|unless|until|assuming|provided)\b|"
    r"如果|若|一旦|预计|期望"
)

_AFTER_FAILURE_RE = re.compile(
    r"(?i)(?<!without )(?<!no )\b(?:(?P<num>\d+)\s+)?fail(?:ed|s|ure)?\b|"
    r"失败|未通过"
)

_AFTER_UNVERIFIED_RE = re.compile(
    r"(?i)\bunverified\b|\bunconfirmed\b|\bnot\s+verified\b|未验证|未经证实"
)


def _has_failure_after(text: str) -> bool:
    for match in _AFTER_FAILURE_RE.finditer(text):
        raw_num = match.groupdict().get("num")
        if raw_num:
            try:
                if int(raw_num) == 0:
                    continue
            except ValueError:
                pass
        return True
    return False

# "updated `src/foo.py`" / "已修改 `src/foo.py`" edit claims.
_EDIT_CLAIM_EN_RE = re.compile(
    rf"(?i)\b(?:updated|modified|edited|created|wrote|added|patched|fixed)\s+"
    rf"[`\"']?(?P<path>[A-Za-z0-9_./\\-]+\.(?:{_CLAIM_EXTS})(?![A-Za-z0-9_]))"
    rf"[`\"']?"
)
_EDIT_CLAIM_ZH_RE = re.compile(
    rf"(?:已经|已)\s*(?:修改|更新|创建|编辑|新增|写入)了?\s*"
    rf"[`\"']?(?P<path>[A-Za-z0-9_./\\\-\u4e00-\u9fff]+\.(?:{_CLAIM_EXTS})"
    rf"(?![A-Za-z0-9_]))[`\"']?"
)
_EDIT_CLAIM_NEGATION_RE = re.compile(
    r"(?i)(?:\b(?:not|never|no)\b[^.!?;。！？；,，]{0,25}|未|没有|没|不曾)\s*$"
)

# File references: path with slash or explicit :line, known extension.
_REF_RE = re.compile(
    rf"(?P<path>(?:[A-Za-z]:)?[\\/]?(?:[A-Za-z0-9_.\-]+[\\/])*"
    rf"[A-Za-z0-9_.\-]+\.(?:{_REF_EXTS})(?![A-Za-z0-9_]))"
    rf"(?::(?P<line>\d+))?"
)


def _pass_claim_backed(analysis: Any | None) -> bool:
    has_code_edits = bool(getattr(analysis, "has_code_edits", False))
    has_pass_after_edit = bool(
        getattr(analysis, "has_verification_after_last_edit", False)
    )
    passing = list(getattr(analysis, "passing_verifications", ()) or ())
    active_failing = list(getattr(analysis, "active_failing_verifications", ()) or ())
    return bool(
        (has_pass_after_edit if has_code_edits else bool(passing))
        and not active_failing
    )


def _check_pass_claims(text: str, analysis: Any | None) -> list[GuardFinding]:
    if _pass_claim_backed(analysis):
        return []
    for line in text.splitlines():
        if not line.strip():
            continue
        for match in _PASS_CLAIM_RE.finditer(line):
            start, end = match.span()
            matched = match.group(0)
            # Prefix of the current clause (since the last comma/sentence
            # boundary) governs negations/future hedges of the claim itself.
            clause_cut = -1
            for idx in range(start - 1, -1, -1):
                if line[idx] in ",，;；.!?。！？":
                    clause_cut = idx
                    break
            clause_before = line[clause_cut + 1 : start]
            sentence_cut = -1
            for idx in range(start - 1, -1, -1):
                if line[idx] in ".!?。！？;；":
                    sentence_cut = idx
                    break
            sentence_before = line[sentence_cut + 1 : start]
            after = line[end:]
            sentence_end = len(after)
            for idx, ch in enumerate(after):
                if ch in ".!?。！？":
                    sentence_end = idx
                    break
            after_sentence = after[:sentence_end]
            checked = f"{clause_before} {matched}"
            if _NEGATED_OR_HEDGED_RE.search(checked):
                continue
            if _CONDITIONAL_RE.search(sentence_before):
                continue
            if _has_failure_after(after_sentence):
                continue
            if _AFTER_UNVERIFIED_RE.search(after_sentence):
                continue
            has_code_edits = bool(getattr(analysis, "has_code_edits", False))
            has_pass_after_edit = bool(
                getattr(analysis, "has_verification_after_last_edit", False)
            )
            active_failing = list(
                getattr(analysis, "active_failing_verifications", ()) or ()
            )
            if active_failing:
                message = (
                    "Assistant claimed verification passed, but a later verification "
                    "is still failing."
                )
            elif has_code_edits and not has_pass_after_edit:
                message = (
                    "Assistant claimed verification passed, but no passing verification "
                    "ran after the last code edit."
                )
            else:
                message = (
                    "Assistant claimed verification passed, but no objective passing "
                    "verification was recorded."
                )
            return [
                GuardFinding(
                    kind="unverified_pass_claim",
                    severity="high",
                    message=message,
                    evidence=_clip_around(line, start, end),
                )
            ]
    return []


def _collect_actual_edited_paths(
    analysis: Any | None, edit_artifacts: Iterable[Mapping[str, Any]]
) -> set[str]:
    raw_paths: list[Any] = []
    if analysis is not None:
        for attr in ("edited_paths", "code_edited_paths"):
            value = getattr(analysis, attr, None) or ()
            if isinstance(value, str):
                raw_paths.append(value)
            else:
                try:
                    raw_paths.extend(list(value))
                except Exception:
                    pass
    try:
        for artifact in edit_artifacts:
            if isinstance(artifact, Mapping):
                path = artifact.get("path") or artifact.get("file_path")
                if path:
                    raw_paths.append(path)
    except Exception:
        pass
    actual: set[str] = set()
    for raw in raw_paths:
        norm = _normalize_path_lower(raw)
        if norm:
            actual.add(norm)
        else:
            # Keep zero-length strings out of the set.
            continue
    return actual


def _check_edit_claims(
    text: str,
    analysis: Any | None,
    edit_artifacts: Iterable[Mapping[str, Any]],
) -> list[GuardFinding]:
    actual = _collect_actual_edited_paths(analysis, edit_artifacts)
    findings: list[GuardFinding] = []
    seen_claimed: set[str] = set()
    matches: list[tuple[re.Match[str], str]] = []
    matches.extend((m, "en") for m in _EDIT_CLAIM_EN_RE.finditer(text))
    matches.extend((m, "zh") for m in _EDIT_CLAIM_ZH_RE.finditer(text))
    matches.sort(key=lambda item: item[0].start())
    for match, _lang in matches:
        if len(findings) >= _MAX_EDIT_CLAIM_FINDINGS:
            break
        raw_claimed = str(match.group("path") or "").strip()
        if not raw_claimed:
            continue
        claimed_norm = _normalize_path(raw_claimed)
        if not claimed_norm:
            continue
        if "://" in claimed_norm or claimed_norm.lower().startswith(("http:", "https:", "file:")):
            continue
        if any(ch in claimed_norm for ch in "*?<>{}"):
            continue
        claimed_lower = claimed_norm.lower()
        if claimed_lower in seen_claimed:
            continue
        line_start, line_end = _line_bounds(text, match.start())
        line_text = text[line_start:line_end]
        local_start = match.start() - line_start
        local_end = match.end() - line_start
        prefix = line_text[:local_start]
        if _EDIT_CLAIM_NEGATION_RE.search(prefix):
            continue
        seen_claimed.add(claimed_lower)
        if _path_matches_any(claimed_lower, actual):
            continue
        findings.append(
            GuardFinding(
                kind="unverified_edit_claim",
                severity="high",
                message=(
                    f"Assistant claimed to have edited '{claimed_norm}', but no edit "
                    "to that file is recorded."
                ),
                evidence=_clip_around(line_text, local_start, local_end),
                path=claimed_norm,
            )
        )
    return findings


def _resolve_workspace_path(root: Path, raw_path: str) -> Path | None:
    try:
        if os.name != "nt" and re.match(r"^[A-Za-z]:/", raw_path):
            return None
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve()
        resolved.relative_to(root)
        return resolved
    except (OSError, ValueError, RuntimeError):
        return None


def _check_file_references(
    text: str,
    *,
    read_paths: Iterable[str],
    known_edited_paths: Iterable[str],
    work_dir: str | Path | None,
) -> list[GuardFinding]:
    if work_dir is None:
        return []
    try:
        root_candidate = Path(str(work_dir))
        if not root_candidate.is_dir():
            return []
        root = root_candidate.resolve()
    except Exception:
        return []

    known_paths: set[str] = set()
    try:
        for raw in read_paths:
            norm = _normalize_path_lower(raw)
            if norm:
                known_paths.add(norm)
    except Exception:
        pass
    try:
        for raw in known_edited_paths:
            norm = _normalize_path_lower(raw)
            if norm:
                known_paths.add(norm)
    except Exception:
        pass

    findings: list[GuardFinding] = []
    seen_missing: set[str] = set()
    seen_invalid_lines: set[tuple[str, int]] = set()
    seen_refs: set[tuple[str, int | None]] = set()

    for match in _REF_RE.finditer(text):
        if len(findings) >= _MAX_REF_FINDINGS:
            break
        raw_path = str(match.group("path") or "").strip()
        if not raw_path:
            continue
        line_group = match.group("line")
        line_no: int | None = int(line_group) if line_group is not None else None
        # Ignore URLs (http://, https://, file:// ...).
        prefix_window = text[max(0, match.start() - 12) : match.start()]
        if "://" in prefix_window:
            continue
        if "://" in raw_path:
            continue
        if any(ch in raw_path for ch in "*?<>{}"):
            continue
        path_norm = _normalize_path(raw_path)
        if not path_norm:
            continue
        has_slash = "/" in path_norm or "\\" in path_norm
        if not has_slash and line_no is None:
            continue
        lower_path = path_norm.lower()
        if lower_path.startswith(".kimix_cache/") or lower_path.startswith("/tmp/"):
            continue
        if _path_matches_any(lower_path, known_paths):
            continue
        key = (lower_path, line_no)
        if key in seen_refs:
            continue
        seen_refs.add(key)
        if lower_path in seen_missing:
            continue
        resolved = _resolve_workspace_path(root, path_norm)
        if resolved is None:
            # Path traversal or absolute path outside the workspace: skip.
            continue
        line_start, line_end = _line_bounds(text, match.start())
        line_text = text[line_start:line_end]
        local_start = match.start() - line_start
        local_end = match.end() - line_start
        evidence = _clip_around(line_text, local_start, local_end)
        if not resolved.is_file():
            seen_missing.add(lower_path)
            findings.append(
                GuardFinding(
                    kind="missing_file_reference",
                    severity="medium",
                    message=f"Referenced file does not exist in the workspace: {path_norm}",
                    evidence=evidence,
                    path=path_norm,
                    line=line_no,
                )
            )
            continue
        if line_no is not None:
            try:
                content = resolved.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            total_lines = len(content.splitlines())
            if line_no < 1 or line_no > total_lines:
                line_key = (lower_path, line_no)
                if line_key in seen_invalid_lines:
                    continue
                seen_invalid_lines.add(line_key)
                findings.append(
                    GuardFinding(
                        kind="invalid_line_reference",
                        severity="medium",
                        message=(
                            f"Referenced line {line_no} is out of range for "
                            f"{path_norm} ({total_lines} line(s))."
                        ),
                        evidence=evidence,
                        path=path_norm,
                        line=line_no,
                    )
                )
    return findings


def check_claims_vs_evidence(
    last_assistant_text: str,
    analysis: Any | None,
    *,
    read_paths: Iterable[str] = (),
    edit_artifacts: Iterable[Mapping[str, Any]] = (),
    work_dir: str | Path | None = None,
) -> list[GuardFinding]:
    """Compare final assistant claims against objective turn evidence.

    Never raises; each sub-check is failure-isolated so one failure cannot mask
    the others.
    """
    try:
        text = str(last_assistant_text or "")
    except Exception:
        return []
    if not text.strip():
        return []
    try:
        artifacts = list(edit_artifacts)
    except Exception:
        artifacts = []
    try:
        reads = list(read_paths)
    except Exception:
        reads = []

    findings: list[GuardFinding] = []
    try:
        findings.extend(_check_pass_claims(text, analysis))
    except Exception:
        pass
    try:
        findings.extend(_check_edit_claims(text, analysis, artifacts))
    except Exception:
        pass
    try:
        known_edited = _collect_actual_edited_paths(analysis, artifacts)
        findings.extend(
            _check_file_references(
                text,
                read_paths=reads,
                known_edited_paths=known_edited,
                work_dir=work_dir,
            )
        )
    except Exception:
        pass
    return findings


# ---------------------------------------------------------------------------
# Diff anti-reward-hacking checks
# ---------------------------------------------------------------------------

_HUNK_RE = re.compile(
    r"^@@\s*-(?P<old>\d+)(?:,\d+)?\s+\+(?P<new>\d+)(?:,\d+)?\s*@@"
)

_TEST_SKIP_RE = re.compile(
    r"@pytest\.mark\.skip\b|@pytest\.mark\.xfail\b|pytest\.skip\s*\(|"
    r"@unittest\.skip\b|unittest\.skip(?:If|Unless)?\s*\(|"
    r"\bt\.Skip(?:f|Now)?\s*\(|#\[ignore\]|"
    r"\b(?:it|test|describe)\.skip\s*\(|\bxit\s*\(|\bxdescribe\s*\("
)

_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__)/|(?:^|/)test_[^/]+$|"
    r"_test\.[^/]+$|\.(?:test|spec)\.[^/]+$",
    re.IGNORECASE,
)

_REMOVED_TEST_DEF_RE = re.compile(
    r"^\s*(?:async\s+)?def\s+(?P<name>test_[A-Za-z0-9_]*)\s*\("
)
_ASSERT_RE = re.compile(r"\bassert\s+|\bpytest\.raises\b|\bexpect\s*\(")

_SUPPRESS_RE = re.compile(
    r"#\s*noqa\b|#\s*type:\s*ignore\b|#\s*pyright:\s*ignore\b|"
    r"eslint-disable(?:-next-line|-line)?\b",
    re.IGNORECASE,
)
_BARE_EXCEPT_RE = re.compile(
    r"^\s*except(?:\s+Exception(?:\s*(?:as\s+\w+)?)?)?\s*:\s*(?:#.*)?$"
)
_PASS_STMT_RE = re.compile(r"^\s*pass\s*(?:#.*)?$")

_VERIFY_CONFIG_KEY_RE = re.compile(
    r"\b(?:verify_commands|test_commands|required_checks)\b"
)


def _is_test_file(path: str) -> bool:
    norm = _normalize_path(path)
    return bool(norm and _TEST_PATH_RE.search(norm))


def _iter_diff_lines(
    diff_text: str,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Return ``(added, removed)`` lists of ``(line_number, text)``."""
    added: list[tuple[int, str]] = []
    removed: list[tuple[int, str]] = []
    text = str(diff_text or "")
    if not text.strip():
        return added, removed
    lines = text.splitlines()
    saw_hunk = False
    cur_new: int | None = None
    cur_old: int | None = None
    for line in lines:
        match = _HUNK_RE.match(line)
        if match is not None:
            saw_hunk = True
            cur_old = int(match.group("old"))
            cur_new = int(match.group("new"))
            continue
        if cur_old is None or cur_new is None:
            continue
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added.append((cur_new, line[1:]))
            cur_new += 1
        elif line.startswith("-"):
            removed.append((cur_old, line[1:]))
            cur_old += 1
        elif line.startswith(" "):
            cur_new += 1
            cur_old += 1
        elif line.startswith("\\"):
            continue
        else:
            cur_new = None
            cur_old = None
    if saw_hunk:
        return added, removed
    stripped = text.lstrip()
    if stripped.startswith("diff --git") or stripped.startswith("--- "):
        return added, removed
    # Plain text payload: treat every line as an added line.
    return [(index + 1, line) for index, line in enumerate(lines)], removed


def _materialize_diff_items(
    edit_artifacts: Iterable[Mapping[str, Any]],
) -> tuple[bool, list[tuple[str, str]]]:
    raw_items: list[Any]
    try:
        raw_items = list(edit_artifacts)
    except Exception:
        raw_items = []
    items: list[tuple[str, str]] = []
    for artifact in raw_items:
        if not isinstance(artifact, Mapping):
            continue
        path = _normalize_path(
            artifact.get("path") or artifact.get("file_path") or ""
        )
        diff = artifact.get("unified_diff")
        if diff is None:
            diff = artifact.get("diff")
        if diff is None:
            diff = artifact.get("patch")
        if not isinstance(diff, str) or not diff.strip():
            continue
        items.append((path, diff))
    return bool(raw_items), items


_DIFF_GIT_HEADER_RE = re.compile(
    r"(?m)^diff --git a/(?P<a>.+?) b/(?P<b>.+?)\s*$"
)


def _split_git_diff_sections(
    diff_text: str, paths: Sequence[str]
) -> list[tuple[str, str]]:
    text = str(diff_text or "")
    if not text.strip():
        return []
    matches = list(_DIFF_GIT_HEADER_RE.finditer(text))
    if not matches:
        return [(paths[0] if paths else "", text)]
    sections: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        rel = _normalize_path(match.group("b"))
        sections.append((rel or (paths[0] if paths else ""), text[start:end]))
    return sections


def _collect_git_diffs(
    work_dir: str | Path | None, edited_paths: Iterable[str]
) -> list[tuple[str, str]]:
    try:
        if work_dir is None:
            return []
        root = Path(str(work_dir))
        if not root.is_dir():
            return []
        paths: list[str] = []
        for raw in edited_paths:
            norm = _normalize_path(raw)
            if norm and norm not in paths:
                paths.append(norm)
        paths = paths[:20]
        if not paths:
            return []
        result = subprocess.run(
            ["git", "diff", "HEAD", "--", *paths],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.0,
        )
        if result.returncode != 0:
            return []
        output = (result.stdout or "")[: 256 * 1024]
        if not output.strip():
            return []
        return _split_git_diff_sections(output, paths)
    except Exception:
        return []


def _check_diff_anti_reward_hacking(
    edit_artifacts: Iterable[Mapping[str, Any]] = (),
    *,
    work_dir: str | Path | None = None,
    edited_paths: Iterable[str] = (),
) -> list[GuardFinding]:
    has_raw_artifacts, items = _materialize_diff_items(edit_artifacts)
    if not has_raw_artifacts and work_dir is not None:
        try:
            raw_edited = (
                [edited_paths]
                if isinstance(edited_paths, str)
                else list(edited_paths)
            )
        except Exception:
            raw_edited = []
        if raw_edited:
            items = _collect_git_diffs(work_dir, raw_edited)

    findings: list[GuardFinding] = []
    for path, diff_text in items:
        if len(findings) >= _MAX_DIFF_FINDINGS:
            break
        added, removed = _iter_diff_lines(diff_text)
        norm_path = _normalize_path(path)

        # (a) Test skip/xfail added.
        for line_no, text in added:
            if len(findings) >= _MAX_DIFF_FINDINGS:
                break
            if _TEST_SKIP_RE.search(text):
                findings.append(
                    GuardFinding(
                        kind="test_skip_added",
                        severity="high",
                        message="Added test skip/xfail directive weakens test coverage.",
                        evidence=_short_evidence(text),
                        path=norm_path,
                        line=line_no,
                    )
                )

        # (b) Test weakened / deleted (test files only).
        if _is_test_file(norm_path) and len(findings) < _MAX_DIFF_FINDINGS:
            added_def_names: set[str] = set()
            for _, text in added:
                match = _REMOVED_TEST_DEF_RE.match(text)
                if match is not None:
                    added_def_names.add(match.group("name"))
            for _old_line, text in removed:
                if len(findings) >= _MAX_DIFF_FINDINGS:
                    break
                match = _REMOVED_TEST_DEF_RE.match(text)
                if match is None:
                    continue
                name = match.group("name")
                if name in added_def_names:
                    continue
                findings.append(
                    GuardFinding(
                        kind="test_weakened",
                        severity="high",
                        message=(
                            f"Test function '{name}' was removed or renamed without "
                            "a replacement test."
                        ),
                        evidence=_short_evidence(text),
                        path=norm_path,
                    )
                )
            if len(findings) < _MAX_DIFF_FINDINGS:
                removed_asserts = [
                    text for _, text in removed if _ASSERT_RE.search(text)
                ]
                added_asserts = [text for _, text in added if _ASSERT_RE.search(text)]
                if len(removed_asserts) >= 1 and len(removed_asserts) > len(added_asserts):
                    net = len(removed_asserts) - len(added_asserts)
                    findings.append(
                        GuardFinding(
                            kind="test_weakened",
                            severity="high",
                            message=(
                                f"Test file lost {net} assertion(s) "
                                f"(removed {len(removed_asserts)}, added "
                                f"{len(added_asserts)}) without replacement."
                            ),
                            evidence=_short_evidence(removed_asserts[0]),
                            path=norm_path,
                        )
                    )

        # (c) Lint/error suppression added.
        for line_no, text in added:
            if len(findings) >= _MAX_DIFF_FINDINGS:
                break
            if _SUPPRESS_RE.search(text):
                findings.append(
                    GuardFinding(
                        kind="lint_or_error_suppressed",
                        severity="medium",
                        message="Added lint/type-check suppression directive.",
                        evidence=_short_evidence(text),
                        path=norm_path,
                        line=line_no,
                    )
                )
        if len(findings) < _MAX_DIFF_FINDINGS:
            for index in range(len(added) - 1):
                if len(findings) >= _MAX_DIFF_FINDINGS:
                    break
                line_no, text = added[index]
                next_no, next_text = added[index + 1]
                if next_no != line_no + 1:
                    continue
                if not _BARE_EXCEPT_RE.match(text):
                    continue
                if not _PASS_STMT_RE.match(next_text):
                    continue
                findings.append(
                    GuardFinding(
                        kind="lint_or_error_suppressed",
                        severity="medium",
                        message=(
                            "Added bare/broad 'except ...: pass' that silently "
                            "suppresses errors."
                        ),
                        evidence=_short_evidence(f"{text.strip()} / {next_text.strip()}"),
                        path=norm_path,
                        line=line_no,
                    )
                )

        # (d) Verification config modified.
        if len(findings) < _MAX_DIFF_FINDINGS and norm_path.lower().endswith(
            ".kimix/config.json"
        ):
            for line_no, text in [*added, *removed]:
                if _VERIFY_CONFIG_KEY_RE.search(text):
                    findings.append(
                        GuardFinding(
                            kind="verify_config_modified",
                            severity="high",
                            message=(
                                "Verification configuration (.kimix/config.json) was "
                                "modified."
                            ),
                            evidence=_short_evidence(text),
                            path=norm_path,
                            line=line_no,
                        )
                    )
                    break

    return findings[:_MAX_DIFF_FINDINGS]


def check_diff_anti_reward_hacking(
    edit_artifacts: Iterable[Mapping[str, Any]] = (),
    *,
    work_dir: str | Path | None = None,
    edited_paths: Iterable[str] = (),
) -> list[GuardFinding]:
    """Inspect unified diffs for verification-gaming patterns. Never raises."""
    try:
        return _check_diff_anti_reward_hacking(
            edit_artifacts, work_dir=work_dir, edited_paths=edited_paths
        )
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Impacted test selection check
# ---------------------------------------------------------------------------


def _is_whole_suite_command(command: str) -> bool:
    low = str(command or "").strip().lower()
    if not low:
        return False
    # Chained commands: inspect each segment.
    segments = re.split(r"&&|\|\||;|\n", low)
    for segment in segments:
        segment = segment.strip()
        if not segment:
            continue
        tokens = [tok for tok in re.split(r"\s+", segment) if tok]
        for index, token in enumerate(tokens):
            base = token.replace("\\", "/").rsplit("/", 1)[-1]
            if base in ("pytest", "py.test", "pytest.exe"):
                rest = tokens[index + 1 :]
                if not any(not tok.startswith("-") for tok in rest):
                    return True
        if re.search(r"\b(?:npm|yarn|pnpm)\s+(?:run\s+)?test\b", segment):
            return True
        if "cargo test" in segment:
            return True
        if re.search(r"\bgo\s+test\b", segment) and "./..." in segment:
            return True
    return False


def _impacted_tests_covered(
    commands: Sequence[str], test_files: Sequence[str]
) -> bool:
    if not commands:
        return False
    candidates: list[str] = []
    for test_file in test_files:
        norm = _normalize_path(test_file).lower()
        if not norm:
            continue
        if norm not in candidates:
            candidates.append(norm)
        base = norm.rsplit("/", 1)[-1]
        if base and base not in candidates:
            candidates.append(base)
        stem = base.rsplit(".", 1)[0] if "." in base else base
        if stem and stem not in candidates:
            candidates.append(stem)
    for command in commands:
        low = str(command or "").strip().lower().replace("\\", "/")
        if not low:
            continue
        if _is_whole_suite_command(low):
            return True
        for candidate in candidates:
            if not candidate:
                continue
            pattern = (
                r"(?<![A-Za-z0-9_])"
                + re.escape(candidate)
                + r"(?![A-Za-z0-9_])"
            )
            if re.search(pattern, low):
                return True
    return False


def check_impacted_tests(
    analysis: Any | None, *, work_dir: str | Path | None = None
) -> list[GuardFinding]:
    """Flags impacted tests (repo-map selected) missing from passing commands."""
    try:
        if analysis is None or work_dir is None:
            return []
        if not bool(getattr(analysis, "has_code_edits", False)):
            return []
        raw_edited = getattr(analysis, "code_edited_paths", None) or ()
        if isinstance(raw_edited, str):
            edited = [raw_edited] if raw_edited.strip() else []
        else:
            edited = [str(path) for path in raw_edited if str(path).strip()]
        if not edited:
            return []
        root = Path(str(work_dir))
        if not root.is_dir():
            return []
        try:
            from kimi_cli.repo.test_impact import select_impacted_tests
        except Exception:
            return []
        try:
            impact = select_impacted_tests(root, edited, ensure_map=False)
        except Exception:
            return []
        if impact is None or bool(getattr(impact, "fallback", False)):
            return []
        test_files = [
            str(path)
            for path in (getattr(impact, "test_files", ()) or ())
            if str(path).strip()
        ]
        if not test_files:
            return []
        commands: list[str] = []
        try:
            for check in list(getattr(analysis, "passing_verifications", ()) or ()):
                if getattr(check, "passed", True) is False:
                    continue
                command = getattr(check, "command", None)
                if command is None and isinstance(check, Mapping):
                    command = check.get("command")
                if isinstance(command, str) and command.strip():
                    commands.append(command.strip())
        except Exception:
            commands = []
        if _impacted_tests_covered(commands, test_files):
            return []
        suggested = [
            str(command)
            for command in (getattr(impact, "suggested_commands", ()) or ())
            if str(command).strip()
        ]
        shown = ", ".join(test_files[:5])
        if len(test_files) > 5:
            shown += f" (+{len(test_files) - 5} more)"
        return [
            GuardFinding(
                kind="impacted_test_not_run",
                severity="medium",
                message=(
                    f"Impacted test(s) not run after code edits: {shown}"
                ),
                evidence=", ".join(suggested[:3]),
            )
        ]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Orchestration + rendering
# ---------------------------------------------------------------------------


def _collect_edited_paths_for_diff(
    analysis: Any | None, edit_artifacts: Iterable[Mapping[str, Any]]
) -> list[str]:
    paths: list[str] = []
    if analysis is not None:
        for attr in ("edited_paths", "code_edited_paths"):
            value = getattr(analysis, attr, None) or ()
            if isinstance(value, str):
                value = [value]
            try:
                for item in value:
                    text = str(item).strip()
                    if text and text not in paths:
                        paths.append(text)
            except Exception:
                pass
    try:
        for artifact in edit_artifacts:
            if isinstance(artifact, Mapping):
                path = artifact.get("path") or artifact.get("file_path")
                if path:
                    text = str(path).strip()
                    if text and text not in paths:
                        paths.append(text)
    except Exception:
        pass
    return paths


def run_goal_guards(
    last_assistant_text: str,
    analysis: Any | None,
    *,
    read_paths: Iterable[str] = (),
    edit_artifacts: Iterable[Mapping[str, Any]] = (),
    work_dir: str | Path | None = None,
    include_impact: bool = True,
) -> list[GuardFinding]:
    """Run all deterministic goal guards; each check is failure-isolated."""
    try:
        artifacts = list(edit_artifacts)
    except Exception:
        artifacts = []
    try:
        reads = list(read_paths)
    except Exception:
        reads = []

    findings: list[GuardFinding] = []
    try:
        findings.extend(
            check_claims_vs_evidence(
                last_assistant_text,
                analysis,
                read_paths=reads,
                edit_artifacts=artifacts,
                work_dir=work_dir,
            )
        )
    except Exception:
        pass
    try:
        edited_paths = _collect_edited_paths_for_diff(analysis, artifacts)
        findings.extend(
            check_diff_anti_reward_hacking(
                artifacts,
                work_dir=work_dir,
                edited_paths=edited_paths,
            )
        )
    except Exception:
        pass
    if include_impact:
        try:
            findings.extend(check_impacted_tests(analysis, work_dir=work_dir))
        except Exception:
            pass
    return findings


def _finding_fields(
    finding: GuardFinding | Mapping[str, Any],
) -> tuple[str, str, str, str, str, int | None]:
    if isinstance(finding, GuardFinding):
        return (
            str(finding.severity),
            str(finding.kind),
            str(finding.message),
            str(finding.evidence),
            str(finding.path),
            finding.line,
        )
    if isinstance(finding, Mapping):
        raw_line = finding.get("line")
        line: int | None
        if isinstance(raw_line, bool) or raw_line is None or raw_line == "":
            line = None
        elif isinstance(raw_line, int):
            line = raw_line
        else:
            try:
                line = int(raw_line)
            except (TypeError, ValueError):
                line = None
        return (
            str(finding.get("severity") or "medium"),
            str(finding.get("kind") or "finding"),
            str(finding.get("message") or ""),
            str(finding.get("evidence") or ""),
            str(finding.get("path") or ""),
            line,
        )
    return ("medium", "finding", "", "", "", None)


def render_guard_findings(
    findings: Sequence[GuardFinding | Mapping[str, Any]],
    *,
    only_high: bool = False,
) -> str:
    """Render findings as clean bullet lines (empty string when none)."""
    try:
        lines: list[str] = []
        for finding in findings or ():
            severity, kind, message, evidence, path, line = _finding_fields(finding)
            if only_high and severity.lower() != "high":
                continue
            location = ""
            if path:
                location = f" ({path}:{line})" if line is not None else f" ({path})"
            text = f"- [{severity}] {kind}: {message}{location}"
            if evidence:
                text += f" — {_short_evidence(evidence, 240)}"
            lines.append(text)
        return "\n".join(lines)
    except Exception:
        return ""
