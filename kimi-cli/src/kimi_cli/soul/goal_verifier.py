"""Independent read-only goal verifier (Option D).

Runs an independent, read-only subagent (the same ``agent_readonly.json``
profile used by :mod:`kimi_cli.soul.specialist_review`) that adversarially
checks whether the original user goal is objectively satisfied by the git
diff and the objective tool evidence.  The verifier must answer with strict
JSON (``PASS`` / ``NEEDS_FIX`` / ``INSUFFICIENT_EVIDENCE`` + gaps), and the
host validates every cited ``path``/``line`` against the workspace before the
gaps are used as feedback.

Failure-isolated: every entry point returns a structured result and never
raises.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import orjson
import regex as re

from kimi_cli.soul.specialist_review import (
    SPECIALIST_AGENT_FILE,
    collect_git_review_inputs,
)

__all__ = [
    "MAX_VERIFIER_ROUNDS",
    "VerifierGap",
    "VerifierResult",
    "build_verifier_prompt",
    "parse_verifier_output",
    "verify_gap_citations",
    "format_verifier_feedback",
    "run_readonly_goal_verifier",
]

MAX_VERIFIER_ROUNDS = 2

Verdict = Literal["PASS", "NEEDS_FIX", "INSUFFICIENT_EVIDENCE"]

_MAX_PROMPT_GOAL_CHARS = 12_000
_MAX_PROMPT_DIFF_CHARS = 24_000
_MAX_PROMPT_EVIDENCE_CHARS = 8_000
_MAX_PROMPT_CLAIMS_CHARS = 8_000
_MAX_GAPS = 50

_TRUNCATION_MARKER = "\n... [truncated]"

_VERDICTS: frozenset[str] = frozenset(
    {"PASS", "NEEDS_FIX", "INSUFFICIENT_EVIDENCE"}
)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class VerifierGap:
    """One concrete gap reported by the independent verifier."""

    issue: str
    path: str = ""
    line: int | None = None
    requirement: str = ""
    suggested_fix: str = ""
    citation_verified: bool | None = None
    citation_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "issue": self.issue,
            "path": self.path,
            "line": self.line,
            "requirement": self.requirement,
            "suggested_fix": self.suggested_fix,
            "citation_verified": self.citation_verified,
            "citation_note": self.citation_note,
        }


@dataclass(slots=True)
class VerifierResult:
    """Structured result of one independent goal verification pass."""

    verdict: Verdict
    summary: str = ""
    gaps: list[VerifierGap] = field(default_factory=list)
    raw_output: str = ""
    rounds_used: int = 1
    unverified_citations: int = 0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "summary": self.summary,
            "gaps": [gap.to_dict() for gap in self.gaps],
            "raw_output": self.raw_output,
            "rounds_used": self.rounds_used,
            "unverified_citations": self.unverified_citations,
            "error": self.error,
        }

    def render(self) -> str:
        lines: list[str] = [f"Verifier verdict: {self.verdict}"]
        if self.summary:
            lines.append(f"Summary: {self.summary}")
        if self.error:
            lines.append(f"Error: {self.error}")
        if self.gaps:
            lines.append("Gaps:")
            for gap in self.gaps:
                lines.append(f"- {_format_gap_line(gap)}")
        if self.unverified_citations:
            lines.append(
                f"Unverified citations ignored: {self.unverified_citations}"
            )
        return "\n".join(lines)

    @property
    def substantive_gaps(self) -> list[VerifierGap]:
        """Gaps with a verified citation or a pure requirement gap (no path)."""
        return [
            gap for gap in self.gaps if gap.citation_verified is not False
        ]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _truncate_text(text: str, limit: int) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    available = max(0, limit - len(_TRUNCATION_MARKER))
    head = value[:available]
    newline = head.rfind("\n")
    if newline >= int(available * 0.6):
        head = head[:newline]
    return head.rstrip() + _TRUNCATION_MARKER


def _gap_location(gap: VerifierGap) -> str:
    if not gap.path:
        return ""
    if gap.line is not None:
        return f"{gap.path}:{gap.line}"
    return gap.path


def _format_gap_line(gap: VerifierGap) -> str:
    location = _gap_location(gap)
    if location and gap.issue:
        text = f"{location} — {gap.issue}"
    elif location:
        text = location
    else:
        text = gap.issue
    if gap.requirement:
        text += f" (requirement: {gap.requirement})"
    if gap.suggested_fix:
        text += f" Suggested fix: {gap.suggested_fix}"
    if gap.citation_verified is False and gap.citation_note:
        text += f" [unverified citation: {gap.citation_note}]"
    elif gap.citation_verified is True:
        text += " [citation verified]"
    return text


def _normalize_verdict(raw: Any) -> Verdict | None:
    value = str(raw or "").strip().upper()
    value = re.sub(r"[\s\-]+", "_", value)
    if value == "PASS":
        return "PASS"
    if value == "NEEDS_FIX":
        return "NEEDS_FIX"
    if value == "INSUFFICIENT_EVIDENCE":
        return "INSUFFICIENT_EVIDENCE"
    return None


def _parse_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"-?\d+", text):
            try:
                return int(text)
            except ValueError:
                return None
    return None


def _split_path_line(raw_path: Any) -> tuple[str, int | None]:
    """Normalize a path and split an inline ``path:line`` suffix if present."""
    if raw_path is None:
        return "", None
    text = str(raw_path).strip().strip("`'\"")
    text = text.replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    line: int | None = None
    match = re.match(
        r"^(?P<path>.+?):(?P<line>\d+)(?:-\d+)?$",
        text,
    )
    if match is not None:
        candidate = match.group("path").strip()
        if candidate:
            text = candidate
            line = int(match.group("line"))
    return text.strip().strip("`'\""), line


def _parse_verifier_gaps(raw: Any) -> list[VerifierGap]:
    if not isinstance(raw, (list, tuple)):
        return []
    gaps: list[VerifierGap] = []
    for item in list(raw)[:_MAX_GAPS]:
        if not isinstance(item, Mapping):
            continue
        issue = str(item.get("issue") or "").strip()
        raw_path = item.get("path")
        if raw_path is None:
            raw_path = item.get("file")
        path, path_line = _split_path_line(raw_path)
        line = _parse_int(item.get("line"))
        if line is None:
            line = path_line
        requirement = str(item.get("requirement") or "").strip()
        suggested_fix = str(item.get("suggested_fix") or "").strip()
        if not (issue or path or requirement or suggested_fix):
            continue
        gaps.append(
            VerifierGap(
                issue=issue,
                path=path,
                line=line,
                requirement=requirement,
                suggested_fix=suggested_fix,
            )
        )
    return gaps


def _invalid_verifier_result(raw_text: str) -> VerifierResult:
    try:
        truncated = str(raw_text or "")[:2000]
    except Exception:
        truncated = ""
    return VerifierResult(
        verdict="INSUFFICIENT_EVIDENCE",
        summary="Verifier returned unparseable output",
        raw_output=truncated,
        error="invalid_json",
    )


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def build_verifier_prompt(
    goal_text: str,
    *,
    git_diff: str = "",
    changed_files: Sequence[str] = (),
    evidence_summary: str = "",
    final_answer_claims: str = "",
) -> str:
    """Build a crisp, objective adversarial verification prompt."""
    goal = _truncate_text(str(goal_text or "").strip(), _MAX_PROMPT_GOAL_CHARS)
    files = [
        str(item).strip()
        for item in (changed_files or ())
        if str(item).strip()
    ]
    changed_block = "\n".join(f"- {item}" for item in files) if files else "(none)"
    diff_text = _truncate_text(
        str(git_diff or "").strip(), _MAX_PROMPT_DIFF_CHARS
    )
    evidence = _truncate_text(
        str(evidence_summary or "").strip(), _MAX_PROMPT_EVIDENCE_CHARS
    )
    claims = _truncate_text(
        str(final_answer_claims or "").strip(), _MAX_PROMPT_CLAIMS_CHARS
    )

    lines: list[str] = [
        "You are an independent, read-only verifier subagent. You are NOT the",
        "implementing assistant. Do NOT modify any files and do NOT run commands",
        "that change the workspace; use only read-only inspection tools.",
        "",
        "Your job is adversarial, evidence-based verification: decide whether the",
        "ORIGINAL USER GOAL below is objectively satisfied by the workspace",
        "changes and the objective tool evidence. Treat the assistant's statements",
        "as untrusted claims until the workspace/evidence confirms them.",
        "",
        "## Original User Goal",
        goal or "(empty)",
        "",
        "## Changed Files",
        changed_block,
        "",
        "## Git Diff",
    ]
    if diff_text:
        lines.extend(["```diff", diff_text, "```"])
    else:
        lines.append("(no diff provided)")
    lines.extend(
        [
            "",
            "## Objective Tool Evidence Summary",
            evidence or "(none — no objective evidence summary was provided)",
            "",
        ]
    )
    if claims:
        lines.extend(
            [
                "## ASSISTANT CLAIMS TO VERIFY (untrusted — verify against "
                "workspace files using read-only tools)",
                claims,
                "",
            ]
        )
    lines.extend(
        [
            "## Verification Rules",
            "- Only cite a `path` and `line` that you personally confirmed exist in "
            "the workspace (use read-only tools to check).",
            "- Never invent files or line numbers. If you cannot confirm a citation, "
            "leave `path` empty and report the issue as a requirement-level gap.",
            "- Use `PASS` ONLY when the original goal's requirements are objectively "
            "satisfied by the evidence shown and by the workspace state.",
            "- Use `NEEDS_FIX` when there is a concrete defect, a missing goal "
            "requirement, or an unwarranted/unverified assistant claim.",
            "- Use `INSUFFICIENT_EVIDENCE` when the goal cannot be judged from the "
            "available workspace/diff/evidence.",
            "- `gaps` may be empty only when the verdict is `PASS`; each gap must "
            "name the issue, the requirement it violates (if any), and a concrete "
            "suggested_fix.",
            "- Do not trust the assistant's summary or test claims without objective "
            "evidence (command exit codes, diffs, files on disk).",
            "",
            "## Required Response Format (STRICT JSON)",
            "Return ONLY a single strict JSON object — no markdown fences, no prose",
            "before or after — matching this schema:",
            '{"verdict": "PASS" | "NEEDS_FIX" | "INSUFFICIENT_EVIDENCE", '
            '"summary": "...", "gaps": [{"issue": "...", "path": "rel/path.py", '
            '"line": 42, "requirement": "...", "suggested_fix": "..."}]}',
            "If the goal is satisfied, return verdict PASS with an empty gaps list.",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Robust JSON parsing
# ---------------------------------------------------------------------------


def _loads_lenient(text: str) -> Any:
    for loader in (orjson.loads, json.loads):
        try:
            return loader(text)
        except Exception:
            continue
    return None


def _match_brace_object(text: str, start: int) -> int | None:
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        ch = text[index]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return index
            if depth < 0:
                return None
    return None


def _iter_json_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    stripped = text.strip()
    if not stripped:
        return candidates
    candidates.append(stripped)
    fenced = [
        match.group(1).strip()
        for match in re.finditer(
            r"```(?:json|JSON)?\s*\n?(.*?)```", text, re.DOTALL
        )
        if match.group(1).strip()
    ]
    # Prefer the last fenced block if a reply contains multiple blocks.
    for inner in reversed(fenced):
        if inner not in candidates:
            candidates.append(inner)
    # Outermost brace-matched objects starting from each '{' (capped).
    # Prefer the last valid JSON object when prose precedes the final verdict.
    brace_candidates: list[str] = []
    attempts = 0
    position = 0
    while attempts < 60:
        start = text.find("{", position)
        if start == -1:
            break
        attempts += 1
        end = _match_brace_object(text, start)
        if end is not None:
            brace_candidates.append(text[start : end + 1])
        position = start + 1
    for candidate in reversed(brace_candidates):
        if candidate not in candidates:
            candidates.append(candidate)
    greedy = re.search(r"\{.*\}", text, re.DOTALL)
    if greedy is not None:
        candidate = greedy.group(0)
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def parse_verifier_output(raw_text: str) -> VerifierResult:
    """Parse the verifier's JSON response, never defaulting to PASS."""
    try:
        text = "" if raw_text is None else str(raw_text)
        if not text.strip():
            return _invalid_verifier_result(text)
        for candidate in _iter_json_candidates(text):
            data = _loads_lenient(candidate)
            if not isinstance(data, Mapping):
                continue
            verdict = _normalize_verdict(data.get("verdict"))
            if verdict is None:
                continue
            summary = str(data.get("summary") or "").strip()
            gaps = _parse_verifier_gaps(data.get("gaps"))
            return VerifierResult(
                verdict=verdict,
                summary=summary,
                gaps=gaps,
                raw_output=text,
                rounds_used=1,
                unverified_citations=0,
                error="",
            )
        return _invalid_verifier_result(text)
    except Exception:
        return _invalid_verifier_result("")


# ---------------------------------------------------------------------------
# Host-side citation validation
# ---------------------------------------------------------------------------


def _resolve_within_workspace(root: Path, raw_path: str) -> Path | None:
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


def verify_gap_citations(
    result: VerifierResult, work_dir: str | Path | None
) -> VerifierResult:
    """Validate every cited ``path``/``line`` in ``result.gaps`` on disk."""
    try:
        root: Path | None = None
        if work_dir is not None:
            try:
                candidate_root = Path(str(work_dir))
                if candidate_root.is_dir():
                    root = candidate_root.resolve()
            except Exception:
                root = None
        if root is None:
            for gap in result.gaps:
                if gap.line is None and gap.path:
                    split_path, split_line = _split_path_line(gap.path)
                    if split_line is not None:
                        gap.path = split_path
                        gap.line = split_line
            result.unverified_citations = sum(
                1 for gap in result.gaps if gap.citation_verified is False
            )
            return result
        for gap in result.gaps:
            try:
                path_text = str(gap.path or "").strip().strip("`'\"")
                if not path_text:
                    continue
                if gap.line is None:
                    split_path, split_line = _split_path_line(path_text)
                    if split_line is not None:
                        path_text = split_path
                        gap.line = split_line
                path_norm = path_text.replace("\\", "/")
                while path_norm.startswith("./"):
                    path_norm = path_norm[2:]
                gap.path = path_norm
                resolved = _resolve_within_workspace(root, path_norm)
                if resolved is None:
                    gap.citation_verified = False
                    gap.citation_note = "path outside workspace"
                    continue
                if not resolved.is_file():
                    gap.citation_verified = False
                    gap.citation_note = "file not found in workspace"
                    continue
                if gap.line is not None:
                    try:
                        content = resolved.read_text(
                            encoding="utf-8", errors="replace"
                        )
                    except OSError:
                        gap.citation_verified = False
                        gap.citation_note = "unable to read file in workspace"
                        continue
                    total_lines = len(content.splitlines())
                    if gap.line < 1 or gap.line > total_lines:
                        gap.citation_verified = False
                        gap.citation_note = (
                            f"line {gap.line} out of range "
                            f"(file has {total_lines} lines)"
                        )
                        continue
                gap.citation_verified = True
                gap.citation_note = ""
            except Exception as exc:
                gap.citation_verified = False
                gap.citation_note = f"citation check failed: {type(exc).__name__}"
        result.unverified_citations = sum(
            1 for gap in result.gaps if gap.citation_verified is False
        )
        return result
    except Exception:
        return result


# ---------------------------------------------------------------------------
# Feedback formatting
# ---------------------------------------------------------------------------


def format_verifier_feedback(
    result: VerifierResult, *, round_num: int, max_rounds: int
) -> str:
    """Build the plain user-message feedback block for the next round."""
    try:
        lines: list[str] = [
            f"[goal-verifier] Independent verification round {round_num}/{max_rounds} "
            f"— verdict: {result.verdict}",
        ]
        if result.summary:
            lines.append(result.summary)
        elif result.error:
            lines.append(f"Verifier error: {result.error}")
        elif result.verdict != "PASS":
            lines.append("The verifier did not provide a summary.")

        substantive = result.substantive_gaps
        if substantive:
            lines.append("")
            lines.append("Verified/substantive gaps to address:")
            for gap in substantive:
                lines.append(f"- {_format_gap_line(gap)}")
        unverified = [
            gap for gap in result.gaps if gap.citation_verified is False
        ]
        if unverified:
            lines.append("")
            lines.append(
                "Ignored unverified citations (host could not confirm these "
                "files/lines; do not chase them):"
            )
            for gap in unverified[:10]:
                location = _gap_location(gap)
                reason = gap.citation_note or "citation not verified"
                prefix = f"- {location}: " if location else "- "
                lines.append(
                    f"{prefix}{gap.issue or 'unverified citation'} ({reason})"
                )
        if result.verdict == "PASS" and not substantive and not unverified:
            lines.append("No substantive gaps found.")
        return "\n".join(lines)
    except Exception:
        return (
            f"[goal-verifier] Independent verification round {round_num}/{max_rounds} "
            "— verdict: INSUFFICIENT_EVIDENCE"
        )


# ---------------------------------------------------------------------------
# Read-only subagent invocation
# ---------------------------------------------------------------------------


async def run_readonly_goal_verifier(
    goal_text: str,
    *,
    parent_session: Any | None,
    work_dir: str | Path | None = None,
    git_diff: str = "",
    changed_files: Sequence[str] = (),
    evidence_summary: str = "",
    final_answer_claims: str = "",
    timeout_s: float = 120.0,
) -> VerifierResult:
    """Run the independent read-only verifier subagent. Never raises."""
    if parent_session is None:
        return VerifierResult(
            verdict="INSUFFICIENT_EVIDENCE",
            summary="No parent session for verifier",
            error="no_session",
        )
    try:
        resolved_changed: list[str] = []
        for item in changed_files or ():
            text = str(item).strip()
            if text and text not in resolved_changed:
                resolved_changed.append(text)
        resolved_diff = str(git_diff or "")
        if not resolved_diff.strip() and work_dir is not None:
            with contextlib.suppress(Exception):
                collected_files, diffs = collect_git_review_inputs(work_dir)
                for rel in collected_files:
                    if rel not in resolved_changed:
                        resolved_changed.append(rel)
                if diffs:
                    parts: list[str] = []
                    for rel, diff_text in diffs.items():
                        text = str(diff_text or "")
                        if text.strip():
                            parts.append(f"### {rel}\n{text}")
                    if parts:
                        resolved_diff = _truncate_text(
                            "\n\n".join(parts), _MAX_PROMPT_DIFF_CHARS * 2
                        )
        prompt = build_verifier_prompt(
            goal_text,
            git_diff=resolved_diff,
            changed_files=resolved_changed,
            evidence_summary=evidence_summary,
            final_answer_claims=final_answer_claims,
        )

        from kimi_cli.tools.swarm import (
            SwarmTask,
            _mark_session_read_only,
            _resolve_subagent_session,
        )

        import kimix.base as base
        import kimix.utils as utils
        from kimix.utils.system_prompt import SystemPromptType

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

        def _output(text: str, msg_type: Any) -> None:
            if not text:
                return
            # Ignore reasoning/thinking chunks so draft JSON in CoT never
            # gets parsed as the final verifier verdict.
            type_name = getattr(msg_type, "name", "")
            if type_name == "Thinking" or str(msg_type) == "MessageType.Thinking":
                return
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
        raw_output = "".join(chunks)
        result = parse_verifier_output(raw_output)
        with contextlib.suppress(Exception):
            verify_gap_citations(result, work_dir)
        return result
    except Exception as exc:
        detail = str(exc) or type(exc).__name__
        return VerifierResult(
            verdict="INSUFFICIENT_EVIDENCE",
            summary=f"Verifier failed: {detail}",
            error=type(exc).__name__,
        )
