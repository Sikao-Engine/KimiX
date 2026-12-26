"""Structured subagent handoff contract.

Standardizes the completion payload a subagent hands back to its parent
without forcing wasteful continuation turns:

* ``status`` — completed / partial / blocked / failed
* ``summary`` — concise factual outcome
* ``evidence_refs`` — file:line citations, artifact IDs, passing check commands
* ``changed_files`` — from the child's ``WorkingStateStore``
* ``confidence`` — high / medium / low
* ``remaining_questions_or_risks``
* ``transcript_artifact_id`` — durable ArtifactStore ID instead of an
  ephemeral ``.kimix_cache/temp_*.md`` path

Public helpers: :func:`serialize_handoff`, :func:`parse_handoff`,
:func:`render_handoff`, :func:`build_structured_handoff`,
:func:`build_handoff_for_soul`, :func:`ensure_transcript_artifact_id`.
Every helper is failure-isolated where it touches a live runtime; the pure
serialize/parse/render API is fully deterministic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import orjson

__all__ = [
    "HANDOFF_CONFIDENCES",
    "HANDOFF_STATUSES",
    "HandoffConfidence",
    "HandoffStatus",
    "SubagentHandoff",
    "build_handoff_for_soul",
    "build_structured_handoff",
    "ensure_transcript_artifact_id",
    "parse_handoff",
    "render_handoff",
    "serialize_handoff",
]

HandoffStatus = Literal["completed", "partial", "blocked", "failed"]
HandoffConfidence = Literal["high", "medium", "low"]

HANDOFF_STATUSES: tuple[str, ...] = ("completed", "partial", "blocked", "failed")
HANDOFF_CONFIDENCES: tuple[str, ...] = ("high", "medium", "low")


def _norm_status(value: Any) -> HandoffStatus:
    text = str(value or "").strip().lower()
    if text in HANDOFF_STATUSES:
        return text  # type: ignore[return-value]
    return "completed"


def _norm_confidence(value: Any) -> HandoffConfidence:
    text = str(value or "").strip().lower()
    if text in HANDOFF_CONFIDENCES:
        return text  # type: ignore[return-value]
    return "medium"


def _coerce_str_list(value: Any, *, limit: int = 40, item_limit: int = 400) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items: Sequence[Any] = value.splitlines()
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
    else:
        items = [value]
    out: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if not text:
            continue
        if len(text) > item_limit:
            text = text[: item_limit - 1] + "…"
        if text not in out:
            out.append(text)
        if len(out) >= limit:
            break
    return out


@dataclass(slots=True)
class SubagentHandoff:
    """Structured handoff payload for a completed (or failed) subagent run."""

    status: HandoffStatus = "completed"
    summary: str = ""
    evidence_refs: list[str] = field(default_factory=list)
    changed_files: list[str] = field(default_factory=list)
    confidence: HandoffConfidence = "medium"
    remaining_questions_or_risks: list[str] = field(default_factory=list)
    transcript_artifact_id: str | None = None
    agent_id: str = ""
    subagent_type: str = ""
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": _norm_status(self.status),
            "summary": str(self.summary or ""),
            "evidence_refs": list(self.evidence_refs),
            "changed_files": list(self.changed_files),
            "confidence": _norm_confidence(self.confidence),
            "remaining_questions_or_risks": list(self.remaining_questions_or_risks),
            "transcript_artifact_id": self.transcript_artifact_id,
            "agent_id": str(self.agent_id or ""),
            "subagent_type": str(self.subagent_type or ""),
            "created_at": float(self.created_at),
        }

    def serialize(self) -> str:
        return orjson.dumps(self.to_dict()).decode("utf-8")

    def render(self) -> str:
        return render_handoff(self)

    @classmethod
    def parse(cls, raw: str | bytes | Mapping[str, Any] | "SubagentHandoff") -> "SubagentHandoff":
        return parse_handoff(raw)

    def to_json(self) -> str:
        return self.serialize()


def serialize_handoff(handoff: SubagentHandoff | Mapping[str, Any]) -> str:
    """Serialize a handoff to compact JSON."""
    if isinstance(handoff, SubagentHandoff):
        return handoff.serialize()
    return orjson.dumps(SubagentHandoff(**dict(handoff)).to_dict()).decode("utf-8")


def parse_handoff(
    raw: str | bytes | Mapping[str, Any] | SubagentHandoff | None,
) -> SubagentHandoff:
    """Parse a structured handoff from JSON or a mapping.

    Raises ``ValueError`` when *raw* is not a JSON object / mapping.  Missing
    optional fields default to the schema defaults.
    """
    if isinstance(raw, SubagentHandoff):
        return raw
    if raw is None:
        raise ValueError("handoff payload is empty")
    data: Any = raw
    if isinstance(raw, (bytes, bytearray)):
        try:
            data = orjson.loads(bytes(raw))
        except Exception as exc:
            raise ValueError(f"invalid handoff JSON: {exc}") from exc
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("handoff payload is empty")
        try:
            data = orjson.loads(text)
        except Exception:
            # Tolerate a fenced JSON block.
            stripped = text
            if "```" in stripped:
                parts = stripped.split("```")
                candidate = ""
                for part in parts:
                    chunk = part.strip()
                    if chunk.startswith("json"):
                        chunk = chunk[4:].strip()
                    if chunk.startswith("{"):
                        candidate = chunk
                        break
                stripped = candidate or stripped
            try:
                data = orjson.loads(stripped)
            except Exception as exc:
                raise ValueError(f"invalid handoff JSON: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError("handoff payload must be a JSON object")
    created_raw = data.get("created_at")
    try:
        created_at = float(created_raw) if created_raw is not None else time.time()
    except (TypeError, ValueError):
        created_at = time.time()
    artifact = data.get("transcript_artifact_id")
    artifact_id = str(artifact).strip() if isinstance(artifact, str) and artifact.strip() else None
    return SubagentHandoff(
        status=_norm_status(data.get("status")),
        summary=str(data.get("summary") or "").strip(),
        evidence_refs=_coerce_str_list(data.get("evidence_refs")),
        changed_files=_coerce_str_list(data.get("changed_files"), limit=200),
        confidence=_norm_confidence(data.get("confidence")),
        remaining_questions_or_risks=_coerce_str_list(
            data.get("remaining_questions_or_risks")
        ),
        transcript_artifact_id=artifact_id,
        agent_id=str(data.get("agent_id") or ""),
        subagent_type=str(data.get("subagent_type") or ""),
        created_at=created_at,
    )


def render_handoff(handoff: SubagentHandoff) -> str:
    """Render a compact structured handoff block for the parent agent."""
    status = _norm_status(handoff.status)
    confidence = _norm_confidence(handoff.confidence)
    lines = [
        "## Structured Handoff",
        f"status: {status}",
        f"confidence: {confidence}",
        f"summary: {handoff.summary or '(none)'}",
    ]
    if handoff.agent_id:
        lines.append(f"agent_id: {handoff.agent_id}")
    if handoff.subagent_type:
        lines.append(f"subagent_type: {handoff.subagent_type}")
    if handoff.changed_files:
        lines.append("changed_files: " + ", ".join(handoff.changed_files[:20]))
    else:
        lines.append("changed_files: (none)")
    if handoff.evidence_refs:
        lines.append("evidence_refs:")
        lines.extend(f"- {ref}" for ref in handoff.evidence_refs[:15])
    else:
        lines.append("evidence_refs: (none)")
    if handoff.remaining_questions_or_risks:
        lines.append("remaining_questions_or_risks:")
        lines.extend(
            f"- {risk}" for risk in handoff.remaining_questions_or_risks[:10]
        )
    else:
        lines.append("remaining_questions_or_risks: (none)")
    lines.append(
        f"transcript_artifact_id: {handoff.transcript_artifact_id or '(none)'}"
    )
    return "\n".join(lines)


def _state_dict(store: Any | None) -> dict[str, Any]:
    if store is None:
        return {}
    try:
        if isinstance(store, Mapping):
            return dict(store)
        to_dict = getattr(store, "to_dict", None)
        if callable(to_dict):
            data = to_dict()
            return dict(data) if isinstance(data, Mapping) else {}
        return {}
    except Exception:
        return {}


def _failure_text(failure: Any | None) -> str:
    if failure is None:
        return ""
    if isinstance(failure, str):
        return failure.strip()
    for attr in ("message", "brief", "summary"):
        value = getattr(failure, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return str(failure).strip()


def _concise_summary(text: str, max_chars: int = 480) -> str:
    compact = " ".join(str(text or "").split())
    if max_chars > 0 and len(compact) > max_chars:
        cut = compact[: max_chars - 1].rstrip()
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        compact = cut + "…"
    return compact


def ensure_transcript_artifact_id(
    artifact_store: Any | None,
    text: str,
    *,
    agent_id: str = "",
    subagent_type: str = "",
) -> str | None:
    """Persist the subagent transcript in the durable ArtifactStore (guarded)."""
    try:
        if artifact_store is None or not str(text or "").strip():
            return None
        store_text = getattr(artifact_store, "store_text", None)
        if not callable(store_text):
            return None
        artifact_id = store_text(
            str(text),
            kind="subagent_report",
            tool_name=subagent_type or "subagent",
            extra={
                "agent_id": agent_id or None,
                "subagent_type": subagent_type or None,
                "structured_handoff": True,
            },
        )
        if isinstance(artifact_id, str) and artifact_id.strip():
            return artifact_id.strip()
        return None
    except Exception:
        return None


def build_structured_handoff(
    *,
    final_response: str | None = None,
    status: HandoffStatus | str | None = None,
    agent_id: str = "",
    subagent_type: str = "",
    working_state: Any | None = None,
    working_state_store: Any | None = None,
    transcript_artifact_id: str | None = None,
    artifact_store: Any | None = None,
    failure: Any | None = None,
    evidence_refs: Sequence[str] | None = None,
    changed_files: Sequence[str] | None = None,
    extra_risks: Sequence[str] | None = None,
    max_summary_chars: int = 480,
) -> SubagentHandoff:
    """Build a structured handoff from the child's working state + outcome."""
    store = working_state_store if working_state_store is not None else working_state
    state = _state_dict(store)
    failure_msg = _failure_text(failure)
    summary_text = _concise_summary(
        str(final_response or "").strip() or failure_msg, max_summary_chars
    )

    state_changed = state.get("changed_files")
    changed: list[str] = []
    diff_artifacts: list[str] = []
    unverified: dict[str, str] = {}
    if isinstance(state_changed, Mapping):
        for path, entry in state_changed.items():
            rel = str(path or "").strip().replace("\\", "/")
            if not rel:
                continue
            changed.append(rel)
            if isinstance(entry, Mapping):
                diff_id = entry.get("diff_artifact_id")
                if isinstance(diff_id, str) and diff_id.strip():
                    diff_artifacts.append(diff_id.strip())
                verification = str(entry.get("verification_status") or "unknown")
                if verification != "verified":
                    unverified[rel] = verification
    elif isinstance(state_changed, (list, tuple, set, frozenset)):
        changed.extend(str(p).strip().replace("\\", "/") for p in state_changed if str(p).strip())
    for path in changed_files or []:
        rel = str(path or "").strip().replace("\\", "/")
        if rel and rel not in changed:
            changed.append(rel)
    changed = sorted(dict.fromkeys(changed))

    evidence: list[str] = []
    failed_checks: list[str] = []
    passing_checks: list[str] = []
    checks = state.get("checks")
    if isinstance(checks, (list, tuple)):
        for item in checks:
            if not isinstance(item, Mapping):
                continue
            command = str(item.get("cmd") or item.get("command") or "").strip()
            passed = item.get("passed")
            exit_code = item.get("exit_code")
            if item.get("stale") or item.get("inconclusive"):
                label = "Stale" if item.get("stale") else "Inconclusive"
                failed_checks.append(f"{label} check: `{command}`")
            elif passed:
                label = command or "check"
                detail = f"`{label}` (exit {exit_code})" if exit_code is not None else f"`{label}`"
                passing_checks.append(detail)
                if detail not in evidence:
                    evidence.append(detail)
            elif passed is False:
                label = command or "check"
                failed_checks.append(
                    f"Check failed: `{label}`"
                    + (f" (exit {exit_code})" if exit_code is not None else "")
                )
            artifact_id = item.get("artifact_id")
            if isinstance(artifact_id, str) and artifact_id.strip():
                ref = f"artifact:{artifact_id.strip()}"
                if ref not in evidence:
                    evidence.append(ref)
    for item in state.get("facts_confirmed") or []:
        if isinstance(item, Mapping):
            ref = str(item.get("evidence_ref") or "").strip()
            if ref and ref not in evidence:
                evidence.append(ref)
    for artifact_id in diff_artifacts:
        ref = f"artifact:{artifact_id}"
        if ref not in evidence:
            evidence.append(ref)
    for ref in evidence_refs or []:
        text = str(ref or "").strip()
        if text and text not in evidence:
            evidence.append(text)

    risks: list[str] = []
    for blocker in state.get("blockers") or []:
        if isinstance(blocker, Mapping):
            text = str(blocker.get("text") or blocker.get("summary") or "").strip()
        else:
            text = str(blocker or "").strip()
        if text and text not in risks:
            risks.append(text)
    risks.extend(failed_checks)
    for rel, verification in unverified.items():
        text = f"Changed file {rel} has not been verified by a passing check ({verification})"
        if text not in risks:
            risks.append(text)
    for risk in extra_risks or []:
        text = str(risk or "").strip()
        if text and text not in risks:
            risks.append(text)
    if failure_msg and failure_msg not in risks:
        risks.append(failure_msg)

    resolved_status: HandoffStatus
    if status is not None:
        resolved_status = _norm_status(status)
    elif failure is not None or not summary_text:
        resolved_status = "failed"
    elif risks and not passing_checks:
        resolved_status = "partial"
    else:
        resolved_status = "completed"

    if resolved_status in ("failed", "blocked") or failure is not None or (
        state.get("blockers")
    ):
        confidence: HandoffConfidence = "low"
    elif (
        resolved_status == "partial"
        or failed_checks
        or unverified
        or not summary_text
        or (changed and not passing_checks)
        or (not changed and not passing_checks and not evidence)
    ):
        confidence = "medium"
    else:
        confidence = "high"

    artifact_id = (
        str(transcript_artifact_id).strip()
        if isinstance(transcript_artifact_id, str) and transcript_artifact_id.strip()
        else None
    )
    if artifact_id is None:
        artifact_id = ensure_transcript_artifact_id(
            artifact_store,
            str(final_response or summary_text),
            agent_id=agent_id,
            subagent_type=subagent_type,
        )
    if artifact_id:
        ref = f"artifact:{artifact_id}"
        if ref not in evidence:
            evidence.append(ref)

    return SubagentHandoff(
        status=resolved_status,
        summary=summary_text,
        evidence_refs=evidence[:40],
        changed_files=changed[:200],
        confidence=confidence,
        remaining_questions_or_risks=risks[:20],
        transcript_artifact_id=artifact_id,
        agent_id=str(agent_id or ""),
        subagent_type=str(subagent_type or ""),
    )


def build_handoff_for_soul(
    soul: Any | None,
    runtime: Any | None = None,
    *,
    final_response: str | None = None,
    status: HandoffStatus | str | None = None,
    agent_id: str = "",
    subagent_type: str = "",
    transcript_artifact_id: str | None = None,
    failure: Any | None = None,
) -> SubagentHandoff | None:
    """Build a handoff from a child soul/runtime (failure-isolated)."""
    try:
        child_runtime = getattr(soul, "runtime", None) or runtime
        store = None
        if child_runtime is not None:
            store = getattr(child_runtime, "working_state_store", None)
        if store is None and soul is not None:
            store = getattr(soul, "_working_state_store", None)
        artifact_store = None
        if child_runtime is not None:
            artifact_store = getattr(child_runtime, "artifact_store", None)
        if artifact_store is None and soul is not None:
            artifact_store = getattr(soul, "_artifact_store", None)
        if artifact_store is None:
            try:
                session = getattr(child_runtime, "session", None) or getattr(
                    runtime, "session", None
                )
                if session is not None:
                    from kimi_cli.soul.artifact_store import get_artifact_store

                    artifact_store = get_artifact_store(session)
            except Exception:
                artifact_store = None
        return build_structured_handoff(
            final_response=final_response,
            status=status,
            agent_id=agent_id,
            subagent_type=subagent_type,
            working_state_store=store,
            transcript_artifact_id=transcript_artifact_id,
            artifact_store=artifact_store,
            failure=failure,
        )
    except Exception:
        return None
