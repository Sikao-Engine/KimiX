"""Minimal-diff / scope guard + reusable edit artifacts (Phase 4 §2.3).

Provides:

* **Whole-file rewrite detection** — ``write(mode="overwrite")`` on an
  existing file (>30 lines) whose diff touches >70% of lines emits a
  structured warning and records ``edit_waste`` telemetry
  (``kind="whole_file_rewrite"``) so the model prefers minimal edits.
* **Editable allowlist scope guard** — when ``.kimix/config.json`` configures
  ``scope.editable_allowlist``, edits to files outside the allowlist append a
  structured warning (and ``out_of_scope_edit`` waste telemetry).
* **Patch-id idempotency registry** — committed ``patch_id`` values are
  remembered per session so retried write/edit/apply_patch calls return an
  idempotent ``ToolOk`` instead of re-applying.
* **Reusable :class:`EditArtifact` recorder** — every committed edit records a
  compact unified diff + before/after xxh64 hashes.  Persisted to Phase 5's
  durable :class:`ArtifactStore` when that module is available (guarded
  import), with a session-side JSONL fallback at
  ``<session dir>/.kimix_cache/edit_artifacts.jsonl`` so diffs can be
  replayed, reviewed, or rolled back.

Every helper is failure-isolated: scope/telemetry/artifact bookkeeping must
never turn a committed edit into an error.
"""

from __future__ import annotations

import contextlib
import fnmatch
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson
import pendulum
from kosong.tooling import ToolOk

from kimi_cli.repo.metrics import get_retrieval_metrics
from kimi_cli.utils.content_hash import xxh64_hex
from kimi_cli.utils.diff import format_unified_diff

#: Existing files must have more than this many lines for rewrite detection.
MIN_REWRITE_LINES = 30
#: Fraction of lines touched at which a full overwrite is considered a rewrite.
REWRITE_LINE_RATIO = 0.70

_EDIT_ARTIFACTS_ATTR = "__edit_artifacts__"
_PATCH_IDS_ATTR = "__committed_patch_ids__"
_MAX_IN_MEMORY_ARTIFACTS = 200

_FALLBACK_ARTIFACTS: dict[int, list["EditArtifact"]] = {}
_FALLBACK_PATCH_IDS: dict[int, dict[str, dict[str, Any]]] = {}


# ── whole-file rewrite detection ─────────────────────────────────────────────


@dataclass(slots=True)
class RewriteAssessment:
    """Statistics about how much of an existing file an overwrite touched."""

    old_lines: int
    new_lines: int
    removed_lines: int
    added_lines: int
    ratio: float
    min_lines: int = MIN_REWRITE_LINES
    threshold: float = REWRITE_LINE_RATIO

    @property
    def is_rewrite(self) -> bool:
        return (
            self.old_lines > self.min_lines
            and self.ratio > self.threshold
        )

    def message(self, display_path: str) -> str:
        pct = self.ratio * 100.0
        return (
            f"Warning: whole-file rewrite detected in `{display_path}` "
            f"({self.removed_lines}/{self.old_lines} lines changed, {pct:.0f}% of the file). "
            "Prefer a minimal edit (`edit` tool) for small local changes so the diff "
            "stays reviewable and unchanged regions are not rewritten."
        )


def assess_rewrite(
    old_text: str,
    new_text: str,
    *,
    min_lines: int = MIN_REWRITE_LINES,
    threshold: float = REWRITE_LINE_RATIO,
) -> RewriteAssessment:
    """Compute how much of *old_text* the overwrite to *new_text* touches."""
    old_lines = len(old_text.splitlines())
    new_lines = len(new_text.splitlines())
    removed = 0
    added = 0
    if old_text != new_text:
        try:
            diff_text = format_unified_diff(old_text, new_text, "file")
        except Exception:
            diff_text = ""
        for line in diff_text.splitlines():
            if line.startswith("+++") or line.startswith("---"):
                continue
            if line.startswith("+"):
                added += 1
            elif line.startswith("-"):
                removed += 1
    denominator = max(old_lines, new_lines, 1)
    ratio = (removed + added) / denominator if denominator > 0 else 0.0
    removed_ratio = removed / old_lines if old_lines > 0 else 0.0
    return RewriteAssessment(
        old_lines=old_lines,
        new_lines=new_lines,
        removed_lines=removed,
        added_lines=added,
        ratio=max(ratio, removed_ratio),
        min_lines=min_lines,
        threshold=threshold,
    )


def check_whole_file_rewrite(
    old_text: str,
    new_text: str,
    *,
    display_path: str = "",
    min_lines: int = MIN_REWRITE_LINES,
    threshold: float = REWRITE_LINE_RATIO,
) -> tuple[str | None, RewriteAssessment]:
    """Return ``(warning_or_None, assessment)`` for a full overwrite."""
    assessment = assess_rewrite(
        old_text, new_text, min_lines=min_lines, threshold=threshold
    )
    if not assessment.is_rewrite:
        return None, assessment
    return assessment.message(display_path or "file"), assessment


def record_waste_event(
    session: Any | None,
    kind: str,
    path: str = "",
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    """Record a waste telemetry event via Phase 3's per-session metrics."""
    try:
        tracker = get_retrieval_metrics(session)
        if tracker is None:
            return
        payload: dict[str, Any] = {"waste_kind": kind, "path": path}
        if extra:
            payload.update(extra)
        tracker.record("edit_waste", extra=payload)
    except Exception:
        pass


def record_whole_file_rewrite(
    session: Any | None,
    path: str,
    assessment: RewriteAssessment,
) -> None:
    record_waste_event(
        session,
        "whole_file_rewrite",
        path,
        extra={
            "old_lines": assessment.old_lines,
            "new_lines": assessment.new_lines,
            "removed_lines": assessment.removed_lines,
            "added_lines": assessment.added_lines,
            "ratio": round(assessment.ratio, 4),
        },
    )


# ── editable allowlist scope guard ───────────────────────────────────────────


def _read_project_config(work_dir: str | Path | None) -> dict[str, Any]:
    if work_dir is None:
        return {}
    path = Path(str(work_dir)) / ".kimix" / "config.json"
    try:
        if not path.is_file():
            return {}
        data = orjson.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _extract_allowlist(config: dict[str, Any]) -> list[str]:
    if not isinstance(config, dict):
        return []
    candidates: list[Any] = []
    scope = config.get("scope")
    if isinstance(scope, dict):
        candidates.append(scope.get("editable_allowlist"))
    candidates.append(config.get("editable_allowlist"))
    for raw in candidates:
        if isinstance(raw, (list, tuple)):
            patterns = [str(item).strip() for item in raw if str(item).strip()]
            if patterns:
                return patterns
    return []


def get_editable_allowlist(
    work_dir: str | Path | None, session: Any | None = None
) -> list[str]:
    """Return the configured ``scope.editable_allowlist`` patterns (or [])."""
    try:
        if session is not None:
            custom = getattr(session, "custom_config", None)
            if isinstance(custom, dict):
                patterns = _extract_allowlist(custom.get("config_json") or {})
                if patterns:
                    return patterns
    except Exception:
        pass
    return _extract_allowlist(_read_project_config(work_dir))


def _normalize_rel(path: str) -> str:
    text = path.replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _matches_allowlist(rel_path: str, patterns: list[str]) -> bool:
    rel = _normalize_rel(rel_path)
    rel_lower = rel.lower()
    for raw_pattern in patterns:
        pattern = _normalize_rel(raw_pattern)
        if not pattern:
            continue
        if pattern.endswith("/"):
            if rel_lower.startswith(pattern.lower()):
                return True
            continue
        if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatchcase(rel, pattern):
            return True
        if fnmatch.fnmatch(rel_lower, pattern.lower()):
            return True
        # Directory pattern without trailing slash: treat as prefix match.
        if rel_lower.startswith(pattern.lower().rstrip("/") + "/"):
            return True
    return False


def check_scope_allowlist(
    work_dir: str | Path | None,
    session: Any | None,
    file_path: str | Path,
    *,
    display_path: str | None = None,
) -> str | None:
    """Warn when *file_path* falls outside ``scope.editable_allowlist``.

    Returns ``None`` when no allowlist is configured or the path is allowed.
    """
    try:
        patterns = get_editable_allowlist(work_dir, session)
        if not patterns:
            return None
        shown = display_path or str(file_path).replace("\\", "/")
        wd = Path(str(work_dir)).resolve() if work_dir is not None else None
        rel: str | None = None
        if wd is not None:
            try:
                p = Path(str(file_path))
                if not p.is_absolute():
                    p = wd / p
                rel = p.resolve().relative_to(wd).as_posix()
            except (OSError, ValueError):
                rel = None
        if rel is None:
            return (
                f"Warning: `{shown}` is outside the workspace and outside the configured "
                f"scope.editable_allowlist ({', '.join(patterns[:5])}); "
                "confirm this out-of-scope change is intended."
            )
        if _matches_allowlist(rel, patterns):
            return None
        return (
            f"Warning: `{shown}` is outside the configured scope.editable_allowlist "
            f"({', '.join(patterns[:5])}); confirm this out-of-scope change is intended."
        )
    except Exception:
        return None


def record_out_of_scope_edit(
    session: Any | None, path: str, warning: str
) -> None:
    record_waste_event(
        session,
        "out_of_scope_edit",
        path,
        extra={"warning": warning[:300]},
    )


# ── patch-id idempotency registry ────────────────────────────────────────────

_COMMITTED_PATCH_IDS_ATTR = _PATCH_IDS_ATTR


def _patch_registry(session: Any | None) -> dict[str, dict[str, Any]]:
    if session is None:
        return {}
    try:
        custom = session.custom_data
    except Exception:
        custom = None
    if isinstance(custom, dict):
        registry = custom.get(_COMMITTED_PATCH_IDS_ATTR)
        if not isinstance(registry, dict):
            registry = {}
            custom[_COMMITTED_PATCH_IDS_ATTR] = registry
        return registry
    return _FALLBACK_PATCH_IDS.setdefault(id(session), {})


def is_patch_committed(session: Any | None, patch_id: str | None) -> bool:
    if not patch_id:
        return False
    try:
        return str(patch_id) in _patch_registry(session)
    except Exception:
        return False


def get_patch_record(session: Any | None, patch_id: str | None) -> dict[str, Any] | None:
    if not patch_id:
        return None
    try:
        record = _patch_registry(session).get(str(patch_id))
        return dict(record) if isinstance(record, dict) else None
    except Exception:
        return None


def record_committed_patch(
    session: Any | None,
    patch_id: str | None,
    *,
    tool: str = "",
    path: str = "",
    message: str = "",
) -> None:
    """Remember *patch_id* as successfully committed in this session."""
    if not patch_id:
        return
    try:
        registry = _patch_registry(session)
        if not isinstance(registry, dict):
            return
        registry[str(patch_id)] = {
            "tool": tool,
            "path": path,
            "message": message[:500],
            "ts": pendulum.now("UTC").isoformat(),
        }
    except Exception:
        pass


def idempotent_patch_result(session: Any | None, patch_id: str | None) -> ToolOk | None:
    """Return an idempotent ``ToolOk`` when *patch_id* already committed."""
    if not patch_id:
        return None
    record = get_patch_record(session, patch_id)
    if record is None:
        return None
    tool = record.get("tool") or "edit"
    path = record.get("path") or ""
    target = f" to `{path}`" if path else ""
    return ToolOk(
        output="",
        message=(
            f"Idempotent replay: patch_id `{patch_id}` was already applied successfully "
            f"by {tool}{target}; no changes were made."
        ),
        brief="Already applied",
    )


def reset_patch_registry(session: Any | None = None) -> None:
    """Clear committed patch ids (tests / context reset)."""
    try:
        if session is None:
            _FALLBACK_PATCH_IDS.clear()
            return
        registry = _patch_registry(session)
        registry.clear()
    except Exception:
        pass


# ── reusable EditArtifact recording ──────────────────────────────────────────


@dataclass(slots=True)
class EditArtifact:
    """Compact reusable record of one committed file transition."""

    patch_id: str
    path: str
    before_hash: str
    after_hash: str
    unified_diff: str
    ts: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "path": self.path,
            "before_hash": self.before_hash,
            "after_hash": self.after_hash,
            "unified_diff": self.unified_diff,
            "ts": self.ts,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EditArtifact":
        return cls(
            patch_id=str(data.get("patch_id") or ""),
            path=str(data.get("path") or ""),
            before_hash=str(data.get("before_hash") or ""),
            after_hash=str(data.get("after_hash") or ""),
            unified_diff=str(data.get("unified_diff") or ""),
            ts=str(data.get("ts") or ""),
        )


def _artifact_list(session: Any | None) -> list[EditArtifact]:
    if session is None:
        return _FALLBACK_ARTIFACTS.setdefault(0, [])
    try:
        custom = session.custom_data
    except Exception:
        custom = None
    if isinstance(custom, dict):
        items = custom.get(_EDIT_ARTIFACTS_ATTR)
        if not isinstance(items, list):
            items = []
            custom[_EDIT_ARTIFACTS_ATTR] = items
        return items
    return _FALLBACK_ARTIFACTS.setdefault(id(session), [])


def _artifact_jsonl_path(session: Any | None) -> Path | None:
    if session is None:
        return None
    try:
        session_dir = session.dir
    except Exception:
        return None
    if session_dir is None:
        return None
    return Path(str(session_dir)) / ".kimix_cache" / "edit_artifacts.jsonl"


def _persist_artifact_phase5(session: Any | None, artifact: EditArtifact) -> None:
    """Guarded Phase 5 durable ArtifactStore hook (no-op when absent)."""
    try:
        module = __import__(
            "kimi_cli.soul.artifact_store", fromlist=["store_artifact"]
        )
    except Exception:
        return
    func = getattr(module, "store_artifact", None)
    if not callable(func):
        return
    try:
        func(
            session,
            kind="edit_artifact",
            data=orjson.dumps(artifact.to_dict()),
            meta={
                "path": artifact.path,
                "patch_id": artifact.patch_id,
            },
        )
    except Exception:
        pass


def record_edit_artifact(
    session: Any | None,
    *,
    path: str,
    before_text: str,
    after_text: str,
    patch_id: str | None = None,
    tool: str = "edit",
) -> EditArtifact | None:
    """Record a committed edit transition; returns the artifact or ``None``."""
    try:
        if before_text == after_text:
            return None
        artifact_id = patch_id or uuid.uuid4().hex[:12]
        try:
            ts = pendulum.now("UTC").isoformat()
        except Exception:
            ts = ""
        try:
            unified = format_unified_diff(before_text, after_text, path)
        except Exception:
            unified = ""
        artifact = EditArtifact(
            patch_id=artifact_id,
            path=path.replace("\\", "/"),
            before_hash=xxh64_hex(before_text),
            after_hash=xxh64_hex(after_text),
            unified_diff=unified,
            ts=ts,
        )
        items = _artifact_list(session)
        items.append(artifact)
        if len(items) > _MAX_IN_MEMORY_ARTIFACTS:
            del items[: len(items) - _MAX_IN_MEMORY_ARTIFACTS]
        jsonl = _artifact_jsonl_path(session)
        if jsonl is not None:
            try:
                jsonl.parent.mkdir(parents=True, exist_ok=True)
                line = orjson.dumps(artifact.to_dict()).decode("utf-8")
                with jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except Exception:
                pass
        _persist_artifact_phase5(session, artifact)
        return artifact
    except Exception:
        return None


def get_edit_artifacts(session: Any | None) -> list[EditArtifact]:
    """Return in-memory recorded artifacts (oldest first)."""
    try:
        return list(_artifact_list(session))
    except Exception:
        return []


def read_edit_artifacts(session: Any | None) -> list[dict[str, Any]]:
    """Read persisted artifacts from session JSONL (or in-memory fallback)."""
    records: list[dict[str, Any]] = []
    jsonl = _artifact_jsonl_path(session)
    if jsonl is not None and jsonl.is_file():
        try:
            for line in jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                with contextlib.suppress(Exception):
                    data = orjson.loads(line)
                    if isinstance(data, dict):
                        records.append(data)
            if records:
                return records
        except OSError:
            pass
    try:
        return [artifact.to_dict() for artifact in get_edit_artifacts(session)]
    except Exception:
        return records


__all__ = [
    "EditArtifact",
    "MIN_REWRITE_LINES",
    "REWRITE_LINE_RATIO",
    "RewriteAssessment",
    "assess_rewrite",
    "check_scope_allowlist",
    "check_whole_file_rewrite",
    "get_edit_artifacts",
    "get_editable_allowlist",
    "get_patch_record",
    "idempotent_patch_result",
    "is_patch_committed",
    "read_edit_artifacts",
    "record_committed_patch",
    "record_edit_artifact",
    "record_out_of_scope_edit",
    "record_waste_event",
    "record_whole_file_rewrite",
    "reset_patch_registry",
]
