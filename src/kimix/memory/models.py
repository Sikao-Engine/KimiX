"""Structured body schemas, dataclasses, and body normalization helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .native_bridge import memory_compat

_c = memory_compat()


def normalize_body(kind: str, body: Any) -> dict[str, Any]:
    result: dict[str, Any] = _c.normalize_body(kind, body)
    return result


def rule_preview(kind: str, body: dict[str, Any], limit: int = 200) -> str:
    return str(_c.rule_preview_for(kind, body, limit))


@dataclass
class GitRepoInfo:
    work_dir: Path
    root: Path
    git_dir: Path
    git_common_dir: Path
    is_bare: bool = False
    repo_id: str = ""
    branch: str | None = None
    head_sha: str | None = None
    worktree_id: str = ""
    remote_url: str | None = None
    db_path: Path | None = None


@dataclass
class DistillOptions:
    lifecycle_mode: str = "draft"  # draft | active
    dry_run: bool = False
    base_rev: str | None = None
    focus: str = ""


@dataclass
class TaskEvidencePackage:
    repo_id: str
    branch: str | None
    worktree_id: str
    base_rev_id: str
    result_rev_id: str
    changed_files: list[dict[str, Any]] = field(default_factory=list)
    diff_summary: str = ""
    referenced_paths: list[str] = field(default_factory=list)
    verification: list[dict[str, Any]] = field(default_factory=list)
    failed_attempts: list[dict[str, Any]] = field(default_factory=list)
    completion_report: str = ""
    similar_memories: list[dict[str, Any]] = field(default_factory=list)
    used_memory_ids: list[str] = field(default_factory=list)
