"""POSIX repo-relative path normalization, glob matching, and escape guards."""

from __future__ import annotations

from pathlib import Path

from .errors import ValidationError
from .native_bridge import memory_shim


def normalize_repo_path(path: str, *, allow_glob: bool = False) -> str:
    return str(memory_shim().normalize_repo_path(path, allow_glob))


def path_glob_match(pattern: str, path: str) -> bool:
    return bool(memory_shim().path_glob_match(pattern, path))


def resolve_inside_repo(repo_root: Path | str, rel_path: str, *, must_exist: bool = False) -> Path:
    """Resolve rel_path inside repo_root, rejecting traversal and symlink escapes."""
    norm = normalize_repo_path(rel_path)
    root = Path(repo_root).resolve()
    target = (root / Path(*norm.split("/"))).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValidationError(f"Path escapes repository root: {rel_path!r}") from exc
    if must_exist and not target.exists():
        raise ValidationError(f"Path does not exist in repository: {rel_path!r}")
    return target
