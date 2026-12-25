"""POSIX repo-relative path normalization, glob matching, and escape guards."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .errors import ValidationError
from .native_bridge import memory_shim


def coerce_local_path(value: Any) -> Path:
    """Coerce a path-like argument into a local ``pathlib.Path``.

    Accepts ``str``, ``Path``, any ``os.PathLike``, and KAOS path objects
    (``kaos.path.KaosPath``), which deliberately do NOT implement ``__fspath__``
    — ``Path(kaos_path)`` raises ``TypeError``.  RepoMem is a local-git-only
    subsystem, so a KAOS path (backed by a local path for the CLI) is converted
    through ``unsafe_to_local_path()`` when available.
    """
    if isinstance(value, Path):
        return value
    to_local = getattr(value, "unsafe_to_local_path", None)
    if callable(to_local):
        try:
            local = to_local()
        except Exception:  # noqa: BLE001 - fall back to str()
            local = None
        if local is not None:
            return coerce_local_path(local)
    if isinstance(value, (str, os.PathLike)):
        return Path(value)
    return Path(str(value))


def normalize_repo_path(path: str, *, allow_glob: bool = False) -> str:
    return str(memory_shim().normalize_repo_path(path, allow_glob))


def path_glob_match(pattern: str, path: str) -> bool:
    return bool(memory_shim().path_glob_match(pattern, path))


def resolve_inside_repo(repo_root: Any, rel_path: str, *, must_exist: bool = False) -> Path:
    """Resolve rel_path inside repo_root, rejecting traversal and symlink escapes."""
    norm = normalize_repo_path(rel_path)
    root = coerce_local_path(repo_root).resolve()
    target = (root / Path(*norm.split("/"))).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValidationError(f"Path escapes repository root: {rel_path!r}") from exc
    if must_exist and not target.exists():
        raise ValidationError(f"Path does not exist in repository: {rel_path!r}")
    return target
