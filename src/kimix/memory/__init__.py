"""RepoMem: Git-native, anti-rot, evidence-linked coding-agent memory system."""

from __future__ import annotations

from .errors import (
    ConflictError,
    CorruptDatabaseError,
    LockedMemoryError,
    NotAGitRepoError,
    NotFoundError,
    PermissionDeniedError,
    RepomemError,
    ValidationError,
)
from .service import RepomemService, open_repomem

__all__ = [
    "open_repomem",
    "RepomemService",
    "RepomemError",
    "NotAGitRepoError",
    "ConflictError",
    "NotFoundError",
    "PermissionDeniedError",
    "ValidationError",
    "LockedMemoryError",
    "CorruptDatabaseError",
]
