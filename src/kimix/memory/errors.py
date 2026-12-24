"""Typed RepoMem exception hierarchy (shared with the native backend envelopes)."""

from __future__ import annotations

from .native_bridge import memory_compat

_compat = memory_compat()

RepomemError = _compat.RepomemError
NotAGitRepoError = _compat.NotAGitRepoError
ConflictError = _compat.ConflictError
NotFoundError = _compat.NotFoundError
PermissionDeniedError = _compat.PermissionDeniedError
ValidationError = _compat.ValidationError
LockedMemoryError = _compat.LockedMemoryError
CorruptDatabaseError = _compat.CorruptDatabaseError
ERROR_CLASSES = _compat.ERROR_CLASSES

__all__ = [
    "RepomemError",
    "NotAGitRepoError",
    "ConflictError",
    "NotFoundError",
    "PermissionDeniedError",
    "ValidationError",
    "LockedMemoryError",
    "CorruptDatabaseError",
    "ERROR_CLASSES",
]
