"""Gitignore rule parsing/matching and glob-pattern safety helpers.

These helpers were extracted from the retired glob tool: they are still shared
by ``read`` (glob-path expansion), ``grep``/retrieval filtering
(``retrieval_ignore``) and the FS cache invalidation hooks.

The rule cache is process-wide and self-validating (per-file mtime plus a
set-diff of discovered ``.gitignore`` paths); it also exposes
:func:`invalidate_gitignore_cache` for explicit busts after writes/deletes.
"""

from __future__ import annotations

import fnmatch
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

from kimi_cli.native_loader import (
    get_module as _native_get_module,
)
from kimi_cli.native_loader import (
    use_native as _native_use_native,
)

# Resolved once at import time (stable runtime: result never changes).
_NATIVE_GLOB = _native_get_module("glob")

# The native glob matcher uses fnmatchcase (case-sensitive).  The Python
# fallback uses fnmatch, which is case-insensitive on Windows.  To keep
# bit-identical outputs we only delegate matching to native on platforms where
# the two agree; native parsing is still used everywhere.
_NATIVE_GLOB_MATCH_CASE_SENSITIVE = not sys.platform.startswith("win")


def _is_unsafe_recursive_pattern(pattern: str) -> bool:
    """Check if a glob pattern would recursively match all files/dirs.

    Blocks patterns like ``**``, ``**/*``, ``**/**``, ``**\\*`` (Windows),
    or any pattern consisting only of wildcard segments (``*``, ``**``)
    that contains at least one ``**`` segment — these are meaningless
    and can be extremely slow.
    """
    # Normalize Windows backslashes to forward slashes
    p = pattern.replace("\\", "/")
    # Strip leading ./
    p = p.lstrip("./")

    # Split into segments
    parts = p.split("/")

    # Must have at least one ** segment to be recursive-all
    if "**" not in parts:
        return False

    # If every segment is a bare wildcard (* or **), it recurses everything
    return all(part in ("*", "**") for part in parts)


# Global cache for .gitignore files under a root directory.
# Key: root directory path (str)
# Value: _GitignoreCacheEntry
_GITIGNORE_CACHE: dict[str, _GitignoreCacheEntry] = {}
# Guards cache reads/refreshes/invalidations across worker threads.
_GITIGNORE_CACHE_LOCK = threading.RLock()


@dataclass
class _GitignoreRule:
    """A single parsed gitignore rule."""

    pattern: str
    negated: bool
    anchored: bool  # True if pattern contains '/' (not just trailing)
    is_dir_only: bool  # True if pattern ends with '/'
    source_dir: Path  # Directory containing the .gitignore
    _native: tuple[str, bool, bool, bool] | None = field(
        default=None, repr=False, compare=False
    )


@dataclass
class _GitignoreCacheEntry:
    """Cached gitignore state for a root directory."""

    gitignore_paths: list[Path] = field(default_factory=list)
    rules: list[_GitignoreRule] = field(default_factory=list)
    mtimes: dict[str, float] = field(default_factory=dict)


def _parse_gitignore(content: str, source_dir: Path) -> list[_GitignoreRule]:
    """Parse a .gitignore file into a list of rules."""
    # Native fast path: kimix_native.glob.parse_gitignore (bit-identical).
    if _native_use_native("GLOB") and _NATIVE_GLOB is not None:
        try:
            native_rules = _NATIVE_GLOB.parse_gitignore(
                content.encode("utf-8"), str(source_dir)
            )
            return [
                _GitignoreRule(
                    pattern=pattern,
                    negated=negated,
                    anchored=anchored,
                    is_dir_only=is_dir_only,
                    source_dir=source_dir,
                    _native=(pattern, negated, anchored, is_dir_only),
                )
                for pattern, negated, anchored, is_dir_only in native_rules
            ]
        except Exception:
            pass

    # Pure-Python fallback.
    rules: list[_GitignoreRule] = []
    for raw_line in content.splitlines():
        line = raw_line.rstrip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:]
        if not line:
            continue
        is_dir_only = line.endswith("/")
        if is_dir_only:
            line = line[:-1]
        # Anchored if it contains a slash anywhere (not just trailing)
        anchored = "/" in line
        # Remove leading slash for anchored patterns
        if line.startswith("/"):
            line = line[1:]
            anchored = True
        rules.append(
            _GitignoreRule(
                pattern=line,
                negated=negated,
                anchored=anchored,
                is_dir_only=is_dir_only,
                source_dir=source_dir,
            )
        )
    return rules


def _gitignore_match(path: Path, rel_path: str, is_dir: bool, rule: _GitignoreRule) -> bool:
    """Check if a path matches a single gitignore rule.

    A dir-only rule (trailing ``/``, e.g. ``.venv/``) matches the directory
    itself **and every descendant**: when *is_dir* is False the rule pattern
    is matched against every ancestor prefix of *rel_path* (``.venv/``
    excludes ``.venv/a.py`` as well as ``a/b/.venv/c/d.py``).  The same
    applies to ``!``-negated dir-only rules, which un-ignore the directory
    and its contents.
    """
    # Normalize to forward slashes so prefix matching works on Windows too.
    rel_path = rel_path.replace("\\", "/")

    if rule.is_dir_only and not is_dir:
        # Check every ancestor directory prefix of the file: a dir-only rule
        # excludes descendants, not just the directory entry itself.
        parts = rel_path.split("/")
        for i in range(1, len(parts)):
            prefix = "/".join(parts[:i])
            if _gitignore_match(path, prefix, True, rule):
                return True
        return False

    pattern = rule.pattern

    # Handle ** patterns
    if "**" in pattern:
        rel_parts = rel_path.split("/")

        if pattern == "**":
            return True
        if pattern.startswith("**/"):
            suffix = pattern[3:]
            # Match suffix against any suffix of rel_parts
            for i in range(len(rel_parts)):
                sub = "/".join(rel_parts[i:])
                if fnmatch.fnmatch(sub, suffix) or fnmatch.fnmatch(rel_parts[-1], suffix):
                    return True
            return False
        if pattern.endswith("/**"):
            prefix = pattern[:-3]
            return rel_path.startswith(prefix + "/") or rel_path == prefix
        if "/**/" in pattern:
            prefix, suffix = pattern.split("/**/", 1)
            if rel_path.startswith(prefix + "/") or rel_path == prefix:
                rest = rel_path[len(prefix) + 1 :] if rel_path.startswith(prefix + "/") else ""
                if not suffix:
                    return True
                # suffix must match somewhere in the rest
                rest_parts = rest.split("/")
                for i in range(len(rest_parts)):
                    sub = "/".join(rest_parts[i:])
                    if fnmatch.fnmatch(sub, suffix) or fnmatch.fnmatch(rest_parts[-1], suffix):
                        return True
            return False

        # Generic ** fallback: replace ** with * and match
        simple_pattern = pattern.replace("**", "*")
        return fnmatch.fnmatch(rel_path, simple_pattern) or fnmatch.fnmatch(
            rel_path.split("/")[-1], simple_pattern
        )

    if rule.anchored:
        # Match against the relative path from the gitignore directory
        return fnmatch.fnmatch(rel_path, pattern)
    else:
        # Match against basename or any path component
        basename = rel_path.split("/")[-1]
        if fnmatch.fnmatch(basename, pattern):
            return True
        # Also match if any directory component matches
        return any(fnmatch.fnmatch(part, pattern) for part in rel_path.split("/")[:-1])


def _is_ignored_by_gitignore(
    path: Path, rules: list[_GitignoreRule], root_dir: Path
) -> bool:
    """Check if a path is ignored by any gitignore rule (with negation support)."""
    # Native fast path: when all rules come from a single .gitignore file we
    # can evaluate the whole list in one native call.  Multi-source-dir cases
    # keep the Python loop because the native is_ignored() API consumes one
    # rel_path and one flat rules list.
    if (
        rules
        and _native_use_native("GLOB")
        and _NATIVE_GLOB is not None
        and _NATIVE_GLOB_MATCH_CASE_SENSITIVE
    ):
        source_dir = rules[0].source_dir
        if all(rule.source_dir == source_dir for rule in rules):
            try:
                rel_path = str(path.relative_to(source_dir)).replace("\\", "/")
                is_dir = path.is_dir()
                native_rules = [
                    rule._native
                    if rule._native is not None
                    else (
                        rule.pattern,
                        rule.negated,
                        rule.anchored,
                        rule.is_dir_only,
                    )
                    for rule in rules
                ]
                return _NATIVE_GLOB.is_ignored(rel_path, is_dir, native_rules)
            except Exception:
                pass

    # Standard gitignore behavior: later rules override earlier ones.
    # We process all rules in order of discovery (root-first, then deeper).
    ignored = False
    for rule in rules:
        try:
            rel_path = str(path.relative_to(rule.source_dir))
        except ValueError:
            continue
        is_dir = path.is_dir()
        if _gitignore_match(path, rel_path, is_dir, rule):
            ignored = not rule.negated
    return ignored


def _safe_getmtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except (OSError, ValueError):
        return 0.0


def _find_gitignore_files(root: Path) -> list[Path]:
    """Find all .gitignore files under root."""
    gitignores: list[Path] = []
    try:
        for dirpath, _dirnames, filenames in os.walk(root):
            if ".gitignore" in filenames:
                gitignores.append(Path(dirpath) / ".gitignore")
    except OSError:
        pass
    return gitignores


def _load_gitignore_rules(root: Path) -> tuple[list[Path], list[_GitignoreRule], dict[str, float]]:
    """Load all gitignore rules under root and their mtimes."""
    gitignore_paths = _find_gitignore_files(root)
    rules: list[_GitignoreRule] = []
    mtimes: dict[str, float] = {}
    for gi_path in gitignore_paths:
        mtime = _safe_getmtime(str(gi_path))
        mtimes[str(gi_path)] = mtime
        try:
            with open(gi_path, encoding="utf-8", errors="replace") as f:
                content = f.read()
        except OSError:
            continue
        rules.extend(_parse_gitignore(content, gi_path.parent))
    return gitignore_paths, rules, mtimes


def _get_gitignore_rules_unlocked(root: Path) -> list[_GitignoreRule]:
    """Get cached gitignore rules for a root directory, refreshing if needed."""
    global _GITIGNORE_CACHE
    root_str = str(root.resolve())

    cache = _GITIGNORE_CACHE.get(root_str)
    needs_refresh = True

    if cache is not None:
        # Check if any file was modified or deleted
        needs_refresh = False
        # Check if new files appeared or old ones changed
        current_paths = set(str(p) for p in cache.gitignore_paths)
        for path_str, old_mtime in cache.mtimes.items():
            if not os.path.exists(path_str):
                needs_refresh = True
                break
            new_mtime = _safe_getmtime(path_str)
            if new_mtime != old_mtime:
                needs_refresh = True
                break
        if not needs_refresh:
            # Also check if any new .gitignore files were added
            gitignores = _find_gitignore_files(root)
            new_paths = set(str(p) for p in gitignores)
            if new_paths != current_paths:
                needs_refresh = True

    if needs_refresh:
        gitignore_paths, rules, mtimes = _load_gitignore_rules(root)
        cache = _GitignoreCacheEntry(
            gitignore_paths=gitignore_paths,
            rules=rules,
            mtimes=mtimes,
        )
        _GITIGNORE_CACHE[root_str] = cache

    return cache.rules


def _invalidate_gitignore_cache_unlocked(path: str) -> None:
    """Drop cached gitignore rule sets affected by a change at *path*.

    Called by ``fs_cache`` after a ``.gitignore`` is written/created/deleted.
    Every cache entry whose search root contains *path* (i.e. the root is an
    ancestor of the file's directory, so its walk would have discovered the
    changed ``.gitignore``) is dropped; the mtime self-refresh inside
    ``_get_gitignore_rules`` remains the backstop.
    """
    try:
        target = Path(path)
    except (TypeError, ValueError):
        return
    try:
        resolved = target.resolve(strict=False)
        candidates = {str(resolved.parent), str(resolved)}
    except (OSError, ValueError):
        candidates = {str(target)}
    stale_roots = []
    for root_str in _GITIGNORE_CACHE:
        for cand in candidates:
            try:
                if Path(cand).is_relative_to(root_str) or root_str == cand:
                    stale_roots.append(root_str)
                    break
            except (TypeError, ValueError):
                continue
    for root_str in stale_roots:
        _GITIGNORE_CACHE.pop(root_str, None)


def _get_gitignore_rules(root: Path) -> list[_GitignoreRule]:
    """Get cached gitignore rules for a root directory, refreshing if needed.

    Holds the process-wide cache lock across lookup/refresh/invalidate so
    concurrent tool calls (and threads) never see a partially published cache
    or race a dict resize.
    """
    with _GITIGNORE_CACHE_LOCK:
        return _get_gitignore_rules_unlocked(root)


def invalidate_gitignore_cache(path: str) -> None:
    """Drop cached gitignore rule sets affected by a change at *path*."""
    with _GITIGNORE_CACHE_LOCK:
        _invalidate_gitignore_cache_unlocked(path)
