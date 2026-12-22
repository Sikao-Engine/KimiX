"""Unified generated-code & scope exclusion policy (Phase 3 §2.1).

Single source of truth used by the repository map, hybrid retrieval,
dependency graph, glob and grep (unless the caller explicitly opts into
``include_ignored``).  It combines:

1. ``kimix_native.glob.is_ignored`` (native-accelerated ``_IGNORED_NAMES`` +
   ``_IGNORED_PATTERNS`` — no C++ change required);
2. ``.gitignore`` (via the cached rule loader in ``tools.file.glob``;
   explicit negations win over the default native ignores);
3. ``<work_dir>/.kimix/config.json`` ``retrieval.exclude_globs`` and
   ``protected_read_paths``;
4. ``proxy tools.file.auto_generated`` filename heuristics plus an optional
   header check for indexers, and lockfiles / minified bundles
   (``uv.lock``, ``package-lock.json``, ``pnpm-lock.yaml``, ``*.min.js`` …).

The module also owns the outside-workspace read policy helpers
(``scope.outside_workspace_read`` in config / ``.kimix/config.json``) so read
and grep enforce one consistent rule without duplicating path checks.
"""

from __future__ import annotations

import functools
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import orjson
import regex as re

from kimi_cli.native_loader import get_module as _native_get_module
from kimi_cli.tools.file.auto_generated import (
    CHECK_BYTE_COUNT,
    detect_auto_generated_marker,
    is_auto_generated_file_name,
)
from kimi_cli.utils.path import is_within_directory

OutsideWorkspacePolicy = Literal["allow", "warn", "block"]

_NATIVE_GLOB = _native_get_module("glob")

# Lockfiles and generated bundles never belong in repo maps / search results
# / token budgets: they are huge, machine-maintained and rarely edited by hand.
LOCKFILE_NAMES: frozenset[str] = frozenset(
    {
        "uv.lock",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "bun.lock",
        "bun.lockb",
        "poetry.lock",
        "Pipfile.lock",
        "Cargo.lock",
        "go.sum",
        "composer.lock",
        "Gemfile.lock",
        "packages.lock.json",
    }
)

MINIFIED_FILE_SUFFIXES: tuple[str, ...] = (
    ".min.js",
    ".min.mjs",
    ".min.cjs",
    ".min.css",
)

# Minimal fallback list when the kimix_native shim is unavailable (isolated
# installs/tests): mirrors the most important entries of the native list.
_FALLBACK_IGNORED_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "dist",
        "build",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".next",
        ".nuxt",
        ".cache",
        "target",
        "out",
        ".idea",
        ".vscode",
        ".DS_Store",
    }
)

_FALLBACK_IGNORED_GLOBS: tuple[str, ...] = (
    "*_cache",
    "*-cache",
    "*.egg-info",
    "*.dist-info",
    "*.pyc",
    "*.pyo",
    "*.class",
    "*.swp",
    "*.swo",
    "*~",
    "*.tmp",
    "*.bak",
)

# Filename glob patterns corresponding to auto_generated filename heuristics
# plus lockfiles/minified bundles, suitable for ``rg --glob !pattern``.
GENERATED_EXCLUDE_GLOBS: tuple[str, ...] = (
    "zz_generated.*",
    "*.pb.go",
    "*.pb.cc",
    "*.pb.h",
    "*.pb.c",
    "*.pb.js",
    "*.pb.ts",
    "*_pb2.py",
    "*_pb2_grpc.py",
    "*.gen.go",
    "*.gen.ts",
    "*.gen.js",
    "*.gen.py",
    "generated.go",
    "generated.ts",
    "generated.js",
    "generated.py",
    "*.swagger.json",
    "*.openapi.json",
    "*.mock.go",
    "*.mock.ts",
    "*.mock.js",
    "*.mocks.go",
    "*.mocks.ts",
    "*.mocks.js",
    "*.min.js",
    "*.min.mjs",
    "*.min.cjs",
    "*.min.css",
    *sorted(LOCKFILE_NAMES),
)


def _native_is_ignored_name(name: str) -> bool:
    if _NATIVE_GLOB is not None:
        try:
            return bool(_NATIVE_GLOB.is_ignored_name(name))
        except Exception:
            pass
    return name in _FALLBACK_IGNORED_NAMES


@functools.lru_cache(maxsize=256)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    """Translate a gitignore-style glob into an anchored regex."""
    pat = pattern.replace("\\", "/")
    anchored = "/" in pat.rstrip("/")
    pat = pat.lstrip("/")
    out: list[str] = []
    i = 0
    n = len(pat)
    while i < n:
        c = pat[i]
        if c == "*":
            if pat[i : i + 3] == "**/":
                out.append("(?:.*/)?")
                i += 3
                continue
            if pat[i : i + 2] == "**":
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
            i += 1
            continue
        if c == "?":
            out.append("[^/]")
            i += 1
            continue
        if c == "[":
            j = pat.find("]", i + 1)
            if j > i:
                out.append(pat[i : j + 1])
                i = j + 1
                continue
        out.append(re.escape(c))
        i += 1
    body = "".join(out)
    flags = re.IGNORECASE if os.name == "nt" else 0
    if anchored:
        return re.compile(r"^" + body + r"(?:/.*)?$", flags)
    # Unanchored patterns may match the basename or any path suffix.
    return re.compile(r"^(?:.*/)?" + body + r"(?:/.*)?$", flags)


def glob_matches(rel_path: str, pattern: str) -> bool:
    """Return True when *rel_path* matches gitignore-style *pattern*."""
    if not pattern:
        return False
    norm = rel_path.replace("\\", "/").lstrip("./")
    try:
        if _compile_glob(pattern).match(norm):
            return True
    except re.error:
        return False
    # Also allow matching a bare suffix (e.g. package-lock.json vs nested path).
    basename = norm.rsplit("/", 1)[-1]
    return bool(_compile_glob(pattern).match(basename))


# ── repo config (.kimix/config.json) ────────────────────────────────────────

_REPO_CONFIG_CACHE: OrderedDict[str, tuple[int, int, dict[str, Any]]] = OrderedDict()
_REPO_CONFIG_CACHE_MAX = 16


def load_repo_config(work_dir: str | Path | None) -> dict[str, Any]:
    """Load ``<work_dir>/.kimix/config.json`` with an (mtime, size) cache."""
    if work_dir is None:
        return {}
    try:
        cfg_path = Path(str(work_dir)) / ".kimix" / "config.json"
        st = cfg_path.stat()
    except (OSError, ValueError):
        return {}
    key = str(cfg_path)
    cached = _REPO_CONFIG_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        _REPO_CONFIG_CACHE.move_to_end(key)
        return cached[2]
    try:
        data = orjson.loads(cfg_path.read_bytes())
        result = data if isinstance(data, dict) else {}
    except Exception:
        result = {}
    _REPO_CONFIG_CACHE[key] = (st.st_mtime_ns, st.st_size, result)
    _REPO_CONFIG_CACHE.move_to_end(key)
    while len(_REPO_CONFIG_CACHE) > _REPO_CONFIG_CACHE_MAX:
        _REPO_CONFIG_CACHE.popitem(last=False)
    return result


def _merge_config(
    work_dir: str | Path | None, config: dict[str, Any] | None
) -> dict[str, Any]:
    repo_cfg = load_repo_config(work_dir)
    if not config:
        return repo_cfg
    if not repo_cfg:
        return config
    merged = dict(repo_cfg)
    for key, value in config.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def _config_exclude_globs(cfg: dict[str, Any]) -> list[str]:
    retrieval = cfg.get("retrieval")
    if not isinstance(retrieval, dict):
        return []
    raw = retrieval.get("exclude_globs")
    if not isinstance(raw, (list, tuple)):
        return []
    return [p for p in raw if isinstance(p, str) and p.strip()]


def _protected_read_paths(cfg: dict[str, Any]) -> list[str]:
    raw = cfg.get("protected_read_paths")
    if not isinstance(raw, (list, tuple)):
        return []
    return [p for p in raw if isinstance(p, str) and p.strip()]


def _path_matches_protected(
    full_path: Path, work_dir: Path | None, patterns: list[str]
) -> str | None:
    try:
        resolved = os.path.normcase(os.path.realpath(str(full_path)))
    except (OSError, ValueError):
        resolved = os.path.normcase(str(full_path))
    for pattern in patterns:
        try:
            p = Path(pattern).expanduser()
            if not p.is_absolute():
                if work_dir is None:
                    continue
                p = work_dir / p
            protected = os.path.normcase(os.path.realpath(str(p)))
            if os.path.commonpath([resolved, protected]) == protected:
                return pattern
        except (OSError, ValueError):
            continue
    return None


# ── gitignore integration ───────────────────────────────────────────────────


def load_gitignore_rules(root: str | Path):
    """Load cached gitignore rules for *root* via ``tools.file.glob``."""
    try:
        from kimi_cli.tools.file.glob import _get_gitignore_rules

        return _get_gitignore_rules(Path(str(root)).resolve())
    except Exception:
        return []


def _gitignore_status(
    full_path: Path, rules: list[Any], root: Path
) -> Literal["ignored", "unignored", "none"]:
    """Return tri-state gitignore status, honoring explicit ``!`` negations."""
    if not rules:
        return "none"
    try:
        from kimi_cli.tools.file.glob import _gitignore_match, _is_ignored_by_gitignore

        if _is_ignored_by_gitignore(full_path, rules, root):
            return "ignored"
        # No final ignore — check whether a negated rule explicitly matched
        # (``!.venv/`` un-ignores a default-ignored directory).
        is_dir = full_path.is_dir()
        for rule in rules:
            if not getattr(rule, "negated", False):
                continue
            try:
                rel = str(full_path.relative_to(rule.source_dir)).replace("\\", "/")
            except ValueError:
                continue
            if _gitignore_match(full_path, rel, is_dir, rule):
                return "unignored"
    except Exception:
        pass
    return "none"


# ── core path decision ──────────────────────────────────────────────────────


def _relative_parts(path: Path, root: Path | None) -> tuple[str, list[str]]:
    if root is not None:
        try:
            rel = str(path.relative_to(root))
        except ValueError:
            try:
                rel = os.path.relpath(str(path), str(root))
            except ValueError:
                rel = str(path)
    else:
        rel = str(path)
    rel = rel.replace("\\", "/")
    if rel.startswith("./"):
        rel = rel[2:]
    parts = [p for p in rel.split("/") if p and p != "."]
    return rel, parts


@dataclass(frozen=True, slots=True)
class IgnoreDecision:
    ignored: bool
    reason: str = ""

    def __bool__(self) -> bool:  # pragma: no cover - convenience
        return self.ignored


def ignore_reason(
    path: str | Path,
    *,
    root: str | Path | None = None,
    is_dir: bool | None = None,
    gitignore_rules: list[Any] | None = None,
    config: dict[str, Any] | None = None,
    include_ignored: bool = False,
    check_header: bool = False,
    content: str | None = None,
) -> str | None:
    """Return why *path* is excluded, or ``None`` when it is included.

    Reasons: ``config_exclude``, ``protected_path``, ``gitignore``,
    ``ignored_name``, ``generated_name``, ``lockfile``, ``minified``,
    ``generated_header``.
    """
    if include_ignored:
        return None
    p = Path(str(path))
    root_path: Path | None = None
    if root is not None:
        try:
            root_path = Path(str(root)).resolve()
        except Exception:
            root_path = Path(str(root))
    if not p.is_absolute() and root_path is not None:
        p = root_path / p
    rel, parts = _relative_parts(p, root_path)

    cfg = _merge_config(root_path, config)
    for pattern in _config_exclude_globs(cfg):
        if glob_matches(rel, pattern):
            return "config_exclude"
    protected_patterns = _protected_read_paths(cfg)
    if protected_patterns and _path_matches_protected(p, root_path, protected_patterns):
        return "protected_path"

    # .gitignore (rules may be passed in by glob.py to reuse its cache).
    rules = gitignore_rules
    if rules is None and root_path is not None:
        rules = load_gitignore_rules(root_path)
    if rules and root_path is not None:
        status = _gitignore_status(p, rules, root_path)
        if status == "ignored":
            return "gitignore"
        if status == "unignored":
            # Explicit negation (``!.venv/``) wins over default ignores.
            return None

    # Native ignored names/patterns apply to every path component.
    for part in parts:
        if _native_is_ignored_name(part):
            return "ignored_name"
    # Native fallback suffix patterns (when the shim is unavailable).
    if _NATIVE_GLOB is None:
        for part in parts:
            for pattern in _FALLBACK_IGNORED_GLOBS:
                if glob_matches(part, pattern):
                    return "ignored_name"

    if not parts:
        return None
    name = parts[-1]
    lowered = name.lower()
    if lowered in LOCKFILE_NAMES:
        return "lockfile"
    if lowered.endswith(MINIFIED_FILE_SUFFIXES):
        return "minified"
    if is_auto_generated_file_name(name):
        return "generated_name"

    if check_header and not (is_dir if is_dir is not None else p.is_dir()):
        if content is not None:
            marker = detect_auto_generated_marker(content[:CHECK_BYTE_COUNT], str(p))
            if marker is not None:
                return "generated_header"
    return None


def is_ignored_path(
    path: str | Path,
    *,
    root: str | Path | None = None,
    is_dir: bool | None = None,
    gitignore_rules: list[Any] | None = None,
    config: dict[str, Any] | None = None,
    include_ignored: bool = False,
    check_header: bool = False,
    content: str | None = None,
) -> bool:
    """Boolean convenience wrapper around :func:`ignore_reason`."""
    return (
        ignore_reason(
            path,
            root=root,
            is_dir=is_dir,
            gitignore_rules=gitignore_rules,
            config=config,
            include_ignored=include_ignored,
            check_header=check_header,
            content=content,
        )
        is not None
    )


def is_generated_file(path: str | Path, *, content: str | None = None) -> bool:
    """Filename/header generated-code check used by indexers."""
    p = Path(str(path))
    name = p.name
    if is_auto_generated_file_name(name):
        return True
    if name.lower() in LOCKFILE_NAMES or name.lower().endswith(MINIFIED_FILE_SUFFIXES):
        return True
    if content is not None:
        marker = detect_auto_generated_marker(content[:CHECK_BYTE_COUNT], str(p))
        if marker is not None:
            return True
    return False


# ── rg exclusion globs ──────────────────────────────────────────────────────


def _native_ignored_names() -> list[str]:
    if _NATIVE_GLOB is not None:
        raw = getattr(_NATIVE_GLOB, "_IGNORED_NAMES", None)
        if isinstance(raw, (set, frozenset, list, tuple)):
            return sorted(str(n) for n in raw)
    return sorted(_FALLBACK_IGNORED_NAMES | {".git", ".svn", ".hg", ".bzr", ".jj", ".sl"})


def glob_exclude_patterns(
    work_dir: str | Path | None = None,
    config: dict[str, Any] | None = None,
    *,
    include_native: bool = True,
) -> list[str]:
    """Return ripgrep-compatible exclusion globs (without the leading ``!``)."""
    patterns: list[str] = []
    seen: set[str] = set()

    def add(pattern: str) -> None:
        if pattern and pattern not in seen:
            seen.add(pattern)
            patterns.append(pattern)

    if include_native:
        for name in _native_ignored_names():
            add(name)
        for pattern in _FALLBACK_IGNORED_GLOBS:
            add(pattern)
    for pattern in GENERATED_EXCLUDE_GLOBS:
        add(pattern)
    cfg = _merge_config(work_dir, config)
    for pattern in _config_exclude_globs(cfg):
        add(pattern)
    if work_dir is not None:
        root = Path(str(work_dir))
        for raw in _protected_read_paths(cfg):
            try:
                pat_path = Path(raw).expanduser()
                if not pat_path.is_absolute():
                    pat_path = (root / pat_path).resolve()
                else:
                    pat_path = pat_path.resolve()
                rel = pat_path.relative_to(root.resolve()).as_posix()
                if rel and rel != ".":
                    add(rel)
                    add(rel + "/**")
            except (OSError, ValueError):
                continue
    return patterns


# ── outside-workspace read policy ───────────────────────────────────────────


def _valid_policy(value: Any) -> OutsideWorkspacePolicy | None:
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("allow", "warn", "block"):
            return v  # type: ignore[return-value]
    return None


def get_outside_workspace_policy(
    session: Any | None = None,
    work_dir: str | Path | None = None,
    runtime_config: Any | None = None,
) -> OutsideWorkspacePolicy:
    """Resolve ``scope.outside_workspace_read`` (default ``allow``)."""
    # 1. Explicit session config (kimix SDK config_json / tests).
    if session is not None:
        try:
            config_json = session.custom_config.get("config_json")
            if isinstance(config_json, dict):
                scope = config_json.get("scope")
                if isinstance(scope, dict):
                    policy = _valid_policy(scope.get("outside_workspace_read"))
                    if policy is not None:
                        return policy
        except Exception:
            pass
    # 2. Repository config file.
    cfg = load_repo_config(work_dir)
    if cfg:
        scope = cfg.get("scope")
        if isinstance(scope, dict):
            policy = _valid_policy(scope.get("outside_workspace_read"))
            if policy is not None:
                return policy
    # 3. Runtime Config object (config.toml).
    if runtime_config is not None:
        try:
            scope_cfg = getattr(runtime_config, "scope", None)
            raw = getattr(scope_cfg, "outside_workspace_read", None)
            policy = _valid_policy(raw)
            if policy is not None and policy != "allow":
                return policy
        except Exception:
            pass
    return "allow"


def is_path_outside_workspace(
    path: str | Path,
    work_dir: str | Path,
    additional_dirs: Any = (),
) -> bool:
    """True when *path* lies outside work_dir and all additional directories."""
    from kaos.path import KaosPath

    try:
        candidate = KaosPath(str(path))
        work = KaosPath(str(work_dir))
    except Exception:
        try:
            candidate = Path(str(path))
            work = Path(str(work_dir))
            if not is_path_within(candidate, work):
                for extra in additional_dirs or ():
                    if is_path_within(candidate, Path(str(extra))):
                        return False
                return True
        except Exception:
            return False
    if is_within_directory(candidate, work):
        return False
    for extra in additional_dirs or ():
        try:
            if is_within_directory(candidate, KaosPath(str(extra))):
                return False
        except Exception:
            continue
    return True


def is_path_within(path: Path, directory: Path) -> bool:
    """Case-aware containment check for plain ``pathlib`` paths."""
    try:
        p = os.path.normcase(os.path.realpath(str(path)))
        d = os.path.normcase(os.path.realpath(str(directory)))
        return os.path.commonpath([p, d]) == d
    except (OSError, ValueError):
        return False


def evaluate_outside_workspace_read(
    path: str | Path,
    work_dir: str | Path,
    additional_dirs: Any = (),
    policy: OutsideWorkspacePolicy = "allow",
) -> str | None:
    """Return ``None`` (allowed), ``"warn"``, or ``"block"`` for *path*."""
    if policy == "allow":
        return None
    if not is_path_outside_workspace(path, work_dir, additional_dirs):
        return None
    return policy


# ── test helpers ────────────────────────────────────────────────────────────


def _clear_caches_for_tests() -> None:
    _REPO_CONFIG_CACHE.clear()
