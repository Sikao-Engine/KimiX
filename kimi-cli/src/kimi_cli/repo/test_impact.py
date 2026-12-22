"""Impact-based test selection (Phase 4 §2.5 item 1).

Uses the Phase 3 ``repo_map.sqlite`` dependency graph (``imports``, ``calls``,
``references`` and ``tests_for`` edges) plus the changed files / symbols of
the current turn to compute the *minimal* targeted test set:

1. **Direct test file matches** — ``pkg/foo.py`` maps to ``tests/test_foo.py``
   (or ``foo_test.py`` / ``foo.test.ts`` / ``__tests__/foo.spec.ts`` …) via
   filename stem matching.
2. **``tests_for`` edges** — explicit source→test mappings recorded by the
   repo map.
3. **Reverse-import closure** — every test file that (transitively) imports a
   changed module, plus tests that reference a changed module's symbols.
4. **Fallback** — when no mapping exists, the project's configured fast smoke
   command (``.kimix/config.json`` ``verify_commands`` / ``test_commands``,
   then the first discovered test command from :mod:`kimi_cli.repo.env_recon`).

The structured :class:`ImpactResult` (test files + suggested commands) is
surfaced for VerificationGate nudges, ``code_intel`` and supervisor review.
The synchronous entry point is CPU/IO heavy (APSW + BFS) and off-loop
friendly; :func:`aselect_impacted_tests` wraps it in
:func:`asyncio.to_thread`.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import orjson

from kimi_cli.repo.dep_graph import _load_edges
from kimi_cli.repo.env_recon import (
    EnvRecon,
    discover_env_recon,
    load_cached_env_recon,
)
from kimi_cli.repo.repo_map import (
    _is_test_file,
    _test_target_stems,
    build_repo_map,
    load_repo_map_records,
    repo_map_db_path,
)

_JS_TS_SUFFIXES = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts")

DEFAULT_MAX_DEPTH = 6
DEFAULT_MAX_TESTS = 50


@dataclass(slots=True)
class ImpactResult:
    """Structured result returned by :func:`select_impacted_tests`."""

    changed_files: list[str] = field(default_factory=list)
    changed_symbols: list[str] = field(default_factory=list)
    test_files: list[str] = field(default_factory=list)
    test_reasons: dict[str, str] = field(default_factory=dict)
    suggested_commands: list[str] = field(default_factory=list)
    fallback: bool = False
    fallback_command: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "changed_files": list(self.changed_files),
            "changed_symbols": list(self.changed_symbols),
            "test_files": list(self.test_files),
            "test_reasons": dict(self.test_reasons),
            "suggested_commands": list(self.suggested_commands),
            "fallback": self.fallback,
            "fallback_command": self.fallback_command,
        }


def _normalize_changed(
    root: Path, changed_files: Iterable[str] | str | None
) -> list[str]:
    if changed_files is None:
        return []
    if isinstance(changed_files, str):
        changed_files = [changed_files]
    resolved_root = root.resolve()
    out: list[str] = []
    for raw in changed_files:
        if not isinstance(raw, str):
            continue
        text = raw.strip()
        if not text:
            continue
        try:
            p = Path(text)
            if not p.is_absolute():
                p = root / p
            rel = p.resolve().relative_to(resolved_root)
            rel_text = rel.as_posix()
        except (OSError, ValueError):
            rel_text = text.replace("\\", "/")
            while rel_text.startswith("./"):
                rel_text = rel_text[2:]
        if rel_text and rel_text not in out:
            out.append(rel_text)
    return out


def _read_config(root: Path) -> dict[str, Any]:
    path = root / ".kimix" / "config.json"
    try:
        if not path.is_file():
            return {}
        data = orjson.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _config_commands(config: dict[str, Any], *keys: str) -> list[str]:
    out: list[str] = []
    for key in keys:
        raw = config.get(key)
        items: list[Any]
        if isinstance(raw, str):
            items = [raw]
        elif isinstance(raw, (list, tuple)):
            items = list(raw)
        else:
            continue
        for item in items:
            if isinstance(item, str) and item.strip() and item.strip() not in out:
                out.append(item.strip())
    return out


def _smoke_command(root: Path, env: EnvRecon) -> str | None:
    config = _read_config(root)
    explicit = _config_commands(
        config, "smoke_command", "verify_commands", "test_commands"
    )
    if explicit:
        return explicit[0]
    return env.test_commands[0] if env.test_commands else None


def _quote_path(rel: str) -> str:
    if any(ch.isspace() for ch in rel):
        return f'"{rel}"'
    return rel


def _load_environment(root: Path) -> EnvRecon:
    cached = load_cached_env_recon(root)
    if cached is not None:
        return cached
    try:
        # No version subprocesses: test selection must stay fast.
        return discover_env_recon(root, probe_versions=False)
    except Exception:
        return EnvRecon()


def _stem_candidates(rel_path: str) -> set[str]:
    p = Path(rel_path)
    stem = p.stem.lower()
    candidates: set[str] = set()
    if stem:
        candidates.add(stem)
    if stem == "__init__" and p.parent.name:
        candidates.add(p.parent.name.lower())
    return candidates


def _suggested_commands(
    root: Path,
    test_files: list[str],
    env: EnvRecon,
) -> tuple[list[str], str | None]:
    """Build per-test targeted commands (deduped, order preserved)."""
    commands: list[str] = []
    smoke = _smoke_command(root, env)
    pytest_base = next(
        (cmd for cmd in env.test_commands if "pytest" in cmd.lower()), "pytest"
    )
    go_base = next(
        (cmd for cmd in env.test_commands if cmd.lower().startswith("go test")),
        "go test",
    )
    vitest_base = next(
        (cmd for cmd in env.test_commands if "vitest" in cmd.lower()), None
    )
    jest_base = next(
        (cmd for cmd in env.test_commands if "jest" in cmd.lower()), None
    )
    npm_test_base = next(
        (cmd for cmd in env.test_commands if cmd.lower().startswith("npm test")),
        None,
    )
    cargo_base = next(
        (cmd for cmd in env.test_commands if "cargo test" in cmd.lower()),
        "cargo test",
    )

    def add(cmd: str) -> None:
        if cmd and cmd not in commands:
            commands.append(cmd)

    for test_rel in test_files:
        suffix = Path(test_rel).suffix.lower()
        quoted = _quote_path(test_rel)
        if suffix == ".py":
            add(f"{pytest_base} {quoted}")
        elif suffix in _JS_TS_SUFFIXES:
            if vitest_base:
                base = vitest_base if " run" in vitest_base else f"{vitest_base} run"
                add(f"{base} {quoted}")
            elif jest_base:
                add(f"{jest_base} {quoted}")
            elif npm_test_base:
                add(f"{npm_test_base} -- {quoted}")
            elif smoke:
                add(smoke)
            else:
                add(f"npx vitest run {quoted}")
        elif suffix == ".go":
            parent = Path(test_rel).parent.as_posix()
            package = "./..." if parent in ("", ".") else "./" + parent.strip("./")
            base = go_base.replace("./...", "").strip() or "go test"
            add(f"{base} {package}")
        elif suffix == ".rs":
            add(cargo_base)
        else:
            if smoke:
                add(smoke)
            else:
                add(f"{pytest_base} {quoted}")
    return commands, smoke


def _run(
    root: Path,
    records: dict[str, Any],
    edges: list[tuple[str, str, str, float]],
    changed_rel: list[str],
    changed_symbols: list[str],
    *,
    max_depth: int,
    max_tests: int,
) -> list[str]:
    """Compute the ordered impacted test list from graph + changes."""
    changed_set = set(changed_rel)
    seeds: set[str] = set(changed_rel)
    result_order: list[str] = []
    reasons: dict[str, str] = {}

    def add_test(rel: str, reason: str) -> None:
        if rel in reasons:
            return
        reasons[rel] = reason
        result_order.append(rel)

    all_tests = [rel for rel in records if _is_test_file(rel)]
    stems_by_test = {rel: set(_test_target_stems(rel)) for rel in all_tests}

    # 1. Direct test file matches + modified test files.
    for changed in changed_rel:
        if _is_test_file(changed) and changed in records:
            add_test(changed, "modified test file")
        stems = _stem_candidates(changed)
        if not stems:
            continue
        for test_rel in all_tests:
            if stems & stems_by_test[test_rel]:
                add_test(test_rel, f"direct match for {changed}")

    # Symbol seeds: files defining the changed symbols.
    symbol_queries: list[str] = []
    for raw in changed_symbols:
        if isinstance(raw, str) and raw.strip():
            symbol_queries.append(raw.strip().lower())
    if symbol_queries:
        for rel, rec in records.items():
            for sym in getattr(rec, "symbols", []) or []:
                names = {
                    str(sym.name).lower(),
                    str(getattr(sym, "full_name", sym.name)).lower(),
                }
                for query in symbol_queries:
                    leaf = query.rsplit(".", 1)[-1]
                    if query in names or leaf in names:
                        seeds.add(rel)
                        changed_set.add(rel)
                        break

    # 2./3. tests_for + call/reference edges into changed modules.
    impacted_sources: set[str] = set()
    reverse_imports: dict[str, set[str]] = {}
    for src, dst, kind, _weight in edges:
        if kind == "tests_for":
            if src in changed_set and _is_test_file(dst):
                add_test(dst, f"tests_for {src}")
        elif kind in ("call", "reference"):
            if dst in changed_set and src in records and src not in changed_set:
                impacted_sources.add(src)
                if _is_test_file(src):
                    add_test(src, f"references {dst}")
        elif kind == "import":
            reverse_imports.setdefault(dst, set()).add(src)

    # 3. Reverse-import closure intersected with test files.
    frontier: list[str] = list(seeds | impacted_sources)
    visited: set[str] = set(frontier)
    queue: deque[tuple[str, int]] = deque((node, 0) for node in frontier)
    while queue:
        node, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for importer in sorted(reverse_imports.get(node, ())):
            if importer in visited:
                continue
            visited.add(importer)
            next_depth = depth + 1
            queue.append((importer, next_depth))
            if _is_test_file(importer) and importer in records:
                add_test(
                    importer,
                    f"imports {node} (reverse-import closure)",
                )

    return result_order[: max(1, max_tests)]


def select_impacted_tests(
    work_dir: str | Path,
    changed_files: Iterable[str] | str | None,
    changed_symbols: Iterable[str] | None = None,
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_tests: int = DEFAULT_MAX_TESTS,
    ensure_map: bool = True,
) -> ImpactResult:
    """Select the minimal targeted test set impacted by the given changes.

    Returns an :class:`ImpactResult` with workspace-relative test files,
    per-test selection reasons and suggested commands (or the configured fast
    smoke-command fallback when no direct/indirect test mapping exists).
    Never raises on missing repo map / index errors — degrades to fallback.
    """
    root = Path(str(work_dir)).resolve()
    changed_rel = _normalize_changed(root, changed_files)
    symbols = [
        str(s) for s in (changed_symbols or []) if isinstance(s, str) and s.strip()
    ]

    env = _load_environment(root)
    result = ImpactResult(changed_files=changed_rel, changed_symbols=symbols)

    records: dict[str, Any] = {}
    edges: list[tuple[str, str, str, float]] = []
    try:
        db_path = repo_map_db_path(root)
        if ensure_map and (not db_path.exists() or not load_repo_map_records(root)):
            try:
                build_repo_map(root)
            except Exception:
                pass
        records = load_repo_map_records(root)
        if records:
            edges = _load_edges(root)
    except Exception:
        records = {}
        edges = []

    ordered: list[str] = []
    reasons: dict[str, str] = {}
    if records:
        try:
            ordered = _run(
                root,
                records,
                edges,
                changed_rel,
                symbols,
                max_depth=max_depth,
                max_tests=max_tests,
            )
        except Exception:
            ordered = []

    # Recompute reasons for display (mirrors _run without side effects).
    if ordered:
        result.test_files = ordered
        for test_rel in ordered:
            if _is_test_file(test_rel) and test_rel in changed_rel:
                reasons[test_rel] = "modified test file"
            elif any(
                _stem_candidates(changed) & set(_test_target_stems(test_rel))
                for changed in changed_rel
            ):
                reasons[test_rel] = "direct match for changed module"
            else:
                reasons[test_rel] = "dependency closure (imports/references)"
        result.test_reasons = reasons
        commands, smoke = _suggested_commands(root, ordered, env)
        result.suggested_commands = commands
        if not result.suggested_commands and smoke:
            result.suggested_commands = [smoke]
        result.fallback = False
        result.fallback_command = None
        return result

    # Fallback: configured/discovered fast smoke command.
    smoke = _smoke_command(root, env)
    result.fallback = True
    result.fallback_command = smoke
    result.test_files = []
    result.test_reasons = {}
    result.suggested_commands = [smoke] if smoke else []
    return result


async def aselect_impacted_tests(
    work_dir: str | Path,
    changed_files: Iterable[str] | str | None,
    changed_symbols: Iterable[str] | None = None,
    **kwargs: Any,
) -> ImpactResult:
    """Async wrapper running :func:`select_impacted_tests` off the event loop."""
    return await asyncio.to_thread(
        select_impacted_tests,
        work_dir,
        changed_files,
        changed_symbols,
        **kwargs,
    )


def render_impact_hint(
    result: ImpactResult,
    *,
    max_tests: int = 8,
    max_commands: int = 3,
) -> str:
    """Render a compact hint for VerificationGate nudges / code_intel."""
    lines: list[str] = []
    if result.test_files:
        shown = ", ".join(result.test_files[:max_tests])
        if len(result.test_files) > max_tests:
            shown += f", … (+{len(result.test_files) - max_tests} more)"
        lines.append(f"Impacted tests ({len(result.test_files)}): {shown}")
    elif result.fallback:
        lines.append("No direct test mapping found for the changed files.")
    for command in result.suggested_commands[:max_commands]:
        lines.append(f"Suggested targeted command: `{command}`")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_MAX_TESTS",
    "ImpactResult",
    "aselect_impacted_tests",
    "render_impact_hint",
    "select_impacted_tests",
]
