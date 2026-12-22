"""Dependency-closure retrieval (Phase 3 §2.5).

Directed graph stored in ``repo_map.sqlite`` (imports, calls, test mappings
and lightweight references).  ``expand_dependency_closure`` expands seeds
(files or symbols) with a priority queue ordered by edge weight:

    direct_import (1.0) > caller/callee (0.85 / 0.7) > mapped_test (0.5) > 2-hop (×0.4) > reference (0.35)

and returns ranked candidate spans trimmed to a token budget.
"""

from __future__ import annotations

import asyncio
import heapq
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import apsw
from rapidfuzz import fuzz

from kimi_cli.repo.repo_map import (
    FileRecord,
    Symbol,
    _is_test_file,
    build_repo_map,
    load_repo_map_records,
    repo_map_db_path,
)
from kimi_cli.utils.tokens import count_tokens

_HOP_DECAY = 0.4
_MAX_SPANS_PER_FILE = 3

# Edge direction weights (higher = stronger relevance).
_EDGE_FORWARD: dict[str, tuple[str, float]] = {
    "import": ("import", 1.0),
    "call": ("call", 0.85),
    "reference": ("reference", 0.35),
    "tests_for": ("tests_for", 0.5),
}
_EDGE_REVERSE: dict[str, tuple[str, float]] = {
    "import": ("imported_by", 0.6),
    "call": ("caller", 0.7),
    "reference": ("referenced_by", 0.3),
    "tests_for": ("test_of", 0.45),
}


@dataclass(slots=True)
class ClosureSpan:
    rel_path: str
    symbol: str | None
    start_line: int
    end_line: int
    score: float
    edge_kind: str
    hop: int
    reason: str
    token_cost: int
    text: str = ""
    language: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class _Seed:
    rel_path: str
    symbol: str | None
    score: float = 1.0


def _load_edges(work_dir: Path) -> list[tuple[str, str, str, float]]:
    db_path = repo_map_db_path(work_dir)
    if not db_path.exists():
        return []
    try:
        conn = apsw.Connection(str(db_path))
        try:
            cur = conn.cursor()
            return [
                (str(src), str(dst), str(kind), float(weight))
                for src, dst, kind, weight in cur.execute(
                    "SELECT src, dst, kind, weight FROM edges"
                )
            ]
        finally:
            conn.close()
    except Exception:
        return []


def _resolve_path_seed(work_dir: Path, raw: str) -> str | None:
    candidates = [raw]
    if "::" in raw:
        candidates.insert(0, raw.split("::", 1)[0])
    for cand in candidates:
        try:
            p = Path(cand)
            if not p.is_absolute():
                p = work_dir / p
            p = p.resolve()
            rel = p.relative_to(work_dir.resolve()).as_posix()
            if (work_dir.resolve() / rel).exists():
                return rel
        except (OSError, ValueError):
            continue
    return None


def _resolve_symbol_seed(
    records: dict[str, FileRecord], query: str
) -> tuple[str, str] | None:
    q = query.strip()
    if not q:
        return None
    ql = q.lower()
    best: tuple[float, str, Symbol] | None = None
    for rel, rec in records.items():
        for sym in rec.symbols:
            full = sym.full_name.lower()
            name = sym.name.lower()
            if ql == full:
                return rel, sym.full_name
            if ql == name:
                score = 99.0
            elif full.endswith("." + ql) or ql.endswith("." + full):
                score = 92.0
            elif ql in full or ql in rec.rel_path.lower():
                score = 80.0 + fuzz.partial_ratio(ql, full) / 100.0
            else:
                score = fuzz.partial_ratio(ql, full)
                if score < 0.7:
                    continue
            if best is None or score > best[0]:
                best = (score, rel, sym)
    if best is not None:
        return best[1], best[2].full_name
    return None


def _resolve_seeds(
    work_dir: Path,
    seeds: list[str] | tuple[str, ...] | str,
    records: dict[str, FileRecord],
) -> list[_Seed]:
    if isinstance(seeds, str):
        seeds = [seeds]
    resolved: list[_Seed] = []
    seen: set[tuple[str, str | None]] = set()
    for raw in seeds:
        if not isinstance(raw, str) or not raw.strip():
            continue
        raw = raw.strip()
        symbol_name: str | None = None
        path_part = raw
        if "::" in raw:
            path_part, symbol_name = raw.split("::", 1)
        rel = _resolve_path_seed(work_dir, path_part)
        if rel is not None:
            seed = _Seed(rel_path=rel, symbol=(symbol_name or "").strip() or None)
            key = (seed.rel_path, seed.symbol)
            if key not in seen:
                seen.add(key)
                resolved.append(seed)
            continue
        # Not a path: try symbol lookup on the whole seed.
        found = _resolve_symbol_seed(records, raw)
        if found is not None:
            found_rel, found_sym = found
            key = (found_rel, found_sym)
            if key not in seen:
                seen.add(key)
                resolved.append(_Seed(rel_path=found_rel, symbol=found_sym))
    return resolved


def _symbol_spans_for_file(
    rec: FileRecord,
    *,
    requested: str | None,
    edge_kind: str,
    hop: int,
    score: float,
    reason: str,
) -> list[ClosureSpan]:
    symbols: list[Symbol] = []
    if requested:
        ql = requested.lower()
        for sym in rec.symbols:
            if sym.full_name.lower() == ql or sym.name.lower() == ql:
                symbols.append(sym)
        if not symbols:
            for sym in rec.symbols:
                if ql.endswith("." + sym.name.lower()) or sym.name.lower() in ql:
                    symbols.append(sym)
    if not symbols and not requested:
        # Prefer public API symbols (classes/functions) for dependency files.
        preferred = [
            s
            for s in rec.symbols
            if s.kind in ("class", "function", "interface", "struct", "trait", "enum")
        ]
        symbols = (preferred or rec.symbols)[: (1 if hop == 0 else 2)]
        # For seed files without a requested symbol, include all top-level
        # classes/functions (capped) so the caller sees the outline.
        if hop == 0:
            symbols = (preferred or rec.symbols)[:3]
    spans: list[ClosureSpan] = []
    for sym in symbols[:_MAX_SPANS_PER_FILE]:
        spans.append(
            ClosureSpan(
                rel_path=rec.rel_path,
                symbol=sym.full_name,
                start_line=max(1, sym.line),
                end_line=max(sym.line, sym.end_line),
                score=score,
                edge_kind=edge_kind,
                hop=hop,
                reason=reason,
                token_cost=0,
                language=rec.language,
            )
        )
    if not spans:
        end_line = max(1, min(rec.line_count or 1, 120))
        spans.append(
            ClosureSpan(
                rel_path=rec.rel_path,
                symbol=None,
                start_line=1,
                end_line=end_line,
                score=score,
                edge_kind=edge_kind,
                hop=hop,
                reason=reason,
                token_cost=0,
                language=rec.language,
            )
        )
    return spans


def expand_dependency_closure(
    first: Any,
    second: Any | None = None,
    *,
    work_dir: str | Path | None = None,
    depth: int = 2,
    token_budget: int = 6000,
    include_tests: bool = True,
    max_spans: int | None = None,
) -> list[ClosureSpan]:
    """Expand *seeds* through the dependency graph, trimmed to *token_budget*.

    Seeds may be workspace-relative / absolute file paths, symbol names
    (``Foo.bar`` / ``bar``), or ``path::symbol`` selectors.

    Accepted call shapes:
    ``expand_dependency_closure(work_dir, seeds, ...)``,
    ``expand_dependency_closure(seeds, work_dir=work_dir, ...)``, and
    ``expand_dependency_closure(seeds, work_dir_path, ...)``.
    """
    seed_arg: Any
    if work_dir is not None:
        root = Path(str(work_dir)).resolve()
        seed_arg = first if second is None else second
    elif second is None:
        raise TypeError("expand_dependency_closure requires work_dir and seeds")
    else:
        first_is_dir = isinstance(first, (str, Path)) and Path(str(first)).is_dir()
        second_is_dir = isinstance(second, (str, Path)) and Path(str(second)).is_dir()
        if first_is_dir and not second_is_dir:
            root = Path(str(first)).resolve()
            seed_arg = second
        elif second_is_dir and not first_is_dir:
            root = Path(str(second)).resolve()
            seed_arg = first
        else:
            root = Path(str(first)).resolve()
            seed_arg = second
    if not repo_map_db_path(root).exists():
        build_repo_map(root)
    records = load_repo_map_records(root)
    if not records:
        return []
    edge_rows = _load_edges(root)
    seed_list = _resolve_seeds(root, seed_arg, records)
    if not seed_list:
        return []

    forward: dict[str, list[tuple[str, str, float]]] = {}
    for src, dst, kind, weight in edge_rows:
        fwd = _EDGE_FORWARD.get(kind)
        rev = _EDGE_REVERSE.get(kind)
        if fwd is not None:
            forward.setdefault(src, []).append((dst, fwd[0], weight * fwd[1] / 1.0))
        if rev is not None:
            forward.setdefault(dst, []).append((src, rev[0], weight * rev[1] / 1.0))

    # Priority queue: (-score, seq, rel_path, hop) — higher score first.
    heap: list[tuple[float, int, str, int]] = []
    seq = 0
    best_priority: dict[str, tuple[float, int, str, str]] = {}
    # value: (priority, hop, edge_kind, reason)
    seed_symbols: dict[str, str | None] = {}
    for seed in seed_list:
        seed_symbols[seed.rel_path] = seed.symbol
        key = (seed.rel_path, seed.symbol)
        heapq.heappush(heap, (-seed.score, seq, seed.rel_path, 0))
        seq += 1
        prev = best_priority.get(seed.rel_path)
        if prev is None or seed.score > prev[0]:
            best_priority[seed.rel_path] = (seed.score, 0, "seed", "seed")

    expanded: dict[str, tuple[float, int, str, str]] = {}
    while heap:
        neg_score, _seq, rel, hop = heapq.heappop(heap)
        priority = -neg_score
        info = best_priority.get(rel)
        if info is not None and priority < info[0] - 1e-9:
            continue
        if rel not in expanded:
            expanded[rel] = info or (priority, hop, "seed", "seed")
        if hop >= depth:
            continue
        for nxt, edge_kind, weight in forward.get(rel, []):
            if nxt == rel or nxt not in records:
                continue
            if not include_tests and _is_test_file(nxt):
                continue
            if edge_kind in ("test_of",) and not include_tests:
                continue
            next_hop = hop + 1
            decay = 1.0 if hop == 0 else _HOP_DECAY
            next_score = priority * weight * decay
            prev = best_priority.get(nxt)
            if prev is None or next_score > prev[0] + 1e-9:
                reason = edge_kind
                best_priority[nxt] = (next_score, next_hop, edge_kind, reason)
                heapq.heappush(heap, (-next_score, seq, nxt, next_hop))
                seq += 1

    # Build ranked span candidates.
    candidates: list[ClosureSpan] = []
    ordered = sorted(
        expanded.items(),
        key=lambda item: (item[1][0], -item[1][1]),
        reverse=True,
    )
    for rel, (priority, hop, edge_kind, reason) in ordered:
        rec = records.get(rel)
        if rec is None:
            continue
        requested = seed_symbols.get(rel) if hop == 0 else None
        candidates.extend(
            _symbol_spans_for_file(
                rec,
                requested=requested,
                edge_kind=edge_kind,
                hop=hop,
                score=priority,
                reason=reason,
            )
        )

    # Rank candidates by score, stable tie-breaker on hop then path/line.
    candidates.sort(key=lambda s: (-s.score, s.hop, s.rel_path, s.start_line))
    if max_spans is not None:
        candidates = candidates[:max_spans]

    # Read files lazily and trim spans to the token budget.
    text_cache: dict[str, list[str]] = {}
    remaining = max(0, token_budget)
    selected: list[ClosureSpan] = []

    def _lines_for(rel: str) -> list[str]:
        if rel in text_cache:
            return text_cache[rel]
        try:
            raw = (root / rel).read_text(encoding="utf-8", errors="replace")
            lines = raw.splitlines()
        except OSError:
            lines = []
        text_cache[rel] = lines
        return lines

    for span in candidates:
        if remaining <= 0:
            break
        lines = _lines_for(span.rel_path)
        if not lines:
            continue
        start = max(1, span.start_line)
        end = min(len(lines), max(start, span.end_line))
        span_text = "\n".join(lines[start - 1 : end])
        tokens = count_tokens(span_text)
        if tokens <= 0:
            continue
        if tokens <= remaining:
            span.start_line = start
            span.end_line = end
            span.text = span_text
            span.token_cost = tokens
            remaining -= tokens
            selected.append(span)
            continue
        # Tight budget: trim the span lines to fit what remains.
        if remaining < 16:
            continue
        kept_lines: list[str] = []
        used = 0
        for line in lines[start - 1 : end]:
            line_tokens = max(1, count_tokens(line))
            if used + line_tokens > remaining:
                break
            kept_lines.append(line)
            used += line_tokens
        if not kept_lines:
            continue
        trimmed_text = "\n".join(kept_lines)
        trimmed_tokens = count_tokens(trimmed_text)
        if trimmed_tokens <= 0 or trimmed_tokens > remaining:
            continue
        span.start_line = start
        span.end_line = start + len(kept_lines) - 1
        span.text = trimmed_text
        span.token_cost = trimmed_tokens
        remaining -= trimmed_tokens
        selected.append(span)

    return selected


async def aexpand_dependency_closure(
    *args: Any,
    **kwargs: Any,
) -> list[ClosureSpan]:
    """Async wrapper running :func:`expand_dependency_closure` off-loop."""
    return await asyncio.to_thread(expand_dependency_closure, *args, **kwargs)


def render_closure(spans: list[ClosureSpan], *, max_chars: int = 8000) -> str:
    """Render closure spans into a compact text block."""
    parts: list[str] = []
    for span in spans:
        label = span.rel_path + (f"::{span.symbol}" if span.symbol else "")
        header = (
            f"## {label} L{span.start_line}-L{span.end_line} "
            f"(score={span.score:.2f}, hop={span.hop}, {span.edge_kind})"
        )
        parts.append(header + "\n" + span.text)
        if sum(len(p) for p in parts) >= max_chars:
            break
    return "\n\n".join(parts)[:max_chars]
