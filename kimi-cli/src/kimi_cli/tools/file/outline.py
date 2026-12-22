"""Progressive disclosure helpers for the ``read`` tool (Phase 3 §2.3).

* :func:`extract_outline` builds a compact structural outline (classes,
  methods, functions, signatures, ``L12-L48`` line ranges and an imports
  summary) for Python and the other languages supported by the repo-map
  extractors.
* :func:`render_outline` renders that outline with a token budget.
* :func:`resolve_symbol_span` resolves ``ClassName.method_name`` (or a
  top-level class/function) to its line span.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz

from kimi_cli.repo.repo_map import (
    Symbol,
    detect_language,
    extract_file_record,
)
from kimi_cli.utils.tokens import count_tokens

SUPPORTED_CODE_LANGUAGES = frozenset(
    {
        "python",
        "typescript",
        "javascript",
        "c",
        "cpp",
        "go",
        "rust",
        "java",
        "kotlin",
        "ruby",
        "php",
        "csharp",
        "swift",
        "scala",
    }
)

SUPPORTED_CODE_SUFFIXES = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".mts",
        ".cts",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".c",
        ".h",
        ".cc",
        ".cpp",
        ".cxx",
        ".hpp",
        ".hh",
        ".hxx",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".kts",
        ".rb",
        ".php",
        ".cs",
        ".swift",
        ".scala",
    }
)


@dataclass(slots=True)
class Outline:
    path: str
    language: str
    line_count: int
    doc: str = ""
    imports: list[str] = field(default_factory=list)
    symbols: list[Symbol] = field(default_factory=list)
    exports: list[str] = field(default_factory=list)
    supported: bool = True
    parsed: bool = True


def is_code_path(path: str | Path) -> bool:
    return Path(str(path)).suffix.lower() in SUPPORTED_CODE_SUFFIXES


def extract_outline(source: str, path: str = "") -> Outline:
    """Extract a structural outline from *source* (pure CPU; offload async)."""
    language = detect_language(path)
    line_count = source.count("\n") + (0 if source.endswith("\n") or not source else 1)
    if line_count == 0:
        line_count = len(source.splitlines())
    if not is_code_path(path) or language not in SUPPORTED_CODE_LANGUAGES:
        return Outline(
            path=path,
            language=language,
            line_count=line_count,
            supported=False,
            parsed=False,
        )
    parsed = True
    if language == "python":
        try:
            ast.parse(source)
        except SyntaxError:
            parsed = False
    try:
        rec = extract_file_record(source, path)
    except Exception:
        rec = None
    if rec is None:
        return Outline(
            path=path,
            language=language,
            line_count=line_count,
            supported=True,
            parsed=False,
        )
    return Outline(
        path=path,
        language=language,
        line_count=line_count or rec.line_count,
        doc=rec.doc,
        imports=list(rec.imports),
        symbols=list(rec.symbols),
        exports=list(rec.exports),
        supported=True,
        parsed=parsed,
    )


def render_outline(
    outline: Outline,
    *,
    display_path: str | None = None,
    max_tokens: int = 1200,
) -> str:
    """Render *outline* as a compact structural summary (token-bounded)."""
    label = display_path or outline.path
    header = (
        f"Outline of {label} ({outline.language}, {outline.line_count} lines, "
        f"{len(outline.symbols)} symbol(s))"
    )
    lines: list[str] = [header]
    if outline.doc:
        lines.append(f"Doc: {outline.doc[:120]}")
    if outline.imports:
        shown = outline.imports[:8]
        suffix = f" (+{len(outline.imports) - len(shown)})" if len(outline.imports) > len(shown) else ""
        lines.append("Imports: " + ", ".join(str(i) for i in shown)[:200] + suffix)
    if outline.exports:
        lines.append("Exports: " + ", ".join(outline.exports[:12])[:180])
    if outline.symbols:
        lines.append("Symbols:")
        for sym in outline.symbols[:80]:
            indent = "  " * (sym.parent.count(".") + 1 if sym.parent else 0)
            sig = sym.signature or f"{sym.kind} {sym.name}"
            range_text = f"L{sym.line}-L{sym.end_line}"
            decorators = ""
            if sym.decorators:
                decorators = " @" + ", @".join(sym.decorators[:3])
            doc = f"  # {sym.doc[:80]}" if sym.doc else ""
            lines.append(
                f"{indent}{range_text} {sig}{decorators}{doc}"[:220]
            )
    else:
        lines.append("Symbols: (none detected)")
    text = "\n".join(lines)
    while count_tokens(text) > max_tokens and len(lines) > 3:
        # Drop from the end (symbols) while preserving header/doc/imports.
        lines.pop()
        if lines and lines[-1] == "Symbols:":
            lines.append("... (truncated)")
            break
        text = "\n".join(lines)
    text = "\n".join(lines)
    # Hard per-line cap fallback.
    while count_tokens(text) > max_tokens and len(lines) > 1:
        lines.pop()
        text = "\n".join(lines)
    return text


def resolve_symbol_span(outline: Outline, symbol: str) -> Symbol | None:
    """Resolve ``ClassName.method`` / top-level symbol to its :class:`Symbol`."""
    query = symbol.strip()
    if not query:
        return None
    symbols = outline.symbols
    # 1. Exact match on full name / bare name.
    for sym in symbols:
        if sym.full_name == query:
            return sym
    for sym in symbols:
        if sym.name == query and sym.parent is None:
            return sym
    for sym in symbols:
        if sym.name == query:
            return sym
    # 2. Case-insensitive / suffix matching (``Foo.bar`` vs nested ``A.Foo.bar``).
    ql = query.lower()
    for sym in symbols:
        if sym.full_name.lower() == ql:
            return sym
    for sym in symbols:
        full = sym.full_name.lower()
        if full.endswith("." + ql) or full.endswith("::" + ql):
            return sym
    # 3. Dotted query where the last part is the method/function name.
    if "." in query:
        parent_part, _, name = query.rpartition(".")
        pl = parent_part.lower()
        nl = name.lower()
        matches = [
            sym
            for sym in symbols
            if sym.name.lower() == nl
            and sym.parent
            and (sym.parent.lower() == pl or sym.parent.lower().endswith("." + pl))
        ]
        if len(matches) == 1:
            return matches[0]
        if matches:
            return matches[0]
    # 4. Fuzzy fallback (rapidfuzz).
    best: tuple[float, Symbol] | None = None
    for sym in symbols:
        score = max(
            fuzz.ratio(ql, sym.full_name.lower()),
            fuzz.ratio(ql, sym.name.lower()),
        )
        if score >= 85 and (best is None or score > best[0]):
            best = (score, sym)
    return best[1] if best is not None else None


def available_symbol_names(outline: Outline, limit: int = 20) -> list[str]:
    names: list[str] = []
    for sym in outline.symbols:
        name = sym.full_name
        if name not in names:
            names.append(name)
        if len(names) >= limit:
            break
    return names


def fallback_message(path: str, *, reason: str = "") -> str:
    detail = f" ({reason})" if reason else ""
    return (
        f"Outline/symbol mode is unavailable for `{path}`{detail}: it is not a "
        "supported source file or could not be parsed. Read the file normally "
        "without outline/symbol."
    )
