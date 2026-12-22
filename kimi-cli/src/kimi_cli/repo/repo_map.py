"""Compact semantic repository map (Phase 3 §2.2).

Builds a token-budgeted structural map of the workspace and persists it in
``<work_dir>/.kimix_cache/repo_map.sqlite`` (APSW) with incremental refresh
keyed by ``(rel_path, mtime_ns, size)``.

Extraction is zero-dependency and fast (run off-loop via ``asyncio.to_thread``):

* Python — ``ast`` module (module docstring, imports, classes/methods/functions
  with signatures + decorators, ``__all__``);
* TypeScript / JavaScript — regex/tokenizer extractor (exported classes,
  interfaces, types, functions, imports, calls);
* C / C++ / Go / Rust — lightweight declaration + include/use/import extractor.

The DB also stores resolved import / call / test-mapping edges consumed by
``repo.dep_graph`` and module PageRank / reference degree so the most central
files rank first.
"""

from __future__ import annotations

import ast
import asyncio
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import apsw
import msgspec
import orjson
import pendulum
import regex as re
from rapidfuzz import fuzz

from kimi_cli.utils.retrieval_ignore import (
    ignore_reason,
    is_generated_file,
    load_gitignore_rules,
    load_repo_config,
)
from kimi_cli.utils.tokens import count_tokens

SCHEMA_VERSION = 1
_MAX_INDEX_BYTES = 512 * 1024
_DB_REL_PATH = Path(".kimix_cache") / "repo_map.sqlite"

_TS_JS_EXTS = {".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"}
_C_EXTS = {".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"}
_OTHER_CODE_EXTS = {
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".rb": "ruby",
    ".php": "php",
    ".cs": "csharp",
    ".swift": "swift",
    ".scala": "scala",
    ".lua": "lua",
    ".sql": "sql",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
}
_TEXT_EXTS = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".toml": "toml",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".xml": "xml",
    ".html": "html",
    ".css": "css",
    ".scss": "css",
    ".less": "css",
}


class Symbol(msgspec.Struct):
    """One structural symbol (class/method/function/interface/type...)."""

    name: str
    kind: str
    line: int
    end_line: int
    signature: str = ""
    parent: str | None = None
    decorators: list[str] = msgspec.field(default_factory=list)
    doc: str = ""

    @property
    def full_name(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name


class FileRecord(msgspec.Struct):
    """Per-file structural index record (serialized into the SQLite blob)."""

    rel_path: str
    mtime_ns: int = 0
    size: int = 0
    language: str = "text"
    doc: str = ""
    imports: list[str] = msgspec.field(default_factory=list)
    symbols: list[Symbol] = msgspec.field(default_factory=list)
    exports: list[str] = msgspec.field(default_factory=list)
    calls: list[str] = msgspec.field(default_factory=list)
    identifiers: list[str] = msgspec.field(default_factory=list)
    line_count: int = 0
    pagerank: float = 0.0


@dataclass(slots=True)
class RepoMapStats:
    files_indexed: int = 0
    files_parsed: int = 0
    files_removed: int = 0
    files_unchanged: int = 0
    elapsed_ms: float = 0.0
    db_path: str = ""
    language_counts: dict[str, int] | None = None


# ── language detection ──────────────────────────────────────────────────────


def detect_language(rel_path: str) -> str:
    p = Path(rel_path)
    suffix = p.suffix.lower()
    if suffix == ".py":
        return "python"
    if suffix in _TS_JS_EXTS:
        return "typescript" if suffix.startswith((".ts", ".mts", ".cts")) else "javascript"
    if suffix in _C_EXTS:
        return "cpp" if suffix in {".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"} else "c"
    if suffix == ".go":
        return "go"
    if suffix == ".rs":
        return "rust"
    if suffix in _OTHER_CODE_EXTS:
        return _OTHER_CODE_EXTS[suffix]
    if suffix in _TEXT_EXTS:
        return _TEXT_EXTS[suffix]
    name = p.name.lower()
    if name == "dockerfile":
        return "docker"
    if name in ("makefile", "justfile"):
        return "make"
    return "text"


def is_indexable_file(rel_path: str) -> bool:
    suffix = Path(rel_path).suffix.lower()
    return (
        suffix == ".py"
        or suffix in _TS_JS_EXTS
        or suffix in _C_EXTS
        or suffix in {".go", ".rs"}
        or suffix in _OTHER_CODE_EXTS
        or suffix in _TEXT_EXTS
        or Path(rel_path).name.lower() in ("dockerfile", "makefile")
    )


# ── Python extractor ────────────────────────────────────────────────────────


def _safe_unparse(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)  # type: ignore[attr-defined]
    except Exception:
        return ""


def _py_doc_first_line(node: ast.AST) -> str:
    try:
        doc = ast.get_docstring(node)  # type: ignore[arg-type]
    except Exception:
        doc = None
    if not doc:
        return ""
    for line in doc.strip().splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:120]
    return ""


def _format_py_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = node.args
    posonly = list(getattr(args, "posonlyargs", []))
    normal = list(args.args)
    full_args = posonly + normal
    defaults = list(args.defaults)
    default_start = len(full_args) - len(defaults)
    parts: list[str] = []

    def _fmt(arg: ast.arg, default: ast.expr | None = None) -> str:
        piece = arg.arg
        if arg.annotation is not None:
            piece += f": {_safe_unparse(arg.annotation)}"
        if default is not None:
            piece += f"={_safe_unparse(default)}"
        return piece

    for idx, arg in enumerate(full_args):
        if posonly and idx == len(posonly):
            parts.append("/")
        default = defaults[idx - default_start] if idx >= default_start else None
        parts.append(_fmt(arg, default))
    if args.vararg is not None:
        piece = f"*{args.vararg.arg}"
        if args.vararg.annotation is not None:
            piece += f": {_safe_unparse(args.vararg.annotation)}"
        parts.append(piece)
    elif args.kwonlyargs:
        parts.append("*")
    for idx, arg in enumerate(args.kwonlyargs):
        default = args.kw_defaults[idx] if idx < len(args.kw_defaults) else None
        parts.append(_fmt(arg, default))
    if args.kwarg is not None:
        piece = f"**{args.kwarg.arg}"
        if args.kwarg.annotation is not None:
            piece += f": {_safe_unparse(args.kwarg.annotation)}"
        parts.append(piece)
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    sig = f"{prefix} {node.name}({', '.join(parts)})"
    if node.returns is not None:
        sig += f" -> {_safe_unparse(node.returns)}"
    return re.sub(r"\s+", " ", sig).strip()[:220]


def _decorator_names(node: ast.AST) -> list[str]:
    decorators: list[str] = []
    for dec in getattr(node, "decorator_list", []) or []:
        text = _safe_unparse(dec).strip()
        if text:
            decorators.append(text[:80])
        if len(decorators) >= 4:
            break
    return decorators


def _extract_python(source: str, rel_path: str, mtime_ns: int, size: int) -> FileRecord:
    rec = FileRecord(
        rel_path=rel_path,
        mtime_ns=mtime_ns,
        size=size,
        language="python",
        line_count=source.count("\n") + 1,
    )
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return rec
    rec.doc = _py_doc_first_line(tree)
    imports: list[str] = []
    exported: list[str] = []
    calls: list[str] = []
    identifiers: list[str] = []

    def _add_import(module: str) -> None:
        module = module.strip()
        if module and module not in imports:
            imports.append(module)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _add_import(alias.name)
                identifiers.append(alias.name.split(".")[-1])
                if alias.asname:
                    identifiers.append(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            prefix = "." * node.level
            _add_import(prefix + module if module else prefix)
            for alias in node.names:
                if alias.name != "*":
                    identifiers.append(alias.name)
                    if alias.asname:
                        identifiers.append(alias.asname)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                calls.append(func.id)
            elif isinstance(func, ast.Attribute):
                calls.append(func.attr)
        elif isinstance(node, ast.Name):
            identifiers.append(node.id)
        elif isinstance(node, ast.Attribute):
            identifiers.append(node.attr)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    value = node.value
                    if isinstance(value, (ast.List, ast.Tuple)):
                        for elt in value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                exported.append(elt.value)

    def _add_function(node: ast.FunctionDef | ast.AsyncFunctionDef, parent: str | None) -> None:
        sig = _format_py_signature(node)
        end_line = getattr(node, "end_lineno", None) or node.lineno
        rec.symbols.append(
            Symbol(
                name=node.name,
                kind="method" if parent else "function",
                line=node.lineno,
                end_line=int(end_line),
                signature=sig,
                parent=parent,
                decorators=_decorator_names(node),
                doc=_py_doc_first_line(node),
            )
        )
        # Nested functions inside functions are skipped; nested classes are
        # rarely useful in a compact map.

    def _walk_class(node: ast.ClassDef, parent: str | None) -> None:
        full = f"{parent}.{node.name}" if parent else node.name
        bases = ", ".join(_safe_unparse(b) for b in node.bases if b is not None)
        sig = f"class {node.name}" + (f"({bases[:100]})" if bases else "")
        end_line = getattr(node, "end_lineno", None) or node.lineno
        rec.symbols.append(
            Symbol(
                name=node.name,
                kind="class",
                line=node.lineno,
                end_line=int(end_line),
                signature=sig[:200],
                parent=parent,
                decorators=_decorator_names(node),
                doc=_py_doc_first_line(node),
            )
        )
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _add_function(child, full)
            elif isinstance(child, ast.ClassDef):
                _walk_class(child, full)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _add_function(node, None)
        elif isinstance(node, ast.ClassDef):
            _walk_class(node, None)

    rec.imports = imports[:80]
    rec.exports = exported[:80]
    rec.calls = list(dict.fromkeys(calls))[:120]
    rec.identifiers = list(dict.fromkeys(identifiers))[:400]
    return rec


# ── TypeScript / JavaScript extractor ───────────────────────────────────────

_TS_IMPORT_FROM_RE = re.compile(
    r"""(?:import|export)\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?['"]([^'"]+)['"]""",
    re.MULTILINE,
)
_TS_REQUIRE_RE = re.compile(r"""require\(\s*['"]([^'"]+)['"]\s*\)""")
_TS_DECL_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?"
    r"(?P<kind>class|interface|type|enum|namespace)\s+(?P<name>[A-Za-z_$][\w$]*)",
    re.MULTILINE,
)
_TS_FUNC_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:async\s+)?function\s+"
    r"(?P<name>[A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\(",
    re.MULTILINE,
)
_TS_ARROW_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+(?P<name>[A-Za-z_$][\w$]*)"
    r"(?:\s*:[^=]+)?\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>",
    re.MULTILINE,
)
_TS_CONST_FN_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+(?P<name>[A-Za-z_$][\w$]*)"
    r"\s*=\s*(?:async\s*)?function\b",
    re.MULTILINE,
)
_TS_CALL_RE = re.compile(r"\b([A-Za-z_$][\w$]*)\s*\(")
_JS_KEYWORDS = frozenset(
    {
        "if", "for", "while", "switch", "catch", "function", "return", "typeof",
        "new", "await", "super", "import", "require", "constructor", "else",
        "case", "do", "with", "try", "throw", "class", "extends",
    }
)


def _brace_end_line(lines: list[str], start_idx: int) -> int:
    """Return 1-based end line of a brace block starting near *start_idx*."""
    depth = 0
    found_open = False
    max_scan = min(len(lines), start_idx + 400)
    for idx in range(start_idx, max_scan):
        line = lines[idx]
        # Rough string/comment stripping so braces inside strings/comments do
        # not skew the count.
        cleaned = re.sub(r"//.*$", "", line)
        cleaned = re.sub(r"/\*.*?\*/", "", cleaned)
        cleaned = re.sub(r"""(['"])(?:\\.|(?!\1).)*\1""", "", cleaned)
        for ch in cleaned:
            if ch == "{":
                depth += 1
                found_open = True
            elif ch == "}":
                depth -= 1
                if found_open and depth <= 0:
                    return idx + 1
        if not found_open and idx - start_idx > 6 and ";" in cleaned:
            return idx + 1
    if not found_open:
        return start_idx + 1
    return max_scan


def _extract_ts_js(source: str, rel_path: str, mtime_ns: int, size: int, language: str) -> FileRecord:
    rec = FileRecord(
        rel_path=rel_path,
        mtime_ns=mtime_ns,
        size=size,
        language=language,
        line_count=source.count("\n") + 1,
    )
    lines = source.splitlines()
    imports: list[str] = []
    for m in _TS_IMPORT_FROM_RE.finditer(source):
        target = m.group(1)
        if target and target not in imports:
            imports.append(target)
    for m in _TS_REQUIRE_RE.finditer(source):
        target = m.group(1)
        if target not in imports:
            imports.append(target)
    rec.imports = imports[:80]

    seen: set[tuple[str, int]] = set()
    exports: list[str] = []

    def _line_of(pos: int) -> int:
        return source.count("\n", 0, pos) + 1

    def _is_exported(pos: int) -> bool:
        line_start = source.rfind("\n", 0, pos) + 1
        prefix = source[line_start:pos]
        return bool(re.search(r"\bexport\b", prefix))

    for m in _TS_DECL_RE.finditer(source):
        name = m.group("name")
        kind = m.group("kind")
        lineno = _line_of(m.start("name"))
        key = (name, lineno)
        if key in seen:
            continue
        seen.add(key)
        end_line = _brace_end_line(lines, lineno - 1)
        sig = lines[lineno - 1].strip()[:200]
        rec.symbols.append(
            Symbol(
                name=name,
                kind=kind,
                line=lineno,
                end_line=end_line,
                signature=sig,
            )
        )
        if _is_exported(m.start()):
            exports.append(name)

    for regex in (_TS_FUNC_RE, _TS_ARROW_RE, _TS_CONST_FN_RE):
        for m in regex.finditer(source):
            name = m.group("name")
            lineno = _line_of(m.start("name"))
            key = (name, lineno)
            if key in seen:
                continue
            seen.add(key)
            end_line = _brace_end_line(lines, lineno - 1)
            sig = lines[lineno - 1].strip()[:200]
            rec.symbols.append(
                Symbol(
                    name=name,
                    kind="function",
                    line=lineno,
                    end_line=end_line,
                    signature=sig,
                )
            )
            if _is_exported(m.start()):
                exports.append(name)

    export_block_re = re.compile(r"^\s*export\s*\{([^}]*)\}", re.MULTILINE)
    for m in export_block_re.finditer(source):
        for piece in m.group(1).split(","):
            name = piece.strip().split(" as ")[0].strip()
            if name and re.match(r"^[A-Za-z_$][\w$]*$", name):
                exports.append(name)

    calls = [
        m.group(1)
        for m in _TS_CALL_RE.finditer(source)
        if m.group(1) not in _JS_KEYWORDS
    ]
    words = re.findall(r"[A-Za-z_$][\w$]{2,}", source)
    rec.exports = list(dict.fromkeys(exports))[:80]
    rec.calls = list(dict.fromkeys(calls))[:120]
    rec.identifiers = list(dict.fromkeys(words))[:400]
    rec.doc = _leading_comment_doc(lines)
    return rec


def _leading_comment_doc(lines: list[str]) -> str:
    for line in lines[:20]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("//", "#", "/*", "*", "*/")):
            cleaned = stripped.lstrip("/*# ").strip()
            if cleaned:
                return cleaned[:120]
            continue
        break
    return ""


# ── C / C++ / Go / Rust extractors ──────────────────────────────────────────

_C_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
_C_DECL_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?(?:class|struct|enum(?:\s+class)?)\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*(?::[^{;]*)?\{?",
    re.MULTILINE,
)
_C_FUNC_RE = re.compile(
    r"^[A-Za-z_][\w:<>,*&\s]*?\b(?P<name>[A-Za-z_]\w*)\s*\([^;{}]*\)\s*"
    r"(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?\{",
    re.MULTILINE,
)
_C_KEYWORDS = frozenset({"if", "for", "while", "switch", "catch", "return", "sizeof", "else"})

_GO_FUNC_RE = re.compile(
    r"^\s*func\s+(?:\((?P<recv>[^)]*)\)\s*)?(?P<name>[A-Za-z_]\w*)\s*\(",
    re.MULTILINE,
)
_GO_TYPE_RE = re.compile(
    r"^\s*type\s+(?P<name>[A-Za-z_]\w*)\s+(?P<kind>struct|interface)\b",
    re.MULTILINE,
)
_GO_IMPORT_LINE_RE = re.compile(r'^\s*import\s+(?:[\w.]+\s+)?"([^"]+)"', re.MULTILINE)
_GO_IMPORT_BLOCK_RE = re.compile(r"^\s*import\s*\((.*?)\)", re.MULTILINE | re.DOTALL)

_RUST_USE_RE = re.compile(r"^\s*(?:pub\s+)?use\s+([^;]+);", re.MULTILINE)
_RUST_FN_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?fn\s+"
    r"(?P<name>[A-Za-z_]\w*)",
    re.MULTILINE,
)
_RUST_DECL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?P<kind>struct|enum|trait)\s+(?P<name>[A-Za-z_]\w*)",
    re.MULTILINE,
)
_RUST_IMPL_RE = re.compile(
    r"^\s*(?:unsafe\s+)?impl(?:<[^>]*>)?\s+(?:[A-Za-z_]\w*(?:<[^>]*>)?\s+for\s+)?"
    r"(?P<name>[A-Za-z_]\w*)",
    re.MULTILINE,
)


def _line_of(source: str, pos: int) -> int:
    return source.count("\n", 0, pos) + 1


def _extract_c_family(source: str, rel_path: str, mtime_ns: int, size: int, language: str) -> FileRecord:
    rec = FileRecord(
        rel_path=rel_path,
        mtime_ns=mtime_ns,
        size=size,
        language=language,
        line_count=source.count("\n") + 1,
    )
    lines = source.splitlines()
    rec.imports = list(dict.fromkeys(m.group(1) for m in _C_INCLUDE_RE.finditer(source)))[:80]
    rec.doc = _leading_comment_doc(lines)
    seen: set[tuple[str, int]] = set()
    for m in _C_DECL_RE.finditer(source):
        name = m.group("name")
        lineno = _line_of(source, m.start("name"))
        if (name, lineno) in seen:
            continue
        seen.add((name, lineno))
        rec.symbols.append(
            Symbol(
                name=name,
                kind="class" if "class" in m.group(0) else "struct",
                line=lineno,
                end_line=_brace_end_line(lines, lineno - 1),
                signature=lines[lineno - 1].strip()[:200],
            )
        )
    for m in _C_FUNC_RE.finditer(source):
        name = m.group("name")
        if name in _C_KEYWORDS:
            continue
        lineno = _line_of(source, m.start("name"))
        if (name, lineno) in seen:
            continue
        seen.add((name, lineno))
        rec.symbols.append(
            Symbol(
                name=name,
                kind="function",
                line=lineno,
                end_line=_brace_end_line(lines, lineno - 1),
                signature=lines[lineno - 1].strip()[:200],
            )
        )
    words = re.findall(r"[A-Za-z_]\w{2,}", source)
    rec.calls = list(dict.fromkeys(words))[:80]
    rec.identifiers = list(dict.fromkeys(words))[:400]
    return rec


def _extract_go(source: str, rel_path: str, mtime_ns: int, size: int) -> FileRecord:
    rec = FileRecord(
        rel_path=rel_path,
        mtime_ns=mtime_ns,
        size=size,
        language="go",
        line_count=source.count("\n") + 1,
    )
    lines = source.splitlines()
    rec.doc = _leading_comment_doc(lines)
    imports: list[str] = []
    for m in _GO_IMPORT_LINE_RE.finditer(source):
        imports.append(m.group(1))
    for block in _GO_IMPORT_BLOCK_RE.finditer(source):
        for quoted in re.findall(r'"([^"]+)"', block.group(1)):
            imports.append(quoted)
    rec.imports = list(dict.fromkeys(imports))[:80]
    seen: set[tuple[str, int]] = set()
    for m in _GO_FUNC_RE.finditer(source):
        name = m.group("name")
        lineno = _line_of(source, m.start("name"))
        if (name, lineno) in seen:
            continue
        seen.add((name, lineno))
        recv = (m.group("recv") or "").strip()
        parent = None
        if recv:
            parts = recv.split()
            if parts:
                parent = parts[-1].lstrip("*")
        rec.symbols.append(
            Symbol(
                name=name,
                kind="method" if parent else "function",
                line=lineno,
                end_line=_brace_end_line(lines, lineno - 1),
                signature=lines[lineno - 1].strip()[:200],
                parent=parent,
            )
        )
    for m in _GO_TYPE_RE.finditer(source):
        name = m.group("name")
        lineno = _line_of(source, m.start("name"))
        if (name, lineno) in seen:
            continue
        seen.add((name, lineno))
        rec.symbols.append(
            Symbol(
                name=name,
                kind=m.group("kind"),
                line=lineno,
                end_line=_brace_end_line(lines, lineno - 1),
                signature=lines[lineno - 1].strip()[:200],
            )
        )
    words = re.findall(r"[A-Za-z_]\w{2,}", source)
    rec.calls = list(dict.fromkeys(words))[:80]
    rec.identifiers = list(dict.fromkeys(words))[:400]
    return rec


def _extract_rust(source: str, rel_path: str, mtime_ns: int, size: int) -> FileRecord:
    rec = FileRecord(
        rel_path=rel_path,
        mtime_ns=mtime_ns,
        size=size,
        language="rust",
        line_count=source.count("\n") + 1,
    )
    lines = source.splitlines()
    rec.doc = _leading_comment_doc(lines)
    rec.imports = list(dict.fromkeys(m.group(1).strip() for m in _RUST_USE_RE.finditer(source)))[:80]
    seen: set[tuple[str, int]] = set()
    for m in _RUST_FN_RE.finditer(source):
        name = m.group("name")
        lineno = _line_of(source, m.start("name"))
        if (name, lineno) in seen:
            continue
        seen.add((name, lineno))
        rec.symbols.append(
            Symbol(
                name=name,
                kind="function",
                line=lineno,
                end_line=_brace_end_line(lines, lineno - 1),
                signature=lines[lineno - 1].strip()[:200],
            )
        )
    for m in _RUST_DECL_RE.finditer(source):
        name = m.group("name")
        lineno = _line_of(source, m.start("name"))
        if (name, lineno) in seen:
            continue
        seen.add((name, lineno))
        rec.symbols.append(
            Symbol(
                name=name,
                kind=m.group("kind"),
                line=lineno,
                end_line=_brace_end_line(lines, lineno - 1),
                signature=lines[lineno - 1].strip()[:200],
            )
        )
    for m in _RUST_IMPL_RE.finditer(source):
        name = m.group("name")
        lineno = _line_of(source, m.start("name"))
        if (name, lineno) in seen:
            continue
        seen.add((name, lineno))
        rec.symbols.append(
            Symbol(
                name=name,
                kind="impl",
                line=lineno,
                end_line=_brace_end_line(lines, lineno - 1),
                signature=lines[lineno - 1].strip()[:200],
            )
        )
    words = re.findall(r"[A-Za-z_]\w{2,}", source)
    rec.calls = list(dict.fromkeys(words))[:80]
    rec.identifiers = list(dict.fromkeys(words))[:400]
    return rec


def _extract_generic(source: str, rel_path: str, mtime_ns: int, size: int, language: str) -> FileRecord:
    rec = FileRecord(
        rel_path=rel_path,
        mtime_ns=mtime_ns,
        size=size,
        language=language,
        line_count=source.count("\n") + 1,
    )
    lines = source.splitlines()
    rec.doc = _leading_comment_doc(lines)
    if language == "json":
        try:
            data = orjson.loads(source)
            if isinstance(data, dict):
                rec.identifiers = [str(k) for k in list(data)[:80]]
        except Exception:
            pass
    elif language == "markdown":
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#"):
                rec.doc = stripped.lstrip("# ").strip()[:120]
                break
    return rec


def extract_file_record(source: str, rel_path: str, *, mtime_ns: int = 0, size: int = 0) -> FileRecord:
    """Extract a :class:`FileRecord` from *source* according to language."""
    language = detect_language(rel_path)
    actual_size = size or len(source.encode("utf-8", errors="ignore"))
    if language == "python":
        return _extract_python(source, rel_path, mtime_ns, actual_size)
    if language in ("typescript", "javascript"):
        return _extract_ts_js(source, rel_path, mtime_ns, actual_size, language)
    if language in ("c", "cpp"):
        return _extract_c_family(source, rel_path, mtime_ns, actual_size, language)
    if language == "go":
        return _extract_go(source, rel_path, mtime_ns, actual_size)
    if language == "rust":
        return _extract_rust(source, rel_path, mtime_ns, actual_size)
    return _extract_generic(source, rel_path, mtime_ns, actual_size, language)


# ── SQLite persistence (APSW) ───────────────────────────────────────────────

_DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    rel_path TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    language TEXT NOT NULL,
    pagerank REAL NOT NULL DEFAULT 0.0,
    record TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS edges (
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    kind TEXT NOT NULL,
    weight REAL NOT NULL,
    PRIMARY KEY (src, dst, kind)
);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
"""


def repo_map_db_path(work_dir: str | Path) -> Path:
    return Path(str(work_dir)) / _DB_REL_PATH


def _open_db(db_path: Path) -> tuple[apsw.Connection, apsw.Cursor]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = apsw.Connection(str(db_path))
    cur = conn.cursor()
    cur.execute("PRAGMA busy_timeout=3000")
    return conn, cur


def _init_schema(cur: apsw.Cursor) -> None:
    try:
        rows = list(cur.execute("SELECT value FROM meta WHERE key='schema_version'"))
        if rows and rows[0][0] == str(SCHEMA_VERSION):
            return
    except Exception:
        pass
    for stmt in _DDL.split(";"):
        stmt = stmt.strip()
        if stmt:
            cur.execute(stmt)
    row = list(cur.execute("SELECT value FROM meta WHERE key='schema_version'"))
    if row and row[0][0] != str(SCHEMA_VERSION):
        cur.execute("DELETE FROM files")
        cur.execute("DELETE FROM edges")
        cur.execute("DELETE FROM meta")
    cur.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
        (str(SCHEMA_VERSION),),
    )


def _decode_record(blob: Any) -> FileRecord | None:
    try:
        if isinstance(blob, memoryview):
            blob = blob.tobytes()
        if isinstance(blob, bytes):
            return msgspec.json.decode(blob, type=FileRecord)
        if isinstance(blob, str):
            return msgspec.json.decode(blob.encode("utf-8"), type=FileRecord)
    except Exception:
        return None
    return None


def _encode_record(rec: FileRecord) -> str:
    return msgspec.json.encode(rec).decode("utf-8")


def _load_records_from_cur(cur: apsw.Cursor) -> dict[str, FileRecord]:
    records: dict[str, FileRecord] = {}
    for rel_path, blob in cur.execute("SELECT rel_path, record FROM files"):
        rec = _decode_record(blob)
        if rec is not None:
            records[str(rel_path)] = rec
    return records


def load_repo_map_records(work_dir: str | Path) -> dict[str, FileRecord]:
    """Read all records from the repo-map DB (empty when missing)."""
    db_path = repo_map_db_path(work_dir)
    if not db_path.exists():
        return {}
    try:
        conn, cur = _open_db(db_path)
        try:
            return _load_records_from_cur(cur)
        finally:
            conn.close()
    except Exception:
        return {}


# ── workspace scan ──────────────────────────────────────────────────────────


def _scan_workspace(work_dir: Path, max_files: int = 20000) -> list[tuple[str, Path, os.stat_result]]:
    root = work_dir.resolve()
    config = load_repo_config(root)
    rules = load_gitignore_rules(root)
    found: list[tuple[str, Path, os.stat_result]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            full = current / d
            try:
                reason = ignore_reason(
                    full,
                    root=root,
                    is_dir=True,
                    gitignore_rules=rules,
                    config=config,
                )
            except Exception:
                reason = None
            if reason is None:
                kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for filename in sorted(filenames):
            full = current / filename
            try:
                rel = full.relative_to(root).as_posix()
            except ValueError:
                continue
            if not is_indexable_file(rel):
                continue
            try:
                st = full.stat()
            except OSError:
                continue
            if st.st_size > _MAX_INDEX_BYTES:
                continue
            if ignore_reason(full, root=root, is_dir=False, gitignore_rules=rules, config=config):
                continue
            found.append((rel, full, st))
            if len(found) >= max_files:
                return found
    return found


def _parse_file(rel_path: str, full_path: Path, st: os.stat_result) -> FileRecord | None:
    try:
        raw = full_path.read_bytes()
    except OSError:
        return None
    if b"\x00" in raw[:1024]:
        return None
    source = raw.decode("utf-8", errors="replace")
    if is_generated_file(rel_path, content=source):
        # Header-detected generated code (@generated / code generated by …)
        # must not pollute the repo map / token budgets.
        return None
    try:
        return extract_file_record(
            source, rel_path, mtime_ns=st.st_mtime_ns, size=st.st_size
        )
    except Exception:
        return FileRecord(
            rel_path=rel_path,
            mtime_ns=st.st_mtime_ns,
            size=st.st_size,
            language=detect_language(rel_path),
            line_count=source.count("\n") + 1,
        )


# ── import/call/test resolution + PageRank ──────────────────────────────────


def _file_keys(rec: FileRecord) -> list[str]:
    suffix = Path(rec.rel_path).suffix.lower()
    parts = list(Path(rec.rel_path).with_suffix("").parts)
    keys: list[str] = []
    if suffix == ".py":
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        for i in range(len(parts)):
            keys.append(".".join(parts[i:]))
        return keys
    if suffix in _TS_JS_EXTS:
        if parts and parts[-1] == "index":
            parts = parts[:-1]
        for i in range(len(parts)):
            keys.append("/".join(parts[i:]))
        return keys
    for i in range(len(parts)):
        keys.append("/".join(parts[i:]))
    return keys


def _resolve_import(
    importer: FileRecord,
    target: str,
    module_map: dict[str, str],
    basename_map: dict[str, str],
) -> str | None:
    target = target.strip().strip('"').strip("'")
    if not target:
        return None
    suffix = Path(importer.rel_path).suffix.lower()
    if suffix in _TS_JS_EXTS and target.startswith("."):
        base = Path(importer.rel_path).parent
        joined = (base / target).as_posix()
        # normalize ../ segments
        norm_parts: list[str] = []
        for part in joined.split("/"):
            if part == "..":
                if norm_parts:
                    norm_parts.pop()
            elif part and part != ".":
                norm_parts.append(part)
        joined = "/".join(norm_parts)
        for ext in ("", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".json"):
            candidate = joined + ext
            if candidate in module_map:
                return module_map[candidate]
            if (joined + "/index" + ext) in module_map:
                return module_map[joined + "/index" + ext]
        return None
    if suffix == ".py":
        key = target.lstrip(".")
        if key in module_map:
            return module_map[key]
        # ``from pkg import mod`` -> pkg.mod
        return None
    if suffix == ".rs":
        key = target.replace("::", "/")
        if key.startswith("crate/"):
            key = key[len("crate/"):]
        for candidate in (key, key + "/mod"):
            if candidate in module_map:
                return module_map[candidate]
            for map_key, rel in module_map.items():
                if map_key.endswith(candidate):
                    return rel
        return None
    if suffix in (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"):
        base = Path(importer.rel_path).parent
        rel = (base / target).as_posix()
        norm_parts: list[str] = []
        for part in rel.split("/"):
            if part == "..":
                if norm_parts:
                    norm_parts.pop()
            elif part and part != ".":
                norm_parts.append(part)
        rel = "/".join(norm_parts)
        if rel in module_map:
            return module_map[rel]
        return basename_map.get(Path(target).name)
    if suffix == ".go":
        # package import path: match any indexed dir suffix
        for map_key, rel in module_map.items():
            if target.endswith(map_key) or map_key.endswith(target):
                return rel
        return None
    if suffix == ".py":
        pass
    key = target.lstrip(".")
    if key in module_map:
        return module_map[key]
    return None


def _is_test_file(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    p = Path(norm)
    name = p.name
    parts = {part.lower() for part in p.parts[:-1]}
    if "tests" in parts or "test" in parts or "__tests__" in parts:
        return True
    lowered = name.lower()
    return (
        lowered.startswith("test_")
        or lowered.endswith("_test.py")
        or lowered.endswith(".test.ts")
        or lowered.endswith(".test.tsx")
        or lowered.endswith(".test.js")
        or lowered.endswith(".spec.ts")
        or lowered.endswith(".spec.js")
        or lowered.endswith("_test.go")
    )


def _test_target_stems(rel_path: str) -> list[str]:
    name = Path(rel_path).name
    stem = Path(name).stem
    lowered = stem.lower()
    candidates: list[str] = []
    if lowered.startswith("test_"):
        candidates.append(lowered[5:])
    if lowered.endswith("_test"):
        candidates.append(lowered[:-5])
    for suffix in (".test", ".spec", "_test"):
        if lowered.endswith(suffix):
            candidates.append(lowered[: -len(suffix)])
    candidates.append(lowered)
    # tokenize hyphen/underscore variants
    for c in list(candidates):
        tokens = [t for t in re.split(r"[_\-.]+", c) if t]
        if len(tokens) > 1:
            candidates.append(tokens[0])
            candidates.append("_".join(tokens))
    return list(dict.fromkeys(c for c in candidates if c))


def _build_edges_and_ranks(
    cur: apsw.Cursor, records: dict[str, FileRecord]
) -> tuple[list[tuple[str, str, str, float]], dict[str, float], list[dict[str, str]]]:
    # Module path lookup: full rel_path w/o suffix and suffixes.
    module_map: dict[str, str] = {}
    basename_map: dict[str, str] = {}
    for rel, rec in records.items():
        for key in _file_keys(rec):
            module_map.setdefault(key, rel)
        if rec.language == "python":
            # also expose dotted full path
            parts = list(Path(rel).with_suffix("").parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            module_map.setdefault(".".join(parts), rel)
        basename_map.setdefault(Path(rel).name, rel)

    edges: dict[tuple[str, str, str], float] = {}
    tests_for: dict[str, list[str]] = {}

    def add_edge(src: str, dst: str, kind: str, weight: float) -> None:
        if src == dst or src not in records or dst not in records:
            return
        key = (src, dst, kind)
        if weight > edges.get(key, 0.0):
            edges[key] = weight

    # Import edges.
    for rel, rec in records.items():
        for target in rec.imports:
            resolved = _resolve_import(rec, target, module_map, basename_map)
            if resolved:
                add_edge(rel, resolved, "import", 1.0)
                if rec.language == "python" and target.startswith("."):
                    # ``from . import x`` style handled by module_map lookup
                    pass

    # Symbol reference / call edges.
    symbol_owners: dict[str, list[str]] = {}
    for rel, rec in records.items():
        for sym in rec.symbols:
            if sym.kind in ("class", "function", "struct", "interface", "trait", "enum") and len(sym.name) >= 4:
                symbol_owners.setdefault(sym.name, []).append(rel)
    for rel, rec in records.items():
        referenced = set(rec.calls) | set(rec.identifiers)
        added = 0
        for sym_name in referenced:
            owners = symbol_owners.get(sym_name)
            if not owners:
                continue
            kind = "call" if sym_name in rec.calls else "reference"
            weight = 0.8 if kind == "call" else 0.35
            for owner in owners:
                if owner == rel:
                    continue
                add_edge(rel, owner, kind, weight)
                added += 1
                if added >= 40:
                    break
            if added >= 40:
                break

    # Test mapping: edge source -> test (so closure from a source surfaces tests).
    source_by_stem: dict[str, str] = {}
    for rel in records:
        if _is_test_file(rel):
            continue
        stem = Path(rel).stem.lower()
        source_by_stem.setdefault(stem, rel)
    test_map: list[dict[str, str]] = []
    for rel in records:
        if not _is_test_file(rel):
            continue
        targets: list[str] = []
        for candidate in _test_target_stems(rel):
            target = source_by_stem.get(candidate)
            if target and target not in targets:
                targets.append(target)
        for target in targets[:4]:
            add_edge(target, rel, "tests_for", 0.5)
            test_map.append({"test": rel, "source": target})

    # PageRank over files (imports + references as directed edges).
    node_count = len(records)
    ranks: dict[str, float] = {rel: 1.0 / max(node_count, 1) for rel in records}
    if node_count > 0:
        outgoing: dict[str, list[tuple[str, float]]] = {rel: [] for rel in records}
        for (src, dst, kind), weight in edges.items():
            if kind == "import":
                outgoing.setdefault(src, []).append((dst, 1.0))
            elif kind == "call":
                outgoing.setdefault(src, []).append((dst, 0.5))
        for _ in range(15):
            new_ranks = {rel: (1.0 - 0.85) / node_count for rel in records}
            dangling = 0.0
            for src, targets in outgoing.items():
                total = sum(w for _, w in targets)
                if total <= 0:
                    dangling += ranks.get(src, 0.0)
                    continue
                for dst, w in targets:
                    new_ranks[dst] = new_ranks.get(dst, 0.0) + 0.85 * ranks.get(src, 0.0) * (w / total)
            dangling_share = 0.85 * dangling / node_count
            for rel in new_ranks:
                new_ranks[rel] += dangling_share
            ranks = new_ranks

    edge_rows = [(src, dst, kind, weight) for (src, dst, kind), weight in edges.items()]
    for rel, rec in records.items():
        rec.pagerank = float(ranks.get(rel, 0.0))
    return edge_rows, ranks, test_map


def _detect_entry_points(work_dir: Path, records: dict[str, FileRecord]) -> list[str]:
    entries: list[str] = []
    root = work_dir.resolve()
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            import tomllib

            data = tomllib.loads(pyproject.read_text(encoding="utf-8", errors="replace"))
            scripts = None
            project = data.get("project")
            if isinstance(project, dict):
                scripts = project.get("scripts")
            if not scripts:
                tool = data.get("tool")
                if isinstance(tool, dict):
                    poetry = tool.get("poetry")
                    if isinstance(poetry, dict):
                        scripts = poetry.get("scripts")
            if isinstance(scripts, dict):
                for name, target in list(scripts.items())[:10]:
                    entries.append(f"pyproject script {name}: {target}")
        except Exception:
            pass
    package_json = root / "package.json"
    if package_json.is_file():
        try:
            data = orjson.loads(package_json.read_bytes())
            if isinstance(data, dict):
                bins = data.get("bin")
                if isinstance(bins, str):
                    entries.append(f"npm bin: {bins}")
                elif isinstance(bins, dict):
                    for name, path in list(bins.items())[:8]:
                        entries.append(f"npm bin {name}: {path}")
                scripts = data.get("scripts")
                if isinstance(scripts, dict):
                    for name in ("start", "dev", "build", "test", "serve"):
                        if isinstance(scripts.get(name), str):
                            entries.append(f"npm script {name}: {scripts[name]}"[:100])
        except Exception:
            pass
    for rel in sorted(records):
        base = Path(rel).name.lower()
        if base == "__main__.py" or rel.endswith(("main.cpp", "main.go", "src/main.rs", "main.rs")):
            entries.append(rel)
        elif base in ("main.py", "cli.py") and len(entries) < 20:
            entries.append(rel)
    seen: set[str] = set()
    out: list[str] = []
    for entry in entries:
        if entry not in seen:
            seen.add(entry)
            out.append(entry)
    return out[:15]


def _write_meta(cur: apsw.Cursor, key: str, value: Any) -> None:
    cur.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
        (key, orjson.dumps(value).decode("utf-8")),
    )


def _read_meta(cur: apsw.Cursor, key: str, default: Any = None) -> Any:
    rows = list(cur.execute("SELECT value FROM meta WHERE key=?", (key,)))
    if not rows:
        return default
    try:
        return orjson.loads(rows[0][0])
    except Exception:
        return default


def _write_edges_and_meta(
    cur: apsw.Cursor,
    work_dir: Path,
    records: dict[str, FileRecord],
    edge_rows: list[tuple[str, str, str, float]],
    test_map: list[dict[str, str]],
) -> None:
    # Single transaction: one fsync instead of one per statement (keeps the
    # post-write single-file refresh in the low-millisecond range on Windows).
    cur.execute("BEGIN")
    try:
        cur.execute("DELETE FROM edges")
        cur.executemany(
            "INSERT OR REPLACE INTO edges(src, dst, kind, weight) VALUES(?, ?, ?, ?)",
            edge_rows,
        )
        for rel, rec in records.items():
            cur.execute(
                "UPDATE files SET pagerank=?, record=? WHERE rel_path=?",
                (rec.pagerank, _encode_record(rec), rel),
            )
        entries = _detect_entry_points(work_dir, records)
        _write_meta(cur, "entry_points", entries)
        _write_meta(cur, "test_map", test_map)
        cur.execute("COMMIT")
    except Exception:
        try:
            cur.execute("ROLLBACK")
        except Exception:
            pass
        raise


# ── public build / refresh API ──────────────────────────────────────────────


def build_repo_map(
    work_dir: str | Path,
    *,
    force: bool = False,
    max_files: int = 20000,
) -> RepoMapStats:
    """Incrementally build/refresh the repository map (sync; offload in async)."""
    started = time.perf_counter()
    root = Path(str(work_dir)).resolve()
    db_path = repo_map_db_path(root)
    stats = RepoMapStats(db_path=str(db_path))
    if force and db_path.exists():
        try:
            db_path.unlink()
        except OSError:
            pass
    scanned = _scan_workspace(root, max_files=max_files)
    conn, cur = _open_db(db_path)
    try:
        _init_schema(cur)
        existing: dict[str, tuple[int, int]] = {}
        for rel_path, mtime_ns, size in cur.execute(
            "SELECT rel_path, mtime_ns, size FROM files"
        ):
            existing[str(rel_path)] = (int(mtime_ns), int(size))
        seen: set[str] = set()
        changed = False
        language_counts: dict[str, int] = {}
        for rel, full, st in scanned:
            seen.add(rel)
            old = existing.get(rel)
            if not force and old is not None and old[0] == st.st_mtime_ns and old[1] == st.st_size:
                stats.files_unchanged += 1
                rec = None
                rows = list(cur.execute("SELECT language FROM files WHERE rel_path=?", (rel,)))
                lang = str(rows[0][0]) if rows else "text"
                language_counts[lang] = language_counts.get(lang, 0) + 1
                continue
            rec = _parse_file(rel, full, st)
            if rec is None:
                continue
            cur.execute(
                "INSERT OR REPLACE INTO files(rel_path, mtime_ns, size, language, pagerank, record) "
                "VALUES(?, ?, ?, ?, ?, ?)",
                (
                    rel,
                    rec.mtime_ns,
                    rec.size,
                    rec.language,
                    rec.pagerank,
                    _encode_record(rec),
                ),
            )
            stats.files_parsed += 1
            stats.files_indexed += 1
            language_counts[rec.language] = language_counts.get(rec.language, 0) + 1
            changed = True
        for rel in list(existing):
            if rel not in seen:
                cur.execute("DELETE FROM files WHERE rel_path=?", (rel,))
                stats.files_removed += 1
                changed = True
        records = _load_records_from_cur(cur)
        if changed or _read_meta(cur, "entry_points") is None:
            edge_rows, _ranks, test_map = _build_edges_and_ranks(cur, records)
            _write_edges_and_meta(cur, root, records, edge_rows, test_map)
        stats.language_counts = language_counts
        stats.elapsed_ms = (time.perf_counter() - started) * 1000.0
        _write_meta(cur, "last_build_ms", stats.elapsed_ms)
        return stats
    finally:
        conn.close()


async def abuild_repo_map(work_dir: str | Path, **kwargs: Any) -> RepoMapStats:
    """Async wrapper: runs :func:`build_repo_map` off the event loop."""
    return await asyncio.to_thread(build_repo_map, work_dir, **kwargs)


def ensure_repo_map(work_dir: str | Path) -> RepoMapStats:
    """Refresh incrementally (build if missing)."""
    return build_repo_map(work_dir)


def refresh_repo_map_file(work_dir: str | Path, file_path: str | Path) -> bool:
    """Re-index ONLY *file_path* in an existing repo map (ms-scale, sync).

    Returns True when the map was updated (False when the DB does not exist,
    the file is outside the workspace, ignored, unchanged, or on any error —
    never raises).
    """
    try:
        root = Path(str(work_dir)).resolve()
        db_path = repo_map_db_path(root)
        if not db_path.exists():
            return False
        full = Path(str(file_path))
        if not full.is_absolute():
            full = root / full
        try:
            full = full.resolve()
            rel = full.relative_to(root).as_posix()
        except (OSError, ValueError):
            return False

        conn, cur = _open_db(db_path)
        try:
            _init_schema(cur)
            exists = list(cur.execute("SELECT 1 FROM files WHERE rel_path=?", (rel,)))
            stay = False
            rec: FileRecord | None = None
            if full.is_file():
                try:
                    st = full.stat()
                except OSError:
                    st = None
                if (
                    st is not None
                    and st.st_size <= _MAX_INDEX_BYTES
                    and is_indexable_file(rel)
                ):
                    config = load_repo_config(root)
                    rules = load_gitignore_rules(root)
                    if not ignore_reason(
                        full,
                        root=root,
                        is_dir=False,
                        gitignore_rules=rules,
                        config=config,
                    ):
                        if exists:
                            old = list(
                                cur.execute(
                                    "SELECT mtime_ns, size FROM files WHERE rel_path=?",
                                    (rel,),
                                )
                            )
                            if old and int(old[0][0]) == st.st_mtime_ns and int(old[0][1]) == st.st_size:
                                return False
                        rec = _parse_file(rel, full, st)
                        if rec is not None:
                            stay = True
            if not stay:
                if exists:
                    cur.execute("DELETE FROM files WHERE rel_path=?", (rel,))
                else:
                    return False
            else:
                assert rec is not None
                cur.execute(
                    "INSERT OR REPLACE INTO files(rel_path, mtime_ns, size, language, pagerank, record) "
                    "VALUES(?, ?, ?, ?, ?, ?)",
                    (
                        rel,
                        rec.mtime_ns,
                        rec.size,
                        rec.language,
                        rec.pagerank,
                        _encode_record(rec),
                    ),
                )
            records = _load_records_from_cur(cur)
            edge_rows, _ranks, test_map = _build_edges_and_ranks(cur, records)
            _write_edges_and_meta(cur, root, records, edge_rows, test_map)
            return True
        finally:
            conn.close()
    except Exception:
        return False


async def arefresh_repo_map_file(work_dir: str | Path, file_path: str | Path) -> bool:
    """Off-loop single-file incremental refresh (failure-isolated)."""
    try:
        return await asyncio.to_thread(refresh_repo_map_file, work_dir, file_path)
    except Exception:
        return False


# ── rendering / query API ───────────────────────────────────────────────────


def _record_summary_line(rec: FileRecord, max_symbols: int = 6) -> str:
    parts: list[str] = [f"- {rec.rel_path} [{rec.language} {rec.pagerank:.3f}]"]
    if rec.doc:
        parts.append(f" — {rec.doc[:80]}")
    if rec.symbols:
        names: list[str] = []
        for sym in rec.symbols[:max_symbols]:
            label = sym.full_name
            if sym.kind in ("class", "interface", "struct", "trait"):
                label += "()"
            names.append(label)
        more = len(rec.symbols) - len(names)
        sym_text = ", ".join(names) + (f" (+{more})" if more > 0 else "")
        parts.append(f" :: {sym_text}")
    return "".join(parts)[:180]


def render_repo_map(
    work_dir: str | Path,
    *,
    max_tokens: int = 400,
    query: str | None = None,
) -> str:
    """Render a compact repository map summary bounded to *max_tokens*.

    The map is never injected into a frozen system prompt; callers decide when
    to surface it (session start when enabled, or via ``code_intel``).
    """
    root = Path(str(work_dir)).resolve()
    db_path = repo_map_db_path(root)
    if not db_path.exists():
        build_repo_map(root)
    records = load_repo_map_records(root)
    if not records:
        return "Repo map: (no indexable files)"
    entries: list[str] = []
    tests_map: list[dict[str, str]] = []
    try:
        conn, cur = _open_db(db_path)
        try:
            entries = _read_meta(cur, "entry_points", []) or []
            tests_map = _read_meta(cur, "test_map", []) or []
        finally:
            conn.close()
    except Exception:
        pass

    ranked = sorted(
        records.values(),
        key=lambda r: (
            r.pagerank,
            len(r.symbols),
            len(r.imports),
            r.doc != "",
        ),
        reverse=True,
    )
    if query:
        q = query.strip().lower()

        def _q_score(rec: FileRecord) -> float:
            best = fuzz.partial_ratio(q, rec.rel_path.lower())
            for sym in rec.symbols:
                best = max(best, fuzz.partial_ratio(q, sym.name.lower()))
            if rec.doc:
                best = max(best, fuzz.partial_ratio(q, rec.doc.lower()))
            return best

        ranked.sort(key=lambda r: (_q_score(r), r.pagerank), reverse=True)

    langs: dict[str, int] = {}
    for rec in records.values():
        langs[rec.language] = langs.get(rec.language, 0) + 1
    lang_text = ", ".join(f"{k}:{v}" for k, v in sorted(langs.items(), key=lambda kv: -kv[1])[:6])
    header = f"Repo map: {len(records)} files ({lang_text})"
    lines: list[str] = [header]
    if entries:
        lines.append("Entry points: " + "; ".join(str(e) for e in entries[:6])[:220])
    lines.append("Modules (rank):")
    shown = 0
    omitted = 0
    test_lines = [
        f"  {t['test']} -> {t['source']}" for t in tests_map[:5]
    ]

    def _fits(candidate_lines: list[str]) -> bool:
        return count_tokens("\n".join(candidate_lines)) <= max_tokens

    for rec in ranked:
        if shown >= 18:
            omitted += 1
            continue
        line = _record_summary_line(rec)
        if not _fits(lines + [line]):
            # Try a shorter version without symbols before giving up.
            short = f"- {rec.rel_path} [{rec.language} {rec.pagerank:.3f}]"[:100]
            if _fits(lines + [short]):
                lines.append(short)
                shown += 1
            else:
                omitted += 1
            continue
        lines.append(line)
        shown += 1
    if test_lines:
        candidate = lines + ["Tests:"] + test_lines
        if _fits(candidate):
            lines = candidate
        else:
            for tline in test_lines:
                if _fits(lines + ["Tests:", tline]):
                    if "Tests:" not in lines:
                        lines.append("Tests:")
                    lines.append(tline)
    if omitted > 0:
        tail = f"... (+{omitted} more files)"
        if _fits(lines + [tail]):
            lines.append(tail)
        else:
            # Drop last line(s) until the marker fits.
            while len(lines) > 2 and not _fits(lines + [tail]):
                lines.pop()
            if _fits(lines + [tail]):
                lines.append(tail)
    # Final hard guard: truncate if counting heuristic still overshoots.
    text = "\n".join(lines)
    while count_tokens(text) > max_tokens and len(lines) > 1:
        lines.pop()
        text = "\n".join(lines)
    return text


def repo_map_query(
    work_dir: str | Path,
    query: str | None = None,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Query the repository map, ranked by relevance then PageRank."""
    root = Path(str(work_dir)).resolve()
    if not repo_map_db_path(root).exists():
        build_repo_map(root)
    records = load_repo_map_records(root)
    if not records:
        return []
    entries: list[str] = []
    test_map: list[dict[str, str]] = []
    try:
        conn, cur = _open_db(repo_map_db_path(root))
        try:
            entries = _read_meta(cur, "entry_points", []) or []
            test_map = _read_meta(cur, "test_map", []) or []
        finally:
            conn.close()
    except Exception:
        pass
    tests_by_source: dict[str, list[str]] = {}
    for item in test_map:
        tests_by_source.setdefault(item["source"], []).append(item["test"])

    q = (query or "").strip().lower()
    scored: list[tuple[float, FileRecord]] = []
    for rec in records.values():
        if q:
            match = 0.0
            path_lower = rec.rel_path.lower()
            if q == Path(path_lower).stem or q == path_lower:
                match = max(match, 1.1)
            elif q in path_lower:
                match = max(match, 0.85)
            for sym in rec.symbols:
                name_l = sym.name.lower()
                full_l = sym.full_name.lower()
                if q == name_l or q == full_l:
                    match = max(match, 1.2)
                elif q in name_l or q in full_l:
                    match = max(match, 0.9)
                else:
                    ratio = max(fuzz.ratio(q, name_l), fuzz.ratio(q, full_l)) / 100.0
                    if ratio >= 0.75:
                        match = max(match, ratio * 0.6)
            if rec.doc and q in rec.doc.lower():
                match = max(match, 0.6)
            if match <= 0.0:
                continue
            score = match * 1000.0 + rec.pagerank * 10.0
        else:
            score = rec.pagerank * 100.0
        scored.append((score, rec))
    scored.sort(key=lambda item: (item[0], item[1].pagerank), reverse=True)
    results: list[dict[str, Any]] = []
    for score, rec in scored[:limit]:
        results.append(
            {
                "rel_path": rec.rel_path,
                "language": rec.language,
                "doc": rec.doc,
                "pagerank": rec.pagerank,
                "score": score,
                "imports": list(rec.imports),
                "exports": list(rec.exports),
                "tests": tests_by_source.get(rec.rel_path, []),
                "symbols": [
                    {
                        "name": sym.name,
                        "full_name": sym.full_name,
                        "kind": sym.kind,
                        "line": sym.line,
                        "end_line": sym.end_line,
                        "signature": sym.signature,
                        "doc": sym.doc,
                    }
                    for sym in rec.symbols
                ],
            }
        )
    if query is None and results:
        results[0]["entry_points"] = entries
    return results


# Kept for tests/tools that want raw records.
def repo_map_records(work_dir: str | Path) -> list[FileRecord]:
    recs = load_repo_map_records(work_dir)
    return sorted(recs.values(), key=lambda r: (r.pagerank, r.rel_path), reverse=True)
