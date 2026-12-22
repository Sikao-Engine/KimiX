"""Built-in fallback intelligence engine (Phase 3 §2.4 item 2).

Guarantees that repository intelligence works with **zero external LSP
binaries installed**.  It is powered by the Phase 3A APSW repo map
(:mod:`kimi_cli.repo.repo_map`) plus direct AST/regex parsing of the queried
files:

* ``diagnostics(path)`` — Python ``compile``/AST + optional ``ruff``/``pyright``
  single-file check when installed; JavaScript ``node --check``; TypeScript via
  the existing :mod:`kimi_cli.tools.file.parse_check` toolchain probe;
  JSON/YAML/TOML/XML structured parse diagnostics.
* ``definition(path, line, col | symbol)`` — local / imported definitions via
  AST + the import graph.
* ``references(symbol | path, line, col)`` — references across indexed
  workspace files.
* ``hover(path, line, col | symbol)`` — signature, type annotations, docstring.
* ``call_graph(symbol, direction="both", depth=2)`` — callers/callees from AST
  call sites.
* ``workspace_symbols(query)`` — ranked symbol lookup via rapidfuzz.

All methods are synchronous CPU/IO work and must be called off the event loop
(every ``a*`` wrapper uses :func:`asyncio.to_thread`).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import os
import shutil
import subprocess
import tomllib
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson
import regex as re
import yaml
from rapidfuzz import fuzz

from kimi_cli.lsp.client import (
    Diagnostic,
    LspHover,
    LspLocation,
    WorkspaceSymbol,
)
from kimi_cli.repo.repo_map import (
    FileRecord,
    Symbol,
    _format_py_signature,
    detect_language,
    ensure_repo_map,
    extract_file_record,
    load_repo_map_records,
    repo_map_db_path,
)

_IDENT_RE = re.compile(r"[A-Za-z_$][\w$]*")
_JS_IMPORT_RE = re.compile(
    r"""(?:from\s+|import\s*\(\s*|require\s*\(\s*)['"]([^'"]+)['"]"""
)
_NODE_HEADER_RE = re.compile(r"^(?P<file>.+?):(?P<line>\d+)$")
_NODE_ERROR_RE = re.compile(r"^(?P<kind>[A-Za-z]*Error):\s*(?P<msg>.+)$")
_TS_ERROR_RE = re.compile(
    r"^(?P<file>.+?)\((?P<line>\d+),(?P<col>\d+)\):\s*error\s+(?P<code>TS\d+):\s*(?P<msg>.+)$"
)
_TS_PACKAGE_ERROR_RE = re.compile(
    r"^TS(?P<code>\d+):\s*(?P<msg>.*?)(?:\s*\((?P<line>\d+):(?P<col>\d+)\))?$"
)
_ESBUILD_POS_RE = re.compile(r"^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+):\s*$")
_ESBUILD_MSG_RE = re.compile(r"^[✘X]\s*\[ERROR\]\s*(?P<msg>.+)$")
_TOML_POS_RE = re.compile(r"at line\s+(\d+),\s+column\s+(\d+)")

_MAX_EXTERNAL_TIMEOUT = 5.0
_MAX_TEXT_BYTES = 2 * 1024 * 1024


# ── internal data classes ────────────────────────────────────────────────────


@dataclass(slots=True)
class _PySymbol:
    name: str
    full_name: str
    kind: str
    line: int
    col: int
    end_line: int
    end_col: int
    signature: str = ""
    doc: str = ""
    decorators: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _PyImport:
    kind: str  # "module" | "symbol"
    local: str
    module: str
    level: int = 0
    name: str = ""
    line: int = 1
    col: int = 1


@dataclass(slots=True)
class _PyFunctionInfo:
    name: str
    full_name: str
    parent: str
    path: str  # absolute
    rel_path: str
    line: int
    end_line: int
    col: int
    calls: list[tuple[str, int, int]] = field(default_factory=list)


def _unparse(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)  # type: ignore[attr-defined]
    except Exception:
        return ""


def _leaf_symbol(query: str) -> str:
    q = query.strip()
    if q.endswith("()"):
        q = q[:-2].strip()
    for sep in ("::", "#", "."):
        if sep in q:
            q = q.rsplit(sep, 1)[-1].strip()
    return q


def _identifier_at(source: str, line: int, col: int) -> str | None:
    """Return the identifier token at 1-based (line, col), if any."""
    lines = source.splitlines()
    if line < 1 or line > len(lines):
        return None
    text = lines[line - 1]
    if not text:
        return None
    idx = max(0, min(len(text), int(col) - 1))
    matches = list(_IDENT_RE.finditer(text))
    for match in matches:
        if match.start() <= idx < match.end():
            return match.group(0)
    # Allow cursor right at the end of an identifier (LSP character after it).
    if idx > 0:
        for match in matches:
            if match.end() == idx:
                return match.group(0)
    return None


def _name_col_in_line(source: str, line: int, name: str) -> int:
    lines = source.splitlines()
    if line < 1 or line > len(lines):
        return 1
    text = lines[line - 1]
    match = re.search(rf"\b{re.escape(name)}\b", text)
    if match:
        return match.start() + 1
    stripped = len(text) - len(text.lstrip())
    return stripped + 1


def _collect_py_symbols(tree: ast.Module) -> list[_PySymbol]:
    out: list[_PySymbol] = []

    def add_assignments(body: list[ast.stmt], parent: str) -> None:
        for child in body:
            targets: list[ast.expr] = []
            annotation: ast.AST | None = None
            value: ast.AST | None = None
            if isinstance(child, ast.AnnAssign):
                targets = [child.target]
                annotation = child.annotation
                value = child.value
            elif isinstance(child, ast.Assign):
                targets = list(child.targets)
                value = child.value
            else:
                continue
            for target in targets:
                if not isinstance(target, ast.Name):
                    continue
                name = target.id
                if name == "__all__":
                    continue
                full = f"{parent}.{name}" if parent else name
                if annotation is not None:
                    sig = f"{name}: {_unparse(annotation)}"
                else:
                    sig = f"{name} = {_unparse(value)}"
                out.append(
                    _PySymbol(
                        name=name,
                        full_name=full,
                        kind="variable",
                        line=child.lineno,
                        col=target.col_offset + 1,
                        end_line=getattr(child, "end_lineno", child.lineno) or child.lineno,
                        end_col=(getattr(child, "end_col_offset", 0) or 0) + 1,
                        signature=sig[:220],
                        doc="",
                    )
                )

    def add_def(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, parent: str | None) -> None:
        name = node.name
        full = f"{parent}.{name}" if parent else name
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(_unparse(b) for b in node.bases if b is not None)
            signature = f"class {name}" + (f"({bases[:100]})" if bases else "")
            kind = "class"
        else:
            signature = _format_py_signature(node)
            kind = "method" if parent else "function"
        doc = ast.get_docstring(node) or ""
        decorators = []
        for dec in getattr(node, "decorator_list", []) or []:
            text = _unparse(dec).strip()
            if text:
                decorators.append(text[:80])
        out.append(
            _PySymbol(
                name=name,
                full_name=full,
                kind=kind,
                line=node.lineno,
                col=node.col_offset + 1,
                end_line=getattr(node, "end_lineno", node.lineno) or node.lineno,
                end_col=(getattr(node, "end_col_offset", 0) or 0) + 1,
                signature=signature[:220],
                doc=doc[:800],
                decorators=decorators,
            )
        )
        if isinstance(node, ast.ClassDef):
            add_assignments(node.body, full)
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    add_def(child, full)

    add_assignments(tree.body, "")
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            add_def(node, None)
    return out


def _collect_py_imports(tree: ast.Module) -> list[_PyImport]:
    imports: list[_PyImport] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                imports.append(
                    _PyImport(
                        kind="module",
                        local=local,
                        module=alias.name,
                        level=0,
                        name="",
                        line=node.lineno,
                        col=node.col_offset + 1,
                    )
                )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            level = int(node.level or 0)
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                imports.append(
                    _PyImport(
                        kind="symbol",
                        local=local,
                        module=module,
                        level=level,
                        name=alias.name,
                        line=node.lineno,
                        col=node.col_offset + 1,
                    )
                )
    return imports


def _collect_py_functions(tree: ast.Module, path: str, rel_path: str) -> list[_PyFunctionInfo]:
    funcs: list[_PyFunctionInfo] = []

    def collect_calls(node: ast.AST) -> list[tuple[str, int, int]]:
        calls: list[tuple[str, int, int]] = []

        def visit(current: ast.AST) -> None:
            for child in ast.iter_child_nodes(current):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(child, ast.Call):
                    func = child.func
                    if isinstance(func, ast.Name):
                        calls.append((func.id, child.lineno, func.col_offset + 1))
                    elif isinstance(func, ast.Attribute):
                        end_col = getattr(func, "end_col_offset", 0) or 0
                        col = max(1, end_col - len(func.attr) + 1)
                        calls.append((func.attr, child.lineno, col))
                visit(child)

        visit(node)
        return calls

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                full = f"{prefix}.{child.name}" if prefix else child.name
                funcs.append(
                    _PyFunctionInfo(
                        name=child.name,
                        full_name=full,
                        parent=prefix,
                        path=path,
                        rel_path=rel_path,
                        line=child.lineno,
                        end_line=getattr(child, "end_lineno", child.lineno) or child.lineno,
                        col=child.col_offset + 1,
                        calls=collect_calls(child),
                    )
                )
                walk(child, full)
            elif isinstance(child, ast.ClassDef):
                full = f"{prefix}.{child.name}" if prefix else child.name
                walk(child, full)
            else:
                walk(child, prefix)

    walk(tree, "")
    return funcs


class FallbackIntelligence:
    """Zero-dependency code intelligence backed by the repo map + parsers."""

    def __init__(self, work_dir: str | Path) -> None:
        self.root = Path(str(work_dir)).resolve()
        self._records_cache: dict[str, FileRecord] = {}
        self._records_key: tuple[int, int] | None = None
        self._py_cache: dict[str, tuple[int, int, ast.Module | None, str]] = {}

    # ── paths / repo map ─────────────────────────────────────────────────

    def resolve_path(self, path: str | Path) -> Path:
        p = Path(str(path))
        if not p.is_absolute():
            p = self.root / p
        return p.resolve()

    def rel_path(self, path: str | Path) -> str | None:
        try:
            return self.resolve_path(path).relative_to(self.root).as_posix()
        except (ValueError, OSError):
            return None

    def _db_key(self, db_path: Path) -> tuple[int, int] | None:
        try:
            st = db_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _records(self) -> dict[str, FileRecord]:
        db_path = repo_map_db_path(self.root)
        key = self._db_key(db_path)
        if key is None:
            try:
                ensure_repo_map(self.root)
            except Exception:
                pass
            key = self._db_key(db_path)
        if key is not None and key == self._records_key and self._records_cache:
            return self._records_cache
        records: dict[str, FileRecord] = {}
        if key is not None:
            try:
                records = load_repo_map_records(self.root)
            except Exception:
                records = {}
            if not records:
                try:
                    ensure_repo_map(self.root)
                    records = load_repo_map_records(self.root)
                except Exception:
                    records = {}
            key = self._db_key(db_path)
        self._records_cache = records
        self._records_key = key
        return records

    def _read_text(self, path: Path, *, python: bool = False) -> str:
        try:
            if python:
                import tokenize

                with tokenize.open(str(path)) as fh:
                    return fh.read()
            return path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            try:
                return path.read_bytes().decode("utf-8", errors="replace")
            except Exception:
                return ""

    def _py_parse(self, path: Path) -> tuple[ast.Module | None, str]:
        key = str(path)
        try:
            st = path.stat()
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            return None, ""
        cached = self._py_cache.get(key)
        if cached is not None and cached[0] == stamp[0] and cached[1] == stamp[1]:
            return cached[2], cached[3]
        source = self._read_text(path, python=True)
        tree: ast.Module | None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(source, filename=str(path))
        except SyntaxError:
            tree = None
        self._py_cache[key] = (stamp[0], stamp[1], tree, source)
        return tree, source

    def _py_parse_rel(self, rel: str) -> tuple[ast.Module | None, str]:
        return self._py_parse((self.root / rel).resolve())

    def _abs(self, rel_or_abs: str) -> str:
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = self.root / p
        return str(p.resolve())

    # ── diagnostics ──────────────────────────────────────────────────────

    def diagnostics(
        self,
        path: str | Path,
        *,
        text: str | None = None,
        run_external: bool = True,
    ) -> list[Diagnostic]:
        """Structural/syntax diagnostics for one file (never raises)."""
        try:
            p = self.resolve_path(path)
            suffix = p.suffix.lower()
            if text is None:
                if not p.is_file():
                    return []
                if suffix == ".py":
                    text = self._read_text(p, python=True)
                else:
                    text = self._read_text(p)
            if suffix == ".py":
                return self._py_diagnostics(p, text, run_external=run_external)
            if suffix in (".js", ".mjs", ".cjs"):
                return self._js_diagnostics(p, text)
            if suffix in (".jsx",):
                return []
            if suffix in (".ts", ".tsx", ".mts", ".cts"):
                return self._ts_diagnostics(p, text)
            if suffix == ".json":
                return self._json_diagnostics(p, text)
            if suffix in (".yaml", ".yml"):
                return self._yaml_diagnostics(p, text)
            if suffix == ".toml":
                return self._toml_diagnostics(p, text)
            if suffix == ".xml":
                return self._xml_diagnostics(p, text)
            return []
        except Exception:
            return []

    def _py_diagnostics(
        self, path: Path, source: str, *, run_external: bool = True
    ) -> list[Diagnostic]:
        out: list[Diagnostic] = []
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                compile(source, str(path), "exec", dont_inherit=True)
        except SyntaxError as exc:
            out.append(
                Diagnostic(
                    path=str(path),
                    line=int(exc.lineno or 1),
                    col=int(exc.offset or 1),
                    severity="error",
                    code="SyntaxError",
                    message=str(exc.msg or exc),
                    end_line=int(getattr(exc, "end_lineno", None) or exc.lineno or 1),
                    end_col=int(getattr(exc, "end_offset", None) or exc.offset or 1),
                    source="fallback",
                )
            )
            return out
        except ValueError as exc:
            out.append(
                Diagnostic(
                    path=str(path),
                    line=1,
                    col=1,
                    severity="error",
                    code=type(exc).__name__,
                    message=str(exc),
                    source="fallback",
                )
            )
            return out
        if not run_external:
            return out
        if path.is_file():
            out.extend(self._ruff_diagnostics(path))
            out.extend(self._pyright_diagnostics(path))
        return out

    def _run_external(
        self, argv: list[str], *, timeout: float = _MAX_EXTERNAL_TIMEOUT
    ) -> subprocess.CompletedProcess[str] | None:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": max(0.5, float(timeout)),
            "check": False,
            "cwd": str(self.root),
        }
        if os.name == "nt":
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if flags:
                kwargs["creationflags"] = flags
        try:
            return subprocess.run(argv, **kwargs)
        except (OSError, subprocess.SubprocessError, ValueError):
            return None

    def _ruff_diagnostics(self, path: Path) -> list[Diagnostic]:
        ruff = shutil.which("ruff")
        if not ruff:
            return []
        result = self._run_external(
            [ruff, "check", "--output-format=json", "--no-cache", str(path)]
        )
        if result is None or not (result.stdout or "").strip():
            return []
        try:
            items = orjson.loads(result.stdout)
        except Exception:
            return []
        if not isinstance(items, list):
            return []
        out: list[Diagnostic] = []
        for item in items[:80]:
            if not isinstance(item, dict):
                continue
            loc = item.get("location") if isinstance(item.get("location"), dict) else {}
            end = item.get("end_location") if isinstance(item.get("end_location"), dict) else {}
            code = str(item.get("code") or (item.get("rule") or "") or "ruff")
            message = str(item.get("message") or "")
            filename = item.get("filename")
            if isinstance(filename, str) and filename:
                with contextlib.suppress(Exception):
                    if Path(filename).resolve() != path.resolve():
                        continue
            severity = "error" if code.startswith(("E9", "F82", "F7")) else "warning"
            out.append(
                Diagnostic(
                    path=str(path),
                    line=int(loc.get("row", 1) or 1),
                    col=int(loc.get("column", 1) or 1),
                    severity=severity,
                    code=code,
                    message=message,
                    end_line=int(end.get("row", loc.get("row", 1)) or 1),
                    end_col=int(end.get("column", loc.get("column", 1)) or 1),
                    source="ruff",
                )
            )
        return out

    def _pyright_diagnostics(self, path: Path) -> list[Diagnostic]:
        pyright = shutil.which("pyright")
        if not pyright:
            return []
        result = self._run_external([pyright, "--outputjson", str(path)])
        if result is None or not (result.stdout or "").strip():
            return []
        try:
            data = orjson.loads(result.stdout)
        except Exception:
            return []
        if not isinstance(data, dict):
            return []
        raw = data.get("generalDiagnostics")
        if not isinstance(raw, list):
            return []
        out: list[Diagnostic] = []
        for item in raw[:80]:
            if not isinstance(item, dict):
                continue
            file_name = item.get("file")
            if isinstance(file_name, str) and file_name:
                with contextlib.suppress(Exception):
                    if Path(file_name).resolve() != path.resolve():
                        continue
            rng = item.get("range") if isinstance(item.get("range"), dict) else {}
            start = rng.get("start") if isinstance(rng.get("start"), dict) else {}
            end = rng.get("end") if isinstance(rng.get("end"), dict) else {}
            severity = str(item.get("severity") or "error").lower()
            if severity == "information":
                severity = "information"
            out.append(
                Diagnostic(
                    path=str(path),
                    line=int(start.get("line", 0)) + 1,
                    col=int(start.get("character", 0)) + 1,
                    severity=severity if severity in ("error", "warning", "information", "hint") else "error",
                    code=str(item.get("rule") or "pyright"),
                    message=str(item.get("message") or ""),
                    end_line=int(end.get("line", start.get("line", 0))) + 1,
                    end_col=int(end.get("character", start.get("character", 0))) + 1,
                    source="pyright",
                )
            )
        return out

    def _parse_node_error(self, path: Path, output: str) -> list[Diagnostic]:
        lines = output.splitlines()
        line_no = 1
        col_no = 1
        message = ""
        code = "SyntaxError"
        for idx, raw in enumerate(lines):
            header = _NODE_HEADER_RE.match(raw.strip())
            if header and not message:
                with contextlib.suppress(ValueError):
                    line_no = int(header.group("line"))
            if raw.strip().startswith("^") and "^" in raw:
                col_no = raw.index("^") + 1
            err = _NODE_ERROR_RE.match(raw.strip())
            if err and not message:
                code = err.group("kind")
                message = err.group("msg")
        if not message:
            text = output.strip()
            message = text.splitlines()[-1][:400] if text else "node --check failed"
        return [
            Diagnostic(
                path=str(path),
                line=max(1, line_no),
                col=max(1, col_no),
                severity="error",
                code=code,
                message=message,
                source="node",
            )
        ]

    def _js_diagnostics(self, path: Path, text: str) -> list[Diagnostic]:
        node = shutil.which("node")
        if not node:
            return []
        tmp_path: Path | None = None
        target = path
        if not path.is_file():
            # In-memory content (e.g. before write): check a temp copy.
            import tempfile

            try:
                fd, name = tempfile.mkstemp(
                    suffix=path.suffix, prefix="kimix_js_check_"
                )
                os.close(fd)
                tmp_path = Path(name)
                tmp_path.write_text(text, encoding="utf-8")
                target = tmp_path
            except OSError:
                return []
        try:
            result = self._run_external([node, "--check", str(target)])
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
        if result is None or result.returncode == 0:
            return []
        diags = self._parse_node_error(path, f"{result.stderr}\n{result.stdout}")
        return diags

    def _ts_diagnostics(self, path: Path, text: str) -> list[Diagnostic]:
        try:
            from kimi_cli.tools.file import parse_check
        except Exception:
            return []
        try:
            if parse_check.source_parses(text, path):
                return []
        except Exception:
            return []
        toolchain: tuple[str, str] | None = None
        try:
            toolchain = parse_check._probe_ts_toolchain(path)
        except Exception:
            toolchain = None
        if toolchain is None:
            return [
                Diagnostic(
                    path=str(path),
                    line=1,
                    col=1,
                    severity="error",
                    code="ParseError",
                    message="TypeScript source does not parse (no toolchain available for details)",
                    source="fallback",
                )
            ]
        kind, exe = toolchain
        try:
            if kind == "typescript":
                env = dict(os.environ)
                env["KIMI_TS_PATHS"] = os.pathsep.join(parse_check._ts_search_paths(path))
                env["KIMI_TS_FILE"] = str(path)
                env["KIMI_TS_TSX"] = "1" if path.suffix.lower() == ".tsx" else "0"
                result = subprocess.run(
                    [exe, "-e", parse_check._TYPESCRIPT_PARSE_SCRIPT],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=_MAX_EXTERNAL_TIMEOUT,
                    check=False,
                    env=env,
                )
                if result.returncode == 1:
                    lines = (result.stderr or "").strip().splitlines()
                    text_err = lines[0] if lines else "TypeScript parse error"
                    match = _TS_PACKAGE_ERROR_RE.match(text_err)
                    if match:
                        return [
                            Diagnostic(
                                path=str(path),
                                line=int(match.group("line") or 1),
                                col=int(match.group("col") or 1),
                                severity="error",
                                code=f"TS{match.group('code')}",
                                message=match.group("msg").strip(),
                                source="typescript",
                            )
                        ]
                    return [
                        Diagnostic(
                            path=str(path),
                            line=1,
                            col=1,
                            severity="error",
                            code="TS",
                            message=text_err[:400],
                            source="typescript",
                        )
                    ]
            elif kind == "tsc":
                result = subprocess.run(
                    [
                        exe,
                        "--noEmit",
                        "--skipLibCheck",
                        "--pretty",
                        "false",
                        "--target",
                        "esnext",
                        "--module",
                        "esnext",
                        "--jsx",
                        "preserve",
                        str(path),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=_MAX_EXTERNAL_TIMEOUT,
                    check=False,
                )
                out = f"{result.stdout}\n{result.stderr}"
                for raw in out.splitlines():
                    match = _TS_ERROR_RE.match(raw.strip())
                    if match and match.group("code").startswith("TS1"):
                        return [
                            Diagnostic(
                                path=str(path),
                                line=int(match.group("line")),
                                col=int(match.group("col")),
                                severity="error",
                                code=match.group("code"),
                                message=match.group("msg"),
                                source="tsc",
                            )
                        ]
            elif kind == "esbuild":
                loader = "tsx" if path.suffix.lower() == ".tsx" else "ts"
                result = subprocess.run(
                    [exe, f"--loader={loader}", "--log-level=warning", str(path)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=_MAX_EXTERNAL_TIMEOUT,
                    check=False,
                )
                out = f"{result.stderr}\n{result.stdout}"
                message = ""
                pos_line = 1
                pos_col = 1
                for raw in out.splitlines():
                    msg_match = _ESBUILD_MSG_RE.match(raw.strip())
                    if msg_match and not message:
                        message = msg_match.group("msg").strip()
                    pos_match = _ESBUILD_POS_RE.match(raw.strip())
                    if pos_match and message:
                        with contextlib.suppress(ValueError):
                            pos_line = int(pos_match.group("line"))
                            pos_col = int(pos_match.group("col"))
                if message:
                    return [
                        Diagnostic(
                            path=str(path),
                            line=pos_line,
                            col=pos_col,
                            severity="error",
                            code="esbuild",
                            message=message,
                            source="esbuild",
                        )
                    ]
            elif kind == "node_strip_types":
                result = subprocess.run(
                    [exe, "--experimental-strip-types", "--check", str(path)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=_MAX_EXTERNAL_TIMEOUT,
                    check=False,
                )
                if result.returncode != 0:
                    return self._parse_node_error(
                        path, f"{result.stderr}\n{result.stdout}"
                    )
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        return [
            Diagnostic(
                path=str(path),
                line=1,
                col=1,
                severity="error",
                code="ParseError",
                message="TypeScript source does not parse",
                source="fallback",
            )
        ]

    def _json_diagnostics(self, path: Path, text: str) -> list[Diagnostic]:
        try:
            orjson.loads(text)
            return []
        except orjson.JSONDecodeError as exc:
            return [
                Diagnostic(
                    path=str(path),
                    line=int(getattr(exc, "lineno", 1) or 1),
                    col=int(getattr(exc, "colno", 1) or 1),
                    severity="error",
                    code="JSONDecodeError",
                    message=str(getattr(exc, "msg", None) or exc),
                    source="fallback",
                )
            ]
        except Exception as exc:
            return [
                Diagnostic(
                    path=str(path),
                    line=1,
                    col=1,
                    severity="error",
                    code=type(exc).__name__,
                    message=str(exc),
                    source="fallback",
                )
            ]

    def _yaml_diagnostics(self, path: Path, text: str) -> list[Diagnostic]:
        try:
            yaml.safe_load(text)
            return []
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            line = int(getattr(mark, "line", 0) or 0) + 1 if mark is not None else 1
            col = int(getattr(mark, "column", 0) or 0) + 1 if mark is not None else 1
            message = str(getattr(exc, "problem", None) or exc)
            return [
                Diagnostic(
                    path=str(path),
                    line=line,
                    col=col,
                    severity="error",
                    code="YAMLError",
                    message=message[:400],
                    source="fallback",
                )
            ]
        except Exception as exc:
            return [
                Diagnostic(
                    path=str(path),
                    line=1,
                    col=1,
                    severity="error",
                    code=type(exc).__name__,
                    message=str(exc),
                    source="fallback",
                )
            ]

    def _toml_diagnostics(self, path: Path, text: str) -> list[Diagnostic]:
        try:
            tomllib.loads(text)
            return []
        except tomllib.TOMLDecodeError as exc:
            message = str(exc)
            line = int(getattr(exc, "lineno", 0) or 0) or 1
            col = int(getattr(exc, "colno", 0) or 0) or 1
            match = _TOML_POS_RE.search(message)
            if match:
                line = int(match.group(1))
                col = int(match.group(2))
            return [
                Diagnostic(
                    path=str(path),
                    line=line,
                    col=col,
                    severity="error",
                    code="TOMLDecodeError",
                    message=message[:400],
                    source="fallback",
                )
            ]
        except Exception as exc:
            return [
                Diagnostic(
                    path=str(path),
                    line=1,
                    col=1,
                    severity="error",
                    code=type(exc).__name__,
                    message=str(exc),
                    source="fallback",
                )
            ]

    def _xml_diagnostics(self, path: Path, text: str) -> list[Diagnostic]:
        try:
            ET.fromstring(text)
            return []
        except ET.ParseError as exc:
            position = getattr(exc, "position", None)
            line = 1
            col = 1
            if isinstance(position, tuple) and len(position) == 2:
                line = int(position[0] or 1)
                col = int(position[1] or 0) + 1
            return [
                Diagnostic(
                    path=str(path),
                    line=line,
                    col=col,
                    severity="error",
                    code="XMLParseError",
                    message=str(exc)[:400],
                    source="fallback",
                )
            ]
        except Exception as exc:
            return [
                Diagnostic(
                    path=str(path),
                    line=1,
                    col=1,
                    severity="error",
                    code=type(exc).__name__,
                    message=str(exc),
                    source="fallback",
                )
            ]

    # ── Python module / symbol resolution ────────────────────────────────

    def _py_module_map(self, records: dict[str, FileRecord]) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for rel in records:
            if not rel.lower().endswith((".py", ".pyi")):
                continue
            parts = list(Path(rel).with_suffix("").parts)
            if parts and parts[-1] == "__init__":
                parts = parts[:-1]
            if not parts:
                continue
            dotted = ".".join(parts)
            mapping.setdefault(dotted, rel)
            if parts[0] in ("src", "lib", "app", "python"):
                mapping.setdefault(".".join(parts[1:]), rel)
            for i in range(1, len(parts)):
                mapping.setdefault(".".join(parts[i:]), rel)
        return mapping

    def _resolve_module_file(
        self,
        current_rel: str | None,
        module: str,
        level: int,
        records: dict[str, FileRecord],
    ) -> Path | None:
        module = (module or "").strip()
        parts = [p for p in module.split(".") if p]
        if level and level > 0:
            if current_rel is None:
                return None
            base = (self.root / current_rel).resolve().parent
            for _ in range(max(0, level - 1)):
                base = base.parent
            target = base.joinpath(*parts) if parts else base
            for candidate in (
                target.with_suffix(".py") if target.suffix != ".py" else target,
                target / "__init__.py",
            ):
                if candidate.is_file():
                    return candidate
            return None
        if not parts:
            return None
        module_map = self._py_module_map(records)
        rel = module_map.get(module)
        if rel:
            candidate = (self.root / rel).resolve()
            if candidate.is_file():
                return candidate
        # Filesystem fallback across common source roots.
        roots = [self.root, self.root / "src", self.root / "lib"]
        if current_rel:
            current_dir = (self.root / current_rel).resolve().parent
            roots.extend([current_dir, *list(current_dir.parents)[:4]])
        for root_dir in roots:
            target = root_dir.joinpath(*parts)
            for candidate in (target.with_suffix(".py"), target / "__init__.py"):
                try:
                    if candidate.is_file():
                        return candidate
                except OSError:
                    continue
        return None

    def _py_locations_from_file(
        self,
        file_path: Path,
        symbol_path: str,
        *,
        kind_hint: str = "",
    ) -> list[LspLocation]:
        tree, _source = self._py_parse(file_path)
        if tree is None:
            return []
        query = symbol_path.strip()
        symbols = _collect_py_symbols(tree)
        ql = query.lower()
        matches: list[_PySymbol] = []
        for sym in symbols:
            if sym.full_name.lower() == ql or sym.name.lower() == ql:
                matches.append(sym)
        if not matches:
            for sym in symbols:
                full = sym.full_name.lower()
                if full.endswith("." + ql) or full.endswith("::" + ql):
                    matches.append(sym)
        if not matches and "." in query:
            leaf = _leaf_symbol(query).lower()
            for sym in symbols:
                if sym.name.lower() == leaf:
                    matches.append(sym)
        matches.sort(key=lambda s: (s.line, s.col))
        return [
            LspLocation(
                path=str(file_path),
                line=s.line,
                col=s.col,
                end_line=s.end_line,
                end_col=s.end_col,
                symbol=s.full_name,
                kind=s.kind or kind_hint,
            )
            for s in matches
        ]

    def _resolve_imported_definition(
        self,
        current_file: Path,
        current_rel: str | None,
        imports: list[_PyImport],
        query: str,
        records: dict[str, FileRecord],
    ) -> list[LspLocation]:
        q = query.strip()
        if not q:
            return []
        parts = q.split(".")
        first = parts[0]
        remaining = parts[1:]
        out: list[LspLocation] = []
        for imp in imports:
            if imp.local != first:
                continue
            if imp.kind == "symbol":
                module_file = self._resolve_module_file(
                    current_rel, imp.module, imp.level, records
                )
                symbol_path = ".".join([imp.name, *remaining])
                if module_file is not None:
                    out.extend(self._py_locations_from_file(module_file, symbol_path))
                    if out:
                        return out
                    out.extend(self._py_locations_from_file(module_file, imp.name))
                    if out:
                        return out
                # ``from . import submodule`` — resolve the imported name as a module.
                sub_file = self._resolve_module_file(
                    current_rel,
                    ".".join([p for p in (imp.module, imp.name) if p]),
                    imp.level,
                    records,
                )
                if sub_file is not None:
                    out.append(
                        LspLocation(
                            path=str(sub_file),
                            line=1,
                            col=1,
                            symbol=imp.name,
                            kind="module",
                        )
                    )
                    return out
            else:
                # ``import pkg.mod [as alias]``
                if remaining:
                    module_name = imp.module
                    if len(remaining) > 1:
                        extra = ".".join(remaining[:-1])
                        module_name = f"{module_name}.{extra}" if module_name else extra
                    symbol_name = remaining[-1]
                    module_file = self._resolve_module_file(
                        current_rel, module_name, 0, records
                    )
                    if module_file is not None:
                        locs = self._py_locations_from_file(module_file, symbol_name)
                        if locs:
                            out.extend(locs)
                            return locs
                    # The dotted query's first segment may itself be part of the
                    # module path (``import pkg.helpers`` + ``pkg.helpers.fn``).
                    if imp.module.startswith(first + "."):
                        combined = imp.module + ("." + ".".join(remaining) if remaining else "")
                        module_file = self._resolve_module_file(
                            current_rel, combined, 0, records
                        )
                        if module_file is not None:
                            out.append(
                                LspLocation(
                                    path=str(module_file),
                                    line=1,
                                    col=1,
                                    symbol=combined.rsplit(".", 1)[-1],
                                    kind="module",
                                )
                            )
                            return out
                else:
                    module_file = self._resolve_module_file(
                        current_rel, imp.module, 0, records
                    )
                    if module_file is not None:
                        return [
                            LspLocation(
                                path=str(module_file),
                                line=1,
                                col=1,
                                symbol=imp.module.rsplit(".", 1)[-1],
                                kind="module",
                            )
                        ]
        return out

    # ── definition ───────────────────────────────────────────────────────

    def definition(
        self,
        path: str | Path | None = None,
        line: int | None = None,
        col: int | None = None,
        *,
        symbol: str | None = None,
    ) -> list[LspLocation]:
        """Resolve local / imported / workspace definitions."""
        try:
            records = self._records()
            query = (symbol or "").strip()
            if path is not None:
                file_path = self.resolve_path(path)
                if not file_path.is_file():
                    return []
                rel = self.rel_path(file_path)
                if file_path.suffix.lower() == ".py":
                    tree, source = self._py_parse(file_path)
                    if not query:
                        if line is None:
                            return []
                        query = _identifier_at(source, int(line), int(col or 1)) or ""
                    if not query:
                        return []
                    # 1. Local definitions in the current file.
                    locs = self._py_locations_from_file(file_path, query)
                    if locs:
                        return locs
                    # 2. Imported definitions.
                    if tree is not None:
                        imports = _collect_py_imports(tree)
                        locs = self._resolve_imported_definition(
                            file_path, rel, imports, query, records
                        )
                        if locs:
                            return locs
                else:
                    source = self._read_text(file_path)
                    if not query:
                        if line is None:
                            return []
                        query = _identifier_at(source, int(line), int(col or 1)) or ""
                    if not query:
                        return []
                    rec = extract_file_record(source, rel or file_path.name)
                    locs = self._non_python_locations(file_path, source, rec, query)
                    if locs:
                        return locs
                    locs = self._non_python_import_definition(file_path, source, query, records)
                    if locs:
                        return locs
            if not query:
                return []
            # 3. Workspace symbol lookup by name / dotted path.
            return self._workspace_definition_locations(query, records)
        except Exception:
            return []

    def _non_python_locations(
        self, file_path: Path, source: str, rec: FileRecord, query: str
    ) -> list[LspLocation]:
        ql = query.lower()
        leaf = _leaf_symbol(query).lower()
        matches: list[Symbol] = []
        for sym in rec.symbols:
            full = sym.full_name.lower()
            if full == ql or sym.name.lower() == ql:
                matches.append(sym)
        if not matches:
            for sym in rec.symbols:
                full = sym.full_name.lower()
                if full.endswith("." + ql) or full.endswith("::" + ql) or sym.name.lower() == leaf:
                    matches.append(sym)
        return [
            LspLocation(
                path=str(file_path),
                line=sym.line,
                col=_name_col_in_line(source, sym.line, sym.name),
                end_line=sym.end_line,
                end_col=_name_col_in_line(source, sym.end_line, sym.name)
                if sym.end_line != sym.line
                else _name_col_in_line(source, sym.line, sym.name) + len(sym.name),
                symbol=sym.full_name,
                kind=sym.kind,
            )
            for sym in matches
        ]

    def _non_python_import_definition(
        self,
        file_path: Path,
        source: str,
        query: str,
        records: dict[str, FileRecord],
    ) -> list[LspLocation]:
        leaf = _leaf_symbol(query)
        base = file_path.parent
        for match in _JS_IMPORT_RE.finditer(source):
            spec = match.group(1).strip()
            if not spec.startswith((".", "/")):
                continue
            target = (base / spec).resolve() if not spec.startswith("/") else Path(spec)
            candidates: list[Path] = []
            if target.suffix:
                candidates.append(target)
            else:
                for ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"):
                    candidates.append(Path(str(target) + ext))
                for ext in (".ts", ".tsx", ".js", ".jsx"):
                    candidates.append(target / f"index{ext}")
            for candidate in candidates:
                if not candidate.is_file():
                    continue
                text = self._read_text(candidate)
                rel = self.rel_path(candidate)
                rec = extract_file_record(text, rel or candidate.name)
                locs = self._non_python_locations(candidate, text, rec, leaf)
                if locs:
                    return locs
        return []

    def _workspace_definition_locations(
        self, query: str, records: dict[str, FileRecord]
    ) -> list[LspLocation]:
        ql = query.strip().lower()
        leaf = _leaf_symbol(query).lower()
        scored: list[tuple[float, str, Symbol]] = []
        for rel, rec in records.items():
            for sym in rec.symbols:
                name_l = sym.name.lower()
                full_l = sym.full_name.lower()
                if full_l == ql or name_l == ql:
                    score = 100.0
                elif full_l.endswith("." + ql) or full_l.endswith("::" + ql):
                    score = 95.0
                elif name_l == leaf:
                    score = 90.0
                else:
                    continue
                scored.append((score + rec.pagerank * 0.01, rel, sym))
        scored.sort(key=lambda item: (-item[0], item[1], item[2].line))
        out: list[LspLocation] = []
        seen: set[tuple[str, int, str]] = set()
        for _score, rel, sym in scored[:50]:
            file_path = (self.root / rel).resolve()
            col = 1
            end_col = 0
            if rel.lower().endswith((".py", ".pyi")):
                tree, _source = self._py_parse(file_path)
                if tree is not None:
                    for py_sym in _collect_py_symbols(tree):
                        if py_sym.name == sym.name and py_sym.line == sym.line:
                            col = py_sym.col
                            end_col = py_sym.end_col
                            break
            else:
                try:
                    text = self._read_text(file_path)
                    col = _name_col_in_line(text, sym.line, sym.name)
                except Exception:
                    pass
            key = (rel, sym.line, sym.full_name)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                LspLocation(
                    path=str(file_path),
                    line=sym.line,
                    col=col,
                    end_line=sym.end_line,
                    end_col=end_col or col,
                    symbol=sym.full_name,
                    kind=sym.kind,
                )
            )
        return out

    # ── references ───────────────────────────────────────────────────────

    def references(
        self,
        symbol: str | None = None,
        path: str | Path | None = None,
        line: int | None = None,
        col: int | None = None,
        *,
        limit: int = 100,
    ) -> list[LspLocation]:
        """Find references to *symbol* (or identifier at path:line:col) workspace-wide.

        Accepts either ``references("name")`` / ``references(symbol="name")`` or
        the positional position form ``references(path, line, col)``.
        """
        if (
            isinstance(path, int)
            and isinstance(line, int)
            and col is None
            and symbol is not None
        ):
            symbol, path, line, col = None, symbol, path, line
        try:
            records = self._records()
            query = (symbol or "").strip()
            if not query and path is not None:
                file_path = self.resolve_path(path)
                if not file_path.is_file():
                    return []
                source = self._read_text(file_path)
                if line is not None:
                    query = _identifier_at(source, int(line), int(col or 1)) or ""
            if not query:
                return []
            leaf = _leaf_symbol(query)
            if not leaf:
                return []
            max_results = max(1, min(int(limit or 100), 1000))
            results: list[LspLocation] = []
            seen: set[tuple[str, int, int]] = set()

            def add(file_path: Path, lineno: int, colno: int, kind: str) -> None:
                key = (str(file_path), lineno, colno)
                if key in seen:
                    return
                seen.add(key)
                results.append(
                    LspLocation(
                        path=str(file_path),
                        line=lineno,
                        col=colno,
                        symbol=query,
                        kind=kind,
                    )
                )

            files: list[tuple[str, Path]] = []
            for rel in sorted(records):
                candidate = (self.root / rel).resolve()
                if candidate.is_file():
                    files.append((rel, candidate))
            # The explicitly queried file may not be indexed yet.
            if path is not None:
                target = self.resolve_path(path)
                if target.is_file() and not any(p == target for _, p in files):
                    files.append((self.rel_path(target) or target.name, target))

            pattern = re.compile(rf"\b{re.escape(leaf)}\b")
            for rel, file_path in files:
                if len(results) >= max_results:
                    break
                suffix = file_path.suffix.lower()
                if suffix in (".py", ".pyi"):
                    tree, source = self._py_parse(file_path)
                    occurrences: list[tuple[int, int, str]] = []
                    if tree is not None:
                        for node in ast.walk(tree):
                            if isinstance(node, ast.Name) and node.id == leaf:
                                occurrences.append(
                                    (node.lineno, node.col_offset + 1, "reference")
                                )
                            elif isinstance(node, ast.Attribute) and node.attr == leaf:
                                end_col = getattr(node, "end_col_offset", 0) or 0
                                occurrences.append(
                                    (node.lineno, max(1, end_col - len(leaf) + 1), "reference")
                                )
                            elif isinstance(
                                node,
                                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                            ) and node.name == leaf:
                                occurrences.append(
                                    (node.lineno, node.col_offset + 1, "definition")
                                )
                            elif isinstance(node, ast.ImportFrom):
                                for alias in node.names:
                                    if (alias.asname or alias.name) == leaf or alias.name == leaf:
                                        occurrences.append(
                                            (
                                                getattr(alias, "lineno", node.lineno),
                                                getattr(alias, "col_offset", node.col_offset) + 1,
                                                "import",
                                            )
                                        )
                            elif isinstance(node, ast.Import):
                                for alias in node.names:
                                    if (alias.asname or alias.name.split(".")[-1]) == leaf:
                                        occurrences.append(
                                            (
                                                getattr(alias, "lineno", node.lineno),
                                                getattr(alias, "col_offset", node.col_offset) + 1,
                                                "import",
                                            )
                                        )
                        if not occurrences:
                            for lineno, text_line in enumerate(source.splitlines(), 1):
                                for match in pattern.finditer(text_line):
                                    occurrences.append((lineno, match.start() + 1, "reference"))
                    else:
                        for lineno, text_line in enumerate(source.splitlines(), 1):
                            for match in pattern.finditer(text_line):
                                occurrences.append((lineno, match.start() + 1, "reference"))
                    for lineno, colno, kind in sorted(occurrences):
                        if len(results) >= max_results:
                            break
                        add(file_path, lineno, colno, kind)
                else:
                    rec = records.get(rel)
                    potential = True
                    if rec is not None:
                        potential = (
                            leaf in rec.identifiers
                            or leaf in rec.calls
                            or any(
                                sym.name == leaf or sym.full_name.endswith("." + leaf)
                                for sym in rec.symbols
                            )
                        )
                    if not potential:
                        continue
                    source = self._read_text(file_path)
                    for lineno, text_line in enumerate(source.splitlines(), 1):
                        for match in pattern.finditer(text_line):
                            add(file_path, lineno, match.start() + 1, "reference")
                            if len(results) >= max_results:
                                break
                        if len(results) >= max_results:
                            break
            results.sort(key=lambda loc: (loc.path, loc.line, loc.col))
            return results[:max_results]
        except Exception:
            return []

    # ── hover ────────────────────────────────────────────────────────────

    def hover(
        self,
        path: str | Path | None = None,
        line: int | None = None,
        col: int | None = None,
        *,
        symbol: str | None = None,
    ) -> LspHover | None:
        """Return signature + type annotations + docstring for a symbol."""
        try:
            records = self._records()
            query = (symbol or "").strip()
            file_path: Path | None = None
            rel: str | None = None
            source = ""
            tree: ast.Module | None = None
            if path is not None:
                file_path = self.resolve_path(path)
                if not file_path.is_file():
                    return None
                rel = self.rel_path(file_path)
                if file_path.suffix.lower() in (".py", ".pyi"):
                    tree, source = self._py_parse(file_path)
                else:
                    source = self._read_text(file_path)
                if not query and line is not None:
                    query = _identifier_at(source, int(line), int(col or 1)) or ""
            if not query:
                return None
            # 1. Local Python definition.
            if file_path is not None and tree is not None:
                hover = self._py_hover_from_file(file_path, tree, query)
                if hover is not None:
                    return hover
                # 2. Imported Python symbol.
                imports = _collect_py_imports(tree)
                locs = self._resolve_imported_definition(
                    file_path, rel, imports, query, records
                )
                for loc in locs:
                    target = Path(loc.path)
                    if target.suffix.lower() in (".py", ".pyi") and target.is_file():
                        target_tree, _src = self._py_parse(target)
                        if target_tree is not None:
                            hover = self._py_hover_from_file(
                                target, target_tree, loc.symbol or query
                            )
                            if hover is not None:
                                return hover
                    else:
                        text = self._read_text(target)
                        rec = extract_file_record(text, self.rel_path(target) or target.name)
                        hover = self._record_hover(target, text, rec, loc.symbol or query)
                        if hover is not None:
                            return hover
            # 3. Local non-Python definition.
            if file_path is not None and tree is None and source:
                rec = extract_file_record(source, rel or file_path.name)
                hover = self._record_hover(file_path, source, rec, query)
                if hover is not None:
                    return hover
                locs = self._non_python_import_definition(file_path, source, query, records)
                for loc in locs:
                    target = Path(loc.path)
                    text = self._read_text(target)
                    rec = extract_file_record(text, self.rel_path(target) or target.name)
                    hover = self._record_hover(target, text, rec, loc.symbol or query)
                    if hover is not None:
                        return hover
            # 4. Workspace Python definition.
            locs = self._workspace_definition_locations(query, records)
            for loc in locs:
                target = Path(loc.path)
                if target.suffix.lower() in (".py", ".pyi") and target.is_file():
                    target_tree, _src = self._py_parse(target)
                    if target_tree is not None:
                        hover = self._py_hover_from_file(
                            target, target_tree, loc.symbol or query
                        )
                        if hover is not None:
                            return hover
                else:
                    text = self._read_text(target)
                    rec = extract_file_record(text, self.rel_path(target) or target.name)
                    hover = self._record_hover(target, text, rec, loc.symbol or query)
                    if hover is not None:
                        return hover
            return None
        except Exception:
            return None

    def _py_hover_from_file(
        self, file_path: Path, tree: ast.Module, query: str
    ) -> LspHover | None:
        symbols = _collect_py_symbols(tree)
        ql = query.strip().lower()
        leaf = _leaf_symbol(query).lower()
        candidates: list[_PySymbol] = []
        for sym in symbols:
            if sym.full_name.lower() == ql or sym.name.lower() == ql:
                candidates.append(sym)
        if not candidates:
            for sym in symbols:
                if sym.full_name.lower().endswith("." + ql) or sym.name.lower() == leaf:
                    candidates.append(sym)
        if not candidates:
            return None
        sym = candidates[0]
        lines: list[str] = []
        header = sym.signature or f"{sym.kind} {sym.name}"
        for dec in sym.decorators:
            lines.append(f"@{dec}")
        lines.append(header)
        body = "\n".join(lines)
        parts = [f"```python\n{body}\n```"]
        if sym.doc:
            parts.append(sym.doc.strip()[:600])
        return LspHover(
            contents="\n\n".join(parts),
            path=str(file_path),
            line=sym.line,
            col=sym.col,
            symbol=sym.full_name,
        )

    def _record_hover(
        self, file_path: Path, source: str, rec: FileRecord, query: str
    ) -> LspHover | None:
        ql = query.strip().lower()
        leaf = _leaf_symbol(query).lower()
        matches: list[Symbol] = []
        for sym in rec.symbols:
            full = sym.full_name.lower()
            if full == ql or sym.name.lower() == ql:
                matches.append(sym)
        if not matches:
            for sym in rec.symbols:
                if sym.name.lower() == leaf or sym.full_name.lower().endswith("." + ql):
                    matches.append(sym)
        if not matches:
            return None
        sym = matches[0]
        lang = detect_language(rec.rel_path) or "text"
        body = sym.signature or f"{sym.kind} {sym.name}"
        parts = [f"```{lang}\n{body}\n```"]
        if sym.doc:
            parts.append(sym.doc.strip()[:600])
        return LspHover(
            contents="\n\n".join(parts),
            path=str(file_path),
            line=sym.line,
            col=_name_col_in_line(source, sym.line, sym.name),
            symbol=sym.full_name,
        )

    # ── call graph ───────────────────────────────────────────────────────

    def _python_functions(self, records: dict[str, FileRecord]) -> list[_PyFunctionInfo]:
        functions: list[_PyFunctionInfo] = []
        for rel in sorted(records):
            if not rel.lower().endswith((".py", ".pyi")):
                continue
            file_path = (self.root / rel).resolve()
            tree, _source = self._py_parse(file_path)
            if tree is None:
                continue
            functions.extend(_collect_py_functions(tree, str(file_path), rel))
        return functions

    @staticmethod
    def _match_functions(
        functions: list[_PyFunctionInfo],
        query: str,
        *,
        preferred_path: str | None = None,
    ) -> list[_PyFunctionInfo]:
        ql = query.strip().lower()
        if not ql:
            return []
        leaf = _leaf_symbol(query).lower()
        exact_full = [f for f in functions if f.full_name.lower() == ql]
        exact_name = [f for f in functions if f.name.lower() == ql or f.name.lower() == leaf]
        suffix = [
            f
            for f in functions
            if f.full_name.lower().endswith("." + ql) or f.full_name.lower().endswith("." + leaf)
        ]
        matches = exact_full or suffix or exact_name
        if preferred_path and len(matches) > 1:
            preferred = [f for f in matches if f.path == preferred_path]
            if preferred:
                matches = preferred
        # Prefer top-level functions over nested duplicate names deterministically.
        matches.sort(key=lambda f: (f.path, f.line, f.full_name))
        return matches

    def call_graph(
        self,
        symbol: str | None = None,
        *,
        direction: str = "both",
        depth: int = 2,
        path: str | Path | None = None,
        line: int | None = None,
        col: int | None = None,
    ) -> dict[str, Any]:
        """Build a callers/callees graph from AST call sites."""
        records = self._records()
        max_depth = max(1, min(int(depth or 1), 6))
        max_nodes = 60
        direction = direction if direction in ("both", "callers", "callees") else "both"
        query = (symbol or "").strip()
        target: _PyFunctionInfo | None = None
        preferred_path: str | None = None
        functions = self._python_functions(records)
        try:
            if path is not None:
                file_path = self.resolve_path(path)
                preferred_path = str(file_path)
                if file_path.suffix.lower() in (".py", ".pyi"):
                    tree, source = self._py_parse(file_path)
                    if tree is not None:
                        file_functions = _collect_py_functions(
                            tree, str(file_path), self.rel_path(file_path) or file_path.name
                        )
                        if line is not None:
                            containing = [
                                f
                                for f in file_functions
                                if f.line <= int(line) <= f.end_line
                            ]
                            if containing:
                                containing.sort(key=lambda f: (f.end_line - f.line, f.line))
                                target = containing[0]
                        if target is None and not query and line is not None:
                            query = _identifier_at(source, int(line), int(col or 1)) or ""
                        if target is None and query:
                            matches = self._match_functions(
                                file_functions, query, preferred_path=str(file_path)
                            )
                            if matches:
                                target = matches[0]
            if target is None and query:
                matches = self._match_functions(
                    functions, query, preferred_path=preferred_path
                )
                if matches:
                    target = matches[0]
        except Exception:
            target = None
        if target is None:
            return {
                "symbol": query,
                "direction": direction,
                "depth": max_depth,
                "found": False,
                "definition": None,
                "callers": [],
                "callees": [],
            }

        definition = {
            "path": target.path,
            "line": target.line,
            "col": target.col,
            "symbol": target.full_name,
        }
        callers: list[dict[str, Any]] = []
        callees: list[dict[str, Any]] = []

        # Clean lookup: lowercase bare name and full name -> functions.
        by_name: dict[str, list[_PyFunctionInfo]] = {}
        for func in functions:
            by_name.setdefault(func.name.lower(), []).append(func)
            by_name.setdefault(func.full_name.lower(), []).append(func)

        def resolve_callee(caller: _PyFunctionInfo, leaf: str) -> _PyFunctionInfo | None:
            key = leaf.lower()
            candidates = by_name.get(key, [])
            if caller.parent:
                same_parent = [
                    f
                    for f in candidates
                    if f.full_name.lower() == f"{caller.parent}.{key}"
                ]
                if same_parent:
                    return same_parent[0]
            same_file = [f for f in candidates if f.path == caller.path]
            if same_file:
                return same_file[0]
            if candidates:
                return candidates[0]
            return None

        def expand_forward(start: _PyFunctionInfo) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            seen: set[tuple[str, int, int, int]] = set()
            queue: list[tuple[_PyFunctionInfo, int]] = [(start, 1)]
            visited_funcs: set[str] = {start.full_name + "@" + start.path}
            while queue and len(out) < max_nodes:
                current, hop = queue.pop(0)
                if hop > max_depth:
                    continue
                for callee_name, call_line, call_col in current.calls:
                    resolved = resolve_callee(current, callee_name)
                    entry: dict[str, Any] = {
                        "symbol": resolved.full_name if resolved else callee_name,
                        "name": callee_name,
                        "path": resolved.path if resolved else current.path,
                        "line": resolved.line if resolved else call_line,
                        "col": resolved.col if resolved else call_col,
                        "hop": hop,
                        "resolved": resolved is not None,
                        "call_site": {
                            "path": current.path,
                            "line": call_line,
                            "col": call_col,
                        },
                    }
                    key = (entry["symbol"], entry["path"], entry["line"], hop)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(entry)
                    if len(out) >= max_nodes:
                        break
                    if resolved is not None and hop < max_depth:
                        ident = resolved.full_name + "@" + resolved.path
                        if ident not in visited_funcs:
                            visited_funcs.add(ident)
                            queue.append((resolved, hop + 1))
            return out

        def expand_backward(start: _PyFunctionInfo) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            seen: set[tuple[str, str, int, int]] = set()
            frontier: list[tuple[_PyFunctionInfo, int]] = [(start, 1)]
            visited_funcs: set[str] = {start.full_name + "@" + start.path}
            while frontier and len(out) < max_nodes:
                current, hop = frontier.pop(0)
                if hop > max_depth:
                    continue
                leaf = current.name.lower()
                for caller in functions:
                    caller_id = caller.full_name + "@" + caller.path
                    if caller_id == current.full_name + "@" + current.path:
                        continue
                    if caller_id in visited_funcs:
                        continue
                    matched_calls = [
                        (name, call_line, call_col)
                        for name, call_line, call_col in caller.calls
                        if name.lower() == leaf
                    ]
                    if not matched_calls:
                        continue
                    # Avoid cross-class method-name collisions on hop > 1 analysis:
                    # keep all matching call sites; consumers see the symbol path.
                    for _name, call_line, call_col in matched_calls[:3]:
                        entry = {
                            "symbol": caller.full_name,
                            "path": caller.path,
                            "line": caller.line,
                            "col": caller.col,
                            "hop": hop,
                            "resolved": True,
                            "call_site": {
                                "path": caller.path,
                                "line": call_line,
                                "col": call_col,
                            },
                        }
                        key = (entry["symbol"], entry["path"], entry["line"], hop)
                        if key in seen:
                            continue
                        seen.add(key)
                        out.append(entry)
                        if len(out) >= max_nodes:
                            break
                    if len(matched_calls):
                        if caller_id not in visited_funcs:
                            visited_funcs.add(caller_id)
                            if hop < max_depth:
                                frontier.append((caller, hop + 1))
                    if len(out) >= max_nodes:
                        break
            return out

        if direction in ("both", "callees"):
            callees = expand_forward(target)
        if direction in ("both", "callers"):
            callers = expand_backward(target)
        return {
            "symbol": target.full_name,
            "direction": direction,
            "depth": max_depth,
            "found": True,
            "definition": definition,
            "callers": callers,
            "callees": callees,
        }

    # ── workspace symbols ────────────────────────────────────────────────

    def workspace_symbols(self, query: str = "", limit: int = 20) -> list[WorkspaceSymbol]:
        """Ranked symbol lookup across indexed workspace files (rapidfuzz)."""
        try:
            records = self._records()
            max_results = max(1, min(int(limit or 20), 200))
            q = (query or "").strip()
            ql = q.lower()
            scored: list[tuple[float, float, str, Symbol]] = []
            for rel, rec in records.items():
                for sym in rec.symbols:
                    name_l = sym.name.lower()
                    full_l = sym.full_name.lower()
                    if not ql:
                        score = 1.0
                    else:
                        if name_l == ql or full_l == ql:
                            score = 100.0
                        elif name_l.startswith(ql) or full_l.startswith(ql):
                            score = 92.0
                        elif ql in name_l or ql in full_l:
                            score = 85.0
                        elif ql in rel.lower():
                            score = 70.0
                        else:
                            score = max(
                                float(fuzz.WRatio(ql, name_l)),
                                float(fuzz.partial_ratio(ql, full_l)),
                            )
                            if score < 55.0:
                                continue
                    scored.append((score, rec.pagerank, rel, sym))
            scored.sort(key=lambda item: (-item[0], -item[1], item[2], item[3].line))
            out: list[WorkspaceSymbol] = []
            for score, _pagerank, rel, sym in scored[:max_results]:
                file_path = (self.root / rel).resolve()
                col = 1
                if rel.lower().endswith((".py", ".pyi")):
                    tree, _source = self._py_parse(file_path)
                    if tree is not None:
                        for py_sym in _collect_py_symbols(tree):
                            if py_sym.name == sym.name and py_sym.line == sym.line:
                                col = py_sym.col
                                break
                else:
                    try:
                        text = self._read_text(file_path)
                        col = _name_col_in_line(text, sym.line, sym.name)
                    except Exception:
                        pass
                out.append(
                    WorkspaceSymbol(
                        name=sym.name,
                        kind=sym.kind,
                        path=str(file_path),
                        line=sym.line,
                        col=col,
                        container=rel,
                        full_name=sym.full_name,
                        score=round(float(score), 3),
                    )
                )
            return out
        except Exception:
            return []

    # ── async wrappers (run all CPU/IO off the event loop) ───────────────

    async def adiagnostics(
        self,
        path: str | Path,
        *,
        text: str | None = None,
        run_external: bool = True,
    ) -> list[Diagnostic]:
        return await asyncio.to_thread(
            self.diagnostics, path, text=text, run_external=run_external
        )

    async def adefinition(
        self,
        path: str | Path | None = None,
        line: int | None = None,
        col: int | None = None,
        *,
        symbol: str | None = None,
    ) -> list[LspLocation]:
        return await asyncio.to_thread(
            self.definition, path, line, col, symbol=symbol
        )

    async def areferences(
        self,
        symbol: str | None = None,
        path: str | Path | None = None,
        line: int | None = None,
        col: int | None = None,
        *,
        limit: int = 100,
    ) -> list[LspLocation]:
        return await asyncio.to_thread(
            self.references, symbol, path, line, col, limit=limit
        )

    async def ahover(
        self,
        path: str | Path | None = None,
        line: int | None = None,
        col: int | None = None,
        *,
        symbol: str | None = None,
    ) -> LspHover | None:
        return await asyncio.to_thread(self.hover, path, line, col, symbol=symbol)

    async def acall_graph(
        self,
        symbol: str | None = None,
        *,
        direction: str = "both",
        depth: int = 2,
        path: str | Path | None = None,
        line: int | None = None,
        col: int | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.call_graph,
            symbol,
            direction=direction,
            depth=depth,
            path=path,
            line=line,
            col=col,
        )

    async def aworkspace_symbols(self, query: str = "", limit: int = 20) -> list[WorkspaceSymbol]:
        return await asyncio.to_thread(self.workspace_symbols, query, limit)


def format_diagnostic(diagnostic: Diagnostic) -> str:
    """Render one diagnostic as ``path:line:col: [code] message``."""
    code = f" [{diagnostic.code}]" if diagnostic.code else ""
    return f"{diagnostic.path}:{diagnostic.line}:{diagnostic.col}:{code} {diagnostic.message}"


#: Convenience alias matching the plan's "fallback intelligence engine" name.
FallbackEngine = FallbackIntelligence


__all__ = ["FallbackIntelligence", "FallbackEngine", "Diagnostic", "format_diagnostic"]
