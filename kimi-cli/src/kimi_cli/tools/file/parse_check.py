"""Per-language syntax checkers for edit/write blackbox detection."""

from __future__ import annotations

import ast
import contextlib
import os
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import regex as re

from kimi_cli.tools.file.check_fmt import (
    check_json_text,
    check_toml_text,
    check_xml_text,
    check_yaml_text,
)


def source_parses(text: str, file_path: str | Path) -> bool:
    """Return True when `text` parses for the language implied by `file_path`.

    Unknown/unsupported languages return True so we never false-positive a
    parse failure for a file we cannot check.
    """
    suffix = Path(file_path).suffix.lower()

    if suffix == ".py":
        try:
            # Silence SyntaxWarning (e.g. invalid escape sequences like "\g"
            # in the checked text): the parse guard runs in the background of
            # an edit call, and those warnings must not leak into tool output.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                ast.parse(text, filename=str(file_path))
            return True
        except SyntaxError:
            return False

    if suffix == ".json":
        return check_json_text(text) is None

    if suffix in (".yaml", ".yml"):
        return check_yaml_text(text) is None

    if suffix == ".toml":
        return check_toml_text(text) is None

    if suffix == ".xml":
        return check_xml_text(text) is None

    if suffix in (".js", ".mjs", ".cjs"):
        return _js_source_parses(text, Path(file_path))

    if suffix in (".ts", ".tsx"):
        return _ts_source_parses(text, Path(file_path))

    # Unknown / non-source files are not checked.
    return True


_node_available: bool | None = None


def _js_source_parses(text: str, file_path: Path) -> bool:
    """Optional `node --check` subprocess checker for JavaScript files.

    If `node` is not on PATH, the checker degrades to True (cannot prove failure).
    All subprocess failures are treated as "cannot prove a parse failure".
    """
    global _node_available  # noqa: PLW0603
    if _node_available is None:
        _node_available = shutil.which("node") is not None
    if not _node_available:
        return True

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=file_path.suffix,
            prefix="node_check_",
            delete=False,
        ) as tmp:
            tmp.write(text)
            tmp_path = tmp.name
    except OSError:
        return True

    try:
        result = subprocess.run(
            ["node", "--check", tmp_path],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return True
    finally:
        with contextlib.suppress(OSError):
            Path(tmp_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# TypeScript / TSX parse checking
# ---------------------------------------------------------------------------
#
# Checking runs on every edit/write of a .ts/.tsx file, so the toolchain probe
# is cached once per process.  Candidate checkers are probed with a known-valid
# AND a known-invalid snippet before being trusted: a broken/unsupported
# checker (e.g. ``node --check`` on a Node version that does not strip types)
# must never produce a false parse failure.
#
# When no external toolchain is available we fall back to a strictly
# zero-false-positive balance scanner: it only reports failure when a clean,
# unambiguous scan finds mismatched/unclosed brackets.  Any ambiguity (regex
# vs division, unterminated string/template/comment, JSX text quirks) makes it
# return True ("cannot prove failure") instead of false-positiveing valid code.

_TS_PROBE_TIMEOUT_SECONDS = 5
_TS_VALID_SOURCE = "const x: number = 1;\nexport {};\n"
_TS_INVALID_SOURCE = "function broken( {\n  const y: number = ;\n"
_TSX_VALID_SOURCE = "const x: number = 1;\nconst el = <div>ok</div>;\nexport {};\n"
_TSX_INVALID_SOURCE = "function broken( {\n  const el = <div>ok</div>;\n"

# Parse-only TypeScript check via the `typescript` package's own parser
# (ts.createSourceFile parseDiagnostics).  Never type-checks, never emits, and
# never executes the user's code.
_TYPESCRIPT_PARSE_SCRIPT = r"""
const fs = require('fs');
const path = require('path');
const file = process.env.KIMI_TS_FILE;
if (!file) process.exit(2);
const searchPaths = (process.env.KIMI_TS_PATHS || '')
  .split(path.delimiter)
  .filter(Boolean);
let ts;
try {
  const resolved = require.resolve('typescript', {
    paths: searchPaths.length ? searchPaths : undefined,
  });
  ts = require(resolved);
} catch (e) {
  process.exit(2);
}
try {
  const text = fs.readFileSync(file, 'utf8');
  const isTsx = process.env.KIMI_TS_TSX === '1';
  const scriptKind = isTsx
    ? (ts.ScriptKind && ts.ScriptKind.TSX) || 4
    : (ts.ScriptKind && ts.ScriptKind.TS) || 3;
  const sf = ts.createSourceFile(
    file, text, ts.ScriptTarget.Latest, true, scriptKind
  );
  const diags = sf.parseDiagnostics || [];
  if (diags.length > 0) {
    const d = diags[0];
    let where = '';
    if (d.start != null && sf.getLineAndCharacterOfPosition) {
      const pos = sf.getLineAndCharacterOfPosition(d.start);
      where = ` (${pos.line + 1}:${pos.character + 1})`;
    }
    process.stderr.write(`TS${d.code || ''}: ${d.messageText}${where}\n`);
    process.exit(1);
  }
  process.exit(0);
} catch (e) {
  process.exit(2);
}
"""

_TS_TOOLCHAIN_TIMEOUT = _TS_PROBE_TIMEOUT_SECONDS

# (kind, executable) once probed; None when no usable toolchain exists.
_ts_toolchain: tuple[str, str] | None = None
_ts_toolchain_probed: bool = False


def _run_probe(
    argv: list[str],
    *,
    input_text: str | None = None,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            argv,
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_TS_TOOLCHAIN_TIMEOUT,
            check=False,
            cwd=cwd,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _write_temp_ts_source(text: str, suffix: str) -> str | None:
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=suffix,
            prefix="ts_check_",
            delete=False,
        ) as tmp:
            tmp.write(text)
            return tmp.name
    except OSError:
        return None


def _ts_search_paths(file_path: Path) -> list[str]:
    """Directories node's ``require.resolve('typescript', {paths})`` searches.

    Includes the edited file's ancestors and cwd (local ``node_modules``), plus
    the install directories of any ``ts-node`` / ``tsc`` binary on PATH so the
    ``typescript`` package bundled with ts-node is found as well.
    """
    search_dirs: list[str] = []

    def add(base: Path) -> None:
        with contextlib.suppress(OSError):
            for candidate in (base, *base.parents[:7]):
                path_str = str(candidate)
                if path_str not in search_dirs:
                    search_dirs.append(path_str)

    add(file_path.parent)
    add(Path.cwd())
    for name in ("ts-node", "tsc"):
        exe = shutil.which(name)
        if not exe:
            continue
        with contextlib.suppress(OSError):
            add(Path(exe).resolve().parent)
    return search_dirs


def _probe_typescript_package(file_path: Path) -> str | None:
    node = shutil.which("node")
    if not node:
        return None
    env = dict(os.environ)
    env["KIMI_TS_PATHS"] = os.pathsep.join(_ts_search_paths(file_path))
    for source, suffix, is_tsx, expect_ok in (
        (_TS_VALID_SOURCE, ".ts", "0", True),
        (_TS_INVALID_SOURCE, ".ts", "0", False),
        (_TSX_VALID_SOURCE, ".tsx", "1", True),
        (_TSX_INVALID_SOURCE, ".tsx", "1", False),
    ):
        tmp_path = _write_temp_ts_source(source, suffix)
        if tmp_path is None:
            return None
        try:
            env["KIMI_TS_FILE"] = tmp_path
            env["KIMI_TS_TSX"] = is_tsx
            result = _run_probe([node, "-e", _TYPESCRIPT_PARSE_SCRIPT], env=env)
        finally:
            with contextlib.suppress(OSError):
                Path(tmp_path).unlink(missing_ok=True)
        if result is None:
            return None
        if result.returncode not in (0, 1):
            # 2 = typescript package unavailable; other crashes are unusable.
            return None
        if (result.returncode == 0) is not expect_ok:
            return None
    return node


def _probe_node_strip_types() -> str | None:
    node = shutil.which("node")
    if not node:
        return None
    for source, expect_ok in ((_TS_VALID_SOURCE, True), (_TS_INVALID_SOURCE, False)):
        tmp_path = _write_temp_ts_source(source, ".ts")
        if tmp_path is None:
            return None
        try:
            result = _run_probe(
                [node, "--experimental-strip-types", "--check", tmp_path]
            )
        finally:
            with contextlib.suppress(OSError):
                Path(tmp_path).unlink(missing_ok=True)
        if result is None:
            return None
        if (result.returncode == 0) is not expect_ok:
            return None
    return node


def _find_local_bin(name: str, file_path: Path) -> str | None:
    exe_names = (f"{name}.cmd", f"{name}.exe", name) if sys_windows() else (name,)
    for base in (file_path.parent, Path.cwd()):
        with contextlib.suppress(OSError):
            for directory in (base, *base.parents):
                bin_dir = directory / "node_modules" / ".bin"
                for exe_name in exe_names:
                    candidate = bin_dir / exe_name
                    if candidate.is_file():
                        return str(candidate)
    return shutil.which(name)


def sys_windows() -> bool:
    return os.name == "nt"


def _tsc_has_syntactic_error(output: str) -> bool:
    return bool(re.search(r"error TS1\d{3}:", output))


def _probe_tsc(file_path: Path) -> str | None:
    tsc = _find_local_bin("tsc", file_path)
    if not tsc:
        return None
    for source, expect_ok in ((_TS_VALID_SOURCE, True), (_TS_INVALID_SOURCE, False)):
        tmp_path = _write_temp_ts_source(source, ".ts")
        if tmp_path is None:
            return None
        try:
            result = _run_probe(
                [
                    tsc,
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
                    tmp_path,
                ]
            )
        finally:
            with contextlib.suppress(OSError):
                Path(tmp_path).unlink(missing_ok=True)
        if result is None:
            return None
        output = f"{result.stdout}\n{result.stderr}"
        has_syntax_error = _tsc_has_syntactic_error(output)
        if has_syntax_error is expect_ok:
            return None
    return tsc


def _probe_esbuild(file_path: Path) -> str | None:
    esbuild = _find_local_bin("esbuild", file_path)
    if not esbuild:
        return None
    for source, loader, expect_ok in (
        (_TS_VALID_SOURCE, "ts", True),
        (_TS_INVALID_SOURCE, "ts", False),
        (_TSX_VALID_SOURCE, "tsx", True),
        (_TSX_INVALID_SOURCE, "tsx", False),
    ):
        result = _run_probe(
            [esbuild, f"--loader={loader}", "--log-level=silent"],
            input_text=source,
        )
        if result is None:
            return None
        if (result.returncode == 0) is not expect_ok:
            return None
    return esbuild


def _probe_swc(file_path: Path) -> str | None:
    swc = _find_local_bin("swc", file_path)
    if not swc:
        return None
    tmp_dir = tempfile.mkdtemp(prefix="swc_probe_")
    try:
        for source, expect_ok in ((_TS_VALID_SOURCE, True), (_TS_INVALID_SOURCE, False)):
            tmp_path = os.path.join(tmp_dir, "probe.ts")
            try:
                Path(tmp_path).write_text(source, encoding="utf-8")
            except OSError:
                return None
            result = _run_probe([swc, tmp_path], cwd=tmp_dir)
            if result is None:
                return None
            if (result.returncode == 0) is not expect_ok:
                return None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return swc


def _detect_ts_toolchain(file_path: Path) -> tuple[str, str] | None:
    # Exact, safe: the typescript package's own parser via node.  Also covers
    # ts-node projects (ts-node depends on the typescript package).
    node = _probe_typescript_package(file_path)
    if node is not None:
        return ("typescript", node)
    # Node >= 22.6 `--experimental-strip-types --check` (.ts only).
    node = _probe_node_strip_types()
    if node is not None:
        return ("node_strip_types", node)
    tsc = _probe_tsc(file_path)
    if tsc is not None:
        return ("tsc", tsc)
    esbuild = _probe_esbuild(file_path)
    if esbuild is not None:
        return ("esbuild", esbuild)
    swc = _probe_swc(file_path)
    if swc is not None:
        return ("swc", swc)
    return None


def _probe_ts_toolchain(file_path: Path) -> tuple[str, str] | None:
    """Return the cached ``(kind, executable)`` TS toolchain, probing once per process."""
    global _ts_toolchain, _ts_toolchain_probed  # noqa: PLW0603
    if _ts_toolchain_probed:
        return _ts_toolchain
    _ts_toolchain_probed = True
    try:
        _ts_toolchain = _detect_ts_toolchain(file_path)
    except Exception:  # noqa: BLE001 — probe failures degrade to the heuristic
        _ts_toolchain = None
    return _ts_toolchain


def _check_typescript_package(
    node: str, text: str, file_path: Path
) -> bool:
    tmp_path = _write_temp_ts_source(text, file_path.suffix)
    if tmp_path is None:
        return True
    env = dict(os.environ)
    env["KIMI_TS_PATHS"] = os.pathsep.join(_ts_search_paths(file_path))
    env["KIMI_TS_FILE"] = tmp_path
    env["KIMI_TS_TSX"] = "1" if file_path.suffix.lower() == ".tsx" else "0"
    try:
        result = _run_probe([node, "-e", _TYPESCRIPT_PARSE_SCRIPT], env=env)
    finally:
        with contextlib.suppress(OSError):
            Path(tmp_path).unlink(missing_ok=True)
    if result is None:
        return True
    if result.returncode == 0:
        return True
    if result.returncode == 1:
        return False
    return True  # 2 = cannot prove a parse failure


def _check_node_strip_types(node: str, text: str, file_path: Path) -> bool:
    if file_path.suffix.lower() == ".tsx":
        # Node's strip-types mode does not parse TSX; fall back to the heuristic.
        return _ts_balance_heuristic(text, is_tsx=True)
    tmp_path = _write_temp_ts_source(text, ".ts")
    if tmp_path is None:
        return True
    try:
        result = _run_probe(
            [node, "--experimental-strip-types", "--check", tmp_path]
        )
    finally:
        with contextlib.suppress(OSError):
            Path(tmp_path).unlink(missing_ok=True)
    if result is None:
        return True
    return result.returncode == 0


def _check_tsc(tsc: str, text: str, file_path: Path) -> bool:
    tmp_path = _write_temp_ts_source(text, file_path.suffix)
    if tmp_path is None:
        return True
    try:
        result = _run_probe(
            [
                tsc,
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
                tmp_path,
            ]
        )
    finally:
        with contextlib.suppress(OSError):
            Path(tmp_path).unlink(missing_ok=True)
    if result is None:
        return True
    output = f"{result.stdout}\n{result.stderr}"
    # Type errors (TS2xxx+) are not parse failures; only syntactic errors
    # (TS1xxx) fail the parse guard.
    return not _tsc_has_syntactic_error(output)


def _check_esbuild(esbuild: str, text: str, file_path: Path) -> bool:
    loader = "tsx" if file_path.suffix.lower() == ".tsx" else "ts"
    result = _run_probe(
        [esbuild, f"--loader={loader}", "--log-level=silent"], input_text=text
    )
    if result is None:
        return True
    return result.returncode == 0


def _check_swc(swc: str, text: str, file_path: Path) -> bool:
    tmp_dir = tempfile.mkdtemp(prefix="swc_check_")
    try:
        tmp_path = os.path.join(tmp_dir, "check" + file_path.suffix.lower())
        try:
            Path(tmp_path).write_text(text, encoding="utf-8")
        except OSError:
            return True
        result = _run_probe([swc, tmp_path], cwd=tmp_dir)
        if result is None:
            return True
        return result.returncode == 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _ts_source_parses(text: str, file_path: Path) -> bool:
    """Return True when *text* parses as TypeScript/TSX.

    Uses a probed local/PATH toolchain when available (typescript package
    parser, node strip-types, tsc, esbuild, swc) and otherwise the built-in
    zero-false-positive balance heuristic.
    """
    toolchain = _probe_ts_toolchain(file_path)
    if toolchain is not None:
        kind, executable = toolchain
        if kind == "typescript":
            return _check_typescript_package(executable, text, file_path)
        if kind == "node_strip_types":
            return _check_node_strip_types(executable, text, file_path)
        if kind == "tsc":
            return _check_tsc(executable, text, file_path)
        if kind == "esbuild":
            return _check_esbuild(executable, text, file_path)
        if kind == "swc":
            return _check_swc(executable, text, file_path)
    return _ts_balance_heuristic(
        text, is_tsx=file_path.suffix.lower() == ".tsx"
    )


_EXPR_PREFIX_KEYWORDS = frozenset({
    "return",
    "throw",
    "case",
    "delete",
    "void",
    "typeof",
    "yield",
    "await",
    "new",
    "in",
    "of",
    "instanceof",
    "do",
    "else",
    "export",
    "default",
    "extends",
})
_CONTROL_KEYWORDS = frozenset({"if", "while", "for", "with", "switch", "catch"})
_JSX_NAME_CHARS = frozenset("_$.:-")


def _is_jsx_name_start(ch: str) -> bool:
    return ch.isalpha() or ch in "_$"


def _is_jsx_name_char(ch: str) -> bool:
    return ch.isalnum() or ch in _JSX_NAME_CHARS


class _TSBalanceScanner:
    """Zero-false-positive bracket/string/template balance scanner for TS/TSX.

    Only reports a definite failure (``broken``) for mismatched/unclosed
    brackets found by a clean scan.  Anything the scanner cannot lex
    confidently (unterminated string/template/comment, regex ambiguity, JSX
    edge cases) sets ``uncertain`` and the caller treats the file as valid.
    """

    def __init__(self, text: str, is_tsx: bool) -> None:
        self.text = text
        self.n = len(text)
        self.is_tsx = is_tsx
        self.uncertain = False
        self.broken = False
        # Stack of code bracket closers: ")" / "]" / "}".
        # Parentheses record whether they are a control-flow condition
        # (`if (...)`, `while (...)`, ...), after which a regex/JSX statement
        # can start.
        self.stack: list[tuple[str, bool]] = []

    def _scan_string(self, i: int) -> int:
        quote = self.text[i]
        j = i + 1
        while j < self.n:
            ch = self.text[j]
            if ch == "\\":
                j += 2
                continue
            if ch == quote:
                return j + 1
            if ch in "\r\n":
                # Valid JS strings never contain a raw newline; reaching one
                # means the scanner misread a regex/JSX region -> uncertain.
                self.uncertain = True
                return self.n
            j += 1
        self.uncertain = True
        return self.n

    def _scan_block_comment(self, i: int) -> int:
        end = self.text.find("*/", i + 2)
        if end == -1:
            self.uncertain = True
            return self.n
        return end + 2

    def _scan_line_comment(self, i: int) -> int:
        end = self.text.find("\n", i + 2)
        return self.n if end == -1 else end + 1

    def _scan_regex(self, i: int) -> int | None:
        j = i + 1
        in_class = False
        while j < self.n:
            ch = self.text[j]
            if ch == "\\":
                j += 2
                continue
            if ch in "\r\n":
                return None
            if ch == "[":
                in_class = True
                j += 1
                continue
            if ch == "]":
                in_class = False
                j += 1
                continue
            if ch == "/" and not in_class:
                j += 1
                while j < self.n and (self.text[j].isalnum() or self.text[j] == "_"):
                    j += 1
                return j
            j += 1
        return None

    def _scan_template(self, i: int) -> int:
        """Scan template-literal text starting after the opening backtick."""
        while i < self.n:
            ch = self.text[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "`":
                return i + 1
            if ch == "$" and i + 1 < self.n and self.text[i + 1] == "{":
                i = self.scan_code(i + 2, stop_at_brace=True)
                if self.uncertain or self.broken:
                    return self.n
                continue
            i += 1
        # Unterminated template literal: be conservative (could be JSX text).
        self.uncertain = True
        return self.n

    def _scan_jsx_tag_rest(self, j: int) -> tuple[int, bool]:
        """Scan JSX opening-tag attributes; return (index_after_gt, self_closing)."""
        while j < self.n:
            ch = self.text[j]
            if ch in "\"'":
                # JSX attribute string.
                quote = ch
                j += 1
                while j < self.n:
                    if self.text[j] == "\\":
                        j += 2
                        continue
                    if self.text[j] == quote:
                        j += 1
                        break
                    j += 1
                else:
                    self.uncertain = True
                    return -1, False
                continue
            if ch == "{":
                j = self.scan_code(j + 1, stop_at_brace=True)
                if self.uncertain or self.broken:
                    return -1, False
                continue
            if ch == "/" and j + 1 < self.n and self.text[j + 1] == ">":
                return j + 2, True
            if ch == ">":
                return j + 1, False
            if ch == "<":
                self.uncertain = True
                return -1, False
            j += 1
        self.uncertain = True
        return -1, False

    def _scan_jsx_children(self, j: int, name: str) -> int:
        """Scan JSX children text until the matching closing tag."""
        while j < self.n:
            ch = self.text[j]
            if ch == "<":
                if j + 1 < self.n and self.text[j + 1] == "/":
                    k = j + 2
                    start = k
                    while k < self.n and _is_jsx_name_char(self.text[k]):
                        k += 1
                    close_name = self.text[start:k]
                    while k < self.n and self.text[k] in " \t\r\n":
                        k += 1
                    if k < self.n and self.text[k] == ">" and close_name == name:
                        return k + 1
                    # Mismatched/unparseable closing tag: stay conservative.
                    self.uncertain = True
                    return self.n
                if j + 1 < self.n and self.text[j + 1] == ">":
                    j = self._scan_jsx_element(j)
                    if self.uncertain or self.broken:
                        return self.n
                    continue
                if j + 1 < self.n and _is_jsx_name_start(self.text[j + 1]):
                    j = self._scan_jsx_element(j)
                    if self.uncertain or self.broken:
                        return self.n
                    continue
                self.uncertain = True
                return self.n
            if ch == "{":
                j = self.scan_code(j + 1, stop_at_brace=True)
                if self.uncertain or self.broken:
                    return self.n
                continue
            j += 1
        self.uncertain = True
        return self.n

    def _scan_jsx_element(self, i: int) -> int:
        """Scan a JSX element/fragment starting at '<' (index i)."""
        # Fragment: <>...</>
        if i + 1 < self.n and self.text[i + 1] == ">":
            return self._scan_jsx_children(i + 2, "")
        j = i + 1
        start = j
        while j < self.n and _is_jsx_name_char(self.text[j]):
            j += 1
        if j == start:
            self.uncertain = True
            return self.n
        name = self.text[start:j]
        j, self_closing = self._scan_jsx_tag_rest(j)
        if j < 0:
            return self.n
        if self_closing:
            return j
        return self._scan_jsx_children(j, name)

    def scan_code(self, i: int, *, stop_at_brace: bool = False) -> int:
        """Scan JS/TS code from *i*; return the index where scanning stopped."""
        base_depth = len(self.stack)
        prev = "prefix"  # "prefix" = expression expected; "value" = value just seen
        last_word = ""
        while i < self.n:
            ch = self.text[i]

            if ch in " \t\r\n\f\v":
                i += 1
                continue

            # Comments
            if ch == "/" and i + 1 < self.n:
                nxt = self.text[i + 1]
                if nxt == "/":
                    i = self._scan_line_comment(i)
                    continue
                if nxt == "*":
                    i = self._scan_block_comment(i)
                    if self.uncertain:
                        return self.n
                    continue

            # Strings
            if ch in "\"'":
                i = self._scan_string(i)
                if self.uncertain:
                    return self.n
                prev = "value"
                last_word = ""
                continue

            # Template literals
            if ch == "`":
                i = self._scan_template(i + 1)
                if self.uncertain or self.broken:
                    return self.n
                prev = "value"
                last_word = ""
                continue

            # Regex literal vs division
            if ch == "/":
                if prev == "prefix":
                    end = self._scan_regex(i)
                    if end is None:
                        self.uncertain = True
                        return self.n
                    i = end
                    prev = "value"
                    last_word = ""
                    continue
                # Division operator
                i += 1
                prev = "prefix"
                last_word = ""
                continue

            # Identifiers / keywords
            if ch.isalpha() or ch in "_$":
                j = i + 1
                while j < self.n and (self.text[j].isalnum() or self.text[j] in "_$"):
                    j += 1
                word = self.text[i:j]
                last_word = word
                if word in _EXPR_PREFIX_KEYWORDS or word in _CONTROL_KEYWORDS:
                    prev = "prefix"
                else:
                    prev = "value"
                i = j
                continue

            # Numbers
            if ch.isdigit():
                j = i + 1
                while j < self.n and (
                    self.text[j].isalnum() or self.text[j] in "._"
                ):
                    j += 1
                i = j
                prev = "value"
                last_word = ""
                continue

            # JSX (TSX only): '<' in expression position followed by a name or '>'
            if (
                self.is_tsx
                and ch == "<"
                and prev == "prefix"
                and i + 1 < self.n
                and (_is_jsx_name_start(self.text[i + 1]) or self.text[i + 1] == ">")
            ):
                end = self._scan_jsx_element(i)
                if self.uncertain or self.broken:
                    return self.n
                i = end
                prev = "value"
                last_word = ""
                continue

            # Brackets
            if ch in "([{":
                if ch == "(":
                    is_control = last_word in _CONTROL_KEYWORDS
                    self.stack.append((")", is_control))
                elif ch == "[":
                    self.stack.append(("]", False))
                else:
                    self.stack.append(("}", False))
                i += 1
                prev = "prefix"
                last_word = ""
                continue

            if ch == ")" or ch == "]" or ch == "}":
                if ch == "}" and stop_at_brace and len(self.stack) == base_depth:
                    return i + 1
                if not self.stack or self.stack[-1][0] != ch:
                    self.broken = True
                    return self.n
                _, is_control = self.stack.pop()
                i += 1
                if ch == ")":
                    prev = "prefix" if is_control else "value"
                else:
                    prev = "value"
                last_word = ""
                continue

            # Operators / punctuation
            if ch == "=" and i + 1 < self.n and self.text[i + 1] == ">":
                i += 2
                prev = "prefix"
                last_word = ""
                continue
            if ch in "+-" and i + 1 < self.n and self.text[i + 1] == ch:
                i += 2
                if prev != "value":
                    prev = "prefix"
                last_word = ""
                continue
            if ch == "?" and i + 1 < self.n and self.text[i + 1] == ".":
                i += 2
                prev = "prefix"
                last_word = ""
                continue
            if ch == ".":
                i += 1
                prev = "prefix"
                last_word = ""
                continue
            # Everything else is a single-char operator/punctuation.
            i += 1
            prev = "prefix"
            last_word = ""

        return self.n


def _ts_balance_heuristic(text: str, *, is_tsx: bool) -> bool:
    """Zero-false-positive bracket/string/template balance check for TS/TSX.

    Returns False only when a clean scan finds mismatched/unclosed brackets;
    returns True on any ambiguity so valid code is never reported as broken.
    """
    try:
        scanner = _TSBalanceScanner(text, is_tsx=is_tsx)
        i = 0
        if text.startswith("#!"):
            nl = text.find("\n")
            i = len(text) if nl == -1 else nl + 1
        scanner.scan_code(i)
    except RecursionError:
        return True
    if scanner.uncertain:
        return True
    if scanner.broken or scanner.stack:
        return False
    return True


def introduced_parse_failure(prev: str, next: str, file_path: str | Path) -> bool:
    """True when `prev` parses and `next` does not, for the given file path."""
    if source_parses(next, file_path):
        return False
    return source_parses(prev, file_path)
